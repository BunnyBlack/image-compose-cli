"""Deterministic image-compositing CLI: curved-surface decal projection and multi-subject stage compositing."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from collections import deque
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter


MAX_YAW_DEG = 35.0
MAX_PITCH_DEG = 25.0
MAX_ROLL_DEG = 30.0
MIN_JACOBIAN_DET = 1e-6


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, np.power(np.clip((x + 0.055) / 1.055, 0.0, 1.0), 2.4))


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    if edge1 <= edge0:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


PAD = 2


def check_image_format(im: Image.Image, role: str, modes=("RGB", "RGBA")) -> None:
    if getattr(im, "n_frames", 1) > 1 or getattr(im, "is_animated", False):
        raise ValueError(f"{role} must be a single-frame image")
    # Some decoders expose an 8-bit Pillow mode even for 16-bit RGB(A) files.
    tiles = getattr(im, "tile", ())
    raw_modes = [str(args[0] if isinstance(args, tuple) and args else args) for _, _, _, args in tiles]
    known_format = im.format in {"PNG", "JPEG", "TIFF", "BMP", "WEBP", "PPM"}
    native_bytes = bool(tiles) and all(tile[0] == "raw" and raw in {"RGB", "RGBA", "BGR", "BGRA", "RGBX", "BGRX"}
                                       for tile, raw in zip(tiles, raw_modes))
    if not known_format and not native_bytes:
        raise ValueError(f"{role}: source bit depth cannot be verified for {im.format}; use an 8-bit PNG")
    scaled_pixmap = any(codec in ("ppm", "ppm_plain") and isinstance(args, tuple) and args[1] > 255
                        for codec, _, _, args in tiles)
    bits = getattr(im, "tag_v2", {}).get(258, ())
    if isinstance(bits, int):
        bits = (bits,)
    if (im.mode not in modes or "transparency" in im.info
            or scaled_pixmap or any("16" in raw for raw in raw_modes) or any(n > 8 for n in bits)):
        raise ValueError(f"{role} must use native 8-bit {'/'.join(modes)} without keyed transparency "
                         f"(got {im.mode}, decoder {raw_modes})")


def load_tight_decal(decal_path: Path | io.BytesIO, alpha_threshold: int = 8,
                     blend_space: str = "srgb") -> tuple[np.ndarray, dict[str, Any]]:
    with Image.open(decal_path) as im:
        check_image_format(im, "decal")
        arr = np.asarray(im.convert("RGBA"))
    alpha = arr[..., 3]
    ys, xs = np.where(alpha > alpha_threshold)
    if not xs.size:
        raise ValueError(f"No decal pixels above alpha threshold {alpha_threshold}")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = arr[y0:y1, x0:x1].astype(np.float32) / 255
    a = crop[..., 3]
    mirror_err = float(np.mean(np.abs(a - a[:, ::-1])))
    if blend_space == "linear":
        crop[..., :3] = srgb_to_linear(crop[..., :3])
    crop[..., :3] *= a[..., None]
    return np.pad(crop, ((PAD, PAD), (PAD, PAD), (0, 0))), {
        "source_size": [arr.shape[1], arr.shape[0]],
        "ink_bbox": [x0, y0, x1, y1], "ink_wh": [x1 - x0, y1 - y0],
        "aspect": (x1 - x0) / (y1 - y0), "uv_mirror_error": round(mirror_err, 5),
    }


def project_geometry(u, v, *, w_half, h_half, bulge, v_bulge, yaw_rad, pitch_rad,
                     roll_rad, focal_mult, cx, cy, need_front=True):
    """Camera-space projection and its four analytic UV partial derivatives."""
    u, v = np.asarray(u, dtype=np.float32), np.asarray(v, dtype=np.float32)
    angle = bulge * (math.pi / 2)
    if angle > 1e-6:
        theta = u * angle
        st, ct = np.sin(theta), np.cos(theta)
        x = w_half * (st / angle)
        z = -2 * w_half * (np.sin(theta * 0.5) ** 2 / angle)
    else:
        st, ct = np.zeros_like(u), np.ones_like(u)
        x, z = w_half * u, np.zeros_like(u)
    y = h_half * v
    z = z + v_bulge * h_half * (1 - v * v)
    ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
    cb, sb = math.cos(pitch_rad), math.sin(pitch_rad)
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)

    # Rows of the rotation matrix, including the image-plane roll.
    xx, xy, xz = cr*ca + sr*sb*sa, -sr*cb, cr*sa - sr*sb*ca
    yx, yy, yz = sr*ca - cr*sb*sa, cr*cb, sr*sa + cr*sb*ca
    zx, zy, zz = -cb*sa, -sb, cb*ca
    px, py, pz = xx*x + xy*y + xz*z, yx*x + yy*y + yz*z, zx*x + zy*y + zz*z
    f = focal_mult * w_half
    depth = f - pz
    # Behind-camera points are marked invalid below. Keep Newton arithmetic finite.
    safe_depth = np.maximum(depth, f * 1e-6)
    scale = f / safe_depth
    xp, yp = px * scale, py * scale

    slope = -2 * v_bulge * v
    xu, yu, zu = w_half*(xx*ct - xz*st), w_half*(yx*ct - yz*st), w_half*(zx*ct - zz*st)
    xv, yv, zv = h_half*(xy + xz*slope), h_half*(yy + yz*slope), h_half*(zy + zz*slope)
    j = (scale * (xu + (px / safe_depth) * zu), scale * (xv + (px / safe_depth) * zv),
         scale * (yu + (py / safe_depth) * zu), scale * (yv + (py / safe_depth) * zv))

    front = None
    if need_front:
        # dP/du cross dP/dv, divided by the common positive w_half*h_half.
        ny = -ct * slope
        nx_cam = xx*st + xy*ny + xz*ct
        ny_cam = yx*st + yy*ny + yz*ct
        nz_cam = zx*st + zy*ny + zz*ct
        view_length = np.hypot(np.hypot(px, py), depth)
        cosine = (-nx_cam*px - ny_cam*py + nz_cam*depth) / (
            np.hypot(1, ny) * np.maximum(view_length, f * 1e-6))
        front = np.asarray(np.where(depth > f * 1e-6, np.clip(cosine, -1, 1), -1), dtype=np.float32)
    return (np.asarray(xp + cx, dtype=np.float32), np.asarray(yp + cy, dtype=np.float32),
            front, tuple(np.asarray(part, dtype=np.float32) for part in j))


def forward_project(u, v, **kw):
    return project_geometry(u, v, **kw)[:3]


def refine_inverse(u, v, x_target, y_target, iters, kw):
    """Take damped Newton steps and validate the resulting front-sheet solution."""
    # Absolute screen coordinates lose fractional precision far from the origin.
    tolerance = np.maximum(2e-5, 2 * np.finfo(np.float32).eps * np.maximum(np.abs(x_target), np.abs(y_target)))
    for _ in range(iters):
        fx, fy, _, (xu, xv, yu, yv) = project_geometry(u, v, need_front=False, **kw)
        ex, ey = fx - x_target, fy - y_target
        moving = (np.abs(ex) + np.abs(ey)) > tolerance
        if not np.any(moving):
            break
        det = xu*yv - xv*yu
        inv = np.divide(1, det, out=np.zeros_like(det), where=moving & (det > MIN_JACOBIAN_DET))
        next_u = np.clip(u - np.clip((yv*ex - xv*ey)*inv, -.5, .5), -1.5, 1.5)
        next_v = np.clip(v - np.clip((xu*ey - yu*ex)*inv, -.5, .5), -1.5, 1.5)
        if np.array_equal(u, next_u) and np.array_equal(v, next_v):
            break
        u, v = next_u, next_v
    fx, fy, front, j = project_geometry(u, v, **kw)
    xu, xv, yu, yv = j
    valid = ((np.abs(u) <= 1) & (np.abs(v) <= 1) & (front > 0)
             & (xu*yv - xv*yu > MIN_JACOBIAN_DET)
             & (np.hypot(fx - x_target, fy - y_target) < np.maximum(.05, 8 * tolerance)))
    return u, v, valid, j


def front_seed_grid(kw):
    axis = np.linspace(-1, 1, 9, dtype=np.float32)
    u, v = np.meshgrid(axis, axis)
    x, y, front = forward_project(u, v, **kw)
    return tuple(a[front > 0] for a in (u, v, x, y))


def invert_project(x_target, y_target, *, iters=8, return_jacobian=False, seeds=None, **kw):
    """Invert the front-facing sheet, retrying failed samples from nearby visible UVs."""
    x, y = np.broadcast_arrays(x_target, y_target)
    shape = x.shape
    x, y = x.ravel(), y.ravel()
    cr, sr = math.cos(kw["roll_rad"]), math.sin(kw["roll_rad"])
    dx, dy = x - kw["cx"], y - kw["cy"]
    u = np.clip((dx*cr + dy*sr) / (kw["w_half"] * max(.35, math.cos(kw["yaw_rad"]))), -1.35, 1.35)
    v = np.clip((dy*cr - dx*sr) / (kw["h_half"] * max(.35, math.cos(kw["pitch_rad"]))), -1.35, 1.35)
    u, v, valid, j = refine_inverse(u.astype(np.float32), v.astype(np.float32), x, y, iters, kw)
    missing = np.flatnonzero(~valid)
    if missing.size:
        su, sv, sx, sy = front_seed_grid(kw) if seeds is None else seeds
        if su.size:
            tx, ty = x[missing], y[missing]
            distance = np.full(tx.shape, np.inf)
            nearest = np.zeros(tx.shape, dtype=np.intp)
            for i in range(su.size):
                d = np.hypot(sx[i] - tx, sy[i] - ty)
                nearer = d < distance
                nearest[nearer] = i
                np.minimum(distance, d, out=distance)
            retry_iters = max(32, 4 * iters)
            ru, rv, ok, rj = refine_inverse(su[nearest], sv[nearest], tx, ty, retry_iters, kw)
            recovered = missing[ok]
            valid[recovered] = True
            for primary, retry in zip((u, v, *j), (ru, rv, *rj)):
                primary[recovered] = retry[ok]
    u, v, valid = (a.reshape(shape) for a in (u, v, valid))
    if return_jacobian:
        return u, v, valid, tuple(a.reshape(shape) for a in j)
    return u, v, valid


def sample_premul_bilinear(pre, u, v, valid):
    h, w = pre.shape[:2]

    def texel_coordinate(uv, padded_length):
        length = padded_length - 2 * PAD
        # UV edges enclose whole texels; a native-scale sample hits its texel center.
        edge = np.clip(uv, -1, 1)
        inside = np.clip((edge + 1) * (.5 * length) - .5, 0, length - 1)
        return np.clip(PAD + inside + (uv - edge) * (.5 * length), 0, padded_length - 1)

    sx, sy = texel_coordinate(u, w), texel_coordinate(v, h)
    ix, iy = sx.astype(np.intp), sy.astype(np.intp)
    wx = (sx - ix.astype(np.float32))[..., None]
    wy = (sy - iy.astype(np.float32))[..., None]
    ix1, iy1 = np.minimum(ix + 1, w - 1), np.minimum(iy + 1, h - 1)
    top = pre[iy, ix] * (1 - wx) + pre[iy, ix1] * wx
    bottom = pre[iy1, ix] * (1 - wx) + pre[iy1, ix1] * wx
    return np.where(np.asarray(valid)[..., None], top * (1 - wy) + bottom * wy, 0)


def halve_axis(texture, axis):
    """Equal-area box integration, including the fractional edges of odd-sized levels."""
    src = np.swapaxes(texture, 0, axis)
    n = len(src)
    count = (n + 1) // 2
    if n == 1:
        return texture
    if n % 2 == 0:
        return np.swapaxes((src[::2] + src[1::2]) * .5, 0, axis)
    edges = np.arange(count + 1, dtype=np.float64) * (n / count)
    start = np.floor(edges[:-1]).astype(np.intp)
    total = np.zeros((count, *src.shape[1:]), dtype=np.float32)
    for offset in range(3):
        i = start + offset
        width = np.maximum(0, np.minimum(edges[1:], i + 1) - np.maximum(edges[:-1], i))
        total += src[np.minimum(i, n - 1)] * (width * count / n).astype(np.float32)[:, None, None]
    return np.swapaxes(total, 0, axis)


def mip_pyramid(padded):
    levels = [padded]
    core = padded[PAD:-PAD, PAD:-PAD]
    while max(core.shape[:2]) > 1:
        core = halve_axis(halve_axis(core, 1), 0)
        levels.append(np.pad(core, ((PAD, PAD), (PAD, PAD), (0, 0))))
    return levels


def sample_mips(levels, u, v, valid, j, ss):
    h, w = levels[0].shape[:2]
    xu, xv, yu, yv = j
    det = xu*yv - xv*yu
    # Inverse-Jacobian columns are the texture-space steps along screen X and Y.
    du = (w - 2*PAD) / (2*ss)
    dv = (h - 2*PAD) / (2*ss)
    footprint = np.maximum(np.hypot(yv*du, yu*dv), np.hypot(xv*du, xu*dv))
    footprint = np.divide(footprint, det, out=np.zeros_like(det), where=valid)
    lod = np.clip(np.log2(np.maximum(1, footprint)), 0, len(levels) - 1)
    if not np.any(lod):
        return sample_premul_bilinear(levels[0], u, v, valid)
    out = np.zeros((*u.shape, 4), dtype=np.float32)
    for i in range(int(lod.min()), int(np.ceil(lod.max())) + 1):
        weight = 1 - np.abs(lod - i)
        use = valid & (weight > 0)
        if np.any(use):
            out[use] += sample_premul_bilinear(levels[i], u[use], v[use], True) * weight[use, None]
    return out


def project_texture(pre, roi, kw, ss, tile_size=None):
    x0, y0, x1, y1 = roi
    if tile_size is None:
        # Keep the Newton solver's working set near 128 x 128 subpixel samples.
        tile_size = max(1, 128 // ss)
    dst = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
    grid = np.linspace(-1, 1, 41, dtype=np.float32)
    px, py, front = forward_project(*np.meshgrid(grid, grid), **kw)
    if not np.any(front > 0):
        return dst
    # At a silhouette or near plane, a sampled front-only bbox can miss an extremum.
    if np.all(front > 0):
        bx0, by0 = max(x0, math.floor(px.min()) - 4), max(y0, math.floor(py.min()) - 4)
        bx1, by1 = min(x1, math.ceil(px.max()) + 5), min(y1, math.ceil(py.max()) + 5)
    else:
        bx0, by0, bx1, by1 = roi
    if bx0 >= bx1 or by0 >= by1:
        return dst
    levels = mip_pyramid(pre)
    seeds = front_seed_grid(kw)
    sub = (np.arange(ss, dtype=np.float32) + .5) / ss
    for top in range(by0, by1, tile_size):
        bottom = min(by1, top + tile_size)
        ys = (np.arange(top, bottom, dtype=np.float32)[:, None] + sub).ravel()
        for left in range(bx0, bx1, tile_size):
            right = min(bx1, left + tile_size)
            xs = (np.arange(left, right, dtype=np.float32)[:, None] + sub).ravel()
            u, v, valid, j = invert_project(*np.meshgrid(xs, ys), return_jacobian=True, seeds=seeds, **kw)
            samples = sample_mips(levels, u, v, valid, j, ss)
            dst[top-y0:bottom-y0, left-x0:right-x0] = samples.reshape(
                bottom - top, ss, right - left, ss, 4).mean(axis=(1, 3))
    return dst


def analyze_surface(base_rgb: np.ndarray, roi: list[int], surface_mode: str,
                    visible_base: np.ndarray | None = None) -> dict[str, Any]:
    """Estimate target surface mask, luminance stats, and optional skin-surface landmarks inside ROI."""
    x0, y0, x1, y1 = roi
    crop = base_rgb[y0:y1, x0:x1].astype(np.float32)
    ch, cw = crop.shape[:2]
    r, g, b = crop[..., 0], crop[..., 1], crop[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    visible_roi = None if visible_base is None else visible_base[y0:y1, x0:x1]
    roi_luma = luma if visible_roi is None else luma[visible_roi]
    if not roi_luma.size:
        roi_luma = np.zeros(1, dtype=luma.dtype)
    roi_median = float(np.median(roi_luma) / 255)
    if surface_mode == "generic":
        surf_mask = np.ones((ch, cw), dtype=bool)
        l_norm = roi_luma / 255.0
        return {
            "surface_mode": "generic",
            "roi_luma_median": round(roi_median, 4),
            "surface_mask": surf_mask,
            "surface_luma_median": round(float(np.median(l_norm)), 4),
            "surface_luma_p85": round(float(np.percentile(l_norm, 85)), 4),
            "surface_luma_p95": round(float(np.percentile(l_norm, 95)), 4),
            "span_width_px": round(float(cw * 0.7), 1),
            "anchor_candidates": [],
            "lower_edge_y": None,
        }

    # `skin` mode: contiguous warm-skin region + upper dip anchor candidates & lower boundary hint
    warm_skin = (luma > 55.0) & (r >= g - 4.0) & (r >= b + 4.0) & ((r - b) < 95.0)
    if visible_roi is not None:
        warm_skin &= visible_roi
    sy0, sy1 = int(ch * 0.22), int(ch * 0.72)
    sx0, sx1 = int(cw * 0.28), int(cw * 0.72)
    sy1, sx1 = max(sy0 + 1, sy1), max(sx0 + 1, sx1)
    seeds = crop[sy0:sy1, sx0:sx1][warm_skin[sy0:sy1, sx0:sx1]]
    if not seeds.size:
        seeds = crop[warm_skin]
    skin_med_rgb = np.median(seeds, axis=0) if seeds.size else np.zeros(3, dtype=np.float32)

    dr = crop[..., 0] - skin_med_rgb[0]
    dg = crop[..., 1] - skin_med_rgb[1]
    db = crop[..., 2] - skin_med_rgb[2]
    d_luma = 0.299 * dr + 0.587 * dg + 0.114 * db
    c_r = dr - d_luma
    c_g = dg - d_luma
    c_b = db - d_luma
    chroma_dist = np.sqrt(c_r * c_r + c_g * c_g + c_b * c_b)

    skin_mask = ((chroma_dist < 28.0) & (d_luma > -85.0) & (d_luma < 45.0)
                 & (luma > 30.0) & (r >= g - 6) & (r >= b + 2) & bool(seeds.size))
    if visible_roi is not None:
        skin_mask &= visible_roi

    cy_c, cx_c = ch // 2, cw // 2
    if not skin_mask[cy_c, cx_c]:
        ys_s, xs_s = np.where(skin_mask)
        if ys_s.size > 0:
            idx = int(np.argmin((ys_s - cy_c) ** 2 + (xs_s - cx_c) ** 2))
            cy_c, cx_c = int(ys_s[idx]), int(xs_s[idx])

    # Flood entire connected runs at once (four-neighbour connectivity).
    if skin_mask[cy_c, cx_c]:
        component = np.zeros_like(skin_mask)
        queue = deque([(cy_c, cx_c)])
        while queue:
            row, col = queue.popleft()
            if component[row, col]:
                continue
            gaps_left = np.flatnonzero(~skin_mask[row, :col])
            gaps_right = np.flatnonzero(~skin_mask[row, col:])
            left = int(gaps_left[-1]) + 1 if gaps_left.size else 0
            right = col + int(gaps_right[0]) if gaps_right.size else cw
            component[row, left:right] = True
            for neighbor in (row - 1, row + 1):
                if 0 <= neighbor < ch:
                    runs = skin_mask[neighbor, left:right] & ~component[neighbor, left:right]
                    starts = np.flatnonzero(runs & ~np.r_[False, runs[:-1]])
                    queue.extend((neighbor, left + int(i)) for i in starts)
        skin_mask = component

    detected = np.count_nonzero(skin_mask) > 50
    reference = (luma[skin_mask] if detected else roi_luma) / 255
    l_med, l_p85, l_p95 = np.percentile(reference, [50, 85, 95])
    row_widths = skin_mask.sum(axis=1)
    valid_rows = np.where(row_widths > cw * 0.2)[0]
    span_width_px = float(np.median(row_widths[valid_rows])) if valid_rows.size > 0 else float(cw * 0.65)

    unit = min(cw, ch)
    erosion = 2 * min(10, max(1, round(unit * .025))) + 1
    blur_radius = min(16, max(1, unit * .045))
    eroded = Image.fromarray((skin_mask * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(erosion))
    interior = np.asarray(eroded) > 127
    if visible_roi is not None:
        # Keep hidden colors out of the blur used to locate skin landmarks.
        luma = np.where(visible_roi, luma, l_med * 255)
    blur_luma = np.asarray(
        Image.fromarray(np.clip(luma, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur_radius)),
        dtype=np.float32,
    )
    dip = np.maximum(0.0, blur_luma - luma)
    band = np.zeros_like(interior)
    band[int(ch * 0.08) : int(ch * 0.55), int(cw * 0.25) : int(cw * 0.75)] = True
    score = np.where(interior & band, dip, 0.0)
    anchor_candidates = []
    max_dip = float(score.max()) if score.size > 0 else 0.0
    if detected and max_dip > 10.0:
        work = score.copy()
        for _ in range(2):
            idx = int(np.argmax(work))
            val = float(work.flat[idx])
            if val < max(10.0, max_dip * 0.55):
                break
            py, px = divmod(idx, cw)
            anchor_candidates.append({"x": int(x0 + px), "y": int(y0 + py), "score": round(val, 2)})
            work[max(0, py - 18) : min(ch, py + 19), max(0, px - 18) : min(cw, px + 19)] = 0.0

    def lower_edge(col, start):
        gaps = np.flatnonzero(~skin_mask[start:, col])
        return y0 + start + int(gaps[0]) if gaps.size else y1

    for cand in anchor_candidates:
        cand["lower_edge_y"] = lower_edge(cand["x"] - x0, cand["y"] - y0 + 1)
    lower_edge_y = (anchor_candidates[0]["lower_edge_y"] if anchor_candidates
                    else lower_edge(cw // 2, int(ch * .35)))

    return {
        "surface_mode": "skin",
        "skin_detected": bool(detected),
        "roi_luma_median": round(roi_median, 4),
        "surface_mask": skin_mask,
        "surface_luma_median": round(float(l_med), 4),
        "surface_luma_p85": round(float(l_p85), 4),
        "surface_luma_p95": round(float(l_p95), 4),
        "span_width_px": round(span_width_px, 1),
        "anchor_candidates": anchor_candidates,
        "lower_edge_y": int(lower_edge_y) if detected else None,
    }


def clip_polygon(polygon, roi, pad):
    """Clip before scaling to Pillow drawing coordinates (Sutherland-Hodgman)."""
    points = polygon
    x0, y0, x1, y1 = roi
    for axis, bound, lower in ((0, x0-pad, True), (0, x1+pad, False),
                               (1, y0-pad, True), (1, y1+pad, False)):
        if not points:
            break
        clipped = []
        prev = points[-1]
        prev_in = prev[axis] >= bound if lower else prev[axis] <= bound
        for curr in points:
            curr_in = curr[axis] >= bound if lower else curr[axis] <= bound
            if prev_in != curr_in:
                # Exact intersections keep even extreme finite endpoints from losing
                # a near-origin crossing to overflow or cancellation.
                a, b = Fraction(prev[axis]), Fraction(curr[axis])
                c, d = Fraction(prev[1-axis]), Fraction(curr[1-axis])
                cross = c + (bound-a) * (d-c) / (b-a)
                clipped.append((bound, cross) if axis == 0 else (cross, bound))
            if curr_in:
                clipped.append(curr)
            prev, prev_in = curr, curr_in
        points = clipped
    return [(float(x), float(y)) for x, y in points]


def rasterize_occluders(
    shape_hw: tuple[int, int],
    roi: list[int],
    occluders: list[list[list[float]]],
    visible_mask_path: str | None,
    feather_px: float,
) -> np.ndarray:
    """Return float32 visibility multiplier in [0, 1] for the ROI."""
    x0, y0, x1, y1 = roi
    ch, cw = y1 - y0, x1 - x0
    vis = np.ones((ch, cw), dtype=np.float32)

    if visible_mask_path:
        with Image.open(visible_mask_path) as im:
            if im.mode not in ("1", "L", "RGB", "LA", "RGBA"):
                raise ValueError(f"Unsupported visible_mask mode: {im.mode}")
            check_image_format(im, "visible_mask", ("1", "L", "RGB", "LA", "RGBA"))
            m = im.convert("L")
            if "A" in im.getbands():
                alpha = im.getchannel("A")
                m = ImageChops.multiply(m, alpha)
                if m.getbbox() is None:
                    m = alpha
            if feather_px:
                m = m.filter(ImageFilter.GaussianBlur(feather_px))
        if m.size == (shape_hw[1], shape_hw[0]):
            m = m.crop((x0, y0, x1, y1))
        elif m.size != (cw, ch):
            raise ValueError(f"visible_mask size {m.size} matches neither full image nor ROI {(cw, ch)}")
        vis *= np.asarray(m, dtype=np.float32) / 255.0

    if occluders:
        ss = 4
        occ_img = Image.new("L", (cw * ss, ch * ss), 255)
        draw = ImageDraw.Draw(occ_img)
        for poly in occluders:
            clipped = clip_polygon(poly, roi, max(4, math.ceil(4 * feather_px)))
            pts = [((x - x0) * ss, (y - y0) * ss) for x, y in clipped]
            if len(pts) >= 3:
                draw.polygon(pts, fill=0)
        occ_img = occ_img.resize((cw, ch), Image.Resampling.BOX)
        if feather_px > 0:
            occ_img = occ_img.filter(ImageFilter.GaussianBlur(radius=feather_px))
        vis *= np.asarray(occ_img, dtype=np.float32) / 255.0

    return np.clip(vis, 0.0, 1.0)


def blur_working_pixels(values, radius):
    """Approximate a Gaussian by three fractional box passes without 8-bit quantization."""
    if radius == 0:
        return values
    variance = radius**2 / 3
    k = math.floor((math.sqrt(12*variance + 1) - 1) / 2)
    edge = (2*k + 1) * (variance - k*(k + 1)/3) / (2*((k + 1)**2 - variance))
    norm = 2*k + 1 + 2*edge
    result = values
    for axis in (0, 1):
        a = np.moveaxis(result, axis, 0)
        n = len(a)
        left = np.arange(n) - k
        right = np.arange(n) + k + 1
        shape = (n,) + (1,) * (a.ndim - 1)
        for _ in range(3):
            prefix = np.empty((n + 1, *a.shape[1:]), dtype=np.float64)
            prefix[0] = 0
            np.cumsum(a, axis=0, dtype=np.float64, out=prefix[1:])
            middle = prefix[np.minimum(right, n)] - prefix[np.maximum(left, 0)]
            middle += np.maximum(-left, 0).reshape(shape) * a[0]
            middle += np.maximum(right - n, 0).reshape(shape) * a[-1]
            ends = a[np.maximum(left - 1, 0)] + a[np.minimum(right, n - 1)]
            a = ((middle + edge * ends) / norm).astype(np.float32)
        result = np.moveaxis(a, 0, axis)
    return np.clip(result, 0, 1)


def validate_mask(mask):
    if not np.all(np.isfinite(mask)) or np.any((mask < 0) | (mask > 1)):
        raise ValueError("Effective alpha mask must be finite and within [0, 1]")


def mask_bytes(mask):
    validate_mask(mask)
    return np.where(mask > 0, np.maximum(1, np.rint(mask * 255)), 0).astype(np.uint8)


def blend_decal_onto_roi(
    base_roi_u8, premul_rgba, vis_mask, *, surface_luma_median, ink_mode, blend_space,
    opacity, highlight_knockout, highlight_offset, highlight_span, halo_strength, halo_radius,
    emissive_glow, halo_color=(1, 1, 1), emissive_glow_radius=3.5, base_alpha_mode="source-over",
):
    base = base_roi_u8[..., :3].astype(np.float32) / 255
    rgba_over = base_roi_u8.shape[2] == 4 and base_alpha_mode == "source-over"
    base_a = base_roi_u8[..., 3].astype(np.float32) / 255 if rgba_over else 1.
    base_luma = .299*base[..., 0] + .587*base[..., 1] + .114*base[..., 2]
    h_start = float(np.clip(surface_luma_median + highlight_offset, .05, .96))
    h_end = min(1., h_start + highlight_span)
    spec = smoothstep(h_start, h_end, base_luma) * base_a
    alpha = np.clip(premul_rgba[..., 3], 0, 1)
    ink = np.divide(premul_rgba[..., :3], alpha[..., None], out=np.zeros_like(base),
                    where=alpha[..., None] > 0)
    ink = np.clip(ink, 0, 1)
    eff_alpha = alpha * (opacity * (1 - highlight_knockout * spec)) * vis_mask
    layers = [(ink, eff_alpha, ink_mode)]
    if opacity and halo_strength and halo_radius:
        visible_alpha = alpha * vis_mask
        ring = np.maximum(0, blur_working_pixels(visible_alpha, halo_radius) - visible_alpha)
        halo_a = np.clip(ring * halo_strength * opacity * vis_mask * (1 - .5*spec), 0, 1) * base_a
        tint = np.asarray(halo_color, dtype=np.float32)
        layers.append((srgb_to_linear(tint) if blend_space == "linear" else tint, halo_a, "multiply"))
    if opacity and ink_mode == "emissive" and emissive_glow:
        glow = blur_working_pixels(premul_rgba[..., :3] * vis_mask[..., None], emissive_glow_radius)
        glow = np.clip(glow * (emissive_glow * opacity * vis_mask * (1 - .7*spec))[..., None], 0, 1)
        glow_a = np.max(glow, axis=-1)
        color = np.divide(glow, glow_a[..., None], out=np.zeros_like(glow), where=glow_a[..., None] > 0)
        layers.append((color, glow_a, "screen"))

    final_mask = np.zeros_like(alpha)
    for _, coverage, _ in layers:
        validate_mask(coverage)
        final_mask += (1 - final_mask) * coverage
    validate_mask(final_mask)

    rgb = srgb_to_linear(base) if blend_space == "linear" else base
    dest_a = base_a[..., None] if rgba_over else 1.
    for color, coverage, mode in layers:
        if mode == "multiply":
            blended = rgb * color
        elif mode == "softlight":
            d = np.where(rgb <= .25, ((16*rgb - 12)*rgb + 4)*rgb, np.sqrt(rgb))
            blended = np.where(color <= .5, rgb - (1 - 2*color)*rgb*(1 - rgb),
                               rgb + (2*color - 1)*(d - rgb))
        elif mode == "screen":
            blended = 1 - (1 - rgb)*(1 - color)
        else:  # Normal paint and the luminous core.
            blended = color
        a = coverage[..., None]
        if rgba_over:
            next_a = a + dest_a*(1 - a)
            premul = a*((1 - dest_a)*color + dest_a*blended) + (1 - a)*dest_a*rgb
            rgb = np.divide(premul, next_a, out=np.zeros_like(rgb), where=next_a > 0)
            dest_a = next_a
        else:
            rgb = (1 - a)*rgb + a*blended
    srgb = linear_to_srgb(rgb) if blend_space == "linear" else np.clip(rgb, 0, 1)
    out = base_roi_u8.copy()
    out[..., :3] = np.rint(srgb * 255).astype(np.uint8)
    if rgba_over:
        out[..., 3:4] = np.rint(dest_a * 255).astype(np.uint8)
    out[final_mask == 0] = base_roi_u8[final_mask == 0]
    spec_ink = (alpha > .25) & (spec > .3)
    return out, final_mask, {
        "highlight_reference_luma": surface_luma_median,
        "highlight_luma_range": [round(h_start, 4), round(h_end, 4)],
        "highlight_residual": round(float(np.mean(eff_alpha[spec_ink])), 4) if np.any(spec_ink) else 0.,
    }


def render_grid_overlay(
    base_roi_u8: np.ndarray,
    roi: list[int],
    proj_kw: dict[str, Any],
    scale: int = 3,
) -> Image.Image:
    x0, y0, x1, y1 = roi
    ch, cw = y1 - y0, x1 - x0
    img = Image.fromarray(base_roi_u8).resize((cw * scale, ch * scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(img)

    def to_px(ux: np.ndarray, vy: np.ndarray) -> list[tuple[float, float]]:
        xr, yr, fc = forward_project(ux, vy, **proj_kw)
        return [((float(x) - x0) * scale, (float(y) - y0) * scale) for x, y, c in zip(xr, yr, fc) if c > 0]

    samples = np.linspace(-1.0, 1.0, 65, dtype=np.float32)
    for v_val in (-1.0, -0.5, 0.0, 0.5, 1.0):
        pts = to_px(samples, np.full_like(samples, v_val))
        if len(pts) >= 2:
            color = (0, 240, 255) if abs(v_val) < 1e-3 else ((255, 220, 0) if abs(v_val) > 0.99 else (0, 180, 210))
            width = 2 if abs(v_val) < 1e-3 or abs(v_val) > 0.99 else 1
            draw.line(pts, fill=color, width=width)

    for u_val in (-1.0, -0.5, 0.0, 0.5, 1.0):
        pts = to_px(np.full_like(samples, u_val), samples)
        if len(pts) >= 2:
            color = (255, 50, 160) if abs(u_val) < 1e-3 else ((255, 220, 0) if abs(u_val) > 0.99 else (0, 180, 210))
            width = 3 if abs(u_val) < 1e-3 else (2 if abs(u_val) > 0.99 else 1)
            draw.line(pts, fill=color, width=width)

    cx_p = (proj_kw["cx"] - x0) * scale
    cy_p = (proj_kw["cy"] - y0) * scale
    draw.ellipse((cx_p - 5, cy_p - 5, cx_p + 5, cy_p + 5), outline=(255, 50, 160), width=2)
    return img


def build_four_panel_preview(
    base_roi_u8: np.ndarray,
    comp_roi_u8: np.ndarray,
    final_mask: np.ndarray,
    surface_info: dict[str, Any],
    roi: list[int],
    proj_kw: dict[str, Any],
    occluders: list[list[list[float]]],
    scale: int = 3,
) -> Image.Image:
    x0, y0, x1, y1 = roi
    ch, cw = y1 - y0, x1 - x0
    pw, ph = cw * scale, ch * scale

    if base_roi_u8.shape[2] == 4 or comp_roi_u8.shape[2] == 4:
        yy, xx = np.ogrid[y0:y1, x0:x1]
        gray = np.where((xx // 8 + yy // 8) % 2, 192, 216).astype(np.uint8)
        checker = Image.fromarray(gray).convert("RGB")

        def on_checker(pixels):
            if pixels.shape[2] == 3:
                return pixels
            im = Image.fromarray(pixels)
            return np.asarray(Image.composite(im.convert("RGB"), checker, im.getchannel("A")))

        base_roi_u8, comp_roi_u8 = on_checker(base_roi_u8), on_checker(comp_roi_u8)
    p1_arr = base_roi_u8.astype(np.float32)
    surf_mask = surface_info["surface_mask"]
    if surface_info["surface_mode"] == "skin":
        p1_arr[~surf_mask] = p1_arr[~surf_mask] * 0.55 + np.array([20.0, 40.0, 90.0]) * 0.45
    p1 = Image.fromarray(np.clip(p1_arr, 0, 255).astype(np.uint8)).resize((pw, ph), Image.Resampling.NEAREST)
    d1 = ImageDraw.Draw(p1)

    step = 20 if max(cw, ch) <= 320 else 50
    label_every = step * 2
    for gx in range(((x0 + step - 1) // step) * step, x1, step):
        px = (gx - x0) * scale
        d1.line([(px, 0), (px, 10)], fill=(255, 255, 0), width=1)
        if gx % label_every == 0:
            d1.text((px + 2, 10), str(gx), fill=(255, 255, 0))
    for gy in range(((y0 + step - 1) // step) * step, y1, step):
        py = (gy - y0) * scale
        d1.line([(0, py), (10, py)], fill=(255, 255, 0), width=1)
        if gy % label_every == 0:
            d1.text((12, py - 5), str(gy), fill=(255, 255, 0))

    for idx, cand in enumerate(surface_info["anchor_candidates"]):
        nx = (cand["x"] - x0) * scale
        ny = (cand["y"] - y0) * scale
        d1.line([(nx - 10, ny), (nx + 10, ny)], fill=(0, 255, 100), width=2)
        d1.line([(nx, ny - 10), (nx, ny + 10)], fill=(0, 255, 100), width=2)
        d1.text((nx + 8, ny - 12), f"A{idx}({cand['x']},{cand['y']})", fill=(0, 255, 100))

    if surface_info["lower_edge_y"] is not None:
        ly = (surface_info["lower_edge_y"] - y0) * scale
        if 0 <= ly < ph:
            d1.line([(0, ly), (pw, ly)], fill=(255, 120, 40), width=2)

    for poly in occluders:
        pts = [((x - x0) * scale, (y - y0) * scale) for x, y in clip_polygon(poly, roi, 4)]
        if len(pts) >= 3:
            d1.polygon(pts, outline=(255, 60, 60))

    p2 = render_grid_overlay(comp_roi_u8, roi, proj_kw, scale=scale)
    alpha_u8 = mask_bytes(final_mask)
    p3 = Image.fromarray(np.stack([alpha_u8, alpha_u8, alpha_u8], axis=-1)).resize(
        (pw, ph), Image.Resampling.NEAREST
    )
    p4 = Image.fromarray(comp_roi_u8).resize((pw, ph), Image.Resampling.NEAREST)

    pad = 8
    header = 24
    canvas = Image.new("RGB", (pw * 2 + pad * 3, ph * 2 + header * 2 + pad * 3), (24, 24, 28))
    cd = ImageDraw.Draw(canvas)
    title1 = "1. Surface / Landmarks / Rulers" if surface_info["surface_mode"] == "skin" else "1. ROI / Occluders / Rulers"
    panels = [
        (title1, p1, pad, pad),
        ("2. Projected UV Grid", p2, pad * 2 + pw, pad),
        ("3. Effective Ink Alpha", p3, pad, pad * 2 + header + ph),
        ("4. Lossless Composite (Zoomed)", p4, pad * 2 + pw, pad * 2 + header + ph),
    ]
    for title, im_p, ox, oy in panels:
        cd.text((ox + 4, oy + 4), title, fill=(235, 235, 240))
        canvas.paste(im_p, (ox, oy + header))
    return canvas


# Defaults are applied after CLI overrides so explicit false/zero values survive replay.
DEFAULTS = dict(surface="generic", anchor_index=0, dx_frac=0., dy_frac=0., width_frac=.55,
                yaw=0., pitch=0., roll=0., bulge=.30, v_bulge=.04, focal_mult=8., supersample=4,
                ink="multiply", blend_space="srgb", base_alpha_mode="source-over", opacity=.88,
                highlight_knockout=.40, highlight_offset=.04, highlight_span=.08, halo_strength=0.,
                halo_radius=2.5, halo_color=(1., 1., 1.), emissive_glow=.55, emissive_glow_radius=3.5,
                occluder_feather=1.5, clip_to_surface=False, allow_out_of_range=False, preview_scale=3)
CHOICES = dict(surface=("generic", "skin"), ink=("multiply", "softlight", "normal", "emissive"),
               blend_space=("srgb", "linear"), base_alpha_mode=("source-over", "preserve"))


def finite_number(value, name, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if integer and int(value) != value:
        raise ValueError(f"{name} must be an integer")
    return int(value) if integer else float(value)


def vector(value, name, size, *, integer=False):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"{name} must have {size} coordinates")
    return [finite_number(v, name, integer=integer) for v in value]


def validate_options(options):
    allowed = DEFAULTS.keys() | {"original", "decal", "out", "json_out", "mask_out", "crop_out",
                                 "roi", "center", "width_px", "occluders", "visible_mask"}
    unknown = options.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown recipe option(s): {', '.join(sorted(unknown))}")
    p = DEFAULTS | options
    for name, default in DEFAULTS.items():
        if isinstance(default, bool):
            if not isinstance(p[name], bool):
                raise ValueError(f"{name} must be a boolean")
        elif isinstance(default, (float, int)):
            p[name] = finite_number(p[name], name, integer=isinstance(default, int))
    if p.get("width_px") is not None:
        p["width_px"] = finite_number(p["width_px"], "width_px")
        if p["width_px"] <= 0:
            raise ValueError("width_px must be positive")
    for key in ("width_frac", "highlight_span"):
        if p[key] <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ("bulge", "halo_strength", "halo_radius", "emissive_glow", "emissive_glow_radius",
                "occluder_feather", "anchor_index"):
        if p[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    for key in ("opacity", "highlight_knockout"):
        if not 0 <= p[key] <= 1:
            raise ValueError(f"{key} must be within [0, 1]")
    for key in ("supersample", "preview_scale"):
        if not 1 <= p[key] <= 16:
            raise ValueError(f"{key} must be within [1, 16]")
    for key in ("halo_radius", "emissive_glow_radius", "occluder_feather"):
        if p[key] > 512:
            raise ValueError(f"{key} must be at most 512 pixels")
    if not 0.1 <= p["focal_mult"] <= 1e6:
        raise ValueError("focal_mult must be within [0.1, 1000000]")
    for key, choices in CHOICES.items():
        if p[key] not in choices:
            raise ValueError(f"{key} must be one of {choices}")
    for key, n in (("roi", 4), ("center", 2), ("halo_color", 3)):
        if key == "halo_color" or p.get(key) is not None:
            p[key] = vector(p[key], key, n, integer=key == "roi")
    if not all(0 <= c <= 1 for c in p["halo_color"]):
        raise ValueError("halo_color components must be within [0, 1]")
    polygons = p.get("occluders", [])
    if not isinstance(polygons, (list, tuple)):
        raise ValueError("occluders must be a list of polygons")
    p["occluders"] = []
    for poly in polygons:
        if not isinstance(poly, (list, tuple)) or len(poly) < 3:
            raise ValueError("Each occluder must have at least three points")
        p["occluders"].append([vector(point, "occluder point", 2) for point in poly])
    return p


OUTPUT_PATH_KEYS = ("out", "json_out", "mask_out", "crop_out")


def check_output_components(path):
    if os.name == "nt":
        for part in path.parts:
            if part not in (path.anchor, "..") and (part.endswith((".", " ")) or ":" in part):
                raise ValueError(f"Invalid Windows output path component: {part!r}")


def resolve_paths(p, mode, recipe_path):
    if mode not in ("preview", "render"):
        raise ValueError(f"Unknown decal mode: {mode}")
    for key in ("original", "decal", "out"):
        if not p.get(key):
            raise ValueError(f"Missing --{key} (or provide it in the recipe)")
    paths = {}
    if recipe_path is not None:
        paths["recipe"] = Path(recipe_path).resolve()
    for key in ("original", "decal", "visible_mask", "out", "json_out", "mask_out", "crop_out"):
        if p.get(key) is None:
            continue
        if not isinstance(p[key], (str, Path)) or not str(p[key]).strip():
            raise ValueError(f"{key} must be a path")
        path = Path(p[key]).expanduser()
        if key in OUTPUT_PATH_KEYS:
            check_output_components(path)
        paths[key] = path.resolve()
    if "json_out" not in paths:
        paths["json_out"] = paths["out"].with_suffix(".json").resolve()
    for key in OUTPUT_PATH_KEYS:
        if key not in paths:
            continue
        path = paths[key]
        check_output_components(path)
        for other, target in paths.items():
            if other != key and (target == path or (target.exists() and path.exists() and path.samefile(target))):
                raise ValueError(f"{key} aliases {other}: {path}")
            if target in path.parents or path in target.parents:
                raise ValueError(f"Conflicting file and directory paths for {key} and {other}")
        if (key in ("mask_out", "crop_out") or (mode == "render" and key == "out")) and path.suffix.lower() != ".png":
            raise ValueError(f"{key} requires lossless PNG (.png)")
        if path.is_dir():
            raise ValueError(f"{key} is a directory: {path}")
        if any(parent.exists() and not parent.is_dir() for parent in path.parents):
            raise ValueError(f"{key} has a parent that is not a directory: {path}")
    if mode == "preview":
        preview_format = Image.registered_extensions().get(paths["out"].suffix.lower())
        if preview_format not in {"PNG", "JPEG", "WEBP", "BMP", "TIFF"} or preview_format not in Image.SAVE:
            raise ValueError("Preview output requires PNG, JPEG, WebP, BMP or TIFF")
    return paths


@contextmanager
def output_transaction(input_paths=()):
    previous = {}
    created_dirs = []

    def ensure_directory(directory):
        if directory.is_dir():
            return
        if directory != directory.parent:
            ensure_directory(directory.parent)
        try:
            directory.mkdir()
        except FileExistsError:
            if not directory.is_dir():
                raise
        else:
            created_dirs.append(directory)

    def prepare(path):
        ensure_directory(path.parent)
        if path.exists():
            for other in (*input_paths, *previous):
                if other.exists() and path.samefile(other):
                    raise ValueError(f"Output path {path} aliases {other}")
            previous[path] = (path.stat(), path.read_bytes())
        else:
            previous[path] = None
        return path

    try:
        yield prepare
    except BaseException as error:
        failed = []
        for path, snapshot in reversed(previous.items()):
            try:
                if snapshot is None:
                    path.unlink(missing_ok=True)
                else:
                    identity, data = snapshot
                    # A replaced output can now be a link to an input or another output.
                    if path.is_symlink() or (path.exists() and not os.path.samestat(identity, path.stat())):
                        path.unlink()
                    if not path.exists() or path.read_bytes() != data:
                        path.write_bytes(data)
            except OSError as exc:
                failed.append(str(exc))
        for directory in reversed(created_dirs):
            try:
                directory.rmdir()
            except FileNotFoundError:
                pass
            except OSError as exc:
                failed.append(str(exc))
        if failed:
            raise OSError(f"{error}. Could not restore outputs: {', '.join(failed)}") from error
        raise


def run_decal(params: dict[str, Any], mode: str, *, recipe_path=None) -> dict[str, Any]:
    p = validate_options(params)
    paths = resolve_paths(p, mode, recipe_path)
    original_path, decal_path, out_path = paths["original"], paths["decal"], paths["out"]
    surface_mode = p["surface"]
    anchor_idx = p["anchor_index"]
    occluders = p["occluders"]
    pose_violations = [f"|{key}|={abs(p[key]):.1f} > {limit}"
                       for key, limit in (("yaw", MAX_YAW_DEG), ("pitch", MAX_PITCH_DEG), ("roll", MAX_ROLL_DEG))
                       if abs(p[key]) > limit]
    if pose_violations and not p["allow_out_of_range"]:
        return {
            "status": "pose_out_of_range", "violations": pose_violations,
            "suggest": ["Pose exceeds the parametric cylinder gate. Consider a 3D mesh."],
        }
    original_bytes = original_path.read_bytes()
    with Image.open(io.BytesIO(original_bytes)) as im:
        check_image_format(im, "original")
        orig_mode = im.mode
        base = np.array(im)
        metadata = {k: im.info[k] for k in ("icc_profile", "exif", "dpi") if k in im.info}
        orientation = im.getexif().get(274)
        if "exif" not in metadata and im.getexif():
            metadata["exif"] = im.getexif().tobytes()
    full_h, full_w = base.shape[:2]
    roi = p.get("roi") or [0, 0, full_w, full_h]
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= full_w and 0 <= y0 < y1 <= full_h):
        raise ValueError(f"roi {roi} must be non-empty and within the {full_w} x {full_h} canvas")

    decal_bytes = decal_path.read_bytes()
    pre_decal, decal_meta = load_tight_decal(io.BytesIO(decal_bytes), blend_space=p["blend_space"])
    visible_base = base[..., 3] > 0 if orig_mode == "RGBA" and p["base_alpha_mode"] == "source-over" else None
    surface_info = analyze_surface(base[..., :3], roi, surface_mode, visible_base)
    width_px = p.get("width_px")
    if width_px is None:
        width_px = max(24., surface_info["span_width_px"] * p["width_frac"])
    ink_w, ink_h = decal_meta["ink_wh"]
    w_half = width_px * .5
    h_half = w_half / (ink_w / max(1, ink_h))

    candidates = surface_info["anchor_candidates"]
    cand = None
    if candidates:
        anchor_idx = min(anchor_idx, len(candidates) - 1)
        cand = candidates[anchor_idx]
        surface_info["lower_edge_y"] = cand["lower_edge_y"]
    if p.get("center") is not None:
        cx, cy = p["center"]
        center_source = "explicit_center"
    elif cand is not None:
        cx = float(cand["x"])
        cy = cand["y"] + .52 * (cand["lower_edge_y"] - cand["y"])
        center_source = f"auto_anchor_{anchor_idx}"
    else:
        cx, cy = (x0 + x1) * .5, (y0 + y1) * .5
        center_source = "roi_center"

    cx += p["dx_frac"] * width_px
    cy += p["dy_frac"] * width_px
    proj_kw = dict(w_half=w_half, h_half=h_half, bulge=p["bulge"], v_bulge=p["v_bulge"],
                   yaw_rad=math.radians(p["yaw"]), pitch_rad=math.radians(p["pitch"]),
                   roll_rad=math.radians(p["roll"]), focal_mult=p["focal_mult"], cx=cx, cy=cy)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        premul_roi = project_texture(pre_decal, roi, proj_kw, p["supersample"])
    vis_mask = rasterize_occluders((full_h, full_w), roi, occluders, paths.get("visible_mask"), p["occluder_feather"])
    if p["clip_to_surface"] and surface_mode == "skin":
        surface = Image.fromarray(surface_info["surface_mask"].astype(np.uint8) * 255)
        if p["occluder_feather"]:
            surface = surface.filter(ImageFilter.GaussianBlur(p["occluder_feather"]))
        vis_mask *= np.asarray(surface, dtype=np.float32) / 255

    base_roi_u8 = base[y0:y1, x0:x1]
    reference = surface_info["surface_luma_median"]
    footprint = premul_roi[..., 3] > 0
    if surface_mode == "generic":
        samples = footprint
        if visible_base is not None:
            visible = visible_base[y0:y1, x0:x1]
            samples = footprint & visible
            if not np.any(samples):
                samples = visible
        if np.any(samples):
            rgb = base_roi_u8[..., :3][samples].astype(np.float32)
            reference = float(np.median(.299*rgb[:, 0] + .587*rgb[:, 1] + .114*rgb[:, 2]) / 255)
    surface_info["highlight_reference_luma"] = reference
    blend_keys = ("blend_space", "base_alpha_mode", "opacity", "highlight_knockout", "highlight_offset",
                  "highlight_span", "halo_strength", "halo_radius", "halo_color", "emissive_glow", "emissive_glow_radius")
    comp_roi_u8, final_mask, blend_diag = blend_decal_onto_roi(
        base_roi_u8, premul_roi, vis_mask, surface_luma_median=reference, ink_mode=p["ink"],
        **{k: p[k] for k in blend_keys})
    roi_mask = mask_bytes(final_mask)

    ink_present = premul_roi[..., 3] > 0.10
    final_present = final_mask > 0.10
    surf_mask = surface_info["surface_mask"]
    surface_coverage = float(np.mean(surf_mask[final_present])) if np.any(final_present) else 0.0
    occluded_pixels = int(np.count_nonzero(ink_present & (vis_mask < 0.95)))
    occluded_ratio = float(occluded_pixels) / max(1, int(np.count_nonzero(ink_present)))

    ys_f, xs_f = np.where(roi_mask != 0)
    if ys_f.size > 0:
        ink_top_y = int(y0 + ys_f.min())
        ink_bot_y = int(y0 + ys_f.max())
        ink_left_x = int(x0 + xs_f.min())
        ink_right_x = int(x0 + xs_f.max())
        rendered_w = ink_right_x - ink_left_x + 1
        rendered_h = ink_bot_y - ink_top_y + 1
    else:
        ink_top_y = ink_bot_y = ink_left_x = ink_right_x = 0
        rendered_w = rendered_h = 0

    anchor_gap_px = None
    lower_clearance_px = None
    if rendered_w and surface_mode == "skin":
        if cand is not None:
            anchor_gap_px = ink_top_y - cand["y"]
        if surface_info["lower_edge_y"] is not None:
            lower_clearance_px = surface_info["lower_edge_y"] - ink_bot_y

    changed = np.any(comp_roi_u8 != base_roi_u8, axis=-1)
    pixels_changed_outside_alpha = int(np.count_nonzero(changed & (roi_mask == 0)))

    if pixels_changed_outside_alpha:
        raise ValueError("Lossless invariant violated inside the ROI")
    suggest = []
    if not np.any(footprint):
        suggest.append("No visible projection in the ROI. Check center, pose and ROI bounds.")
    if surface_mode == "skin" and not surface_info["skin_detected"]:
        suggest.append("Skin segmentation found at most 50 pixels. Using ROI luminance; check ROI and surface mode.")
    if surface_mode == "skin":
        if surface_coverage < 0.96 and np.any(final_present):
            suggest.append(
                f"surface_coverage={surface_coverage:.3f} < 0.96: reduce width_px/width_frac, shift center, or add occluder polygon."
            )
        if anchor_gap_px is not None and anchor_gap_px < 4:
            suggest.append(f"anchor_gap_px={anchor_gap_px} < 4: decal top is too close to upper landmark; increase dy_frac.")
        if lower_clearance_px is not None and lower_clearance_px < 2:
            suggest.append(
                f"lower_clearance_px={lower_clearance_px} < 2: decal bottom nears/crosses lower edge; adjust dy_frac, shrink width, or add occluder."
            )
    if blend_diag["highlight_residual"] > 0.65:
        suggest.append(f"highlight_residual={blend_diag['highlight_residual']:.3f}: consider increasing highlight_knockout.")
    if 0 < rendered_w < 110:
        suggest.append(f"rendered_width_px={rendered_w} is narrow; ultra-fine lines may look thin.")
    resolved_recipe = {k: p[k] for k in DEFAULTS if k not in ("dx_frac", "dy_frac", "width_frac")}
    resolved_recipe.update(original=str(original_path), decal=str(decal_path), center=[cx, cy], width_px=width_px,
                           roi=roi, occluders=occluders, visible_mask=str(paths["visible_mask"]) if "visible_mask" in paths else None)
    report = {
        "status": "ok", "command": f"decal {mode}", "center_source": center_source,
        "orig_mode": orig_mode, "exif_orientation": orientation, "has_icc_profile": bool(metadata.get("icc_profile")),
        "decal_meta": decal_meta, "surface_info": {k: v for k, v in surface_info.items() if k != "surface_mask"},
        "metrics": {
            "rendered_bbox": [ink_left_x, ink_top_y, ink_right_x + 1, ink_bot_y + 1] if rendered_w else None,
            "rendered_wh": [rendered_w, rendered_h], "anchor_gap_px": anchor_gap_px,
            "lower_clearance_px": lower_clearance_px, "surface_coverage": round(surface_coverage, 4),
            "occluded_ratio": round(occluded_ratio, 4), "pixels_changed_outside_alpha": pixels_changed_outside_alpha,
            **blend_diag,
        },
        "suggest": suggest, "recipe": resolved_recipe, "json_out": str(paths["json_out"]),
    }
    input_paths = tuple(path for key, path in paths.items() if key not in OUTPUT_PATH_KEYS)
    with output_transaction(input_paths) as prepare:
        if mode == "preview":
            panel = build_four_panel_preview(base_roi_u8, comp_roi_u8, final_mask, surface_info,
                                             roi, proj_kw, occluders, scale=p["preview_scale"])
            panel.save(prepare(out_path))
            report["preview_path"] = str(out_path)
        else:
            hashes = {"original_sha256": hashlib.sha256(original_bytes).hexdigest(),
                      "decal_sha256": hashlib.sha256(decal_bytes).hexdigest()}
            full_out = base.copy()
            full_out[y0:y1, x0:x1] = comp_roi_u8
            full_mask = np.zeros((full_h, full_w), np.uint8)
            full_mask[y0:y1, x0:x1] = roi_mask
            Image.fromarray(full_out).save(prepare(out_path), format="PNG", **metadata)
            output_bytes = out_path.read_bytes()
            hashes["output_sha256"] = hashlib.sha256(output_bytes).hexdigest()
            with Image.open(io.BytesIO(output_bytes)) as saved:
                if saved.format != "PNG" or saved.mode != orig_mode or saved.size != (full_w, full_h):
                    raise ValueError("Lossless audit failed: PNG format, dimensions or channels changed")
                disk_pixels = np.asarray(saved)
            del output_bytes
            changed = np.any(disk_pixels != base, axis=-1)
            outside = int(np.count_nonzero(changed & (full_mask == 0)))
            if outside or not np.array_equal(disk_pixels, full_out):
                raise ValueError(f"Lossless disk audit failed: {outside} pixels changed outside effective alpha")
            report["metrics"].update(full_pixels_changed_outside_alpha=outside,
                                     total_pixels_modified=int(np.count_nonzero(changed)))
            report.update(output_path=str(out_path), hashes=hashes)
            for key, array in (("mask_out", full_mask), ("crop_out", comp_roi_u8)):
                if key in paths:
                    Image.fromarray(array).save(prepare(paths[key]), format="PNG")
                    report[key] = str(paths[key])
        content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        prepare(paths["json_out"]).write_text(content + "\n", encoding="utf-8", newline="\r\n")
        if mode == "render":
            for key, path in paths.items():
                if key != "out" and out_path.samefile(path):
                    raise ValueError(f"Audited PNG aliases {key}: {path}")
            if sha256_file(out_path) != hashes["output_sha256"]:
                raise ValueError("Audited PNG changed after writing sidecars")
    return report


class JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parse_occluder_arg(raw):
    points = [pair.split(",") for pair in raw.split(";") if pair.strip()]
    if len(points) < 3 or any(len(point) != 2 for point in points):
        raise argparse.ArgumentTypeError("occluder requires three or more x,y points separated by ';'")
    return [[float(x), float(y)] for x, y in points]


def _add_decal_common_args(parser):
    parser.add_argument("--recipe", type=Path, help="Read raw options or the recipe in a previous JSON report")
    parser.add_argument("--original", help="8-bit RGB/RGBA base image")
    parser.add_argument("--decal", help="8-bit RGB/RGBA decal, cropped to its ink")
    parser.add_argument("--out", help="Output path, required on the CLI or in the recipe (render: PNG)")
    parser.add_argument("--json-out", help="Report path (default: output path with .json suffix)")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                        help="Half-open box inside original (default: full canvas)")
    parser.add_argument("--center", type=float, nargs=2, metavar=("CX", "CY"),
                        help="Full-image center (default: skin anchor or ROI midpoint)")
    parser.add_argument("--width-px", type=float, help="Flat ink width in pixels (default: derive from --width-frac)")
    numeric_help = {
        "anchor_index": "Zero-based skin anchor, clamped to last available",
        "dx_frac": "Horizontal offset in resolved widths", "dy_frac": "Vertical offset in resolved widths",
        "width_frac": "Fraction of estimated span, with 24 px minimum for derived widths",
        "yaw": "Yaw in degrees, gate +/-35", "pitch": "Pitch in degrees, gate +/-25",
        "roll": "Clockwise image rotation in degrees, gate +/-30",
        "bulge": "Horizontal circular arc: half-angle = bulge * 90 degrees",
        "v_bulge": "Vertical parabolic depth in half-heights", "focal_mult": "Focal length in half-widths [0.1,1000000]",
        "supersample": "Samples per output axis [1,16]", "opacity": "Overall opacity [0,1], including effects",
        "highlight_knockout": "Highlight attenuation [0,1]", "highlight_offset": "Offset from reference luma",
        "highlight_span": "Positive luma transition span", "halo_strength": "Outer multiplicative tint strength",
        "halo_radius": "Halo blur radius in pixels [0,512]", "emissive_glow": "Emissive screen glow strength",
        "emissive_glow_radius": "Glow blur radius in pixels [0,512]", "occluder_feather": "Visibility blur radius in pixels [0,512]",
    }
    for key, description in numeric_help.items():
        default = DEFAULTS[key]
        parser.add_argument("--" + key.replace("_", "-"), type=type(default),
                            help=f"{description} (default: {default})")
    for key, choices in CHOICES.items():
        parser.add_argument("--" + key.replace("_", "-"), choices=choices, help=f"Default: {DEFAULTS[key]}")
    parser.add_argument("--halo-color", type=lambda s: [float(v) for v in s.split(",")], metavar="R,G,B",
                        help="Multiplicative tint in sRGB [0,1] (default: 1,1,1)")
    parser.add_argument("--occluder", action="append", type=parse_occluder_arg,
                        help="Hidden polygon 'x1,y1;x2,y2;x3,y3;...' (repeatable)")
    parser.add_argument("--visible-mask", help="Full-image or ROI visibility mask (default: all visible)")
    parser.add_argument("--clip-to-surface", action=argparse.BooleanOptionalAction, default=None,
                        help="Apply the detected skin mask (default: off)")
    parser.add_argument("--allow-out-of-range", action=argparse.BooleanOptionalAction, default=None,
                        help="Override pose gate (default: off)")


def _estimate_bilinear_gradient_bg(rgb_f: np.ndarray, margin_px: int = 32, smooth_k: int = 41) -> tuple[np.ndarray, np.ndarray]:
    """Estimate smooth 2D bilinear row-wise background field B(x,y) from left/right margins."""
    h, w, _ = rgb_f.shape
    m = max(4, min(margin_px, max(4, w // 12)))
    bl = np.median(rgb_f[:, :m, :], axis=1)
    br = np.median(rgb_f[:, w - m :, :], axis=1)
    k = max(3, min(smooth_k | 1, h | 1))
    def _smooth(v: np.ndarray) -> np.ndarray:
        pad = np.pad(v, ((k // 2, k // 2), (0, 0)), mode="edge")
        ker = np.ones(k, dtype=np.float32) / float(k)
        return np.stack([np.convolve(pad[:, c], ker, mode="valid") for c in range(3)], axis=1)
    bl_s = _smooth(bl)
    br_s = _smooth(br)
    t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    bg_2d = bl_s[:, None, :] * (1.0 - t) + br_s[:, None, :] * t
    return bg_2d, 0.5 * (bl_s + br_s)


def _flood_fill_border_bg(mask_candidate: np.ndarray) -> np.ndarray:
    """Return boolean mask of pixels connected to top, left, or right borders."""
    h, w = mask_candidate.shape
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        if mask_candidate[0, x] and not visited[0, x]:
            visited[0, x] = True
            q.append((0, x))
    for y in range(h):
        if mask_candidate[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if mask_candidate[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))
    while q:
        cy, cx = q.popleft()
        if cy > 0 and mask_candidate[cy - 1, cx] and not visited[cy - 1, cx]:
            visited[cy - 1, cx] = True
            q.append((cy - 1, cx))
        if cy + 1 < h and mask_candidate[cy + 1, cx] and not visited[cy + 1, cx]:
            visited[cy + 1, cx] = True
            q.append((cy + 1, cx))
        if cx > 0 and mask_candidate[cy, cx - 1] and not visited[cy, cx - 1]:
            visited[cy, cx - 1] = True
            q.append((cy, cx - 1))
        if cx + 1 < w and mask_candidate[cy, cx + 1] and not visited[cy, cx + 1]:
            visited[cy, cx + 1] = True
            q.append((cy, cx + 1))
    return visited


def _matte_gradient_subject(
    img_path: Path,
    bg_low: float,
    bg_high: float,
    hole_thresh: float,
    defringe: float,
    edge_feather: float,
) -> tuple[Image.Image, np.ndarray, dict[str, Any]]:
    """Matte a subject off a smooth gradient backdrop with border flood fill, flat interior holes, and color unmixing."""
    with Image.open(img_path) as im_raw:
        check_image_format(im_raw, "stage layer")
        im_loaded = im_raw.copy()

    if im_loaded.mode == "RGBA":
        a_np = np.asarray(im_loaded.getchannel("A"), dtype=np.uint8)
        if int(a_np.min()) < 250:
            rgb_np = np.asarray(im_loaded.convert("RGB"), dtype=np.float32)
            m = max(4, min(16, rgb_np.shape[1] // 8))
            bg_row = np.median(np.concatenate([rgb_np[:, :m, :], rgb_np[:, -m:, :]], axis=1), axis=1)
            fg_y, fg_x = np.where(a_np > 127)
            bbox = [int(fg_x.min()), int(fg_y.min()), int(fg_x.max()), int(fg_y.max())] if fg_x.size else [0, 0, 0, 0]
            return im_loaded, bg_row, {
                "source_alpha": True,
                "fg_pixels": int((a_np > 127).sum()),
                "hole_pixels": 0,
                "fg_bbox": bbox,
            }

    rgb_f = np.asarray(im_loaded.convert("RGB"), dtype=np.float32)
    h, w, _ = rgb_f.shape
    bg_2d, bg_row_avg = _estimate_bilinear_gradient_bg(rgb_f)
    diff = np.linalg.norm(rgb_f - bg_2d, axis=2)

    outer_bg = _flood_fill_border_bg(diff < bg_high)
    if hole_thresh > 0.0:
        gx = np.abs(np.diff(rgb_f, axis=1, prepend=rgb_f[:, :1, :])).mean(axis=2)
        gy = np.abs(np.diff(rgb_f, axis=0, prepend=rgb_f[:1, :, :])).mean(axis=2)
        interior_hole = (~outer_bg) & (diff < hole_thresh) & ((gx + gy) < 3.0)
    else:
        interior_hole = np.zeros((h, w), dtype=bool)

    any_bg_u8 = ((outer_bg | interior_hole).astype(np.uint8) * 255)
    near_bg = np.asarray(Image.fromarray(any_bg_u8, mode="L").filter(ImageFilter.MaxFilter(5)), dtype=np.uint8) > 0

    soft = np.clip((diff - bg_low) / max(1.0, bg_high - bg_low), 0.0, 1.0)
    alpha = np.where(near_bg, soft, 1.0)
    alpha = np.where(outer_bg & (diff <= bg_low), 0.0, alpha)
    alpha = np.where(interior_hole & (diff <= min(bg_low, hole_thresh * 0.82)), 0.0, alpha)

    if edge_feather > 0.0:
        a_im = Image.fromarray(np.rint(np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
        a_blur = np.asarray(a_im.filter(ImageFilter.GaussianBlur(radius=edge_feather)), dtype=np.float32) / 255.0
        alpha = np.where(near_bg, a_blur, 1.0)
        alpha = np.where(alpha < 0.015, 0.0, np.where(alpha > 0.992, 1.0, alpha))

    out_rgb = rgb_f.copy()
    if defringe > 0.0:
        semi = (alpha > 0.015) & (alpha < 0.985)
        if np.any(semi):
            a_safe = np.maximum(alpha, 0.16)[..., None]
            unmixed = np.clip((rgb_f - (1.0 - alpha[..., None]) * bg_2d) / a_safe, 0.0, 255.0)
            mix_w = float(np.clip(defringe, 0.0, 1.0))
            out_rgb = np.where(semi[..., None], rgb_f * (1.0 - mix_w) + unmixed * mix_w, rgb_f)

    rgba_u8 = np.concatenate(
        [
            np.rint(np.clip(out_rgb, 0.0, 255.0)).astype(np.uint8),
            np.rint(np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8)[..., None],
        ],
        axis=2,
    )
    fg_y, fg_x = np.where(alpha > 0.5)
    bbox = [int(fg_x.min()), int(fg_y.min()), int(fg_x.max()), int(fg_y.max())] if fg_x.size else [0, 0, 0, 0]
    return Image.fromarray(rgba_u8, mode="RGBA"), bg_row_avg, {
        "source_alpha": False,
        "fg_pixels": int((alpha > 0.5).sum()),
        "hole_pixels": int(interior_hole.sum()),
        "fg_bbox": bbox,
    }


def _parse_rgb_csv(spec: str | list[float] | tuple[float, ...]) -> np.ndarray:
    if isinstance(spec, str):
        parts = [float(x.strip()) for x in spec.split(",")]
    else:
        parts = [float(x) for x in spec]
    if len(parts) != 3 or not all(math.isfinite(v) and 0.0 <= v <= 255.0 for v in parts):
        raise ValueError(f"Expected R,G,B values in [0, 255], got: {spec}")
    return np.array(parts, dtype=np.float32)


def run_stage(params: dict[str, Any]) -> dict[str, Any]:
    layers_raw: list[dict[str, Any]] = list(params.get("layers") or [])
    if not layers_raw:
        raise ValueError("stage requires at least one layer via --spec or --layer")

    out_path = Path(params["out"]).expanduser().resolve()
    json_out = Path(params["json_out"]).expanduser().resolve() if params.get("json_out") else None
    in_paths = {Path(l["path"]).expanduser().resolve() for l in layers_raw}
    if out_path in in_paths:
        raise ValueError("Output path must be distinct from all input layers")
    if json_out is not None and (json_out in in_paths or json_out == out_path):
        raise ValueError("JSON output path must be distinct from inputs and --out")

    bg_low = float(params.get("bg_low", 9.5))
    bg_high = float(params.get("bg_high", 22.0))
    hole_thresh = float(params.get("hole_thresh", 6.0))
    defringe = float(params.get("defringe", 0.90))
    edge_feather = float(params.get("edge_feather", 0.65))
    overlap_shadow = float(params.get("overlap_shadow", 0.20))
    overlap_shadow_radius = float(params.get("overlap_shadow_radius", 22.0))
    shadow_dx, shadow_dy = [float(v) for v in params.get("overlap_shadow_offset", [8.0, 6.0])]
    matte_debug_dir = Path(params["matte_debug_dir"]).expanduser().resolve() if params.get("matte_debug_dir") else None
    if matte_debug_dir is not None:
        matte_debug_dir.mkdir(parents=True, exist_ok=True)

    prepared: list[dict[str, Any]] = []
    bg_ramps: list[np.ndarray] = []
    max_x, max_y = 0, 0

    for idx, lspec in enumerate(layers_raw):
        p = Path(lspec["path"]).expanduser().resolve()
        scale = float(lspec.get("scale", 1.0))
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"Layer scale must be positive, got {scale}")
        x = int(round(float(lspec.get("x", 0))))
        y = int(round(float(lspec.get("y", 0))))
        z = float(lspec.get("z", idx))
        l_low = float(lspec.get("bg_low", bg_low))
        l_high = float(lspec.get("bg_high", bg_high))
        l_hole = float(lspec.get("hole_thresh", hole_thresh))
        l_defringe = float(lspec.get("defringe", defringe))

        rgba, bg_row, meta = _matte_gradient_subject(p, l_low, l_high, l_hole, l_defringe, edge_feather)
        if abs(scale - 1.0) > 1e-4:
            nw = max(1, int(round(rgba.width * scale)))
            nh = max(1, int(round(rgba.height * scale)))
            rgba = rgba.resize((nw, nh), Image.Resampling.LANCZOS)

        if matte_debug_dir is not None:
            rgba.save(matte_debug_dir / f"layer_{idx}_{p.stem}_cutout.png", "PNG")
            rgba.getchannel("A").save(matte_debug_dir / f"layer_{idx}_{p.stem}_alpha.png", "PNG")

        bg_ramps.append(bg_row)
        max_x = max(max_x, x + rgba.width)
        max_y = max(max_y, y + rgba.height)
        prepared.append({
            "index": idx,
            "path": str(p),
            "sha256": sha256_file(p),
            "x": x,
            "y": y,
            "scale": scale,
            "z": z,
            "size": [rgba.width, rgba.height],
            "rgba": rgba,
            "matte_meta": meta,
        })

    if params.get("canvas_size"):
        cw, ch = int(params["canvas_size"][0]), int(params["canvas_size"][1])
    else:
        cw, ch = max(1, max_x), max(1, max_y)
    if cw <= 0 or ch <= 0:
        raise ValueError(f"Canvas size must be positive, got {cw}x{ch}")

    if params.get("bg_top") is not None and params.get("bg_bottom") is not None:
        top_rgb = _parse_rgb_csv(params["bg_top"])
        bot_rgb = _parse_rgb_csv(params["bg_bottom"])
        t_y = np.linspace(0.0, 1.0, ch, dtype=np.float32)[:, None]
        unified_row = top_rgb[None, :] * (1.0 - t_y) + bot_rgb[None, :] * t_y
    else:
        resampled = []
        for r in bg_ramps:
            r_im = Image.fromarray(np.clip(np.rint(r), 0, 255).astype(np.uint8)[:, None, :], mode="RGB")
            r_res = np.asarray(r_im.resize((1, ch), Image.Resampling.BILINEAR), dtype=np.float32)[:, 0, :]
            resampled.append(r_res)
        unified_row = np.mean(np.stack(resampled, axis=0), axis=0)

    rng = np.random.default_rng(20261211)
    dither = (rng.random((ch, cw, 3), dtype=np.float32) - 0.5) * 0.9
    canvas_rgb = np.clip(unified_row[:, None, :] + dither, 0.0, 255.0).astype(np.float32)
    occ_alpha = np.zeros((ch, cw), dtype=np.float32)

    prepared.sort(key=lambda item: (item["z"], item["index"]))
    overlap_pixels_total = 0

    for item in prepared:
        rgba_np = np.asarray(item["rgba"], dtype=np.float32)
        lh, lw, _ = rgba_np.shape
        x0, y0 = item["x"], item["y"]
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(cw, x0 + lw), min(ch, y0 + lh)
        if dx1 <= dx0 or dy1 <= dy0:
            item["overlap_pixels_with_rear"] = 0
            continue
        sx0, sy0 = dx0 - x0, dy0 - y0
        sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)

        fg_rgb = rgba_np[sy0:sy1, sx0:sx1, :3]
        fg_a = rgba_np[sy0:sy1, sx0:sx1, 3] / 255.0

        rear_sub = occ_alpha[dy0:dy1, dx0:dx1]
        ov_px = int(((fg_a > 0.3) & (rear_sub > 0.3)).sum())
        overlap_pixels_total += ov_px
        item["overlap_pixels_with_rear"] = ov_px

        if overlap_shadow > 0.0 and overlap_shadow_radius > 0.0 and float(occ_alpha.max()) > 0.05:
            full_front = np.zeros((ch, cw), dtype=np.uint8)
            sh_x0, sh_y0 = int(round(x0 + shadow_dx)), int(round(y0 + shadow_dy))
            sdx0, sdy0 = max(0, sh_x0), max(0, sh_y0)
            sdx1, sdy1 = min(cw, sh_x0 + lw), min(ch, sh_y0 + lh)
            if sdx1 > sdx0 and sdy1 > sdy0:
                ssx0, ssy0 = sdx0 - sh_x0, sdy0 - sh_y0
                full_front[sdy0:sdy1, sdx0:sdx1] = np.rint(
                    rgba_np[ssy0 : ssy0 + (sdy1 - sdy0), ssx0 : ssx0 + (sdx1 - sdx0), 3]
                ).astype(np.uint8)
                sh_blur = np.asarray(
                    Image.fromarray(full_front, mode="L").filter(ImageFilter.GaussianBlur(radius=overlap_shadow_radius)),
                    dtype=np.float32,
                ) / 255.0
                sh_strength = np.clip(sh_blur * occ_alpha * overlap_shadow, 0.0, 0.75)
                canvas_rgb *= (1.0 - sh_strength[..., None])

        a3 = fg_a[..., None]
        canvas_rgb[dy0:dy1, dx0:dx1] = fg_rgb * a3 + canvas_rgb[dy0:dy1, dx0:dx1] * (1.0 - a3)
        occ_alpha[dy0:dy1, dx0:dx1] = np.clip(fg_a + rear_sub * (1.0 - fg_a), 0.0, 1.0)

    out_im = Image.fromarray(np.rint(np.clip(canvas_rgb, 0.0, 255.0)).astype(np.uint8), mode="RGB")
    crop_box = params.get("crop")
    if crop_box is not None:
        cx0, cy0, cx1, cy1 = [int(v) for v in crop_box]
        if not (0 <= cx0 < cx1 <= cw and 0 <= cy0 < cy1 <= ch):
            raise ValueError(f"Crop box {crop_box} out of canvas bounds {cw}x{ch}")
        out_im = out_im.crop((cx0, cy0, cx1, cy1))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_im.save(out_path, "PNG")

    report = {
        "status": "ok",
        "command": "stage",
        "canvas_size": [cw, ch],
        "crop": list(crop_box) if crop_box is not None else None,
        "output_size": [out_im.width, out_im.height],
        "output_path": str(out_path),
        "output_sha256": sha256_file(out_path),
        "overlap_pixels_total": overlap_pixels_total,
        "layers": [{k: v for k, v in item.items() if k != "rgba"} for item in prepared],
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def build_parser():
    parser = JsonArgumentParser(description=__doc__)
    top = parser.add_subparsers(dest="module", required=True)
    decal = top.add_parser("decal", help="Curved-surface decal placement")
    actions = decal.add_subparsers(dest="action", required=True)
    preview = actions.add_parser("preview", help="2x2 diagnostic sheet and JSON report")
    render = actions.add_parser("render", help="Full-resolution lossless PNG and disk audit")
    _add_decal_common_args(preview)
    _add_decal_common_args(render)
    preview.add_argument("--preview-scale", type=int, help="Diagnostic panel magnification [1,16] (default: 3)")
    render.add_argument("--mask-out", help="Optional full-canvas effective alpha PNG")
    render.add_argument("--crop-out", help="Optional native-resolution RGB/RGBA ROI PNG")

    stg = top.add_parser(
        "stage",
        help="Multi-subject gradient-background matting (with color unmixing) and Z-order overlap compositing",
    )
    stg.add_argument("--spec", type=Path, help="Optional JSON layout spec (layers, canvas_size, crop, backdrop, shadow)")
    stg.add_argument("--layer", action="append", help="Layer 'path:x:y[:scale[:z]]' (repeatable; higher z renders in front)")
    stg.add_argument("--canvas-size", type=int, nargs=2, metavar=("W", "H"), help="Output canvas W H before optional --crop")
    stg.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="Optional final lossless crop box")
    stg.add_argument("--bg-top", type=str, help="Unified backdrop top RGB 'R,G,B' (default: averaged from layer backgrounds)")
    stg.add_argument("--bg-bottom", type=str, help="Unified backdrop bottom RGB 'R,G,B' (default: averaged from layer backgrounds)")
    stg.add_argument("--bg-low", type=float, default=None, help="Color-distance low threshold for alpha=0 background (default: 9.5)")
    stg.add_argument("--bg-high", type=float, default=None, help="Color-distance high threshold for alpha=1 foreground (default: 22.0)")
    stg.add_argument("--hole-thresh", type=float, default=None, help="Strict flat interior-hole threshold (default: 6.0; 0 disables)")
    stg.add_argument("--defringe", type=float, default=None, help="Color-unmixing strength on semi-transparent edges [0,1] (default: 0.90)")
    stg.add_argument("--edge-feather", type=float, default=None, help="Sub-pixel edge anti-alias blur radius (default: 0.65)")
    stg.add_argument("--overlap-shadow", type=float, default=None, help="Soft contact drop-shadow opacity cast onto rear layers (default: 0.20)")
    stg.add_argument("--overlap-shadow-radius", type=float, default=None, help="Gaussian blur radius in px for contact shadow (default: 22.0)")
    stg.add_argument("--overlap-shadow-offset", type=float, nargs=2, default=None, metavar=("DX", "DY"), help="Contact shadow offset DX DY in px (default: 8 6)")
    stg.add_argument("--matte-debug-dir", type=Path, help="Optional folder to save per-layer RGBA cutouts and alpha masks")
    stg.add_argument("--out", type=Path, required=True, help="Output lossless PNG path")
    stg.add_argument("--json-out", type=Path, help="Optional JSON audit report path")
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = vars(build_parser().parse_args(argv))
        module = args.pop("module")
        if module == "stage":
            params: dict[str, Any] = {}
            spec_path = args.pop("spec")
            if spec_path is not None:
                loaded = json.loads(spec_path.expanduser().resolve().read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise ValueError("Expected a JSON object for --spec")
                params.update(loaded)
            raw_layers = args.pop("layer")
            if raw_layers:
                parsed_layers = []
                for idx, tok in enumerate(raw_layers):
                    path_str = tok
                    nums: list[float] = []
                    while ":" in path_str and len(nums) < 4:
                        head, tail = path_str.rsplit(":", 1)
                        try:
                            nums.insert(0, float(tail))
                            path_str = head
                        except ValueError:
                            break
                    if len(nums) < 2:
                        raise ValueError(f"Invalid --layer '{tok}'; expected 'path:x:y[:scale[:z]]'")
                    parsed_layers.append({
                        "path": path_str,
                        "x": nums[0],
                        "y": nums[1],
                        "scale": nums[2] if len(nums) >= 3 else 1.0,
                        "z": nums[3] if len(nums) >= 4 else float(idx),
                    })
                params["layers"] = parsed_layers
            for k, v in args.items():
                if v is not None:
                    params[k] = v
            report = run_stage(params)
            code = 0 if report["status"] == "ok" else 2
        else:
            mode = args.pop("action")
            recipe_path = args.pop("recipe")
            params = {}
            if recipe_path is not None:
                recipe_path = recipe_path.expanduser().resolve()
                loaded = json.loads(recipe_path.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict) or not isinstance(loaded.get("recipe", loaded), dict):
                    raise ValueError("Expected a JSON recipe object or a report containing one")
                params.update(loaded.get("recipe", loaded))
            if args["width_frac"] is not None and args["width_px"] is None:
                params.pop("width_px", None)
            if args["anchor_index"] is not None and args["center"] is None:
                params.pop("center", None)
            args["occluders"] = args.pop("occluder")
            params.update({k: v for k, v in args.items() if v is not None})
            report = run_decal(params, mode, recipe_path=recipe_path)
            code = 0 if report["status"] == "ok" else 2
    except (ValueError, OSError, ArithmeticError, Image.DecompressionBombError) as exc:
        report, code = {"status": "error", "error": str(exc)}, 1
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
