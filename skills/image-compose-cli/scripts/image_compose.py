"""Deterministic image-compositing CLI: decal projection, stage compositing, Gaussian blur, and typography."""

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
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

import install_fonts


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


def _rgba_on_checkerboard(pixels_u8: np.ndarray, origin_xy: tuple[int, int] = (0, 0)) -> np.ndarray:
    if pixels_u8.shape[2] == 3:
        return pixels_u8
    h, w = pixels_u8.shape[:2]
    ox, oy = origin_xy
    yy, xx = np.ogrid[oy : oy + h, ox : ox + w]
    gray = np.where((xx // 8 + yy // 8) % 2, 192, 216).astype(np.uint8)
    checker = Image.fromarray(gray).convert("RGB")
    im = Image.fromarray(pixels_u8)
    return np.asarray(Image.composite(im.convert("RGB"), checker, im.getchannel("A")))


def _draw_canvas_rulers(draw: ImageDraw.ImageDraw, full_w: int, full_h: int, scale: float) -> None:
    max_dim = max(full_w, full_h)
    step = 20 if max_dim <= 200 else (50 if max_dim <= 600 else (100 if max_dim <= 1600 else 200))
    label_every = step * 2
    for gx in range(0, full_w, step):
        px = int(round(gx * scale))
        draw.line([(px, 0), (px, 10)], fill=(255, 255, 0), width=1)
        if gx % label_every == 0:
            draw.text((px + 2, 10), str(gx), fill=(255, 255, 0))
    for gy in range(0, full_h, step):
        py = int(round(gy * scale))
        draw.line([(0, py), (10, py)], fill=(255, 255, 0), width=1)
        if gy % label_every == 0:
            draw.text((12, max(0, py - 5)), str(gy), fill=(255, 255, 0))


def _resolve_module_paths(
    p: dict[str, Any],
    mode: str,
    *,
    input_keys: tuple[str, ...],
    required_inputs: tuple[str, ...],
    output_keys: tuple[str, ...],
    png_only_outputs: tuple[str, ...],
    recipe_path: Path | None = None,
    extra_input_paths: list[tuple[str, Path]] | None = None,
) -> dict[str, Path]:
    if mode not in ("preview", "render"):
        raise ValueError(f"Unknown mode: {mode}")
    for key in (*required_inputs, "out"):
        if not p.get(key):
            raise ValueError(f"Missing --{key.replace('_', '-')} (or provide it in the recipe)")
    paths: dict[str, Path] = {}
    if recipe_path is not None:
        paths["recipe"] = Path(recipe_path).resolve()
    if extra_input_paths:
        for label, ep in extra_input_paths:
            paths[label] = Path(ep).resolve()
    for key in (*input_keys, *output_keys):
        if p.get(key) is None:
            continue
        if not isinstance(p[key], (str, Path)) or not str(p[key]).strip():
            raise ValueError(f"{key} must be a path")
        path = Path(p[key]).expanduser()
        if key in output_keys:
            check_output_components(path)
        paths[key] = path.resolve()
    if "json_out" not in paths:
        paths["json_out"] = paths["out"].with_suffix(".json").resolve()
    for key in output_keys:
        if key not in paths:
            continue
        path = paths[key]
        check_output_components(path)
        for other, target in paths.items():
            if other != key and (target == path or (target.exists() and path.exists() and path.samefile(target))):
                raise ValueError(f"{key} aliases {other}: {path}")
            if target in path.parents or path in target.parents:
                raise ValueError(f"Conflicting file and directory paths for {key} and {other}")
        if (key in png_only_outputs or (mode == "render" and key == "out")) and path.suffix.lower() != ".png":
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


def _load_single_frame_mask(mask_path: Path, expected_wh: tuple[int, int], role: str = "mask") -> np.ndarray:
    with Image.open(mask_path) as im:
        if im.mode not in ("1", "L", "RGB", "LA", "RGBA"):
            raise ValueError(f"Unsupported {role} mode: {im.mode}")
        check_image_format(im, role, ("1", "L", "RGB", "LA", "RGBA"))
        if im.size != expected_wh:
            raise ValueError(f"{role} size {im.size} does not match canvas size {expected_wh}")
        m = im.convert("L")
        if "A" in im.getbands():
            alpha = im.getchannel("A")
            m = ImageChops.multiply(m, alpha)
            lo_a, hi_a = alpha.getextrema()
            # Only treat as an alpha-only cutout when the mask actually carries transparency.
            if m.getbbox() is None and lo_a < 255 and hi_a > 0:
                m = alpha
    return np.asarray(m, dtype=np.float32) / 255.0


BLUR_DEFAULTS: dict[str, Any] = dict(
    radius=12.0,
    strength=1.0,
    blend_space="srgb",
    base_alpha_mode="source-over",
    corner_radius=0.0,
    feather=0.0,
    invert_mask=False,
    preview_max_dim=960,
)
BLUR_CHOICES: dict[str, tuple[str, ...]] = dict(
    blend_space=("srgb", "linear"),
    base_alpha_mode=("source-over", "preserve"),
)


def validate_blur_options(options: dict[str, Any]) -> dict[str, Any]:
    allowed = BLUR_DEFAULTS.keys() | {"original", "out", "json_out", "mask_out", "roi", "regions", "mask"}
    unknown = options.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown blur recipe option(s): {', '.join(sorted(unknown))}")
    p = BLUR_DEFAULTS | options
    for name, default in BLUR_DEFAULTS.items():
        if isinstance(default, bool):
            if not isinstance(p[name], bool):
                raise ValueError(f"{name} must be a boolean")
        elif isinstance(default, (float, int)):
            p[name] = finite_number(p[name], name, integer=isinstance(default, int))
    if not 0.0 <= p["radius"] <= 512.0:
        raise ValueError("radius must be within [0, 512]")
    if not 0.0 <= p["strength"] <= 1.0:
        raise ValueError("strength must be within [0, 1]")
    if not 0.0 <= p["feather"] <= 512.0:
        raise ValueError("feather must be within [0, 512]")
    if not 0.0 <= p["corner_radius"] <= 4096.0:
        raise ValueError("corner_radius must be within [0, 4096]")
    if not 64 <= p["preview_max_dim"] <= 4096:
        raise ValueError("preview_max_dim must be within [64, 4096]")
    for key, choices in BLUR_CHOICES.items():
        if p[key] not in choices:
            raise ValueError(f"{key} must be one of {choices}")
    if p.get("roi") is not None:
        p["roi"] = vector(p["roi"], "roi", 4, integer=True)
    polygons = p.get("regions", [])
    if polygons is None:
        polygons = []
    if not isinstance(polygons, (list, tuple)):
        raise ValueError("regions must be a list of polygons")
    p["regions"] = []
    for poly in polygons:
        if not isinstance(poly, (list, tuple)) or len(poly) < 3:
            raise ValueError("Each region polygon must have at least three points")
        p["regions"].append([vector(point, "region point", 2) for point in poly])
    return p


def build_blur_selection_mask(
    shape_hw: tuple[int, int],
    *,
    roi: list[int] | None,
    corner_radius: float,
    regions: list[list[list[float]]],
    mask_path: Path | None,
    invert_mask: bool,
    feather: float,
) -> np.ndarray:
    full_h, full_w = shape_hw
    has_selector = (roi is not None) or bool(regions) or (mask_path is not None)
    if not has_selector:
        sel = np.ones((full_h, full_w), dtype=np.float32)
    else:
        sel = np.ones((full_h, full_w), dtype=np.float32)
        if roi is not None:
            x0, y0, x1, y1 = roi
            if corner_radius > 0.0:
                ss = 4
                rw, rh = x1 - x0, y1 - y0
                r_img = Image.new("L", (rw * ss, rh * ss), 0)
                draw = ImageDraw.Draw(r_img)
                cr = min(corner_radius, 0.5 * min(rw, rh)) * ss
                draw.rounded_rectangle([0, 0, rw * ss - 1, rh * ss - 1], radius=cr, fill=255)
                r_box = np.asarray(r_img.resize((rw, rh), Image.Resampling.BOX), dtype=np.float32) / 255.0
                roi_mask = np.zeros((full_h, full_w), dtype=np.float32)
                roi_mask[y0:y1, x0:x1] = r_box
            else:
                roi_mask = np.zeros((full_h, full_w), dtype=np.float32)
                roi_mask[y0:y1, x0:x1] = 1.0
            sel *= roi_mask
        if regions:
            ss = 4
            # Limit supersample on huge canvases so region rasterization stays memory-safe.
            if full_w * full_h > 4_000_000:
                ss = 2
            reg_img = Image.new("L", (full_w * ss, full_h * ss), 0)
            draw = ImageDraw.Draw(reg_img)
            bounds = [0, 0, full_w, full_h]
            for poly in regions:
                clipped = clip_polygon(poly, bounds, 4)
                pts = [(x * ss, y * ss) for x, y in clipped]
                if len(pts) >= 3:
                    draw.polygon(pts, fill=255)
            reg_mask = np.asarray(reg_img.resize((full_w, full_h), Image.Resampling.BOX), dtype=np.float32) / 255.0
            sel *= reg_mask
        if mask_path is not None:
            sel *= _load_single_frame_mask(mask_path, (full_w, full_h), role="mask")

    if invert_mask:
        sel = 1.0 - sel
    if feather > 0.0:
        sel = blur_working_pixels(sel, feather)
    return np.clip(sel, 0.0, 1.0)


def apply_gaussian_blur(
    base_u8: np.ndarray,
    sel_mask: np.ndarray,
    *,
    radius: float,
    strength: float,
    blend_space: str,
    base_alpha_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    full_h, full_w = base_u8.shape[:2]
    if radius == 0.0 or strength == 0.0 or not np.any(sel_mask > 0.0):
        return base_u8.copy(), np.zeros((full_h, full_w), dtype=np.float32)

    final_mask = np.clip(sel_mask * strength, 0.0, 1.0).astype(np.float32)
    validate_mask(final_mask)
    ys, xs = np.where(final_mask > 0.0)
    if not xs.size:
        return base_u8.copy(), np.zeros((full_h, full_w), dtype=np.float32)

    pad = min(max(full_w, full_h), math.ceil(3.0 * radius) + 2)
    wx0 = max(0, int(xs.min()) - pad)
    wy0 = max(0, int(ys.min()) - pad)
    wx1 = min(full_w, int(xs.max()) + 1 + pad)
    wy1 = min(full_h, int(ys.max()) + 1 + pad)

    win_u8 = base_u8[wy0:wy1, wx0:wx1]
    win_mask = final_mask[wy0:wy1, wx0:wx1]
    rgba_over = (win_u8.shape[2] == 4) and (base_alpha_mode == "source-over")

    rgb_f = win_u8[..., :3].astype(np.float32) / 255.0
    if blend_space == "linear":
        rgb_f = srgb_to_linear(rgb_f)

    m3 = win_mask[..., None]
    if win_u8.shape[2] == 4:
        a_f = win_u8[..., 3].astype(np.float32) / 255.0
        pre = np.concatenate([rgb_f * a_f[..., None], a_f[..., None]], axis=-1)
        blur_pre = blur_working_pixels(pre, radius)
        if rgba_over:
            out_a = (1.0 - win_mask) * a_f + win_mask * blur_pre[..., 3]
            out_pre_rgb = (1.0 - m3) * pre[..., :3] + m3 * blur_pre[..., :3]
            out_rgb = np.divide(
                out_pre_rgb,
                out_a[..., None],
                out=np.zeros_like(rgb_f),
                where=out_a[..., None] > 1e-6,
            )
        else:
            # Preserve original alpha while weighting blurred RGB by visible alpha so hidden
            # RGB values behind fully transparent pixels cannot contaminate visible edges.
            blur_rgb = np.divide(
                blur_pre[..., :3],
                blur_pre[..., 3:4],
                out=rgb_f.copy(),
                where=blur_pre[..., 3:4] > 1e-6,
            )
            out_rgb = (1.0 - m3) * rgb_f + m3 * blur_rgb
            out_a = None
    else:
        blur_rgb = blur_working_pixels(rgb_f, radius)
        out_rgb = (1.0 - m3) * rgb_f + m3 * blur_rgb
        out_a = None

    if blend_space == "linear":
        out_rgb = linear_to_srgb(out_rgb)
    else:
        out_rgb = np.clip(out_rgb, 0.0, 1.0)

    out_win = win_u8.copy()
    out_win[..., :3] = np.rint(out_rgb * 255.0).astype(np.uint8)
    if rgba_over and out_a is not None:
        out_win[..., 3] = np.rint(np.clip(out_a, 0.0, 1.0) * 255.0).astype(np.uint8)
    out_win[win_mask == 0.0] = win_u8[win_mask == 0.0]

    full_out = base_u8.copy()
    full_out[wy0:wy1, wx0:wx1] = out_win
    full_out[final_mask == 0.0] = base_u8[final_mask == 0.0]
    return full_out, final_mask


def build_blur_preview_sheet(
    base_u8: np.ndarray,
    comp_u8: np.ndarray,
    final_mask: np.ndarray,
    *,
    roi: list[int] | None,
    regions: list[list[list[float]]],
    preview_max_dim: int = 960,
) -> Image.Image:
    full_h, full_w = base_u8.shape[:2]
    scale = min(1.0, float(preview_max_dim) / float(max(full_w, full_h)))
    pw = max(1, int(round(full_w * scale)))
    ph = max(1, int(round(full_h * scale)))
    resample = Image.Resampling.LANCZOS if scale < 1.0 else Image.Resampling.NEAREST

    base_rgb = _rgba_on_checkerboard(base_u8)
    comp_rgb = _rgba_on_checkerboard(comp_u8)

    # Panel 1: original + blue selection tint + rulers + ROI/polygon outlines.
    p1_arr = base_rgb.astype(np.float32)
    tint_w = (final_mask * 0.35)[..., None]
    p1_arr = p1_arr * (1.0 - tint_w) + np.array([40.0, 130.0, 255.0], dtype=np.float32) * tint_w
    p1 = Image.fromarray(np.clip(p1_arr, 0, 255).astype(np.uint8)).resize((pw, ph), resample)
    d1 = ImageDraw.Draw(p1)
    _draw_canvas_rulers(d1, full_w, full_h, scale)
    if roi is not None:
        rx0, ry0, rx1, ry1 = roi
        d1.rectangle([rx0 * scale, ry0 * scale, rx1 * scale, ry1 * scale], outline=(255, 70, 70), width=2)
    for poly in regions:
        pts = [(x * scale, y * scale) for x, y in clip_polygon(poly, [0, 0, full_w, full_h], 4)]
        if len(pts) >= 3:
            d1.polygon(pts, outline=(255, 70, 70))

    # Panel 2: effective mask.
    m_u8 = mask_bytes(final_mask)
    p2 = Image.fromarray(np.stack([m_u8, m_u8, m_u8], axis=-1)).resize((pw, ph), resample)

    # Panel 3: blurred result.
    p3 = Image.fromarray(comp_rgb).resize((pw, ph), resample)

    # Panel 4: split compare (left original | right blurred).
    ys, xs = np.where(final_mask > 0.0)
    split_x = int(round((int(xs.min()) + int(xs.max())) * 0.5)) if xs.size else full_w // 2
    split_p = max(1, min(pw - 1, int(round(split_x * scale))))
    p4_base = Image.fromarray(base_rgb).resize((pw, ph), resample)
    p4 = p3.copy()
    p4.paste(p4_base.crop((0, 0, split_p, ph)), (0, 0))
    d4 = ImageDraw.Draw(p4)
    d4.line([(split_p, 0), (split_p, ph)], fill=(255, 60, 180), width=2)
    d4.text((6, 6), "ORIG", fill=(255, 255, 0))
    d4.text((min(pw - 40, split_p + 6), 6), "BLUR", fill=(0, 255, 200))

    pad, header = 8, 24
    canvas = Image.new("RGB", (pw * 2 + pad * 3, ph * 2 + header * 2 + pad * 3), (24, 24, 28))
    cd = ImageDraw.Draw(canvas)
    panels = [
        ("1. Original + Selection & Rulers", p1, pad, pad),
        ("2. Effective Blur Mask", p2, pad * 2 + pw, pad),
        ("3. Blurred Result", p3, pad, pad * 2 + header + ph),
        ("4. Split Compare (Orig | Blur)", p4, pad * 2 + pw, pad * 2 + header + ph),
    ]
    for title, im_p, ox, oy in panels:
        cd.text((ox + 4, oy + 4), title, fill=(235, 235, 240))
        canvas.paste(im_p, (ox, oy + header))
    return canvas


def run_blur(params: dict[str, Any], mode: str, *, recipe_path: Path | None = None) -> dict[str, Any]:
    p = validate_blur_options(params)
    paths = _resolve_module_paths(
        p,
        mode,
        input_keys=("original", "mask"),
        required_inputs=("original",),
        output_keys=("out", "json_out", "mask_out"),
        png_only_outputs=("mask_out",),
        recipe_path=recipe_path,
    )
    original_path, out_path = paths["original"], paths["out"]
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
    roi = p.get("roi")
    if roi is not None:
        x0, y0, x1, y1 = roi
        if not (0 <= x0 < x1 <= full_w and 0 <= y0 < y1 <= full_h):
            raise ValueError(f"roi {roi} must be non-empty and within the {full_w} x {full_h} canvas")

    sel_mask = build_blur_selection_mask(
        (full_h, full_w),
        roi=roi,
        corner_radius=p["corner_radius"],
        regions=p["regions"],
        mask_path=paths.get("mask"),
        invert_mask=p["invert_mask"],
        feather=p["feather"],
    )
    full_out, final_mask = apply_gaussian_blur(
        base,
        sel_mask,
        radius=p["radius"],
        strength=p["strength"],
        blend_space=p["blend_space"],
        base_alpha_mode=p["base_alpha_mode"],
    )
    full_mask = mask_bytes(final_mask)
    ys, xs = np.where(full_mask != 0)
    if xs.size:
        affected_bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    else:
        affected_bbox = None

    changed_mem = np.any(full_out != base, axis=-1)
    outside_mem = int(np.count_nonzero(changed_mem & (full_mask == 0)))
    if outside_mem:
        raise ValueError("Lossless invariant violated in blur output")

    suggest: list[str] = []
    if affected_bbox is None:
        suggest.append("No pixels were blurred. Check radius, strength, roi, regions, or mask/invert-mask.")

    resolved_recipe = {k: p[k] for k in BLUR_DEFAULTS}
    resolved_recipe.update(
        original=str(original_path),
        roi=roi,
        regions=p["regions"],
        mask=str(paths["mask"]) if "mask" in paths else None,
    )
    report: dict[str, Any] = {
        "status": "ok",
        "command": f"blur {mode}",
        "orig_mode": orig_mode,
        "canvas_size": [full_w, full_h],
        "exif_orientation": orientation,
        "has_icc_profile": bool(metadata.get("icc_profile")),
        "metrics": {
            "affected_bbox": affected_bbox,
            "affected_coverage": round(float(np.mean(full_mask > 0)), 4),
            "pixels_changed_outside_alpha": outside_mem,
            "total_pixels_modified": int(np.count_nonzero(changed_mem)),
        },
        "suggest": suggest,
        "recipe": resolved_recipe,
        "json_out": str(paths["json_out"]),
    }

    input_paths = tuple(path for key, path in paths.items() if key not in ("out", "json_out", "mask_out"))
    with output_transaction(input_paths) as prepare:
        if mode == "preview":
            sheet = build_blur_preview_sheet(
                base,
                full_out,
                final_mask,
                roi=roi,
                regions=p["regions"],
                preview_max_dim=p["preview_max_dim"],
            )
            sheet.save(prepare(out_path))
            report["preview_path"] = str(out_path)
        else:
            hashes = {"original_sha256": hashlib.sha256(original_bytes).hexdigest()}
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
                raise ValueError(f"Lossless disk audit failed: {outside} pixels changed outside effective mask")
            report["metrics"].update(
                full_pixels_changed_outside_alpha=outside,
                total_pixels_modified=int(np.count_nonzero(changed)),
            )
            report.update(output_path=str(out_path), hashes=hashes)
            if "mask_out" in paths:
                Image.fromarray(full_mask).save(prepare(paths["mask_out"]), format="PNG")
                report["mask_out"] = str(paths["mask_out"])
        content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        prepare(paths["json_out"]).write_text(content + "\n", encoding="utf-8", newline="\r\n")
        if mode == "render":
            for key, path in paths.items():
                if key != "out" and out_path.samefile(path):
                    raise ValueError(f"Audited PNG aliases {key}: {path}")
            if sha256_file(out_path) != hashes["output_sha256"]:
                raise ValueError("Audited PNG changed after writing sidecars")
    return report


TEXT_LAYER_DEFAULTS: dict[str, Any] = dict(
    font=None,
    font_size=48,
    weight=None,
    color="#FFFFFFFF",
    opacity=1.0,
    anchor="mm",
    max_width=None,
    align="center",
    line_spacing=1.25,
    letter_spacing=0.0,
    direction="horizontal",
    rotate=0.0,
    stroke_width=0.0,
    stroke_color="#000000FF",
    shadow_offset=[0.0, 0.0],
    shadow_blur=0.0,
    shadow_color="#00000080",
    glow_radius=0.0,
    glow_color="#FFFFFFFF",
    glow_strength=0.0,
    box_color=None,
    box_padding=[16, 12],
    box_radius=8.0,
    blend_mode="normal",
)
TEXT_TOP_DEFAULTS: dict[str, Any] = dict(
    blend_space="srgb",
    base_alpha_mode="source-over",
    auto_fit=False,
    auto_fit_padding=24,
    preview_max_dim=960,
)
TEXT_ANCHORS = ("lt", "mt", "rt", "lm", "mm", "rm", "lb", "mb", "rb")
TEXT_ALIGNS = ("left", "center", "right")
TEXT_DIRECTIONS = ("horizontal", "vertical")
TEXT_BLEND_MODES = ("normal", "multiply", "screen", "softlight")


def parse_rgba_color(spec: str | list[int] | tuple[int, ...], name: str = "color") -> list[int]:
    if isinstance(spec, (list, tuple)):
        if len(spec) not in (3, 4):
            raise ValueError(f"{name} must have 3 or 4 channels")
        vals = [finite_number(v, name, integer=True) for v in spec]
        if len(vals) == 3:
            vals.append(255)
        if not all(0 <= c <= 255 for c in vals):
            raise ValueError(f"{name} channels must be within [0, 255]")
        return vals
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError(f"{name} must be a hex color (#RRGGBB[AA]) or R,G,B[,A]")
    raw = spec.strip()
    if raw.startswith("#"):
        h = raw[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h) + "FF"
        elif len(h) == 4:
            h = "".join(c * 2 for c in h)
        elif len(h) == 6:
            h = h + "FF"
        elif len(h) != 8:
            raise ValueError(f"Invalid hex color for {name}: {spec!r}")
        if not all(c in "0123456789abcdefABCDEF" for c in h):
            raise ValueError(f"Invalid hex color for {name}: {spec!r}")
        return [int(h[i : i + 2], 16) for i in (0, 2, 4, 6)]
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) not in (3, 4):
        raise ValueError(f"Invalid color for {name}: {spec!r} (use #RRGGBB[AA] or R,G,B[,A])")
    try:
        vals = [int(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"{name} channels must be integers in [0, 255]: {spec!r}") from exc
    if len(vals) == 3:
        vals.append(255)
    if not all(0 <= c <= 255 for c in vals):
        raise ValueError(f"{name} channels must be within [0, 255]: {spec!r}")
    return vals


def _load_pillow_font(font_path: str, size_px: int, weight: int | None) -> tuple[ImageFont.FreeTypeFont, dict[str, Any]]:
    font = ImageFont.truetype(font_path, size=size_px)
    variation_info: dict[str, Any] = {"variable_axes_applied": None}
    if weight is not None:
        try:
            axes = font.get_variation_axes()
        except (OSError, ValueError, AttributeError):
            axes = []
        if axes:
            axis_values: list[float] = []
            applied: dict[str, float] = {}
            found_wght = False
            for axis in axes:
                tag = axis.get("name", b"")
                tag_str = tag.decode("ascii", errors="ignore").lower() if isinstance(tag, bytes) else str(tag).lower()
                lo = float(axis.get("minimum", 0))
                hi = float(axis.get("maximum", 1000))
                default = float(axis.get("default", lo))
                if tag_str in ("weight", "wght"):
                    val = float(min(max(float(weight), lo), hi))
                    found_wght = True
                elif tag_str in ("optical size", "opsz"):
                    val = float(min(max(float(size_px), lo), hi))
                else:
                    val = default
                axis_values.append(val)
                applied[tag_str] = round(val, 2)
            if found_wght:
                try:
                    font.set_variation_by_axes(axis_values)
                    variation_info["variable_axes_applied"] = applied
                except (OSError, ValueError):
                    pass
    return font, variation_info


def _measure_line_advance(line: str, font: ImageFont.FreeTypeFont, letter_spacing: float) -> float:
    if not line:
        return 0.0
    if abs(letter_spacing) < 1e-6:
        return float(font.getlength(line))
    return float(sum(font.getlength(ch) for ch in line) + letter_spacing * max(0, len(line) - 1))


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF) or (0x3000 <= code <= 0x30FF) or (0xAC00 <= code <= 0xD7AF)


def _tokenize_for_wrap(paragraph: str) -> list[str]:
    tokens: list[str] = []
    buf: list[str] = []
    for ch in paragraph:
        if ch.isspace() or _is_cjk_char(ch):
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(ch)
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    return tokens


def _wrap_horizontal_text(text: str, font: ImageFont.FreeTypeFont, max_width: float | None, letter_spacing: float) -> list[str]:
    paragraphs = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if max_width is None:
        return paragraphs
    lines: list[str] = []
    for para in paragraphs:
        if not para:
            lines.append("")
            continue
        cur = ""
        for tok in _tokenize_for_wrap(para):
            if not cur and tok.isspace():
                continue
            cand = cur + tok
            if _measure_line_advance(cand, font, letter_spacing) <= max_width:
                cur = cand
            else:
                if cur:
                    lines.append(cur.rstrip(" "))
                    cur = ""
                if tok.isspace():
                    continue
                if _measure_line_advance(tok, font, letter_spacing) <= max_width:
                    cur = tok
                else:
                    # Break an overlong token character by character.
                    for ch in tok:
                        if cur and _measure_line_advance(cur + ch, font, letter_spacing) > max_width:
                            lines.append(cur)
                            cur = ch
                        else:
                            cur += ch
        if cur or not lines:
            lines.append(cur.rstrip(" "))
    return lines


def _validate_text_layer(raw: Any, index: int) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"text layer[{index}] must be a JSON object")
    allowed = TEXT_LAYER_DEFAULTS.keys() | {"text", "text_file", "pos", "pos_frac"}
    unknown = raw.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown text layer[{index}] option(s): {', '.join(sorted(unknown))}")
    layer = TEXT_LAYER_DEFAULTS | raw
    if layer.get("font") is not None and not isinstance(layer["font"], (str, Path)):
        raise ValueError(f"text layer[{index}].font must be a string path, open-source ID, or family name")
    text_val = layer.get("text")
    text_file = layer.get("text_file")
    resolved_text_file: Path | None = None
    if text_file is not None:
        if not isinstance(text_file, (str, Path)) or not str(text_file).strip():
            raise ValueError(f"text layer[{index}].text_file must be a path")
        tf_path = Path(text_file).expanduser().resolve()
        if not tf_path.is_file():
            raise ValueError(f"text_file not found: {tf_path}")
        resolved_text_file = tf_path
        text_val = tf_path.read_text(encoding="utf-8")
    if not isinstance(text_val, str) or not text_val:
        raise ValueError(f"text layer[{index}] requires non-empty 'text' or 'text_file'")
    layer["text"] = text_val
    layer.pop("text_file", None)
    layer["_text_file_path"] = resolved_text_file

    layer["font_size"] = finite_number(layer["font_size"], "font_size", integer=True)
    if not 4 <= layer["font_size"] <= 2048:
        raise ValueError("font_size must be within [4, 2048]")
    layer["weight"] = install_fonts.parse_weight(layer.get("weight"))
    layer["opacity"] = finite_number(layer["opacity"], "opacity")
    if not 0.0 <= layer["opacity"] <= 1.0:
        raise ValueError("opacity must be within [0, 1]")
    if layer["anchor"] not in TEXT_ANCHORS:
        raise ValueError(f"anchor must be one of {TEXT_ANCHORS}")
    if layer["align"] not in TEXT_ALIGNS:
        raise ValueError(f"align must be one of {TEXT_ALIGNS}")
    if layer["direction"] not in TEXT_DIRECTIONS:
        raise ValueError(f"direction must be one of {TEXT_DIRECTIONS}")
    if layer["blend_mode"] not in TEXT_BLEND_MODES:
        raise ValueError(f"blend_mode must be one of {TEXT_BLEND_MODES}")
    if layer.get("max_width") is not None:
        layer["max_width"] = finite_number(layer["max_width"], "max_width")
        if layer["max_width"] <= 0:
            raise ValueError("max_width must be positive")
    layer["line_spacing"] = finite_number(layer["line_spacing"], "line_spacing")
    if not 0.5 <= layer["line_spacing"] <= 5.0:
        raise ValueError("line_spacing must be within [0.5, 5.0]")
    layer["letter_spacing"] = finite_number(layer["letter_spacing"], "letter_spacing")
    if not -128.0 <= layer["letter_spacing"] <= 512.0:
        raise ValueError("letter_spacing must be within [-128, 512]")
    layer["rotate"] = finite_number(layer["rotate"], "rotate")
    if not -360.0 <= layer["rotate"] <= 360.0:
        raise ValueError("rotate must be within [-360, 360]")
    layer["stroke_width"] = finite_number(layer["stroke_width"], "stroke_width")
    if not 0.0 <= layer["stroke_width"] <= 128.0:
        raise ValueError("stroke_width must be within [0, 128]")
    layer["shadow_offset"] = vector(layer["shadow_offset"], "shadow_offset", 2)
    if any(abs(v) > 512.0 for v in layer["shadow_offset"]):
        raise ValueError("shadow_offset components must be within [-512, 512]")
    layer["shadow_blur"] = finite_number(layer["shadow_blur"], "shadow_blur")
    if not 0.0 <= layer["shadow_blur"] <= 256.0:
        raise ValueError("shadow_blur must be within [0, 256]")
    layer["glow_radius"] = finite_number(layer["glow_radius"], "glow_radius")
    if not 0.0 <= layer["glow_radius"] <= 256.0:
        raise ValueError("glow_radius must be within [0, 256]")
    layer["glow_strength"] = finite_number(layer["glow_strength"], "glow_strength")
    if not 0.0 <= layer["glow_strength"] <= 5.0:
        raise ValueError("glow_strength must be within [0, 5]")
    layer["box_radius"] = finite_number(layer["box_radius"], "box_radius")
    if not 0.0 <= layer["box_radius"] <= 512.0:
        raise ValueError("box_radius must be within [0, 512]")

    pad_raw = layer["box_padding"]
    if isinstance(pad_raw, (int, float)) and not isinstance(pad_raw, bool):
        pv = finite_number(pad_raw, "box_padding", integer=True)
        layer["box_padding"] = [pv, pv]
    else:
        layer["box_padding"] = vector(pad_raw, "box_padding", 2, integer=True)
    if any(v < 0 or v > 512 for v in layer["box_padding"]):
        raise ValueError("box_padding values must be within [0, 512]")

    layer["color"] = parse_rgba_color(layer["color"], "color")
    layer["stroke_color"] = parse_rgba_color(layer["stroke_color"], "stroke_color")
    layer["shadow_color"] = parse_rgba_color(layer["shadow_color"], "shadow_color")
    layer["glow_color"] = parse_rgba_color(layer["glow_color"], "glow_color")
    if layer.get("box_color") is not None:
        layer["box_color"] = parse_rgba_color(layer["box_color"], "box_color")

    if layer.get("pos") is not None:
        layer["pos"] = vector(layer["pos"], "pos", 2)
    if layer.get("pos_frac") is not None:
        layer["pos_frac"] = vector(layer["pos_frac"], "pos_frac", 2)
    return layer


def validate_text_options(options: dict[str, Any]) -> dict[str, Any]:
    top_allowed = (
        TEXT_TOP_DEFAULTS.keys()
        | TEXT_LAYER_DEFAULTS.keys()
        | {"original", "out", "json_out", "mask_out", "canvas_size", "font_dir", "layers", "text", "text_file", "pos", "pos_frac"}
    )
    unknown = options.keys() - top_allowed
    if unknown:
        raise ValueError(f"Unknown text recipe option(s): {', '.join(sorted(unknown))}")
    p = TEXT_TOP_DEFAULTS | options
    for name, default in TEXT_TOP_DEFAULTS.items():
        if isinstance(default, bool):
            if not isinstance(p[name], bool):
                raise ValueError(f"{name} must be a boolean")
        elif isinstance(default, (int, float)):
            p[name] = finite_number(p[name], name, integer=isinstance(default, int))
    if p.get("font_dir") is not None and not isinstance(p["font_dir"], (str, Path)):
        raise ValueError("font_dir must be a path")
    if p["blend_space"] not in ("srgb", "linear"):
        raise ValueError("blend_space must be 'srgb' or 'linear'")
    if p["base_alpha_mode"] not in ("source-over", "preserve"):
        raise ValueError("base_alpha_mode must be 'source-over' or 'preserve'")
    if not 0 <= p["auto_fit_padding"] <= 512:
        raise ValueError("auto_fit_padding must be within [0, 512]")
    if not 64 <= p["preview_max_dim"] <= 4096:
        raise ValueError("preview_max_dim must be within [64, 4096]")
    if p.get("canvas_size") is not None:
        cw, ch = vector(p["canvas_size"], "canvas_size", 2, integer=True)
        if cw <= 0 or ch <= 0 or cw > 16384 or ch > 16384:
            raise ValueError("canvas_size dimensions must be within [1, 16384]")
        p["canvas_size"] = [cw, ch]

    has_original = p.get("original") is not None and str(p["original"]).strip() != ""
    if p.get("original") is not None and not isinstance(p["original"], (str, Path)):
        raise ValueError("original must be a path")
    if has_original and (p.get("canvas_size") is not None or p["auto_fit"]):
        raise ValueError("Cannot combine --original with --canvas-size or --auto-fit")
    if p.get("canvas_size") is not None and p["auto_fit"]:
        raise ValueError("Cannot combine --auto-fit with --canvas-size")
    if not has_original and p.get("canvas_size") is None and not p["auto_fit"]:
        raise ValueError("Provide --original <image>, --canvas-size W H, or --auto-fit")
    if not has_original and p["base_alpha_mode"] == "preserve":
        raise ValueError("--base-alpha-mode preserve cannot be used on a transparent synthesized canvas (output would remain invisible)")

    raw_layers = p.get("layers")
    if raw_layers is not None:
        if not isinstance(raw_layers, list) or not raw_layers:
            raise ValueError("layers must be a non-empty list of text layer objects")
        layers = [_validate_text_layer(item, idx) for idx, item in enumerate(raw_layers)]
    else:
        single_keys = TEXT_LAYER_DEFAULTS.keys() | {"text", "text_file", "pos", "pos_frac"}
        single = {k: p[k] for k in single_keys if k in p and p[k] is not None}
        layers = [_validate_text_layer(single, 0)]
    if p["auto_fit"]:
        for idx, lyr in enumerate(layers):
            if lyr.get("pos_frac") is not None:
                raise ValueError(f"text layer[{idx}]: --pos-frac cannot be combined with --auto-fit; use --pos or --canvas-size")
    p["layers"] = layers
    return p


def _rotate_rgba_sprite(rgba_u8: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 1e-6:
        return rgba_u8
    # Pillow's bicubic RGBA rotation already converts internally to premultiplied RGBa;
    # pass straight RGBA once to avoid double-premultiplication color corruption.
    rot = Image.fromarray(rgba_u8, mode="RGBA").rotate(-angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    return np.asarray(rot, dtype=np.uint8)


def _rasterize_text_layer(layer: dict[str, Any], font_dir: str | Path | None) -> tuple[np.ndarray, dict[str, Any]]:
    resolved = install_fonts.resolve_font_spec(
        layer.get("font"),
        weight=layer.get("weight"),
        text=layer["text"],
        font_dir=font_dir,
    )
    font, var_info = _load_pillow_font(resolved["path"], layer["font_size"], layer.get("weight"))
    resolved = {**resolved, **var_info}

    ascent, descent = font.getmetrics()
    base_line_h = max(1, ascent + descent)
    line_step = max(1.0, base_line_h * layer["line_spacing"])
    stroke_w = int(round(layer["stroke_width"]))
    letter_sp = layer["letter_spacing"]
    direction = layer["direction"]

    # Build exact draw placements in virtual coordinates first, then measure true glyph ink bounds.
    draw_items: list[tuple[str, float, float]] = []
    if direction == "horizontal":
        lines = _wrap_horizontal_text(layer["text"], font, layer.get("max_width"), letter_sp)
        line_widths = [_measure_line_advance(ln, font, letter_sp) for ln in lines]
        block_w = max(line_widths, default=0.0)
        for idx, (ln, lw) in enumerate(zip(lines, line_widths)):
            if not ln:
                continue
            y_pos = idx * line_step
            if layer["align"] == "center":
                x_start = (block_w - lw) * 0.5
            elif layer["align"] == "right":
                x_start = block_w - lw
            else:
                x_start = 0.0
            if abs(letter_sp) < 1e-6:
                draw_items.append((ln, x_start, y_pos))
            else:
                cx = x_start
                for ch in ln:
                    draw_items.append((ch, cx, y_pos))
                    cx += float(font.getlength(ch)) + letter_sp
    else:
        raw_cols = layer["text"].replace("\r\n", "\n").replace("\r", "\n").split("\n")
        lines = raw_cols
        col_w = max(1.0, float(layer["font_size"]) * layer["line_spacing"])
        char_h = max(1.0, float(layer["font_size"]) * 1.08 + letter_sp)
        num_cols = len(lines)
        for col_idx, col_text in enumerate(lines):
            # Traditional right-to-left column order for vertical typography.
            col_x = (num_cols - 1 - col_idx) * col_w
            for row_idx, ch in enumerate(col_text):
                if ch == " ":
                    continue
                ch_w = float(font.getlength(ch))
                cx = col_x + (col_w - ch_w) * 0.5
                cy = row_idx * char_h
                draw_items.append((ch, cx, cy))

    ink_min_x = math.inf
    ink_min_y = math.inf
    ink_max_x = -math.inf
    ink_max_y = -math.inf
    for txt, px, py in draw_items:
        bb = font.getbbox(txt, stroke_width=stroke_w)
        if bb is None:
            continue
        bx0, by0, bx1, by1 = bb
        if bx1 <= bx0 or by1 <= by0:
            continue
        ink_min_x = min(ink_min_x, px + bx0)
        ink_min_y = min(ink_min_y, py + by0)
        ink_max_x = max(ink_max_x, px + bx1)
        ink_max_y = max(ink_max_y, py + by1)
    if not math.isfinite(ink_min_x):
        raise ValueError("Rendered text produced zero visible pixels; check font, color alpha, or text content")

    has_visible_box = layer.get("box_color") is not None and layer["box_color"][3] > 0
    box_pad_x, box_pad_y = layer["box_padding"] if has_visible_box else (0, 0)
    sh_dx, sh_dy = layer["shadow_offset"]
    effect_pad = int(math.ceil(max(
        layer["glow_radius"] * 3.0,
        layer["shadow_blur"] * 3.0 + max(abs(sh_dx), abs(sh_dy)),
        stroke_w + 4,
    ))) + 6
    ox = effect_pad + box_pad_x - ink_min_x
    oy = effect_pad + box_pad_y - ink_min_y
    buf_w = int(math.ceil(ink_max_x - ink_min_x)) + 2 * (effect_pad + box_pad_x) + 4
    buf_h = int(math.ceil(ink_max_y - ink_min_y)) + 2 * (effect_pad + box_pad_y) + 4
    if buf_w > 16384 or buf_h > 16384:
        raise ValueError(f"Text layer dimensions ({buf_w}x{buf_h}) exceed maximum supported 16384x16384 buffer")

    # Rasterize stroke and fill masks separately via ImageChops.lighter so negative letter-spacing
    # never lets one glyph's stroke carve into an adjacent glyph's fill, and translucent fills
    # never punch holes in opaque strokes.
    fill_rgba = np.asarray(layer["color"], dtype=np.float32) / 255.0
    stroke_rgba = np.asarray(layer["stroke_color"], dtype=np.float32) / 255.0

    def _rasterize_mask(with_stroke: bool) -> np.ndarray:
        accum = Image.new("L", (buf_w, buf_h), 0)
        if len(draw_items) == 1:
            txt, px, py = draw_items[0]
            ImageDraw.Draw(accum).text(
                (ox + px, oy + py),
                txt,
                font=font,
                fill=255,
                stroke_width=stroke_w if with_stroke else 0,
                stroke_fill=255 if with_stroke else None,
            )
        else:
            for txt, px, py in draw_items:
                glyph_im = Image.new("L", (buf_w, buf_h), 0)
                ImageDraw.Draw(glyph_im).text(
                    (ox + px, oy + py),
                    txt,
                    font=font,
                    fill=255,
                    stroke_width=stroke_w if with_stroke else 0,
                    stroke_fill=255 if with_stroke else None,
                )
                accum = ImageChops.lighter(accum, glyph_im)
        return np.asarray(accum, dtype=np.float32) / 255.0

    fill_cov = _rasterize_mask(with_stroke=False) * fill_rgba[3]
    stroke_cov = _rasterize_mask(with_stroke=True) * stroke_rgba[3] if (stroke_w > 0 and stroke_rgba[3] > 0.0) else None
    text_a = fill_cov if stroke_cov is None else np.clip(fill_cov + stroke_cov * (1.0 - fill_cov), 0.0, 1.0)

    ys_t, xs_t = np.where(text_a > 0.0)
    if not xs_t.size:
        raise ValueError("Rendered text produced zero visible pixels; check font, color alpha, or text content")
    tx0, ty0, tx1, ty1 = int(xs_t.min()), int(ys_t.min()), int(xs_t.max()) + 1, int(ys_t.max()) + 1

    # Composite stack in premultiplied RGBA: [shadow] -> [box] -> [glow] -> [stroke] -> [fill].
    stack_pre = np.zeros((buf_h, buf_w, 4), dtype=np.float32)

    def _over_premul(dst_pre: np.ndarray, src_rgb: np.ndarray, src_a: np.ndarray) -> np.ndarray:
        a = np.clip(src_a, 0.0, 1.0)[..., None]
        src_p = np.concatenate([src_rgb * a, a], axis=-1)
        return src_p + dst_pre * (1.0 - a)

    box_alpha = None
    box_eff_alpha = None
    if has_visible_box:
        bx0 = max(0, tx0 - box_pad_x)
        by0 = max(0, ty0 - box_pad_y)
        bx1 = min(buf_w, tx1 + box_pad_x)
        by1 = min(buf_h, ty1 + box_pad_y)
        bw, bh = bx1 - bx0, by1 - by0
        ss = 4 if bw * bh <= 1_000_000 else 2
        b_im = Image.new("L", (bw * ss, bh * ss), 0)
        bd = ImageDraw.Draw(b_im)
        cr = min(layer["box_radius"], 0.5 * min(bw, bh)) * ss
        bd.rounded_rectangle([0, 0, bw * ss - 1, bh * ss - 1], radius=cr, fill=255)
        b_small = np.asarray(b_im.resize((bw, bh), Image.Resampling.BOX), dtype=np.float32) / 255.0
        box_alpha = np.zeros((buf_h, buf_w), dtype=np.float32)
        box_alpha[by0:by1, bx0:bx1] = b_small
        bc = np.asarray(layer["box_color"], dtype=np.float32) / 255.0
        box_eff_alpha = box_alpha * bc[3]

    # Shadow (cast by visible box + text union if box is visible, else by text).
    sh_c = np.asarray(layer["shadow_color"], dtype=np.float32) / 255.0
    if sh_c[3] > 0.0 and (layer["shadow_blur"] > 0.0 or abs(sh_dx) > 1e-6 or abs(sh_dy) > 1e-6):
        caster = np.maximum(text_a, box_eff_alpha) if box_eff_alpha is not None else text_a
        ix, iy = int(round(sh_dx)), int(round(sh_dy))
        shifted = np.zeros_like(caster)
        sx0, sy0 = max(0, -ix), max(0, -iy)
        dx0, dy0 = max(0, ix), max(0, iy)
        w_ov = min(buf_w - sx0, buf_w - dx0)
        h_ov = min(buf_h - sy0, buf_h - dy0)
        if w_ov > 0 and h_ov > 0:
            shifted[dy0 : dy0 + h_ov, dx0 : dx0 + w_ov] = caster[sy0 : sy0 + h_ov, sx0 : sx0 + w_ov]
        if layer["shadow_blur"] > 0.0:
            shifted = blur_working_pixels(shifted, layer["shadow_blur"])
        sh_a = np.clip(shifted * sh_c[3], 0.0, 1.0)
        sh_rgb = np.broadcast_to(sh_c[:3], (buf_h, buf_w, 3))
        stack_pre = _over_premul(stack_pre, sh_rgb, sh_a)

    if box_eff_alpha is not None:
        bc = np.asarray(layer["box_color"], dtype=np.float32) / 255.0
        b_rgb = np.broadcast_to(bc[:3], (buf_h, buf_w, 3))
        stack_pre = _over_premul(stack_pre, b_rgb, box_eff_alpha)

    if layer["glow_radius"] > 0.0 and layer["glow_strength"] > 0.0:
        gc = np.asarray(layer["glow_color"], dtype=np.float32) / 255.0
        g_a = blur_working_pixels(text_a, layer["glow_radius"])
        g_a = np.clip(g_a * layer["glow_strength"] * gc[3], 0.0, 1.0)
        g_rgb = np.broadcast_to(gc[:3], (buf_h, buf_w, 3))
        stack_pre = _over_premul(stack_pre, g_rgb, g_a)

    if stroke_cov is not None:
        s_rgb = np.broadcast_to(stroke_rgba[:3], (buf_h, buf_w, 3))
        stack_pre = _over_premul(stack_pre, s_rgb, stroke_cov)
    if fill_rgba[3] > 0.0:
        f_rgb = np.broadcast_to(fill_rgba[:3], (buf_h, buf_w, 3))
        stack_pre = _over_premul(stack_pre, f_rgb, fill_cov)

    sa = stack_pre[..., 3]
    out_rgb = np.divide(stack_pre[..., :3], sa[..., None], out=np.zeros_like(stack_pre[..., :3]), where=sa[..., None] > 1e-6)
    sprite_u8 = np.concatenate([
        np.rint(np.clip(out_rgb, 0.0, 1.0) * 255.0).astype(np.uint8),
        np.rint(np.clip(sa, 0.0, 1.0) * 255.0).astype(np.uint8)[..., None],
    ], axis=-1)

    # Crop tightly to non-zero pixels before optional rotation.
    ys_s, xs_s = np.where(sprite_u8[..., 3] > 0)
    sprite_u8 = sprite_u8[int(ys_s.min()) : int(ys_s.max()) + 1, int(xs_s.min()) : int(xs_s.max()) + 1]
    if abs(layer["rotate"]) >= 1e-6:
        sprite_u8 = _rotate_rgba_sprite(sprite_u8, layer["rotate"])
        ys_r, xs_r = np.where(sprite_u8[..., 3] > 0)
        if xs_r.size:
            sprite_u8 = sprite_u8[int(ys_r.min()) : int(ys_r.max()) + 1, int(xs_r.min()) : int(xs_r.max()) + 1]

    meta = {
        "resolved_font": resolved,
        "lines": lines,
        "line_count": len(lines),
        "sprite_wh": [int(sprite_u8.shape[1]), int(sprite_u8.shape[0])],
    }
    return sprite_u8, meta


def _anchor_top_left(anchor: str, ax: float, ay: float, sw: int, sh: int) -> tuple[int, int]:
    h_key, v_key = anchor[0], anchor[1]
    if h_key == "l":
        x0 = ax
    elif h_key == "r":
        x0 = ax - sw
    else:
        x0 = ax - sw * 0.5
    if v_key == "t":
        y0 = ay
    elif v_key == "b":
        y0 = ay - sh
    else:
        y0 = ay - sh * 0.5
    return int(round(x0)), int(round(y0))


def _blend_rgba_sprite_onto_canvas(
    canvas_u8: np.ndarray,
    sprite_u8: np.ndarray,
    x0: int,
    y0: int,
    *,
    opacity: float,
    blend_mode: str,
    blend_space: str,
    base_alpha_mode: str,
) -> tuple[np.ndarray, np.ndarray, list[int] | None]:
    ch, cw = canvas_u8.shape[:2]
    sh, sw = sprite_u8.shape[:2]
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(cw, x0 + sw), min(ch, y0 + sh)
    layer_mask = np.zeros((ch, cw), dtype=np.float32)
    if dx1 <= dx0 or dy1 <= dy0 or opacity <= 0.0:
        return canvas_u8.copy(), layer_mask, None

    sx0, sy0 = dx0 - x0, dy0 - y0
    sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
    sub_base = canvas_u8[dy0:dy1, dx0:dx1]
    sub_spr = sprite_u8[sy0:sy1, sx0:sx1]

    cov = np.clip((sub_spr[..., 3].astype(np.float32) / 255.0) * opacity, 0.0, 1.0)
    if not np.any(cov > 0.0):
        return canvas_u8.copy(), layer_mask, None

    base_rgb = sub_base[..., :3].astype(np.float32) / 255.0
    spr_rgb = sub_spr[..., :3].astype(np.float32) / 255.0
    if blend_space == "linear":
        base_rgb = srgb_to_linear(base_rgb)
        spr_rgb = srgb_to_linear(spr_rgb)

    if blend_mode == "multiply":
        blended = base_rgb * spr_rgb
    elif blend_mode == "screen":
        blended = 1.0 - (1.0 - base_rgb) * (1.0 - spr_rgb)
    elif blend_mode == "softlight":
        d = np.where(base_rgb <= 0.25, ((16.0 * base_rgb - 12.0) * base_rgb + 4.0) * base_rgb, np.sqrt(base_rgb))
        blended = np.where(
            spr_rgb <= 0.5,
            base_rgb - (1.0 - 2.0 * spr_rgb) * base_rgb * (1.0 - base_rgb),
            base_rgb + (2.0 * spr_rgb - 1.0) * (d - base_rgb),
        )
    else:
        blended = spr_rgb

    rgba_over = (sub_base.shape[2] == 4) and (base_alpha_mode == "source-over")
    a = cov[..., None]
    if rgba_over:
        dest_a = (sub_base[..., 3].astype(np.float32) / 255.0)[..., None]
        next_a = a + dest_a * (1.0 - a)
        premul = a * ((1.0 - dest_a) * spr_rgb + dest_a * blended) + (1.0 - a) * dest_a * base_rgb
        out_rgb = np.divide(premul, next_a, out=np.zeros_like(base_rgb), where=next_a > 0.0)
    else:
        out_rgb = (1.0 - a) * base_rgb + a * blended
        next_a = None

    srgb = linear_to_srgb(out_rgb) if blend_space == "linear" else np.clip(out_rgb, 0.0, 1.0)
    sub_out = sub_base.copy()
    sub_out[..., :3] = np.rint(srgb * 255.0).astype(np.uint8)
    if rgba_over and next_a is not None:
        sub_out[..., 3:4] = np.rint(np.clip(next_a, 0.0, 1.0) * 255.0).astype(np.uint8)
    sub_out[cov == 0.0] = sub_base[cov == 0.0]

    out = canvas_u8.copy()
    out[dy0:dy1, dx0:dx1] = sub_out
    layer_mask[dy0:dy1, dx0:dx1] = cov
    ys_m, xs_m = np.where(cov > 0.0)
    bbox = [int(dx0 + xs_m.min()), int(dy0 + ys_m.min()), int(dx0 + xs_m.max()) + 1, int(dy0 + ys_m.max()) + 1]
    return out, layer_mask, bbox


def build_text_preview_sheet(
    comp_u8: np.ndarray,
    layer_reports: list[dict[str, Any]],
    *,
    preview_max_dim: int = 960,
) -> Image.Image:
    full_h, full_w = comp_u8.shape[:2]
    scale = min(1.0, float(preview_max_dim) / float(max(full_w, full_h)))
    pw = max(1, int(round(full_w * scale)))
    ph = max(1, int(round(full_h * scale)))
    resample = Image.Resampling.LANCZOS if scale < 1.0 else Image.Resampling.NEAREST

    comp_rgb = _rgba_on_checkerboard(comp_u8)
    clean_im = Image.fromarray(comp_rgb).resize((pw, ph), resample)
    guide_im = clean_im.copy()
    dg = ImageDraw.Draw(guide_im)
    _draw_canvas_rulers(dg, full_w, full_h, scale)

    # Safe margin frame (5% inset).
    mx, my = int(round(pw * 0.05)), int(round(ph * 0.05))
    if pw > 40 and ph > 40:
        dg.rectangle([mx, my, pw - mx, ph - my], outline=(110, 170, 255), width=1)

    for idx, lr in enumerate(layer_reports):
        bbox = lr.get("text_bbox")
        if bbox is not None:
            bx0, by0, bx1, by1 = bbox
            color = (255, 70, 70) if lr.get("clipped") else (0, 240, 255)
            dg.rectangle([bx0 * scale, by0 * scale, bx1 * scale, by1 * scale], outline=color, width=2)
            dg.text((max(2, bx0 * scale + 2), max(2, by0 * scale - 14)), f"T{idx}", fill=color)
        ax, ay = lr["anchor_xy"]
        apx, apy = ax * scale, ay * scale
        dg.line([(apx - 8, apy), (apx + 8, apy)], fill=(255, 50, 160), width=2)
        dg.line([(apx, apy - 8), (apx, apy + 8)], fill=(255, 50, 160), width=2)

    pad, header = 8, 24
    canvas = Image.new("RGB", (pw * 2 + pad * 3, ph + header + pad * 2), (24, 24, 28))
    cd = ImageDraw.Draw(canvas)
    cd.text((pad + 4, pad + 4), "1. Rulers, Anchor & Text BBox", fill=(235, 235, 240))
    canvas.paste(guide_im, (pad, pad + header))
    cd.text((pad * 2 + pw + 4, pad + 4), "2. Clean Typography Preview", fill=(235, 235, 240))
    canvas.paste(clean_im, (pad * 2 + pw, pad + header))
    return canvas


def run_text(
    params: dict[str, Any],
    mode: str,
    *,
    recipe_path: Path | None = None,
    spec_path: Path | None = None,
) -> dict[str, Any]:
    p = validate_text_options(params)
    has_original = p.get("original") is not None and str(p["original"]).strip() != ""
    font_dir = p.get("font_dir")

    # Collect all text_file and spec inputs before touching the filesystem, then resolve fonts
    # and include every resolved font file in path-collision and transaction protection.
    extra_inputs: list[tuple[str, Path]] = []
    if spec_path is not None:
        extra_inputs.append(("spec", Path(spec_path).resolve()))
    for idx, layer in enumerate(p["layers"]):
        tf = layer.get("_text_file_path")
        if tf is not None:
            extra_inputs.append((f"layer[{idx}].text_file", tf))

    # Validate output paths upfront (before expensive rasterization), then re-check with resolved fonts.
    _resolve_module_paths(
        p,
        mode,
        input_keys=("original",),
        required_inputs=("original",) if has_original else (),
        output_keys=("out", "json_out", "mask_out"),
        png_only_outputs=("mask_out",),
        recipe_path=recipe_path,
        extra_input_paths=extra_inputs,
    )

    sprites: list[tuple[np.ndarray, dict[str, Any]]] = []
    for idx, layer in enumerate(p["layers"]):
        spr, smeta = _rasterize_text_layer(layer, font_dir)
        sprites.append((spr, smeta))
        extra_inputs.append((f"layer[{idx}].font", Path(smeta["resolved_font"]["path"]).resolve()))

    paths = _resolve_module_paths(
        p,
        mode,
        input_keys=("original",),
        required_inputs=("original",) if has_original else (),
        output_keys=("out", "json_out", "mask_out"),
        png_only_outputs=("mask_out",),
        recipe_path=recipe_path,
        extra_input_paths=extra_inputs,
    )
    out_path = paths["out"]

    original_bytes: bytes | None = None
    metadata: dict[str, Any] = {}
    orientation = None
    auto_fit_placements: list[tuple[float, float, int, int]] | None = None
    if has_original:
        original_path = paths["original"]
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
    elif p["auto_fit"]:
        pad_af = p["auto_fit_padding"]
        raw_boxes: list[tuple[float, float, int, int, int, int]] = []
        for layer, (spr, _) in zip(p["layers"], sprites):
            sh, sw = spr.shape[:2]
            raw_ax, raw_ay = (float(layer["pos"][0]), float(layer["pos"][1])) if layer.get("pos") is not None else (0.0, 0.0)
            rx0, ry0 = _anchor_top_left(layer["anchor"], raw_ax, raw_ay, sw, sh)
            raw_boxes.append((raw_ax, raw_ay, rx0, ry0, rx0 + sw, ry0 + sh))
        min_x = min(b[2] for b in raw_boxes)
        min_y = min(b[3] for b in raw_boxes)
        max_x = max(b[4] for b in raw_boxes)
        max_y = max(b[5] for b in raw_boxes)
        full_w = (max_x - min_x) + 2 * pad_af
        full_h = (max_y - min_y) + 2 * pad_af
        if full_w <= 0 or full_h <= 0 or full_w > 16384 or full_h > 16384:
            raise ValueError(f"Auto-fit canvas dimensions ({full_w}x{full_h}) exceed maximum supported 16384x16384")
        shift_x = pad_af - min_x
        shift_y = pad_af - min_y
        auto_fit_placements = [
            (raw_ax + shift_x, raw_ay + shift_y, rx0 + shift_x, ry0 + shift_y)
            for raw_ax, raw_ay, rx0, ry0, _, _ in raw_boxes
        ]
        orig_mode = "RGBA"
        base = np.zeros((full_h, full_w, 4), dtype=np.uint8)
    else:
        full_w, full_h = p["canvas_size"]
        orig_mode = "RGBA"
        base = np.zeros((full_h, full_w, 4), dtype=np.uint8)

    comp = base.copy()
    final_mask = np.zeros((full_h, full_w), dtype=np.float32)
    layer_reports: list[dict[str, Any]] = []
    resolved_layers: list[dict[str, Any]] = []
    suggest: list[str] = []

    for idx, (layer, (sprite_u8, smeta)) in enumerate(zip(p["layers"], sprites)):
        sh, sw = sprite_u8.shape[:2]
        if auto_fit_placements is not None:
            ax, ay, x0, y0 = auto_fit_placements[idx]
        else:
            if layer.get("pos") is not None:
                ax, ay = float(layer["pos"][0]), float(layer["pos"][1])
            elif layer.get("pos_frac") is not None:
                ax, ay = float(layer["pos_frac"][0]) * full_w, float(layer["pos_frac"][1]) * full_h
            else:
                ax, ay = full_w * 0.5, full_h * 0.5
            x0, y0 = _anchor_top_left(layer["anchor"], ax, ay, sw, sh)
        clipped = (x0 < 0) or (y0 < 0) or (x0 + sw > full_w) or (y0 + sh > full_h)

        comp, lmask, bbox = _blend_rgba_sprite_onto_canvas(
            comp,
            sprite_u8,
            x0,
            y0,
            opacity=layer["opacity"],
            blend_mode=layer["blend_mode"],
            blend_space=p["blend_space"],
            base_alpha_mode=p["base_alpha_mode"],
        )
        validate_mask(lmask)
        final_mask += (1.0 - final_mask) * lmask
        validate_mask(final_mask)

        if clipped:
            suggest.append(
                f"Layer {idx} extends outside the {full_w}x{full_h} canvas "
                f"(placed [{x0},{y0},{x0+sw},{y0+sh}]). Reduce font_size, adjust pos/anchor, or set max_width."
            )
        if install_fonts.has_cjk_chars(layer["text"]) and not smeta["resolved_font"].get("cjk_capable", True):
            suggest.append(
                f"Layer {idx} contains CJK characters but resolved font '{smeta['resolved_font']['family']}' "
                "may lack full CJK glyph coverage. Run 'image-compose fonts check --lang zh'."
            )

        layer_reports.append({
            "index": idx,
            "anchor": layer["anchor"],
            "anchor_xy": [round(ax, 2), round(ay, 2)],
            "placed_bbox": [x0, y0, x0 + sw, y0 + sh],
            "text_bbox": bbox,
            "clipped": clipped,
            "line_count": smeta["line_count"],
            "lines": smeta["lines"],
            "resolved_font": smeta["resolved_font"],
        })
        rec_layer = {k: layer[k] for k in TEXT_LAYER_DEFAULTS}
        rec_layer.update(
            text=layer["text"],
            font=smeta["resolved_font"]["path"],
        )
        # Preserve automatic centering/sizing for auto-fit layers that had no explicit pos.
        if p["auto_fit"]:
            if layer.get("pos") is not None:
                rec_layer["pos"] = list(layer["pos"])
        else:
            rec_layer["pos"] = [ax, ay]
        resolved_layers.append(rec_layer)

    comp[final_mask == 0.0] = base[final_mask == 0.0]
    full_mask = mask_bytes(final_mask)
    changed_mem = np.any(comp != base, axis=-1)
    outside_mem = int(np.count_nonzero(changed_mem & (full_mask == 0)))
    if outside_mem:
        raise ValueError("Lossless invariant violated in text output")

    ys_f, xs_f = np.where(full_mask != 0)
    rendered_bbox = [int(xs_f.min()), int(ys_f.min()), int(xs_f.max()) + 1, int(ys_f.max()) + 1] if xs_f.size else None

    resolved_recipe: dict[str, Any] = {k: p[k] for k in TEXT_TOP_DEFAULTS}
    resolved_recipe.update(
        original=str(paths["original"]) if has_original else None,
        canvas_size=None if (has_original or p["auto_fit"]) else [full_w, full_h],
        auto_fit=False if has_original else p["auto_fit"],
        font_dir=str(font_dir) if font_dir is not None else None,
        layers=resolved_layers,
    )
    report: dict[str, Any] = {
        "status": "ok",
        "command": f"text {mode}",
        "orig_mode": orig_mode,
        "canvas_size": [full_w, full_h],
        "exif_orientation": orientation,
        "has_icc_profile": bool(metadata.get("icc_profile")),
        "layers": layer_reports,
        "metrics": {
            "rendered_bbox": rendered_bbox,
            "any_clipped": any(lr["clipped"] for lr in layer_reports),
            "pixels_changed_outside_alpha": outside_mem,
            "total_pixels_modified": int(np.count_nonzero(changed_mem)),
        },
        "suggest": suggest,
        "recipe": resolved_recipe,
        "json_out": str(paths["json_out"]),
    }

    input_paths = tuple(path for key, path in paths.items() if key not in ("out", "json_out", "mask_out"))
    with output_transaction(input_paths) as prepare:
        if mode == "preview":
            sheet = build_text_preview_sheet(comp, layer_reports, preview_max_dim=p["preview_max_dim"])
            sheet.save(prepare(out_path))
            report["preview_path"] = str(out_path)
        else:
            hashes: dict[str, str] = {}
            if original_bytes is not None:
                hashes["original_sha256"] = hashlib.sha256(original_bytes).hexdigest()
            Image.fromarray(comp).save(prepare(out_path), format="PNG", **metadata)
            output_bytes = out_path.read_bytes()
            hashes["output_sha256"] = hashlib.sha256(output_bytes).hexdigest()
            with Image.open(io.BytesIO(output_bytes)) as saved:
                if saved.format != "PNG" or saved.mode != orig_mode or saved.size != (full_w, full_h):
                    raise ValueError("Lossless audit failed: PNG format, dimensions or channels changed")
                disk_pixels = np.asarray(saved)
            del output_bytes
            changed = np.any(disk_pixels != base, axis=-1)
            outside = int(np.count_nonzero(changed & (full_mask == 0)))
            if outside or not np.array_equal(disk_pixels, comp):
                raise ValueError(f"Lossless disk audit failed: {outside} pixels changed outside effective alpha")
            report["metrics"].update(
                full_pixels_changed_outside_alpha=outside,
                total_pixels_modified=int(np.count_nonzero(changed)),
            )
            report.update(output_path=str(out_path), hashes=hashes)
            if "mask_out" in paths:
                Image.fromarray(full_mask).save(prepare(paths["mask_out"]), format="PNG")
                report["mask_out"] = str(paths["mask_out"])
        content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        prepare(paths["json_out"]).write_text(content + "\n", encoding="utf-8", newline="\r\n")
        if mode == "render":
            for key, path in paths.items():
                if key != "out" and out_path.samefile(path):
                    raise ValueError(f"Audited PNG aliases {key}: {path}")
            if sha256_file(out_path) != hashes["output_sha256"]:
                raise ValueError("Audited PNG changed after writing sidecars")
    return report


def _add_blur_common_args(parser):
    parser.add_argument("--recipe", type=Path, help="Read raw options or the recipe in a previous JSON report")
    parser.add_argument("--original", help="8-bit RGB/RGBA source image")
    parser.add_argument("--out", help="Output path, required on the CLI or in the recipe (render: PNG)")
    parser.add_argument("--json-out", help="Report path (default: output path with .json suffix)")
    parser.add_argument("--radius", type=float, help="Gaussian blur radius in pixels [0,512] (default: 12.0)")
    parser.add_argument("--strength", type=float, help="Blur blend strength [0,1] (default: 1.0)")
    parser.add_argument("--blend-space", choices=BLUR_CHOICES["blend_space"], help="Default: srgb")
    parser.add_argument("--base-alpha-mode", choices=BLUR_CHOICES["base_alpha_mode"], help="Default: source-over")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                        help="Optional half-open rectangular region to blur (default: full canvas)")
    parser.add_argument("--corner-radius", type=float, help="Rounded corner radius in px for --roi (default: 0.0)")
    parser.add_argument("--region", action="append", type=parse_occluder_arg,
                        help="Polygon selection 'x1,y1;x2,y2;x3,y3;...' to blur (repeatable)")
    parser.add_argument("--mask", help="Optional full-canvas selection mask (white=blur)")
    parser.add_argument("--invert-mask", action=argparse.BooleanOptionalAction, default=None,
                        help="Invert the selection mask, e.g. keep subject sharp and blur background (default: off)")
    parser.add_argument("--feather", type=float, help="Selection edge feather blur radius [0,512] (default: 0.0)")


def _add_text_common_args(parser):
    parser.add_argument("--recipe", type=Path, help="Read raw options or the recipe in a previous JSON report")
    parser.add_argument("--spec", type=Path, help="Optional JSON layout spec with multiple text layers")
    parser.add_argument("--original", help="8-bit RGB/RGBA base image (omit to render onto a transparent RGBA canvas)")
    parser.add_argument("--canvas-size", type=int, nargs=2, metavar=("W", "H"),
                        help="Transparent RGBA canvas W H when --original is omitted")
    parser.add_argument("--auto-fit", action=argparse.BooleanOptionalAction, default=None,
                        help="Auto-size transparent RGBA canvas tightly around rendered text (default: off)")
    parser.add_argument("--auto-fit-padding", type=int, help="Margin in px around auto-fit text (default: 24)")
    parser.add_argument("--out", help="Output path, required on the CLI or in the recipe (render: PNG)")
    parser.add_argument("--json-out", help="Report path (default: output path with .json suffix)")
    parser.add_argument("--text", help="Text content (use real newlines or --text-file for multi-line/complex text)")
    parser.add_argument("--text-file", help="UTF-8 text file to render")
    parser.add_argument("--font", help="Font file path, open-source catalog ID (e.g. noto-sans-sc, inter), or local family name")
    parser.add_argument("--font-dir", help="Optional custom open-source font directory")
    parser.add_argument("--font-size", type=int, help="Font size in pixels [4,2048] (default: 48)")
    parser.add_argument("--weight", help="Font weight 100-900 or thin/light/regular/medium/semibold/bold/black")
    parser.add_argument("--color", help="Text color as #RRGGBB[AA] or R,G,B[,A] (default: #FFFFFFFF)")
    parser.add_argument("--opacity", type=float, help="Overall text layer opacity [0,1] (default: 1.0)")
    parser.add_argument("--pos", type=float, nargs=2, metavar=("X", "Y"), help="Anchor coordinates in pixels (default: canvas center)")
    parser.add_argument("--pos-frac", type=float, nargs=2, metavar=("FX", "FY"),
                        help="Anchor position as fractions of canvas width/height (e.g. 0.5 0.85)")
    parser.add_argument("--anchor", choices=TEXT_ANCHORS, help="9-point anchor: lt/mt/rt/lm/mm/rm/lb/mb/rb (default: mm)")
    parser.add_argument("--max-width", type=float, help="Maximum line width in pixels for automatic wrapping")
    parser.add_argument("--align", choices=TEXT_ALIGNS, help="Multi-line alignment (default: center)")
    parser.add_argument("--line-spacing", type=float, help="Line-height multiplier [0.5,5.0] (default: 1.25)")
    parser.add_argument("--letter-spacing", type=float, help="Extra spacing between characters in px (default: 0.0)")
    parser.add_argument("--direction", choices=TEXT_DIRECTIONS, help="Text layout direction (default: horizontal)")
    parser.add_argument("--rotate", type=float, help="Clockwise rotation in degrees [-360,360] (default: 0.0)")
    parser.add_argument("--stroke-width", type=float, help="Outline stroke width in pixels [0,128] (default: 0.0)")
    parser.add_argument("--stroke-color", help="Outline stroke color #RRGGBB[AA] or R,G,B[,A] (default: #000000FF)")
    parser.add_argument("--shadow-offset", type=float, nargs=2, metavar=("DX", "DY"), help="Drop shadow offset in px (default: 0 0)")
    parser.add_argument("--shadow-blur", type=float, help="Drop shadow Gaussian blur radius [0,256] (default: 0.0)")
    parser.add_argument("--shadow-color", help="Drop shadow color #RRGGBB[AA] or R,G,B[,A] (default: #00000080)")
    parser.add_argument("--glow-radius", type=float, help="Outer glow blur radius [0,256] (default: 0.0)")
    parser.add_argument("--glow-color", help="Outer glow color #RRGGBB[AA] or R,G,B[,A] (default: #FFFFFFFF)")
    parser.add_argument("--glow-strength", type=float, help="Outer glow intensity [0,5] (default: 0.0)")
    parser.add_argument("--box-color", help="Optional rounded background badge color #RRGGBB[AA] or R,G,B[,A]")
    parser.add_argument("--box-padding", type=int, nargs=2, metavar=("PX", "PY"), help="Background box horizontal/vertical padding (default: 16 12)")
    parser.add_argument("--box-radius", type=float, help="Background box corner radius in px (default: 8.0)")
    parser.add_argument("--blend-mode", choices=TEXT_BLEND_MODES, help="Layer blend mode (default: normal)")
    parser.add_argument("--blend-space", choices=("srgb", "linear"), help="Blending color space (default: srgb)")
    parser.add_argument("--base-alpha-mode", choices=("source-over", "preserve"), help="RGBA base alpha handling (default: source-over)")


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

    blur_p = top.add_parser("blur", help="Deterministic full-canvas or masked/ROI Gaussian blur")
    blur_actions = blur_p.add_subparsers(dest="action", required=True)
    blur_prev = blur_actions.add_parser("preview", help="2x2 diagnostic sheet (rulers, mask, result, split compare)")
    blur_rend = blur_actions.add_parser("render", help="Full-resolution lossless PNG and disk audit")
    _add_blur_common_args(blur_prev)
    _add_blur_common_args(blur_rend)
    blur_prev.add_argument("--preview-max-dim", type=int, help="Max edge length per preview panel [64,4096] (default: 960)")
    blur_rend.add_argument("--mask-out", help="Optional full-canvas effective blur mask PNG")

    text_p = top.add_parser("text", help="Deterministic typography overlay or transparent text PNG export")
    text_actions = text_p.add_subparsers(dest="action", required=True)
    text_prev = text_actions.add_parser("preview", help="2-panel diagnostic sheet (rulers, anchor, bbox, clean preview)")
    text_rend = text_actions.add_parser("render", help="Full-resolution lossless PNG and disk audit")
    _add_text_common_args(text_prev)
    _add_text_common_args(text_rend)
    text_prev.add_argument("--preview-max-dim", type=int, help="Max edge length per preview panel [64,4096] (default: 960)")
    text_rend.add_argument("--mask-out", help="Optional full-canvas effective text alpha mask PNG")

    fonts_p = top.add_parser("fonts", help="Inspect local system fonts and manage on-demand Google Fonts catalog")
    fonts_actions = fonts_p.add_subparsers(dest="action", required=True)
    for act_name, act_help in (
        ("check", "Check installed local + open-source fonts and output Agent guidance + download links"),
        ("list", "List curated open-source Google Fonts, sizes, presets, and GitHub links"),
    ):
        fp = fonts_actions.add_parser(act_name, help=act_help)
        fp.add_argument("--lang", choices=("all", "zh", "en"), default="all", help="Language filter (default: all)")
        fp.add_argument("--search", help="Substring filter for font names")
        fp.add_argument("--dir", dest="font_dir", help="Custom open-source font directory")
        if act_name == "check":
            fp.add_argument("--all-system", action="store_true", help="Include full scanned system font list")
    f_inst = fonts_actions.add_parser("install", help="Download selected open-source Google Fonts into user font dir")
    f_inst.add_argument("--preset", choices=("quick", "en", "zh-light", "all"), help="Curated font preset to install")
    f_inst.add_argument("--install", nargs="+", metavar="FONT_ID", help="Specific open-source font IDs to install")
    f_inst.add_argument("--dir", dest="font_dir", help="Custom open-source font directory")
    f_inst.add_argument("--mirror", help="Optional GitHub mirror prefix or template ({url} / {path})")
    f_inst.add_argument("--force", action="store_true", help="Re-download fonts even if already installed")
    f_inst.add_argument("--dry-run", action="store_true", help="Preview download URLs and sizes without downloading")
    f_inst.add_argument("--timeout", type=float, default=45.0, help="Per-file timeout in seconds (default: 45)")
    f_inst.add_argument("--register-user-fonts", action="store_true",
                        help="On Windows, also copy downloaded fonts to the user Windows Fonts folder")
    return parser


def _load_recipe_dict(recipe_path: Path) -> dict[str, Any]:
    loaded = json.loads(recipe_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or not isinstance(loaded.get("recipe", loaded), dict):
        raise ValueError("Expected a JSON recipe object or a report containing one")
    return dict(loaded.get("recipe", loaded))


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
        elif module == "blur":
            mode = args.pop("action")
            recipe_path = args.pop("recipe")
            params = {}
            if recipe_path is not None:
                recipe_path = recipe_path.expanduser().resolve()
                params.update(_load_recipe_dict(recipe_path))
            args["regions"] = args.pop("region")
            params.update({k: v for k, v in args.items() if v is not None})
            report = run_blur(params, mode, recipe_path=recipe_path)
            code = 0 if report["status"] == "ok" else 2
        elif module == "text":
            mode = args.pop("action")
            recipe_path = args.pop("recipe")
            spec_path = args.pop("spec")
            params = {}
            if recipe_path is not None:
                recipe_path = recipe_path.expanduser().resolve()
                params.update(_load_recipe_dict(recipe_path))
            if spec_path is not None:
                spec_path = spec_path.expanduser().resolve()
                loaded_spec = json.loads(spec_path.read_text(encoding="utf-8"))
                if not isinstance(loaded_spec, dict):
                    raise ValueError("Expected a JSON object for --spec")
                params.update(loaded_spec)
            layer_keys = TEXT_LAYER_DEFAULTS.keys() | {"text", "text_file", "pos", "pos_frac"}
            cli_overrides = {k: v for k, v in args.items() if v is not None}

            # Reconcile mutually exclusive canvas source overrides cleanly when switching modes.
            cli_has_orig = "original" in cli_overrides
            cli_has_auto = cli_overrides.get("auto_fit") is True
            cli_has_canvas = "canvas_size" in cli_overrides
            if cli_has_orig and not cli_has_auto and not cli_has_canvas:
                params.pop("canvas_size", None)
                params["auto_fit"] = False
            elif cli_has_auto and not cli_has_orig and not cli_has_canvas:
                params.pop("original", None)
                params.pop("canvas_size", None)
            elif cli_has_canvas and not cli_has_orig and not cli_has_auto:
                params.pop("original", None)
                params["auto_fit"] = False

            def _apply_layer_overrides(target_layer: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
                merged = dict(target_layer)
                if "pos_frac" in overrides and "pos" not in overrides:
                    merged.pop("pos", None)
                if "pos" in overrides and "pos_frac" not in overrides:
                    merged.pop("pos_frac", None)
                if "text" in overrides and "text_file" not in overrides:
                    merged.pop("text_file", None)
                if "text_file" in overrides and "text" not in overrides:
                    merged.pop("text", None)
                merged.update(overrides)
                return merged

            layer_overrides = {k: v for k, v in cli_overrides.items() if k in layer_keys}
            if isinstance(params.get("layers"), list):
                if len(params["layers"]) > 1 and layer_overrides:
                    raise ValueError(
                        "Cannot apply single-layer CLI overrides "
                        f"({', '.join(sorted(layer_overrides))}) to a multi-layer recipe/spec; "
                        "edit the spec/recipe JSON instead"
                    )
                if len(params["layers"]) == 1 and layer_overrides:
                    if not isinstance(params["layers"][0], dict):
                        raise ValueError("text layer[0] must be a JSON object")
                    params["layers"] = [_apply_layer_overrides(params["layers"][0], layer_overrides)]
                for k, v in cli_overrides.items():
                    if k not in layer_keys:
                        params[k] = v
            else:
                params = _apply_layer_overrides(params, cli_overrides)
            report = run_text(params, mode, recipe_path=recipe_path, spec_path=spec_path)
            code = 0 if report["status"] == "ok" else 2
        elif module == "fonts":
            action = args.pop("action")
            if action == "check":
                report = install_fonts.build_font_check_report(
                    lang=args["lang"],
                    font_dir=args["font_dir"],
                    search=args["search"],
                    include_all_system=args["all_system"],
                )
                code = 0
            elif action == "list":
                chk = install_fonts.build_font_check_report(
                    lang=args["lang"],
                    font_dir=args["font_dir"],
                    search=args["search"],
                )
                report = {
                    "status": "ok",
                    "command": "fonts list",
                    "open_source_font_dir": chk["open_source_font_dir"],
                    "source_repo": chk["source_repo"],
                    "cjk_release_repo": chk["cjk_release_repo"],
                    "presets": chk["presets"],
                    "open_source_fonts": chk["open_source_fonts"],
                }
                code = 0
            else:
                report = install_fonts.install_open_source_fonts(
                    font_ids=args["install"],
                    preset=args["preset"],
                    font_dir=args["font_dir"],
                    mirror=args["mirror"],
                    force=args["force"],
                    dry_run=args["dry_run"],
                    timeout=args["timeout"],
                    register_user_fonts=args["register_user_fonts"],
                )
                code = 0 if report["status"] in ("ok", "dry_run") else 1
        else:
            mode = args.pop("action")
            recipe_path = args.pop("recipe")
            params = {}
            if recipe_path is not None:
                recipe_path = recipe_path.expanduser().resolve()
                params.update(_load_recipe_dict(recipe_path))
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
    install_fonts.emit_json(report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
