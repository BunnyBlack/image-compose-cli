"""Deterministic image-compositing CLI: decal projection, stage compositing, Gaussian blur, typography, and atmospheric effects."""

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


ATMO_FLUSH_DEFAULTS: dict[str, Any] = dict(
    color="#FF6B78",
    strength=0.32,
    rotate=0.0,
    falloff=1.8,
    mode="subsurface",
    highlight_protect=0.65,
    lineart_protect=0.85,
    chroma_gate="none",
)
ATMO_WISP_DEFAULTS: dict[str, Any] = dict(
    height=220.0,
    width=90.0,
    gap=0.0,
    drift_x=14.0,
    opacity=0.28,
    color="#FFF8F2",
    strands=4,
    curl=1.0,
    softness=9.0,
    turbulence=0.55,
    breakup=0.35,
    blend_mode="screen",
    seed=0,
)
ATMO_TERMINATOR_DEFAULTS: dict[str, Any] = dict(
    strength=0.0,
    sigma=14.0,
    gain=5.5,
    color="#FF6D4A",
    highlight_protect=0.75,
    lineart_protect=0.92,
    chroma_gate="warm-skin",
    roi=None,
    zones=None,
)
ATMO_WETNESS_DEFAULTS: dict[str, Any] = dict(
    darken=0.0,
    sat_boost=0.0,
    spec_boost=0.0,
    spec_threshold=0.78,
    spec_sharpness=3.5,
    spec_color="#FFFBF6",
    lineart_protect=0.90,
    chroma_gate="warm-skin",
    roi=None,
    zones=None,
)
ATMO_HAZE_DEFAULTS: dict[str, Any] = dict(
    strength=0.0,
    color="#E8F0FA",
    max_luma=0.55,
    luma_feather=0.18,
    roi=None,
)
ATMO_BLOOM_DEFAULTS: dict[str, Any] = dict(
    strength=0.0,
    radius=28.0,
    threshold=0.62,
    color="#FFD8CE",
    chroma_gate="none",
    roi=None,
)
ATMO_GLOSS_DEFAULTS: dict[str, Any] = dict(
    width=12.0,
    opacity=0.45,
    color="#FFFDF8",
    sharpness=2.6,
    asymmetry=0.35,
    taper=0.85,
    breakup=0.30,
    contrast_dip=0.05,
    lineart_protect=0.94,
    chroma_gate="warm-skin",
    seed=0,
)
ATMO_DROPLET_DEFAULTS: dict[str, Any] = dict(
    radius=[3.2, 4.8],
    rotate=0.0,
    opacity=0.80,
    shadow_strength=0.42,
    highlight_strength=0.92,
    trail_length=0.0,
    trail_drift=0.0,
    light_angle=-65.0,
    lineart_protect=0.88,
    chroma_gate="warm-skin",
)
ATMO_RIM_DEFAULTS: dict[str, Any] = dict(
    strength=0.0,
    color="#D8EBFF",
    sigma=7.0,
    gain=5.5,
    side="both",
    lineart_protect=0.88,
    chroma_gate="warm-skin",
    roi=None,
    zones=None,
)
ATMO_RIM_SIDES = ("both", "left", "right")
ATMO_TOP_DEFAULTS: dict[str, Any] = dict(
    blend_space="srgb",
    base_alpha_mode="preserve",
    occluder_feather=4.0,
    preview_max_dim=960,
)
ATMO_FLUSH_MODES = ("subsurface", "softlight", "multiply", "tint")
ATMO_CHROMA_GATES = ("none", "warm-skin")
ATMO_WISP_BLENDS = ("screen", "normal")


def _parse_atmo_rgb_color(value: Any, name: str) -> list[int]:
    """Parse an opaque RGB color for atmosphere layers; reject translucent RGBA colors whose alpha would be ignored."""
    rgba = parse_rgba_color(value, name)
    if rgba[3] != 255:
        raise ValueError(f"{name} must be an opaque RGB color (control intensity via strength/opacity, not color alpha)")
    return rgba[:3]


def _compute_warm_skin_gate(rgb_f: np.ndarray, *, feather: float = 2.5) -> np.ndarray:
    """Continuous soft matte selecting warm light-to-medium skin-like hues while rejecting cool backgrounds and neutral white fabric."""
    r, g, b = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    rg = r - g
    rb = r - b
    # Reject dark lineart/shadows, cool/blue areas, overly neutral white/ivory fabric (tiny R-G), and vivid saturated reds/oranges.
    g_luma = smoothstep(0.18, 0.36, luma) * (1.0 - smoothstep(0.97, 1.00, luma) * 0.4)
    g_rg = smoothstep(0.018, 0.065, rg) * (1.0 - smoothstep(0.32, 0.48, rg))
    g_rb = smoothstep(0.030, 0.095, rb) * (1.0 - smoothstep(0.45, 0.65, rb))
    # Reject strong yellow/ivory cloth where G stays relatively close to R while B drops noticeably.
    g_not_yellow = 1.0 - smoothstep(0.018, 0.075, (g - b) - 0.65 * np.maximum(0.0, rg))
    gate = (g_luma * g_rg * g_rb * g_not_yellow).astype(np.float32)
    if feather > 0.0:
        gate = blur_working_pixels(gate, feather)
    return np.clip(gate, 0.0, 1.0)


def _validate_atmo_flush(item: Any, idx: int, full_w: int, full_h: int) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"flushes[{idx}] must be a JSON object")
    allowed = ATMO_FLUSH_DEFAULTS.keys() | {"center", "center_frac", "radius", "radius_frac", "label"}
    unknown = item.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown option(s) in flushes[{idx}]: {', '.join(sorted(unknown))}")
    f = ATMO_FLUSH_DEFAULTS | item
    if f.get("center") is not None and f.get("center_frac") is not None:
        raise ValueError(f"flushes[{idx}]: specify either center or center_frac, not both")
    if f.get("center") is not None:
        cx, cy = vector(f["center"], f"flushes[{idx}].center", 2)
    elif f.get("center_frac") is not None:
        fx, fy = vector(f["center_frac"], f"flushes[{idx}].center_frac", 2)
        cx, cy = fx * full_w, fy * full_h
    else:
        raise ValueError(f"flushes[{idx}] requires center or center_frac")

    if f.get("radius") is not None and f.get("radius_frac") is not None:
        raise ValueError(f"flushes[{idx}]: specify either radius or radius_frac, not both")
    if f.get("radius") is not None:
        rx, ry = vector(f["radius"], f"flushes[{idx}].radius", 2)
    elif f.get("radius_frac") is not None:
        frx, fry = vector(f["radius_frac"], f"flushes[{idx}].radius_frac", 2)
        rx, ry = frx * full_w, fry * full_h
    else:
        raise ValueError(f"flushes[{idx}] requires radius or radius_frac")

    if not (1.0 <= rx <= 8192.0 and 1.0 <= ry <= 8192.0):
        raise ValueError(f"flushes[{idx}].radius values must be within [1, 8192]")
    strength = finite_number(f["strength"], f"flushes[{idx}].strength")
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"flushes[{idx}].strength must be within [0, 1]")
    rotate = finite_number(f["rotate"], f"flushes[{idx}].rotate")
    if not -360.0 <= rotate <= 360.0:
        raise ValueError(f"flushes[{idx}].rotate must be within [-360, 360]")
    falloff = finite_number(f["falloff"], f"flushes[{idx}].falloff")
    if not 0.3 <= falloff <= 8.0:
        raise ValueError(f"flushes[{idx}].falloff must be within [0.3, 8.0]")
    hp = finite_number(f["highlight_protect"], f"flushes[{idx}].highlight_protect")
    lp = finite_number(f["lineart_protect"], f"flushes[{idx}].lineart_protect")
    if not (0.0 <= hp <= 1.0 and 0.0 <= lp <= 1.0):
        raise ValueError(f"flushes[{idx}] highlight_protect/lineart_protect must be within [0, 1]")
    mode = f["mode"]
    if mode not in ATMO_FLUSH_MODES:
        raise ValueError(f"flushes[{idx}].mode must be one of {ATMO_FLUSH_MODES}")
    cg = f["chroma_gate"]
    if cg not in ATMO_CHROMA_GATES:
        raise ValueError(f"flushes[{idx}].chroma_gate must be one of {ATMO_CHROMA_GATES}")
    rgb = _parse_atmo_rgb_color(f["color"], f"flushes[{idx}].color")
    out = dict(
        center=[round(cx, 2), round(cy, 2)],
        radius=[round(rx, 2), round(ry, 2)],
        rotate=round(rotate, 2),
        falloff=round(falloff, 3),
        color=rgb,
        strength=round(strength, 4),
        mode=mode,
        highlight_protect=round(hp, 4),
        lineart_protect=round(lp, 4),
        chroma_gate=cg,
    )
    if f.get("label") is not None:
        out["label"] = str(f["label"])
    return out


def _validate_atmo_wisp(item: Any, idx: int, full_w: int, full_h: int) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"wisps[{idx}] must be a JSON object")
    allowed = ATMO_WISP_DEFAULTS.keys() | {"origin", "origin_frac", "label"}
    unknown = item.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown option(s) in wisps[{idx}]: {', '.join(sorted(unknown))}")
    w = ATMO_WISP_DEFAULTS | item
    if w.get("origin") is not None and w.get("origin_frac") is not None:
        raise ValueError(f"wisps[{idx}]: specify either origin or origin_frac, not both")
    if w.get("origin") is not None:
        ox, oy = vector(w["origin"], f"wisps[{idx}].origin", 2)
    elif w.get("origin_frac") is not None:
        fx, fy = vector(w["origin_frac"], f"wisps[{idx}].origin_frac", 2)
        ox, oy = fx * full_w, fy * full_h
    else:
        raise ValueError(f"wisps[{idx}] requires origin or origin_frac")

    height = finite_number(w["height"], f"wisps[{idx}].height")
    width = finite_number(w["width"], f"wisps[{idx}].width")
    gap = finite_number(w["gap"], f"wisps[{idx}].gap")
    drift_x = finite_number(w["drift_x"], f"wisps[{idx}].drift_x")
    opacity = finite_number(w["opacity"], f"wisps[{idx}].opacity")
    strands = finite_number(w["strands"], f"wisps[{idx}].strands", integer=True)
    curl = finite_number(w["curl"], f"wisps[{idx}].curl")
    softness = finite_number(w["softness"], f"wisps[{idx}].softness")
    turbulence = finite_number(w["turbulence"], f"wisps[{idx}].turbulence")
    breakup = finite_number(w["breakup"], f"wisps[{idx}].breakup")
    seed = finite_number(w["seed"], f"wisps[{idx}].seed", integer=True)
    if not (8.0 <= height <= 8192.0 and 4.0 <= width <= 4096.0):
        raise ValueError(f"wisps[{idx}] height/width out of range")
    if not 0.0 <= gap <= 512.0:
        raise ValueError(f"wisps[{idx}].gap must be within [0, 512]")
    if not -4096.0 <= drift_x <= 4096.0:
        raise ValueError(f"wisps[{idx}].drift_x must be within [-4096, 4096]")
    if not 0.0 <= opacity <= 1.0:
        raise ValueError(f"wisps[{idx}].opacity must be within [0, 1]")
    if not 1 <= strands <= 12:
        raise ValueError(f"wisps[{idx}].strands must be within [1, 12]")
    if not 0.0 <= curl <= 4.0:
        raise ValueError(f"wisps[{idx}].curl must be within [0, 4]")
    if not 0.0 <= softness <= 128.0:
        raise ValueError(f"wisps[{idx}].softness must be within [0, 128]")
    if not 0.0 <= turbulence <= 1.0:
        raise ValueError(f"wisps[{idx}].turbulence must be within [0, 1]")
    if not 0.0 <= breakup <= 1.0:
        raise ValueError(f"wisps[{idx}].breakup must be within [0, 1]")
    blend_mode = w["blend_mode"]
    if blend_mode not in ATMO_WISP_BLENDS:
        raise ValueError(f"wisps[{idx}].blend_mode must be one of {ATMO_WISP_BLENDS}")
    rgb = _parse_atmo_rgb_color(w["color"], f"wisps[{idx}].color")
    out = dict(
        origin=[round(ox, 2), round(oy, 2)],
        height=round(height, 2),
        width=round(width, 2),
        gap=round(gap, 2),
        drift_x=round(drift_x, 2),
        opacity=round(opacity, 4),
        color=rgb,
        strands=strands,
        curl=round(curl, 3),
        softness=round(softness, 2),
        turbulence=round(turbulence, 3),
        breakup=round(breakup, 3),
        blend_mode=blend_mode,
        seed=seed,
    )
    if w.get("label") is not None:
        out["label"] = str(w["label"])
    return out


def _validate_atmo_zones(zones: Any, prefix: str, full_w: int, full_h: int) -> list[dict[str, Any]]:
    if zones is None:
        return []
    if not isinstance(zones, list):
        raise ValueError(f"{prefix}.zones must be a list of ellipse zone objects")
    parsed: list[dict[str, Any]] = []
    for idx, z in enumerate(zones):
        if not isinstance(z, dict):
            raise ValueError(f"{prefix}.zones[{idx}] must be a JSON object")
        allowed = {"center", "center_frac", "radius", "radius_frac", "rotate", "weight"}
        unknown = z.keys() - allowed
        if unknown:
            raise ValueError(f"Unknown option(s) in {prefix}.zones[{idx}]: {', '.join(sorted(unknown))}")
        if z.get("center") is not None:
            cx, cy = vector(z["center"], f"{prefix}.zones[{idx}].center", 2)
        elif z.get("center_frac") is not None:
            fx, fy = vector(z["center_frac"], f"{prefix}.zones[{idx}].center_frac", 2)
            cx, cy = fx * full_w, fy * full_h
        else:
            raise ValueError(f"{prefix}.zones[{idx}] requires center or center_frac")
        if z.get("radius") is not None:
            rx, ry = vector(z["radius"], f"{prefix}.zones[{idx}].radius", 2)
        elif z.get("radius_frac") is not None:
            frx, fry = vector(z["radius_frac"], f"{prefix}.zones[{idx}].radius_frac", 2)
            rx, ry = frx * full_w, fry * full_h
        else:
            raise ValueError(f"{prefix}.zones[{idx}] requires radius or radius_frac")
        if not (2.0 <= rx <= 8192.0 and 2.0 <= ry <= 8192.0):
            raise ValueError(f"{prefix}.zones[{idx}].radius out of range")
        rot = finite_number(z.get("rotate", 0.0), f"{prefix}.zones[{idx}].rotate")
        wt = finite_number(z.get("weight", 1.0), f"{prefix}.zones[{idx}].weight")
        if not -360.0 <= rot <= 360.0 or not 0.0 <= wt <= 1.0:
            raise ValueError(f"{prefix}.zones[{idx}] rotate/weight out of range")
        parsed.append(dict(center=[round(cx, 2), round(cy, 2)], radius=[round(rx, 2), round(ry, 2)], rotate=round(rot, 2), weight=round(wt, 4)))
    return parsed


def _build_zones_mask(zones: list[dict[str, Any]], shape_hw: tuple[int, int]) -> np.ndarray:
    full_h, full_w = shape_hw
    if not zones:
        return np.ones((full_h, full_w), dtype=np.float32)
    out = np.zeros((full_h, full_w), dtype=np.float32)
    for z in zones:
        cx, cy = z["center"]
        rx, ry = z["radius"]
        th = math.radians(z["rotate"])
        ct, st = math.cos(th), math.sin(th)
        ext = max(rx, ry) * 1.05 + 2.0
        bx0, by0 = max(0, int(math.floor(cx - ext))), max(0, int(math.floor(cy - ext)))
        bx1, by1 = min(full_w, int(math.ceil(cx + ext))), min(full_h, int(math.ceil(cy + ext)))
        if bx0 >= bx1 or by0 >= by1:
            continue
        yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
        dx, dy = xx - cx, yy - cy
        ux = (dx * ct + dy * st) / rx
        uy = (-dx * st + dy * ct) / ry
        r = np.sqrt(np.clip(ux * ux + uy * uy, 0.0, 2.0))
        w = (1.0 - smoothstep(0.55, 1.0, r)) * float(z["weight"])
        out[by0:by1, bx0:bx1] = np.maximum(out[by0:by1, bx0:bx1], w)
    return out


def _validate_atmo_terminator(item: Any, full_w: int, full_h: int) -> dict[str, Any]:
    if item is None:
        t = dict(ATMO_TERMINATOR_DEFAULTS)
        t["color"] = _parse_atmo_rgb_color(t["color"], "terminator.color")
        t["zones"] = []
        return t
    if not isinstance(item, dict):
        raise ValueError("terminator must be a JSON object")
    unknown = item.keys() - ATMO_TERMINATOR_DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown terminator option(s): {', '.join(sorted(unknown))}")
    t = ATMO_TERMINATOR_DEFAULTS | item
    strength = finite_number(t["strength"], "terminator.strength")
    sigma = finite_number(t["sigma"], "terminator.sigma")
    gain = finite_number(t["gain"], "terminator.gain")
    hp = finite_number(t["highlight_protect"], "terminator.highlight_protect")
    lp = finite_number(t["lineart_protect"], "terminator.lineart_protect")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("terminator.strength must be within [0, 1]")
    if not 2.0 <= sigma <= 128.0:
        raise ValueError("terminator.sigma must be within [2, 128]")
    if not 0.5 <= gain <= 24.0:
        raise ValueError("terminator.gain must be within [0.5, 24]")
    if not (0.0 <= hp <= 1.0 and 0.0 <= lp <= 1.0):
        raise ValueError("terminator protect parameters must be within [0, 1]")
    if t["chroma_gate"] not in ATMO_CHROMA_GATES:
        raise ValueError(f"terminator.chroma_gate must be one of {ATMO_CHROMA_GATES}")
    roi = t.get("roi")
    if roi is not None:
        roi = vector(roi, "terminator.roi", 4, integer=True)
        if not (0 <= roi[0] < roi[2] <= full_w and 0 <= roi[1] < roi[3] <= full_h):
            raise ValueError(f"terminator.roi {roi} must be within {full_w} x {full_h}")
    return dict(
        strength=round(strength, 4),
        sigma=round(sigma, 2),
        gain=round(gain, 3),
        color=_parse_atmo_rgb_color(t["color"], "terminator.color"),
        highlight_protect=round(hp, 4),
        lineart_protect=round(lp, 4),
        chroma_gate=t["chroma_gate"],
        roi=roi,
        zones=_validate_atmo_zones(t.get("zones"), "terminator", full_w, full_h),
    )


def _validate_atmo_wetness(item: Any, full_w: int, full_h: int) -> dict[str, Any]:
    if item is None:
        w = dict(ATMO_WETNESS_DEFAULTS)
        w["spec_color"] = _parse_atmo_rgb_color(w["spec_color"], "wetness.spec_color")
        w["zones"] = []
        return w
    if not isinstance(item, dict):
        raise ValueError("wetness must be a JSON object")
    unknown = item.keys() - ATMO_WETNESS_DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown wetness option(s): {', '.join(sorted(unknown))}")
    w = ATMO_WETNESS_DEFAULTS | item
    darken = finite_number(w["darken"], "wetness.darken")
    sat_boost = finite_number(w["sat_boost"], "wetness.sat_boost")
    spec_boost = finite_number(w["spec_boost"], "wetness.spec_boost")
    spec_th = finite_number(w["spec_threshold"], "wetness.spec_threshold")
    spec_sh = finite_number(w["spec_sharpness"], "wetness.spec_sharpness")
    lp = finite_number(w["lineart_protect"], "wetness.lineart_protect")
    if not 0.0 <= darken <= 0.35:
        raise ValueError("wetness.darken must be within [0, 0.35]")
    if not 0.0 <= sat_boost <= 0.60:
        raise ValueError("wetness.sat_boost must be within [0, 0.60]")
    if not 0.0 <= spec_boost <= 1.0:
        raise ValueError("wetness.spec_boost must be within [0, 1]")
    if not 0.50 <= spec_th <= 0.98:
        raise ValueError("wetness.spec_threshold must be within [0.50, 0.98]")
    if not 1.0 <= spec_sh <= 12.0:
        raise ValueError("wetness.spec_sharpness must be within [1, 12]")
    if not 0.0 <= lp <= 1.0:
        raise ValueError("wetness.lineart_protect must be within [0, 1]")
    if w["chroma_gate"] not in ATMO_CHROMA_GATES:
        raise ValueError(f"wetness.chroma_gate must be one of {ATMO_CHROMA_GATES}")
    roi = w.get("roi")
    if roi is not None:
        roi = vector(roi, "wetness.roi", 4, integer=True)
        if not (0 <= roi[0] < roi[2] <= full_w and 0 <= roi[1] < roi[3] <= full_h):
            raise ValueError(f"wetness.roi {roi} must be within {full_w} x {full_h}")
    return dict(
        darken=round(darken, 4),
        sat_boost=round(sat_boost, 4),
        spec_boost=round(spec_boost, 4),
        spec_threshold=round(spec_th, 4),
        spec_sharpness=round(spec_sh, 3),
        spec_color=_parse_atmo_rgb_color(w["spec_color"], "wetness.spec_color"),
        lineart_protect=round(lp, 4),
        chroma_gate=w["chroma_gate"],
        roi=roi,
        zones=_validate_atmo_zones(w.get("zones"), "wetness", full_w, full_h),
    )


def _validate_atmo_haze(item: Any, full_w: int, full_h: int) -> dict[str, Any]:
    if item is None:
        h = dict(ATMO_HAZE_DEFAULTS)
        h["color"] = _parse_atmo_rgb_color(h["color"], "ambient_haze.color")
        return h
    if not isinstance(item, dict):
        raise ValueError("ambient_haze must be a JSON object")
    unknown = item.keys() - ATMO_HAZE_DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown ambient_haze option(s): {', '.join(sorted(unknown))}")
    h = ATMO_HAZE_DEFAULTS | item
    strength = finite_number(h["strength"], "ambient_haze.strength")
    max_luma = finite_number(h["max_luma"], "ambient_haze.max_luma")
    luma_feather = finite_number(h["luma_feather"], "ambient_haze.luma_feather")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("ambient_haze.strength must be within [0, 1]")
    if not 0.05 <= max_luma <= 1.0:
        raise ValueError("ambient_haze.max_luma must be within [0.05, 1]")
    if not 0.01 <= luma_feather <= 0.6:
        raise ValueError("ambient_haze.luma_feather must be within [0.01, 0.6]")
    roi = h.get("roi")
    if roi is not None:
        roi = vector(roi, "ambient_haze.roi", 4, integer=True)
        if not (0 <= roi[0] < roi[2] <= full_w and 0 <= roi[1] < roi[3] <= full_h):
            raise ValueError(f"ambient_haze.roi {roi} must be within {full_w} x {full_h}")
    return dict(
        strength=round(strength, 4),
        color=_parse_atmo_rgb_color(h["color"], "ambient_haze.color"),
        max_luma=round(max_luma, 4),
        luma_feather=round(luma_feather, 4),
        roi=roi,
    )


def _validate_atmo_bloom(item: Any, full_w: int, full_h: int) -> dict[str, Any]:
    if item is None:
        b = dict(ATMO_BLOOM_DEFAULTS)
        b["color"] = _parse_atmo_rgb_color(b["color"], "bloom.color")
        return b
    if not isinstance(item, dict):
        raise ValueError("bloom must be a JSON object")
    unknown = item.keys() - ATMO_BLOOM_DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown bloom option(s): {', '.join(sorted(unknown))}")
    b = ATMO_BLOOM_DEFAULTS | item
    strength = finite_number(b["strength"], "bloom.strength")
    radius = finite_number(b["radius"], "bloom.radius")
    threshold = finite_number(b["threshold"], "bloom.threshold")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("bloom.strength must be within [0, 1]")
    if not 1.0 <= radius <= 256.0:
        raise ValueError("bloom.radius must be within [1, 256]")
    if not 0.0 <= threshold <= 0.99:
        raise ValueError("bloom.threshold must be within [0, 0.99]")
    cg = b["chroma_gate"]
    if cg not in ATMO_CHROMA_GATES:
        raise ValueError(f"bloom.chroma_gate must be one of {ATMO_CHROMA_GATES}")
    roi = b.get("roi")
    if roi is not None:
        roi = vector(roi, "bloom.roi", 4, integer=True)
        x0, y0, x1, y1 = roi
        if not (0 <= x0 < x1 <= full_w and 0 <= y0 < y1 <= full_h):
            raise ValueError(f"bloom.roi {roi} must be within {full_w} x {full_h}")
    return dict(
        strength=round(strength, 4),
        radius=round(radius, 2),
        threshold=round(threshold, 4),
        color=_parse_atmo_rgb_color(b["color"], "bloom.color"),
        chroma_gate=cg,
        roi=roi,
    )


def _render_wisp_density(wisp: dict[str, Any], shape_hw: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Generate a deterministic, organic rising vapor wisp density map in a tight local window."""
    full_h, full_w = shape_hw
    ox, oy = wisp["origin"]
    gap = float(wisp.get("gap", 0.0))
    oy_start = oy - gap
    h_span = float(wisp["height"])
    w_span = float(wisp["width"])
    drift = float(wisp["drift_x"])
    soft = float(wisp["softness"])
    curl = float(wisp["curl"])
    pad = math.ceil(soft * 3.0 + w_span * 0.75 + abs(drift) * 0.15 + 16.0)

    x_min = min(ox, ox + drift) - w_span * (1.2 + 0.35 * curl) - pad
    x_max = max(ox, ox + drift) + w_span * (1.2 + 0.35 * curl) + pad
    y_min = oy_start - h_span - pad
    y_max = oy_start + pad
    bx0, by0 = max(0, int(math.floor(x_min))), max(0, int(math.floor(y_min)))
    bx1, by1 = min(full_w, int(math.ceil(x_max))), min(full_h, int(math.ceil(y_max)))
    if bx0 >= bx1 or by0 >= by1:
        return np.zeros((0, 0), dtype=np.float32), None

    lh, lw = by1 - by0, bx1 - bx0
    yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
    t = (oy_start - yy) / max(1.0, h_span)
    in_v = (t >= 0.0) & (t <= 1.0)
    t_cl = np.clip(t, 0.0, 1.0)

    # Smooth vertical condensation after surface gap, clear mid puff, graceful fade at top.
    env_v = (
        smoothstep(0.0, 0.18, t_cl)
        * (1.0 - smoothstep(0.58, 1.0, t_cl))
        * np.power(np.maximum(0.0, np.sin(math.pi * np.power(t_cl, 0.78))), 0.85)
    )
    env_v = np.where(in_v, env_v, 0.0).astype(np.float32)

    rng = np.random.default_rng(int(wisp["seed"]) & 0xFFFFFFFF)
    strands = int(wisp["strands"])
    density = np.zeros((lh, lw), dtype=np.float32)
    for k in range(strands):
        frac = (k / max(1, strands - 1) - 0.5) if strands > 1 else 0.0
        base_off = frac * w_span * 0.55 + float(rng.uniform(-0.14, 0.14)) * w_span
        f1 = float(rng.uniform(1.1, 2.4)) * math.pi
        p1 = float(rng.uniform(0.0, 2.0 * math.pi))
        f2 = float(rng.uniform(2.5, 4.9)) * math.pi
        p2 = float(rng.uniform(0.0, 2.0 * math.pi))
        amp = w_span * (0.16 + 0.18 * curl) * (0.35 + 0.65 * t_cl)
        wave = amp * (np.sin(f1 * t_cl + p1) + 0.45 * np.sin(f2 * t_cl + p2))
        cx_t = ox + base_off * (0.45 + 0.90 * t_cl) + drift * np.power(t_cl, 1.25) + wave
        sigma_x = np.maximum(2.5, w_span * float(rng.uniform(0.11, 0.24)) * (0.55 + 1.15 * t_cl))
        dx = (xx - cx_t) / sigma_x
        ribbon = np.exp(-0.5 * dx * dx) * float(rng.uniform(0.60, 1.0))
        density += ribbon * env_v

    density = np.nan_to_num(density, nan=0.0, posinf=0.0, neginf=0.0)
    pos = density[density > 1e-4]
    if pos.size > 0:
        density /= float(np.percentile(pos, 97) + 1e-6)
        density = np.clip(density, 0.0, 1.0)
    else:
        density.fill(0.0)

    turb = float(wisp["turbulence"])
    breakup = float(wisp.get("breakup", 0.35))
    if (turb > 0.0 or breakup > 0.0) and lh >= 4 and lw >= 4:
        gh = max(4, min(28, int(round(lh / max(12.0, w_span * 0.28)))))
        gw = max(4, min(28, int(round(lw / max(12.0, w_span * 0.28)))))
        grid1 = rng.uniform(0.10, 1.0, size=(gh, gw)).astype(np.float32)
        grid2 = rng.uniform(0.15, 1.0, size=(max(4, gh * 2), max(4, gw * 2))).astype(np.float32)
        n1 = np.asarray(Image.fromarray(grid1, mode="F").resize((lw, lh), Image.Resampling.BICUBIC), dtype=np.float32)
        n2 = np.asarray(Image.fromarray(grid2, mode="F").resize((lw, lh), Image.Resampling.BICUBIC), dtype=np.float32)
        noise = np.clip(0.62 * n1 + 0.38 * n2, 0.0, 1.0)
        if turb > 0.0:
            density = density * ((1.0 - turb) + turb * (0.30 + 1.00 * noise))
        if breakup > 0.0:
            # Carve organic gaps (mimicking textured eraser breakup) so vapor reads as drifting wisps, not uniform stripes.
            gap_grid = rng.uniform(0.0, 1.0, size=(max(4, gh), max(4, gw))).astype(np.float32)
            gap_field = np.asarray(Image.fromarray(gap_grid, mode="F").resize((lw, lh), Image.Resampling.BICUBIC), dtype=np.float32)
            carve = smoothstep(0.15 * breakup, 0.68 * breakup + 0.15, gap_field)
            density = density * ((1.0 - breakup) + breakup * carve)

    if soft > 0.0:
        density = blur_working_pixels(density, soft)

    # Hard-zero microscopic feather tails so outside-mask lossless audit stays exact.
    density = np.where(density >= (1.0 / 510.0), np.clip(density, 0.0, 1.0), 0.0).astype(np.float32)
    return density, (bx0, by0, bx1, by1)


def _validate_atmo_gloss(item: Any, idx: int, full_w: int, full_h: int) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"gloss[{idx}] must be a JSON object")
    allowed = ATMO_GLOSS_DEFAULTS.keys() | {"points", "points_frac", "label"}
    unknown = item.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown option(s) in gloss[{idx}]: {', '.join(sorted(unknown))}")
    g = ATMO_GLOSS_DEFAULTS | item
    if g.get("points") is not None and g.get("points_frac") is not None:
        raise ValueError(f"gloss[{idx}]: specify either points or points_frac, not both")
    if g.get("points") is not None:
        raw_pts = g["points"]
        if not isinstance(raw_pts, (list, tuple)) or not (2 <= len(raw_pts) <= 24):
            raise ValueError(f"gloss[{idx}].points must have between 2 and 24 [x, y] points")
        pts = [[round(v[0], 2), round(v[1], 2)] for v in (vector(pt, f"gloss[{idx}].points", 2) for pt in raw_pts)]
    elif g.get("points_frac") is not None:
        raw_pts = g["points_frac"]
        if not isinstance(raw_pts, (list, tuple)) or not (2 <= len(raw_pts) <= 24):
            raise ValueError(f"gloss[{idx}].points_frac must have between 2 and 24 [fx, fy] points")
        pts = [[round(v[0] * full_w, 2), round(v[1] * full_h, 2)] for v in (vector(pt, f"gloss[{idx}].points_frac", 2) for pt in raw_pts)]
    else:
        raise ValueError(f"gloss[{idx}] requires points or points_frac")
    width = finite_number(g["width"], f"gloss[{idx}].width")
    opacity = finite_number(g["opacity"], f"gloss[{idx}].opacity")
    sharpness = finite_number(g["sharpness"], f"gloss[{idx}].sharpness")
    asymmetry = finite_number(g["asymmetry"], f"gloss[{idx}].asymmetry")
    taper = finite_number(g["taper"], f"gloss[{idx}].taper")
    breakup = finite_number(g["breakup"], f"gloss[{idx}].breakup")
    contrast_dip = finite_number(g["contrast_dip"], f"gloss[{idx}].contrast_dip")
    lp = finite_number(g["lineart_protect"], f"gloss[{idx}].lineart_protect")
    seed = finite_number(g["seed"], f"gloss[{idx}].seed", integer=True)
    if not 1.5 <= width <= 256.0:
        raise ValueError(f"gloss[{idx}].width must be within [1.5, 256]")
    if not 0.0 <= opacity <= 1.0:
        raise ValueError(f"gloss[{idx}].opacity must be within [0, 1]")
    if not 0.4 <= sharpness <= 10.0:
        raise ValueError(f"gloss[{idx}].sharpness must be within [0.4, 10]")
    if not -1.0 <= asymmetry <= 1.0:
        raise ValueError(f"gloss[{idx}].asymmetry must be within [-1, 1]")
    if not 0.0 <= taper <= 1.0 or not 0.0 <= breakup <= 1.0:
        raise ValueError(f"gloss[{idx}] taper/breakup must be within [0, 1]")
    if not 0.0 <= contrast_dip <= 0.30:
        raise ValueError(f"gloss[{idx}].contrast_dip must be within [0, 0.30]")
    if not 0.0 <= lp <= 1.0:
        raise ValueError(f"gloss[{idx}].lineart_protect must be within [0, 1]")
    if g["chroma_gate"] not in ATMO_CHROMA_GATES:
        raise ValueError(f"gloss[{idx}].chroma_gate must be one of {ATMO_CHROMA_GATES}")
    out = dict(
        points=pts,
        width=round(width, 2),
        opacity=round(opacity, 4),
        color=_parse_atmo_rgb_color(g["color"], f"gloss[{idx}].color"),
        sharpness=round(sharpness, 3),
        asymmetry=round(asymmetry, 3),
        taper=round(taper, 3),
        breakup=round(breakup, 3),
        contrast_dip=round(contrast_dip, 4),
        lineart_protect=round(lp, 4),
        chroma_gate=g["chroma_gate"],
        seed=seed,
    )
    if g.get("label") is not None:
        out["label"] = str(g["label"])
    return out


def _validate_atmo_droplet(item: Any, idx: int, full_w: int, full_h: int) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"droplets[{idx}] must be a JSON object")
    allowed = ATMO_DROPLET_DEFAULTS.keys() | {"center", "center_frac", "label"}
    unknown = item.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown option(s) in droplets[{idx}]: {', '.join(sorted(unknown))}")
    d = ATMO_DROPLET_DEFAULTS | item
    if d.get("center") is not None and d.get("center_frac") is not None:
        raise ValueError(f"droplets[{idx}]: specify either center or center_frac, not both")
    if d.get("center") is not None:
        cx, cy = vector(d["center"], f"droplets[{idx}].center", 2)
    elif d.get("center_frac") is not None:
        fx, fy = vector(d["center_frac"], f"droplets[{idx}].center_frac", 2)
        cx, cy = fx * full_w, fy * full_h
    else:
        raise ValueError(f"droplets[{idx}] requires center or center_frac")
    rx, ry = vector(d["radius"], f"droplets[{idx}].radius", 2)
    if not (1.2 <= rx <= 64.0 and 1.2 <= ry <= 96.0):
        raise ValueError(f"droplets[{idx}].radius out of range")
    rotate = finite_number(d["rotate"], f"droplets[{idx}].rotate")
    opacity = finite_number(d["opacity"], f"droplets[{idx}].opacity")
    sh = finite_number(d["shadow_strength"], f"droplets[{idx}].shadow_strength")
    hi = finite_number(d["highlight_strength"], f"droplets[{idx}].highlight_strength")
    tl = finite_number(d["trail_length"], f"droplets[{idx}].trail_length")
    td = finite_number(d["trail_drift"], f"droplets[{idx}].trail_drift")
    la = finite_number(d["light_angle"], f"droplets[{idx}].light_angle")
    lp = finite_number(d["lineart_protect"], f"droplets[{idx}].lineart_protect")
    if not -360.0 <= rotate <= 360.0 or not -360.0 <= la <= 360.0:
        raise ValueError(f"droplets[{idx}] angle out of range")
    if not (0.0 <= opacity <= 1.0 and 0.0 <= sh <= 1.0 and 0.0 <= hi <= 1.0 and 0.0 <= lp <= 1.0):
        raise ValueError(f"droplets[{idx}] strength/opacity must be within [0, 1]")
    if not 0.0 <= tl <= 512.0 or not -256.0 <= td <= 256.0:
        raise ValueError(f"droplets[{idx}] trail_length/trail_drift out of range")
    if d["chroma_gate"] not in ATMO_CHROMA_GATES:
        raise ValueError(f"droplets[{idx}].chroma_gate must be one of {ATMO_CHROMA_GATES}")
    out = dict(
        center=[round(cx, 2), round(cy, 2)],
        radius=[round(rx, 2), round(ry, 2)],
        rotate=round(rotate, 2),
        opacity=round(opacity, 4),
        shadow_strength=round(sh, 4),
        highlight_strength=round(hi, 4),
        trail_length=round(tl, 2),
        trail_drift=round(td, 2),
        light_angle=round(la, 2),
        lineart_protect=round(lp, 4),
        chroma_gate=d["chroma_gate"],
    )
    if d.get("label") is not None:
        out["label"] = str(d["label"])
    return out


def _validate_atmo_rim(item: Any, full_w: int, full_h: int) -> dict[str, Any]:
    if item is None:
        r = dict(ATMO_RIM_DEFAULTS)
        r["color"] = _parse_atmo_rgb_color(r["color"], "rim.color")
        r["zones"] = []
        return r
    if not isinstance(item, dict):
        raise ValueError("rim must be a JSON object")
    unknown = item.keys() - ATMO_RIM_DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown rim option(s): {', '.join(sorted(unknown))}")
    r = ATMO_RIM_DEFAULTS | item
    strength = finite_number(r["strength"], "rim.strength")
    sigma = finite_number(r["sigma"], "rim.sigma")
    gain = finite_number(r["gain"], "rim.gain")
    lp = finite_number(r["lineart_protect"], "rim.lineart_protect")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("rim.strength must be within [0, 1]")
    if not 1.5 <= sigma <= 48.0 or not 0.5 <= gain <= 24.0:
        raise ValueError("rim sigma/gain out of range")
    if not 0.0 <= lp <= 1.0:
        raise ValueError("rim.lineart_protect must be within [0, 1]")
    if r["side"] not in ATMO_RIM_SIDES:
        raise ValueError(f"rim.side must be one of {ATMO_RIM_SIDES}")
    if r["chroma_gate"] not in ATMO_CHROMA_GATES:
        raise ValueError(f"rim.chroma_gate must be one of {ATMO_CHROMA_GATES}")
    roi = r.get("roi")
    if roi is not None:
        roi = vector(roi, "rim.roi", 4, integer=True)
        if not (0 <= roi[0] < roi[2] <= full_w and 0 <= roi[1] < roi[3] <= full_h):
            raise ValueError(f"rim.roi {roi} must be within {full_w} x {full_h}")
    return dict(
        strength=round(strength, 4),
        color=_parse_atmo_rgb_color(r["color"], "rim.color"),
        sigma=round(sigma, 2),
        gain=round(gain, 3),
        side=r["side"],
        lineart_protect=round(lp, 4),
        chroma_gate=r["chroma_gate"],
        roi=roi,
        zones=_validate_atmo_zones(r.get("zones"), "rim", full_w, full_h),
    )


def _sample_catmull_rom(points: list[list[float]], step_px: float = 4.0) -> np.ndarray:
    """Sample a smooth Catmull-Rom curve through >=2 control points."""
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) == 2:
        dist = float(np.linalg.norm(pts[1] - pts[0]))
        n = max(4, min(64, int(math.ceil(dist / max(1.5, step_px)))))
        ts = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
        return pts[0] * (1.0 - ts) + pts[1] * ts
    ext = np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])
    out_segs: list[np.ndarray] = []
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        seg_len = float(np.linalg.norm(p2 - p1))
        n = max(3, min(32, int(math.ceil(seg_len / max(1.5, step_px)))))
        t = np.linspace(0.0, 1.0, n, endpoint=(i == len(pts) - 2), dtype=np.float32)[:, None]
        t2, t3 = t * t, t * t * t
        seg = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        out_segs.append(seg)
    return np.vstack(out_segs)


def _render_gloss_stroke(
    gloss: dict[str, Any],
    shape_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int] | None]:
    """Render an asymmetric, organically broken specular highlight ribbon and optional surround contrast collar."""
    full_h, full_w = shape_hw
    curve = _sample_catmull_rom(gloss["points"], step_px=5.0)
    w_peak = float(gloss["width"])
    pad = int(math.ceil(w_peak * 2.8 + 10.0))
    bx0 = max(0, int(math.floor(float(curve[:, 0].min()) - pad)))
    by0 = max(0, int(math.floor(float(curve[:, 1].min()) - pad)))
    bx1 = min(full_w, int(math.ceil(float(curve[:, 0].max()) + pad)))
    by1 = min(full_h, int(math.ceil(float(curve[:, 1].max()) + pad)))
    if bx0 >= bx1 or by0 >= by1:
        z = np.zeros((0, 0), dtype=np.float32)
        return z, z, None

    seg_lens = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)]).astype(np.float32)
    total_len = max(1e-4, float(cum[-1]))
    u_nodes = cum / total_len

    lh, lw = by1 - by0, bx1 - bx0
    yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
    best_d2 = np.full((lh, lw), 1e18, dtype=np.float32)
    best_signed = np.zeros((lh, lw), dtype=np.float32)
    best_u = np.zeros((lh, lw), dtype=np.float32)

    for i in range(len(curve) - 1):
        ax, ay = float(curve[i, 0]), float(curve[i, 1])
        bx, by = float(curve[i + 1, 0]), float(curve[i + 1, 1])
        vx, vy = bx - ax, by - ay
        v2 = vx * vx + vy * vy
        if v2 < 1e-6:
            continue
        inv_v = 1.0 / math.sqrt(v2)
        tx, ty = vx * inv_v, vy * inv_v
        nx, ny = -ty, tx
        dx, dy = xx - ax, yy - ay
        proj = np.clip((dx * vx + dy * vy) / v2, 0.0, 1.0)
        px, py = ax + proj * vx, ay + proj * vy
        rx, ry = xx - px, yy - py
        d2 = rx * rx + ry * ry
        better = d2 < best_d2
        if np.any(better):
            best_d2 = np.where(better, d2, best_d2)
            signed = rx * nx + ry * ny
            best_signed = np.where(better, signed, best_signed)
            u_seg = float(u_nodes[i]) + proj * float(u_nodes[i + 1] - u_nodes[i])
            best_u = np.where(better, u_seg, best_u)

    dist = np.sqrt(np.maximum(0.0, best_d2))
    taper = float(gloss["taper"])
    brk = float(gloss["breakup"])
    asym = float(gloss["asymmetry"])
    sharp = float(gloss["sharpness"])

    t_edge = 0.04 + 0.30 * taper
    env_u = smoothstep(0.0, t_edge, best_u) * (1.0 - smoothstep(1.0 - t_edge, 1.0, best_u))
    rng = np.random.default_rng(int(gloss["seed"]) & 0xFFFFFFFF)
    p1, p2, p3, p4 = [float(rng.uniform(0.0, 2.0 * math.pi)) for _ in range(4)]
    w_mod = np.clip(
        1.0 + brk * (0.34 * np.sin(best_u * math.pi * 3.4 + p1) + 0.22 * np.sin(best_u * math.pi * 6.9 + p2)),
        0.35,
        1.55,
    )
    # Organic gap modulation along the highlight ribbon so it reads as painted liquid gloss, not a plastic strip.
    gap_wave = 0.5 + 0.5 * np.sin(best_u * math.pi * 4.6 + p3) * np.cos(best_u * math.pi * 8.3 + p4)
    brk_w = smoothstep(0.0, 0.42, 1.0 - brk * 0.92 * gap_wave)

    w_pos = np.maximum(1.2, w_peak * w_mod * (1.0 - 0.48 * asym))
    w_neg = np.maximum(1.2, w_peak * w_mod * (1.0 + 0.52 * asym))
    half_w = np.where(best_signed >= 0.0, w_pos, w_neg)
    nd = dist / half_w
    edge_lo = float(np.clip(1.0 - 1.15 / max(0.5, sharp), 0.0, 0.88))
    core = (1.0 - smoothstep(edge_lo, 1.0, nd)) * env_u * brk_w
    # Slight feather (0.9px) for anti-aliased liquid contour while keeping crisp specular feel.
    core = blur_working_pixels(core.astype(np.float32), 0.9)
    core = np.where(core >= (1.0 / 510.0), np.clip(core, 0.0, 1.0), 0.0).astype(np.float32)

    collar = np.zeros_like(core)
    if float(gloss["contrast_dip"]) > 0.0:
        collar = (1.0 - smoothstep(0.65, 2.4, nd)) * (1.0 - np.clip(core * 1.4, 0.0, 1.0)) * env_u
        collar = blur_working_pixels(collar.astype(np.float32), 2.5)
        collar = np.where(collar >= (1.0 / 510.0), np.clip(collar, 0.0, 1.0), 0.0).astype(np.float32)
    return core, collar, (bx0, by0, bx1, by1)


def _render_droplet_patch(
    drop: dict[str, Any],
    shape_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int] | None]:
    """Render optical lens droplet maps: (shadow_w, spec_w, caustic_w, bbox)."""
    full_h, full_w = shape_hw
    cx, cy = float(drop["center"][0]), float(drop["center"][1])
    rx, ry = float(drop["radius"][0]), float(drop["radius"][1])
    tl = float(drop["trail_length"])
    td = float(drop["trail_drift"])
    pad = int(math.ceil(max(rx, ry) * 2.4 + 6.0))
    x_min = min(cx, cx + td) - pad
    x_max = max(cx, cx + td) + pad
    y_min = cy - tl - pad
    y_max = cy + pad
    bx0, by0 = max(0, int(math.floor(x_min))), max(0, int(math.floor(y_min)))
    bx1, by1 = min(full_w, int(math.ceil(x_max))), min(full_h, int(math.ceil(y_max)))
    if bx0 >= bx1 or by0 >= by1:
        z = np.zeros((0, 0), dtype=np.float32)
        return z, z, z, None

    yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
    th = math.radians(float(drop["rotate"]))
    ct, st = math.cos(th), math.sin(th)
    dx, dy = xx - cx, yy - cy
    lx_u = (dx * ct + dy * st) / rx
    ly_u = (-dx * st + dy * ct) / ry

    # Teardrop contour: slightly narrower toward top, rounded fuller base.
    tear_w = np.maximum(0.45, 1.0 - 0.18 * np.clip(-ly_u, 0.0, 1.2))
    r_drop = np.sqrt((lx_u / tear_w) ** 2 + ly_u * ly_u)
    inside = 1.0 - smoothstep(0.84, 1.04, r_drop)

    la = math.radians(float(drop["light_angle"]))
    ldx, ldy = math.cos(la), math.sin(la)
    # 1. Cast drop shadow shifted away from light source + upper-inner lens-inversion dark rim.
    s_dx = lx_u + 0.30 * ldx
    s_dy = ly_u + 0.36 * ldy
    r_sh = np.sqrt((s_dx / np.maximum(0.5, tear_w)) ** 2 + s_dy * s_dy)
    cast_sh = (1.0 - smoothstep(0.60, 1.22, r_sh)) * (1.0 - 0.72 * inside)
    dot_l = (lx_u * ldx + ly_u * ldy) / np.maximum(0.25, r_drop)
    inner_dark = inside * smoothstep(0.15, 0.78, dot_l) * smoothstep(0.45, 0.92, r_drop) * 0.65
    rim_dark = inside * smoothstep(0.74, 0.98, r_drop) * 0.42
    shadow_w = np.clip(cast_sh * 0.90 + inner_dark + rim_dark, 0.0, 1.0) * float(drop["shadow_strength"])

    # 2. Crisp specular pinpoint on light-facing upper dome.
    hx, hy = lx_u - 0.36 * ldx, ly_u - 0.36 * ldy
    r_hi = np.sqrt(hx * hx + hy * hy)
    spec_dot = (1.0 - smoothstep(0.10, 0.36, r_hi)) * inside * float(drop["highlight_strength"])

    # 3. Warm refracted caustic bounce arc inside opposite lower rim.
    caustic = (
        inside
        * smoothstep(0.18, 0.82, -dot_l)
        * smoothstep(0.28, 0.72, r_drop)
        * (1.0 - smoothstep(0.82, 0.98, r_drop))
        * float(drop["highlight_strength"])
        * 0.58
    )

    # 4. Optional gravity trickle trail running upward from droplet crown.
    if tl > 2.0:
        y_top = cy - ry * 0.65
        t_tr = (y_top - yy) / max(1.0, tl)
        in_tr = (t_tr >= 0.0) & (t_tr <= 1.0)
        t_cl = np.clip(t_tr, 0.0, 1.0)
        x_tr = cx + td * np.power(t_cl, 1.15) + math.sin(cx * 0.07) * 2.2 * np.sin(t_cl * math.pi * 2.0)
        w_tr = np.maximum(1.0, rx * 0.44 * (1.0 - 0.58 * t_cl))
        d_tr = np.abs(xx - x_tr) / w_tr
        tr_env = np.where(in_tr, (1.0 - smoothstep(0.65, 1.0, t_cl)) * smoothstep(0.0, 0.08, t_cl), 0.0)
        tr_spec = np.where(in_tr, (1.0 - smoothstep(0.15, 0.85, np.abs(xx - (x_tr + 0.35 * ldx)) / np.maximum(0.8, w_tr * 0.55))) * tr_env, 0.0)
        tr_sh = np.where(in_tr, (1.0 - smoothstep(0.40, 1.25, d_tr)) * (1.0 - 0.6 * tr_spec) * tr_env, 0.0)
        spec_dot = np.maximum(spec_dot, tr_spec * float(drop["highlight_strength"]) * 0.48)
        shadow_w = np.maximum(shadow_w, tr_sh * float(drop["shadow_strength"]) * 0.45)

    op = float(drop["opacity"])
    shadow_w = np.where(shadow_w * op >= (1.0 / 510.0), np.clip(shadow_w * op, 0.0, 1.0), 0.0).astype(np.float32)
    spec_dot = np.where(spec_dot * op >= (1.0 / 510.0), np.clip(spec_dot * op, 0.0, 1.0), 0.0).astype(np.float32)
    caustic = np.where(caustic * op >= (1.0 / 510.0), np.clip(caustic * op, 0.0, 1.0), 0.0).astype(np.float32)
    return shadow_w, spec_dot, caustic, (bx0, by0, bx1, by1)


def apply_atmosphere(
    base_u8: np.ndarray,
    *,
    flushes: list[dict[str, Any]],
    terminator: dict[str, Any],
    wetness: dict[str, Any],
    gloss: list[dict[str, Any]],
    droplets: list[dict[str, Any]],
    rim: dict[str, Any],
    wisps: list[dict[str, Any]],
    ambient_haze: dict[str, Any],
    bloom: dict[str, Any],
    occluders: list[list[list[float]]],
    occluder_feather: float,
    global_mask: np.ndarray | None,
    blend_space: str,
    build_viz: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply deterministic local flushes, SSS terminator warmth, wet-surface optics, specular gloss strokes, lens droplets, rim light, rising vapor wisps, ambient haze, and highlight bloom.

    Returns (out_u8, effective_mask_f32, viz_rgb_f32_or_none) where viz_rgb encodes (Flush+Terminator, Wet+Gloss+Drop+Rim+Bloom, Wisp+Haze) coverage.
    """
    full_h, full_w = base_u8.shape[:2]
    rgb_srgb = base_u8[..., :3].astype(np.float32) / 255.0
    rgb_work = srgb_to_linear(rgb_srgb) if blend_space == "linear" else rgb_srgb.copy()
    luma = (0.299 * rgb_srgb[..., 0] + 0.587 * rgb_srgb[..., 1] + 0.114 * rgb_srgb[..., 2]).astype(np.float32)

    wet_active = (wetness["darken"] > 0.0) or (wetness["sat_boost"] > 0.0) or (wetness["spec_boost"] > 0.0)
    need_skin_gate = (
        any(f["chroma_gate"] == "warm-skin" for f in flushes)
        or (terminator["strength"] > 0.0 and terminator["chroma_gate"] == "warm-skin")
        or (wet_active and wetness["chroma_gate"] == "warm-skin")
        or any(g["chroma_gate"] == "warm-skin" and g["opacity"] > 0.0 for g in gloss)
        or any(d["chroma_gate"] == "warm-skin" and d["opacity"] > 0.0 for d in droplets)
        or (rim["strength"] > 0.0 and rim["chroma_gate"] == "warm-skin")
        or (bloom["strength"] > 0.0 and bloom["chroma_gate"] == "warm-skin")
    )
    skin_gate = _compute_warm_skin_gate(rgb_srgb) if need_skin_gate else None
    del rgb_srgb

    occ_keep = np.ones((full_h, full_w), dtype=np.float32)
    if occluders:
        ss = 2 if full_w * full_h > 4_000_000 else 4
        occ_img = Image.new("L", (full_w * ss, full_h * ss), 0)
        od = ImageDraw.Draw(occ_img)
        bounds = [0, 0, full_w, full_h]
        for poly in occluders:
            pts = [(x * ss, y * ss) for x, y in clip_polygon(poly, bounds, 4)]
            if len(pts) >= 3:
                od.polygon(pts, fill=255)
        occ_f = np.asarray(occ_img.resize((full_w, full_h), Image.Resampling.BOX), dtype=np.float32) / 255.0
        if occluder_feather > 0.0:
            occ_f = blur_working_pixels(occ_f, occluder_feather)
        occ_keep = np.clip(1.0 - occ_f, 0.0, 1.0)
        del occ_f
    if global_mask is not None:
        occ_keep = np.clip(occ_keep * global_mask, 0.0, 1.0)
    if base_u8.shape[2] == 4:
        occ_keep = occ_keep * (base_u8[..., 3].astype(np.float32) / 255.0)

    viz_flush = np.zeros((full_h, full_w), dtype=np.float32) if build_viz else None
    viz_bloom = np.zeros((full_h, full_w), dtype=np.float32) if build_viz else None
    viz_wisp = np.zeros((full_h, full_w), dtype=np.float32) if build_viz else None
    eff_mask = np.zeros((full_h, full_w), dtype=np.float32)

    # 1. Local highlight- & lineart-protected flushes.
    for fl in flushes:
        if fl["strength"] <= 0.0:
            continue
        cx, cy = fl["center"]
        rx, ry = fl["radius"]
        theta = math.radians(fl["rotate"])
        ct, st = math.cos(theta), math.sin(theta)
        extent = max(rx, ry) * 1.15 + 4.0
        bx0 = max(0, int(math.floor(cx - extent)))
        by0 = max(0, int(math.floor(cy - extent)))
        bx1 = min(full_w, int(math.ceil(cx + extent)))
        by1 = min(full_h, int(math.ceil(cy + extent)))
        if bx0 >= bx1 or by0 >= by1:
            continue

        yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
        dx, dy = xx - cx, yy - cy
        ux = (dx * ct + dy * st) / rx
        uy = (-dx * st + dy * ct) / ry
        r2 = ux * ux + uy * uy
        inside = r2 < 1.0
        if not np.any(inside):
            continue

        # Smooth window that hits exact 0 at r == 1.0 for clean finite support.
        r = np.sqrt(np.clip(r2, 0.0, 1.0))
        win = np.where(inside, np.power(1.0 - r * r, 2.0) * np.exp(-fl["falloff"] * 0.45 * r2), 0.0).astype(np.float32)

        l_win = luma[by0:by1, bx0:bx1]
        hp_w = 1.0 - fl["highlight_protect"] * smoothstep(0.76, 0.98, l_win)
        lp_w = 1.0 - fl["lineart_protect"] * (1.0 - smoothstep(0.16, 0.42, l_win))
        w = win * hp_w * lp_w * occ_keep[by0:by1, bx0:bx1] * float(fl["strength"])
        if fl["chroma_gate"] == "warm-skin" and skin_gate is not None:
            w = w * skin_gate[by0:by1, bx0:bx1]
        w = np.where(w >= (1.0 / 510.0), np.clip(w, 0.0, 1.0), 0.0).astype(np.float32)
        if not np.any(w > 0.0):
            continue

        fcol = np.array(fl["color"], dtype=np.float32) / 255.0
        if blend_space == "linear":
            fcol = srgb_to_linear(fcol)
        src = rgb_work[by0:by1, bx0:bx1]
        w3 = w[..., None]
        mode = fl["mode"]
        if mode == "multiply":
            blended = src * (1.0 - w3 * (1.0 - fcol[None, None, :]))
        elif mode == "tint":
            blended = src * (1.0 - w3) + fcol[None, None, :] * w3
        elif mode == "softlight":
            sl = (1.0 - 2.0 * fcol[None, None, :]) * src * src + 2.0 * fcol[None, None, :] * src
            blended = src * (1.0 - w3) + np.clip(sl, 0.0, 1.0) * w3
        else:
            # `subsurface`: translucent warm blood-flush preserving bright sheen and avoiding grey mud.
            mul_part = src * (1.0 - w3 * (1.0 - fcol[None, None, :]))
            lift_part = src + w3 * 0.30 * (fcol[None, None, :] - src) * (1.0 - src * 0.55)
            blended = np.clip(0.72 * mul_part + 0.28 * lift_part, 0.0, 1.0)

        rgb_work[by0:by1, bx0:bx1] = np.where(w3 > 0.0, blended, src)
        if viz_flush is not None:
            viz_flush[by0:by1, bx0:bx1] = np.maximum(viz_flush[by0:by1, bx0:bx1], w)
        eff_mask[by0:by1, bx0:bx1] = np.maximum(eff_mask[by0:by1, bx0:bx1], w)

    # 1b. SSS-style shadow-boundary (terminator) warm glow: follows lighting transitions inside skin.
    if terminator["strength"] > 0.0:
        roi = terminator["roi"] if terminator["roi"] is not None else [0, 0, full_w, full_h]
        rx0, ry0, rx1, ry1 = roi
        z_mask = _build_zones_mask(terminator["zones"], (full_h, full_w))[ry0:ry1, rx0:rx1]
        l_r = luma[ry0:ry1, rx0:rx1]
        m_base = occ_keep[ry0:ry1, rx0:rx1] * z_mask
        if terminator["chroma_gate"] == "warm-skin" and skin_gate is not None:
            m_base = m_base * skin_gate[ry0:ry1, rx0:rx1]
        # Exclude dark lineart from normalized Gaussian so contours/hair never inject false shadow bleed.
        dark_line = 1.0 - smoothstep(0.24, 0.48, l_r)
        m_valid = m_base * (1.0 - dark_line)
        if np.any(m_valid > 0.02):
            sig = float(terminator["sigma"])
            num = blur_working_pixels(l_r * m_valid, sig)
            den = blur_working_pixels(m_valid, sig)
            l_soft = np.divide(num, den, out=l_r.copy(), where=den > 0.08)
            # Medium-scale normalized luma isolates broad form-shadow transitions while rejecting narrow filaments/creases.
            sig_mid = max(2.2, sig * 0.28)
            num_m = blur_working_pixels(l_r * m_valid, sig_mid)
            den_m = blur_working_pixels(m_valid, sig_mid)
            l_mid = np.divide(num_m, den_m, out=l_r.copy(), where=den_m > 0.08)
            raw_edge = np.maximum(0.0, l_soft - l_mid)
            gain = float(terminator["gain"])
            edge_w = smoothstep(0.008, 0.008 + 1.0 / gain, raw_edge)
            # Suppress narrow dark pits (creases/pinholes) and immediate dark-lineart halos (hair strands/contours).
            local_dip = np.maximum(0.0, blur_working_pixels(l_r, 3.5) - l_r)
            pit_keep = 1.0 - smoothstep(0.032, 0.105, local_dip)
            line_halo = blur_working_pixels(dark_line, 2.8)
            halo_keep = 1.0 - float(terminator["lineart_protect"]) * smoothstep(0.06, 0.32, line_halo)
            hp_w = 1.0 - float(terminator["highlight_protect"]) * smoothstep(0.76, 0.96, l_r)
            lp_w = 1.0 - float(terminator["lineart_protect"]) * dark_line
            tw = edge_w * m_valid * pit_keep * halo_keep * hp_w * lp_w * float(terminator["strength"])
            tw = np.where(tw >= (1.0 / 510.0), np.clip(tw, 0.0, 1.0), 0.0).astype(np.float32)
            if np.any(tw > 0.0):
                tcol = np.array(terminator["color"], dtype=np.float32) / 255.0
                if blend_space == "linear":
                    tcol = srgb_to_linear(tcol)
                src_r = rgb_work[ry0:ry1, rx0:rx1]
                tw3 = tw[..., None]
                # Shift hue/chroma toward warm peach-orange while preserving luminance structure.
                mul_t = src_r * (1.0 - tw3 * (1.0 - tcol[None, None, :]))
                lift_t = src_r + tw3 * 0.35 * (tcol[None, None, :] - src_r) * (1.0 - src_r * 0.45)
                tinted = np.clip(0.62 * mul_t + 0.38 * lift_t, 0.0, 1.0)
                l_src = 0.299 * src_r[..., 0] + 0.587 * src_r[..., 1] + 0.114 * src_r[..., 2]
                l_tin = 0.299 * tinted[..., 0] + 0.587 * tinted[..., 1] + 0.114 * tinted[..., 2]
                l_ratio = np.clip(np.divide(l_src, l_tin, out=np.ones_like(l_src), where=l_tin > 1e-4), 0.88, 1.12)
                tinted_lp = np.clip(tinted * l_ratio[..., None], 0.0, 1.0)
                rgb_work[ry0:ry1, rx0:rx1] = np.where(tw3 > 0.0, tinted_lp, src_r)
                if viz_flush is not None:
                    viz_flush[ry0:ry1, rx0:rx1] = np.maximum(viz_flush[ry0:ry1, rx0:rx1], tw)
                eff_mask[ry0:ry1, rx0:rx1] = np.maximum(eff_mask[ry0:ry1, rx0:rx1], tw)

    # 1c. Wet-surface optics: slight diffuse darkening + warm saturation rise + crisp specular glints.
    if wet_active:
        roi = wetness["roi"] if wetness["roi"] is not None else [0, 0, full_w, full_h]
        rx0, ry0, rx1, ry1 = roi
        z_mask = _build_zones_mask(wetness["zones"], (full_h, full_w))[ry0:ry1, rx0:rx1]
        l_r = luma[ry0:ry1, rx0:rx1]
        lp_w = 1.0 - float(wetness["lineart_protect"]) * (1.0 - smoothstep(0.20, 0.44, l_r))
        wm = occ_keep[ry0:ry1, rx0:rx1] * z_mask * lp_w
        if wetness["chroma_gate"] == "warm-skin" and skin_gate is not None:
            wm = wm * skin_gate[ry0:ry1, rx0:rx1]
        wm = np.where(wm >= (1.0 / 510.0), np.clip(wm, 0.0, 1.0), 0.0).astype(np.float32)
        if np.any(wm > 0.0):
            src_r = rgb_work[ry0:ry1, rx0:rx1]
            # Crisp specular peak detector: combines bright lit planes with local positive curvature peaks.
            th = float(wetness["spec_threshold"])
            l_local_fine = blur_working_pixels(l_r, 4.5)
            l_local_med = blur_working_pixels(l_r, 14.0)
            crest = np.maximum(
                smoothstep(0.004, 0.045, np.maximum(0.0, l_r - l_local_fine)),
                smoothstep(0.008, 0.065, np.maximum(0.0, l_r - l_local_med)) * 0.85,
            )
            hi_plane = smoothstep(th, min(0.995, th + 0.16), l_r)
            spec_raw = np.clip(hi_plane * (0.45 + 0.85 * crest), 0.0, 1.0)
            spec_w = np.power(spec_raw, float(wetness["spec_sharpness"]) * 0.40) * wm * float(wetness["spec_boost"])
            spec_w = np.where(spec_w >= (1.0 / 510.0), np.clip(spec_w, 0.0, 1.0), 0.0).astype(np.float32)

            # Non-specular diffuse wetting (subtle darkening + saturation lift), excluded from specular zones.
            diff_w = wm * (1.0 - smoothstep(max(0.0, th - 0.10), min(1.0, th + 0.04), l_r)) * (1.0 - np.clip(spec_raw * 1.25, 0.0, 1.0))
            out_r = src_r.copy()
            if wetness["darken"] > 0.0 or wetness["sat_boost"] > 0.0:
                l_cur = (0.299 * out_r[..., 0] + 0.587 * out_r[..., 1] + 0.114 * out_r[..., 2])[..., None]
                sat_g = 1.0 + float(wetness["sat_boost"]) * diff_w[..., None]
                dark_g = 1.0 - float(wetness["darken"]) * diff_w[..., None]
                out_r = np.clip((l_cur + (out_r - l_cur) * sat_g) * dark_g, 0.0, 1.0)
            if wetness["spec_boost"] > 0.0 and np.any(spec_w > 0.0):
                scol = np.array(wetness["spec_color"], dtype=np.float32) / 255.0
                if blend_space == "linear":
                    scol = srgb_to_linear(scol)
                s3 = spec_w[..., None] * scol[None, None, :]
                out_r = np.clip(1.0 - (1.0 - out_r) * (1.0 - s3), 0.0, 1.0)

            wet_eff = np.maximum(
                diff_w * max(float(wetness["darken"]), float(wetness["sat_boost"])),
                spec_w,
            )
            wet_eff = np.where(wet_eff >= (1.0 / 510.0), np.clip(wet_eff, 0.0, 1.0), 0.0).astype(np.float32)
            rgb_work[ry0:ry1, rx0:rx1] = np.where(wet_eff[..., None] > 0.0, out_r, src_r)
            if viz_bloom is not None:
                viz_bloom[ry0:ry1, rx0:rx1] = np.maximum(viz_bloom[ry0:ry1, rx0:rx1], np.maximum(spec_w, wet_eff))
            eff_mask[ry0:ry1, rx0:rx1] = np.maximum(eff_mask[ry0:ry1, rx0:rx1], wet_eff)

    # 1d. Curved asymmetric specular gloss strokes (liquid surface sheen ribbons/patches).
    for gl in gloss:
        if gl["opacity"] <= 0.0:
            continue
        core, collar, bbox = _render_gloss_stroke(gl, (full_h, full_w))
        if bbox is None or (not np.any(core > 0.0) and not np.any(collar > 0.0)):
            continue
        bx0, by0, bx1, by1 = bbox
        l_sub = luma[by0:by1, bx0:bx1]
        lp_w = 1.0 - float(gl["lineart_protect"]) * (1.0 - smoothstep(0.24, 0.48, l_sub))
        gate = occ_keep[by0:by1, bx0:bx1] * lp_w
        if gl["chroma_gate"] == "warm-skin" and skin_gate is not None:
            gate = gate * skin_gate[by0:by1, bx0:bx1]
        op = float(gl["opacity"])
        sw = np.where(core * gate * op >= (1.0 / 510.0), np.clip(core * gate * op, 0.0, 1.0), 0.0).astype(np.float32)
        if not np.any(sw > 0.0):
            continue
        dip_eff = float(gl["contrast_dip"]) * min(1.0, op / 0.15)
        cw = np.where(collar * gate * dip_eff >= (1.0 / 510.0), collar * gate, 0.0).astype(np.float32)
        src = rgb_work[by0:by1, bx0:bx1]
        out_s = src.copy()
        if np.any(cw > 0.0):
            dip = dip_eff * cw[..., None]
            l_cur = (0.299 * out_s[..., 0] + 0.587 * out_s[..., 1] + 0.114 * out_s[..., 2])[..., None]
            out_s = np.clip((l_cur + (out_s - l_cur) * (1.0 + dip * 2.2)) * (1.0 - dip), 0.0, 1.0)
        gcol = np.array(gl["color"], dtype=np.float32) / 255.0
        if blend_space == "linear":
            gcol = srgb_to_linear(gcol)
        a3 = sw[..., None]
        scr = 1.0 - (1.0 - out_s) * (1.0 - a3 * gcol[None, None, :])
        direct = out_s * (1.0 - a3) + gcol[None, None, :] * a3
        out_s = np.clip(0.42 * scr + 0.58 * direct, 0.0, 1.0)
        g_eff = np.maximum(sw, cw * dip_eff)
        g_eff = np.where(g_eff >= (1.0 / 510.0), np.clip(g_eff, 0.0, 1.0), 0.0).astype(np.float32)
        rgb_work[by0:by1, bx0:bx1] = np.where(g_eff[..., None] > 0.0, out_s, src)
        if viz_bloom is not None:
            viz_bloom[by0:by1, bx0:bx1] = np.maximum(viz_bloom[by0:by1, bx0:bx1], np.maximum(sw, g_eff))
        eff_mask[by0:by1, bx0:bx1] = np.maximum(eff_mask[by0:by1, bx0:bx1], g_eff)

    # 1e. Optical lens water droplets & gravity trickle trails.
    for dr in droplets:
        if dr["opacity"] <= 0.0:
            continue
        sh_w, sp_w, ca_w, bbox = _render_droplet_patch(dr, (full_h, full_w))
        if bbox is None or not (np.any(sh_w > 0.0) or np.any(sp_w > 0.0) or np.any(ca_w > 0.0)):
            continue
        bx0, by0, bx1, by1 = bbox
        l_sub = luma[by0:by1, bx0:bx1]
        lp_w = 1.0 - float(dr["lineart_protect"]) * (1.0 - smoothstep(0.20, 0.44, l_sub))
        gate = occ_keep[by0:by1, bx0:bx1] * lp_w
        if dr["chroma_gate"] == "warm-skin" and skin_gate is not None:
            gate = gate * skin_gate[by0:by1, bx0:bx1]
        sh_w = np.where(sh_w * gate >= (1.0 / 510.0), sh_w * gate, 0.0).astype(np.float32)
        sp_w = np.where(sp_w * gate >= (1.0 / 510.0), sp_w * gate, 0.0).astype(np.float32)
        ca_w = np.where(ca_w * gate >= (1.0 / 510.0), ca_w * gate, 0.0).astype(np.float32)
        d_eff = np.maximum(sh_w, np.maximum(sp_w, ca_w))
        if not np.any(d_eff > 0.0):
            continue
        src = rgb_work[by0:by1, bx0:bx1]
        out_d = src.copy()
        if np.any(sh_w > 0.0):
            # Subtle warm-tinted translucent lens shadow (never muddy grey).
            sh_tint = np.array([0.52, 0.36, 0.34], dtype=np.float32)
            if blend_space == "linear":
                sh_tint = srgb_to_linear(sh_tint)
            out_d = out_d * (1.0 - sh_w[..., None] * (1.0 - sh_tint[None, None, :]))
        if np.any(ca_w > 0.0):
            c_col = np.array([1.0, 0.96, 0.93], dtype=np.float32)
            if blend_space == "linear":
                c_col = srgb_to_linear(c_col)
            out_d = np.clip(out_d + ca_w[..., None] * 0.45 * (c_col[None, None, :] - out_d), 0.0, 1.0)
        if np.any(sp_w > 0.0):
            p_col = np.array([1.0, 0.995, 0.99], dtype=np.float32)
            if blend_space == "linear":
                p_col = srgb_to_linear(p_col)
            out_d = np.clip(out_d * (1.0 - sp_w[..., None]) + p_col[None, None, :] * sp_w[..., None], 0.0, 1.0)
        rgb_work[by0:by1, bx0:bx1] = np.where(d_eff[..., None] > 0.0, out_d, src)
        if viz_bloom is not None:
            viz_bloom[by0:by1, bx0:bx1] = np.maximum(viz_bloom[by0:by1, bx0:bx1], d_eff)
        eff_mask[by0:by1, bx0:bx1] = np.maximum(eff_mask[by0:by1, bx0:bx1], d_eff)

    # 1f. Optional cool/ambient rim-light reflection along outer surface contour.
    if rim["strength"] > 0.0:
        roi = rim["roi"] if rim["roi"] is not None else [0, 0, full_w, full_h]
        rx0, ry0, rx1, ry1 = roi
        z_mask = _build_zones_mask(rim["zones"], (full_h, full_w))[ry0:ry1, rx0:rx1]
        l_r = luma[ry0:ry1, rx0:rx1]
        dark_line = 1.0 - smoothstep(0.22, 0.46, l_r)
        surf = skin_gate[ry0:ry1, rx0:rx1] if (rim["chroma_gate"] == "warm-skin" and skin_gate is not None) else smoothstep(0.35, 0.65, l_r)
        surf_soft = blur_working_pixels(surf, float(rim["sigma"]))
        edge = np.maximum(0.0, surf - surf_soft)
        if rim["side"] != "both":
            gx = np.zeros_like(surf_soft)
            gx[:, 1:-1] = surf_soft[:, 2:] - surf_soft[:, :-2]
            side_w = smoothstep(0.0, 0.12, gx) if rim["side"] == "left" else smoothstep(0.0, 0.12, -gx)
            edge = edge * side_w
        rw = smoothstep(0.02, 0.02 + 1.0 / float(rim["gain"]), edge) * smoothstep(0.35, 0.72, surf)
        rw = rw * z_mask * occ_keep[ry0:ry1, rx0:rx1] * (1.0 - float(rim["lineart_protect"]) * dark_line) * float(rim["strength"])
        rw = np.where(rw >= (1.0 / 510.0), np.clip(rw, 0.0, 1.0), 0.0).astype(np.float32)
        if np.any(rw > 0.0):
            rcol = np.array(rim["color"], dtype=np.float32) / 255.0
            if blend_space == "linear":
                rcol = srgb_to_linear(rcol)
            src_r = rgb_work[ry0:ry1, rx0:rx1]
            r3 = rw[..., None]
            blended_r = np.clip(0.55 * (1.0 - (1.0 - src_r) * (1.0 - r3 * rcol[None, None, :])) + 0.45 * (src_r * (1.0 - r3) + rcol[None, None, :] * r3), 0.0, 1.0)
            rgb_work[ry0:ry1, rx0:rx1] = np.where(r3 > 0.0, blended_r, src_r)
            if viz_bloom is not None:
                viz_bloom[ry0:ry1, rx0:rx1] = np.maximum(viz_bloom[ry0:ry1, rx0:rx1], rw)
            eff_mask[ry0:ry1, rx0:rx1] = np.maximum(eff_mask[ry0:ry1, rx0:rx1], rw)

    # 2. Subtle warm air / highlight bloom.
    if bloom["strength"] > 0.0:
        roi = bloom["roi"] if bloom["roi"] is not None else [0, 0, full_w, full_h]
        rx0, ry0, rx1, ry1 = roi
        src_r = rgb_work[ry0:ry1, rx0:rx1]
        l_r = luma[ry0:ry1, rx0:rx1]
        hi = smoothstep(float(bloom["threshold"]), 1.0, l_r)
        if bloom["chroma_gate"] == "warm-skin" and skin_gate is not None:
            hi = hi * skin_gate[ry0:ry1, rx0:rx1]
        hi = hi * occ_keep[ry0:ry1, rx0:rx1]
        glow = blur_working_pixels(hi, float(bloom["radius"])) * float(bloom["strength"])
        glow = glow * occ_keep[ry0:ry1, rx0:rx1]
        glow = np.where(glow >= (1.0 / 510.0), np.clip(glow, 0.0, 1.0), 0.0).astype(np.float32)
        if np.any(glow > 0.0):
            bcol = np.array(bloom["color"], dtype=np.float32) / 255.0
            if blend_space == "linear":
                bcol = srgb_to_linear(bcol)
            g3 = glow[..., None] * bcol[None, None, :]
            rgb_work[ry0:ry1, rx0:rx1] = np.clip(1.0 - (1.0 - src_r) * (1.0 - g3), 0.0, 1.0)
            if viz_bloom is not None:
                viz_bloom[ry0:ry1, rx0:rx1] = np.maximum(viz_bloom[ry0:ry1, rx0:rx1], glow)
            eff_mask[ry0:ry1, rx0:rx1] = np.maximum(eff_mask[ry0:ry1, rx0:rx1], glow)

    # 2b. Optional background / dark-region ambient humidity haze (preserves bright foreground clarity).
    if ambient_haze["strength"] > 0.0:
        roi = ambient_haze["roi"] if ambient_haze["roi"] is not None else [0, 0, full_w, full_h]
        rx0, ry0, rx1, ry1 = roi
        l_r = luma[ry0:ry1, rx0:rx1]
        ml = float(ambient_haze["max_luma"])
        lf = float(ambient_haze["luma_feather"])
        dark_w = 1.0 - smoothstep(max(0.0, ml - lf), min(1.0, ml + lf), l_r)
        # Softly feather non-canvas-edge ROI borders so ambient haze never forms a hard rectangle seam.
        roi_w = np.ones_like(dark_w, dtype=np.float32)
        if ambient_haze["roi"] is not None:
            rh, rw = dark_w.shape
            f_px = float(min(32, max(8, min(rh, rw) // 8)))
            yy_r, xx_r = np.mgrid[0:rh, 0:rw].astype(np.float32)
            if rx0 > 0:
                roi_w *= smoothstep(0.0, f_px, xx_r)
            if rx1 < full_w:
                roi_w *= smoothstep(0.0, f_px, (rw - 1.0) - xx_r)
            if ry0 > 0:
                roi_w *= smoothstep(0.0, f_px, yy_r)
            if ry1 < full_h:
                roi_w *= smoothstep(0.0, f_px, (rh - 1.0) - yy_r)
        hw = dark_w * roi_w * occ_keep[ry0:ry1, rx0:rx1] * float(ambient_haze["strength"])
        hw = np.where(hw >= (1.0 / 510.0), np.clip(hw, 0.0, 1.0), 0.0).astype(np.float32)
        if np.any(hw > 0.0):
            hcol = np.array(ambient_haze["color"], dtype=np.float32) / 255.0
            if blend_space == "linear":
                hcol = srgb_to_linear(hcol)
            src_r = rgb_work[ry0:ry1, rx0:rx1]
            h3 = hw[..., None]
            rgb_work[ry0:ry1, rx0:rx1] = np.clip(1.0 - (1.0 - src_r) * (1.0 - h3 * hcol[None, None, :]), 0.0, 1.0)
            if viz_wisp is not None:
                viz_wisp[ry0:ry1, rx0:rx1] = np.maximum(viz_wisp[ry0:ry1, rx0:rx1], hw)
            eff_mask[ry0:ry1, rx0:rx1] = np.maximum(eff_mask[ry0:ry1, rx0:rx1], hw)

    # 3. Procedural rising wispy vapor strands.
    for wp in wisps:
        if wp["opacity"] <= 0.0:
            continue
        dens, bbox = _render_wisp_density(wp, (full_h, full_w))
        if bbox is None or not np.any(dens > 0.0):
            continue
        bx0, by0, bx1, by1 = bbox
        a = dens * float(wp["opacity"]) * occ_keep[by0:by1, bx0:bx1]
        a = np.where(a >= (1.0 / 510.0), np.clip(a, 0.0, 1.0), 0.0).astype(np.float32)
        if not np.any(a > 0.0):
            continue
        wcol = np.array(wp["color"], dtype=np.float32) / 255.0
        if blend_space == "linear":
            wcol = srgb_to_linear(wcol)
        src = rgb_work[by0:by1, bx0:bx1]
        a3 = a[..., None]
        if wp["blend_mode"] == "screen":
            blended = 1.0 - (1.0 - src) * (1.0 - a3 * wcol[None, None, :])
        else:
            blended = src * (1.0 - a3) + wcol[None, None, :] * a3
        rgb_work[by0:by1, bx0:bx1] = np.where(a3 > 0.0, np.clip(blended, 0.0, 1.0), src)
        if viz_wisp is not None:
            viz_wisp[by0:by1, bx0:bx1] = np.maximum(viz_wisp[by0:by1, bx0:bx1], a)
        eff_mask[by0:by1, bx0:bx1] = np.maximum(eff_mask[by0:by1, bx0:bx1], a)

    out_srgb = linear_to_srgb(rgb_work) if blend_space == "linear" else np.clip(rgb_work, 0.0, 1.0)
    del rgb_work, luma, occ_keep, skin_gate
    out_u8 = base_u8.copy()
    out_u8[..., :3] = np.rint(out_srgb * 255.0).astype(np.uint8)
    del out_srgb
    out_u8[eff_mask == 0.0] = base_u8[eff_mask == 0.0]
    viz_rgb = np.stack([viz_flush, viz_bloom, viz_wisp], axis=-1) if build_viz else None
    return out_u8, eff_mask, viz_rgb


def build_atmosphere_preview_sheet(
    base_u8: np.ndarray,
    comp_u8: np.ndarray,
    viz_rgb: np.ndarray,
    *,
    flushes: list[dict[str, Any]],
    gloss: list[dict[str, Any]],
    droplets: list[dict[str, Any]],
    wisps: list[dict[str, Any]],
    occluders: list[list[list[float]]],
    preview_max_dim: int = 960,
) -> Image.Image:
    full_h, full_w = base_u8.shape[:2]
    scale = min(1.0, float(preview_max_dim) / float(max(full_w, full_h)))
    pw = max(1, int(round(full_w * scale)))
    ph = max(1, int(round(full_h * scale)))
    resample = Image.Resampling.LANCZOS if scale < 1.0 else Image.Resampling.NEAREST

    base_rgb = _rgba_on_checkerboard(base_u8)
    comp_rgb = _rgba_on_checkerboard(comp_u8)

    # Panel 1: Original + rulers + flush ellipses + wisp arrows + occluders.
    p1 = Image.fromarray(base_rgb).resize((pw, ph), resample)
    d1 = ImageDraw.Draw(p1)
    _draw_canvas_rulers(d1, full_w, full_h, scale)
    for fl in flushes:
        cx, cy = fl["center"]
        rx, ry = fl["radius"]
        th = math.radians(fl["rotate"])
        pts = []
        for deg in range(0, 360, 15):
            a = math.radians(deg)
            ex, ey = rx * math.cos(a), ry * math.sin(a)
            px = (cx + ex * math.cos(th) - ey * math.sin(th)) * scale
            py = (cy + ex * math.sin(th) + ey * math.cos(th)) * scale
            pts.append((px, py))
        d1.polygon(pts, outline=(255, 80, 160))
        d1.ellipse([cx * scale - 3, cy * scale - 3, cx * scale + 3, cy * scale + 3], fill=(255, 80, 160))
    for gl in gloss:
        gpts = [(pt[0] * scale, pt[1] * scale) for pt in gl["points"]]
        if len(gpts) >= 2:
            d1.line(gpts, fill=(100, 255, 140), width=2)
    for dr in droplets:
        cx, cy = dr["center"]
        d1.ellipse([cx * scale - 2, cy * scale - 2, cx * scale + 2, cy * scale + 2], outline=(160, 255, 220))
    for wp in wisps:
        ox, oy = wp["origin"]
        oy_start = oy - float(wp.get("gap", 0.0))
        tx, ty = ox + wp["drift_x"], oy_start - wp["height"]
        if oy_start < oy:
            d1.line([(ox * scale, oy * scale), (ox * scale, oy_start * scale)], fill=(90, 150, 180), width=1)
        d1.line([(ox * scale, oy_start * scale), (tx * scale, ty * scale)], fill=(0, 230, 255), width=2)
        d1.ellipse([ox * scale - 4, oy * scale - 4, ox * scale + 4, oy * scale + 4], fill=(0, 230, 255))
    for poly in occluders:
        pts = [(x * scale, y * scale) for x, y in clip_polygon(poly, [0, 0, full_w, full_h], 4)]
        if len(pts) >= 3:
            d1.polygon(pts, outline=(255, 220, 40))

    # Panel 2: 3-channel effect heatmap (R=Flush, G=Bloom, B=Wisp), boosted for legibility.
    heat = np.clip(viz_rgb * 2.2, 0.0, 1.0)
    p2 = Image.fromarray(np.rint(heat * 255.0).astype(np.uint8)).resize((pw, ph), resample)

    # Panel 3: Full result.
    p3 = Image.fromarray(comp_rgb).resize((pw, ph), resample)

    # Panel 4: Split compare (Orig | Atmo).
    split_p = max(1, min(pw - 1, pw // 2))
    p4_base = Image.fromarray(base_rgb).resize((pw, ph), resample)
    p4 = p3.copy()
    p4.paste(p4_base.crop((0, 0, split_p, ph)), (0, 0))
    d4 = ImageDraw.Draw(p4)
    d4.line([(split_p, 0), (split_p, ph)], fill=(255, 60, 180), width=2)
    d4.text((6, 6), "ORIG", fill=(255, 255, 0))
    d4.text((min(pw - 44, split_p + 6), 6), "ATMO", fill=(0, 255, 200))

    pad, header = 8, 24
    canvas = Image.new("RGB", (pw * 2 + pad * 3, ph * 2 + header * 2 + pad * 3), (24, 24, 28))
    cd = ImageDraw.Draw(canvas)
    panels = [
        ("1. Guides (Flush=Pink, Wisp=Cyan)", p1, pad, pad),
        ("2. Effect Map (R=Flush/SSS G=Wet/Bloom B=Wisp/Haze)", p2, pad * 2 + pw, pad),
        ("3. Atmosphere Result", p3, pad, pad * 2 + header + ph),
        ("4. Split Compare (Orig | Atmo)", p4, pad * 2 + pw, pad * 2 + header + ph),
    ]
    for title, im_p, ox, oy in panels:
        cd.text((ox + 4, oy + 4), title, fill=(235, 235, 240))
        canvas.paste(im_p, (ox, oy + header))
    return canvas


def run_atmosphere(
    params: dict[str, Any],
    mode: str,
    *,
    recipe_path: Path | None = None,
    spec_path: Path | None = None,
) -> dict[str, Any]:
    allowed = ATMO_TOP_DEFAULTS.keys() | {
        "original", "out", "json_out", "mask_out", "mask",
        "flushes", "terminator", "wetness", "gloss", "droplets", "rim", "wisps", "ambient_haze", "bloom", "occluders",
    }
    unknown = params.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown atmosphere option(s): {', '.join(sorted(unknown))}")
    p = ATMO_TOP_DEFAULTS | params
    if p["blend_space"] not in ("srgb", "linear"):
        raise ValueError("blend_space must be 'srgb' or 'linear'")
    if p["base_alpha_mode"] != "preserve":
        raise ValueError("atmosphere only supports base_alpha_mode='preserve'")
    p["occluder_feather"] = finite_number(p["occluder_feather"], "occluder_feather")
    if not 0.0 <= p["occluder_feather"] <= 256.0:
        raise ValueError("occluder_feather must be within [0, 256]")
    p["preview_max_dim"] = finite_number(p["preview_max_dim"], "preview_max_dim", integer=True)
    if not 64 <= p["preview_max_dim"] <= 4096:
        raise ValueError("preview_max_dim must be within [64, 4096]")

    paths = _resolve_module_paths(
        p,
        mode,
        input_keys=("original", "mask"),
        required_inputs=("original",),
        output_keys=("out", "json_out", "mask_out"),
        png_only_outputs=("mask_out",),
        recipe_path=recipe_path or spec_path,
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
    raw_flushes = [] if p.get("flushes") is None else p["flushes"]
    raw_gloss = [] if p.get("gloss") is None else p["gloss"]
    raw_droplets = [] if p.get("droplets") is None else p["droplets"]
    raw_wisps = [] if p.get("wisps") is None else p["wisps"]
    if not isinstance(raw_flushes, list) or not isinstance(raw_wisps, list) or not isinstance(raw_gloss, list) or not isinstance(raw_droplets, list):
        raise ValueError("flushes, gloss, droplets, and wisps must be lists")
    flushes = [_validate_atmo_flush(it, idx, full_w, full_h) for idx, it in enumerate(raw_flushes)]
    terminator = _validate_atmo_terminator(p.get("terminator"), full_w, full_h)
    wetness = _validate_atmo_wetness(p.get("wetness"), full_w, full_h)
    gloss = [_validate_atmo_gloss(it, idx, full_w, full_h) for idx, it in enumerate(raw_gloss)]
    droplets = [_validate_atmo_droplet(it, idx, full_w, full_h) for idx, it in enumerate(raw_droplets)]
    rim = _validate_atmo_rim(p.get("rim"), full_w, full_h)
    wisps = [_validate_atmo_wisp(it, idx, full_w, full_h) for idx, it in enumerate(raw_wisps)]
    ambient_haze = _validate_atmo_haze(p.get("ambient_haze"), full_w, full_h)
    bloom = _validate_atmo_bloom(p.get("bloom"), full_w, full_h)

    raw_occ = [] if p.get("occluders") is None else p["occluders"]
    if not isinstance(raw_occ, (list, tuple)):
        raise ValueError("occluders must be a list of polygons")
    occluders: list[list[list[float]]] = []
    for poly in raw_occ:
        if not isinstance(poly, (list, tuple)) or len(poly) < 3:
            raise ValueError("Each occluder polygon must have at least three points")
        occluders.append([vector(pt, "occluder point", 2) for pt in poly])

    global_mask = _load_single_frame_mask(paths["mask"], (full_w, full_h), role="mask") if "mask" in paths else None

    full_out, eff_mask, viz_rgb = apply_atmosphere(
        base,
        flushes=flushes,
        terminator=terminator,
        wetness=wetness,
        gloss=gloss,
        droplets=droplets,
        rim=rim,
        wisps=wisps,
        ambient_haze=ambient_haze,
        bloom=bloom,
        occluders=occluders,
        occluder_feather=p["occluder_feather"],
        global_mask=global_mask,
        blend_space=p["blend_space"],
        build_viz=(mode == "preview"),
    )
    full_mask = mask_bytes(eff_mask)
    ys, xs = np.where(full_mask != 0)
    affected_bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if xs.size else None

    changed_mem = np.any(full_out != base, axis=-1)
    outside_mem = int(np.count_nonzero(changed_mem & (full_mask == 0)))
    if outside_mem:
        raise ValueError("Lossless invariant violated in atmosphere output")

    resolved_recipe = {k: p[k] for k in ATMO_TOP_DEFAULTS}
    resolved_recipe.update(
        original=str(original_path),
        flushes=flushes,
        terminator=terminator,
        wetness=wetness,
        gloss=gloss,
        droplets=droplets,
        rim=rim,
        wisps=wisps,
        ambient_haze=ambient_haze,
        bloom=bloom,
        occluders=occluders,
        mask=str(paths["mask"]) if "mask" in paths else None,
    )
    report: dict[str, Any] = {
        "status": "ok",
        "command": f"atmosphere {mode}",
        "orig_mode": orig_mode,
        "canvas_size": [full_w, full_h],
        "exif_orientation": orientation,
        "has_icc_profile": bool(metadata.get("icc_profile")),
        "metrics": {
            "flush_count": len(flushes),
            "terminator_active": terminator["strength"] > 0.0,
            "wetness_active": (wetness["darken"] > 0.0) or (wetness["sat_boost"] > 0.0) or (wetness["spec_boost"] > 0.0),
            "gloss_count": len(gloss),
            "droplet_count": len(droplets),
            "rim_active": rim["strength"] > 0.0,
            "wisp_count": len(wisps),
            "ambient_haze_active": ambient_haze["strength"] > 0.0,
            "bloom_active": bloom["strength"] > 0.0,
            "affected_bbox": affected_bbox,
            "affected_coverage": round(float(np.mean(full_mask > 0)), 4),
            "pixels_changed_outside_alpha": outside_mem,
            "total_pixels_modified": int(np.count_nonzero(changed_mem)),
        },
        "recipe": resolved_recipe,
        "json_out": str(paths["json_out"]),
    }

    input_paths = tuple(path for key, path in paths.items() if key not in ("out", "json_out", "mask_out"))
    if spec_path is not None:
        input_paths = input_paths + (spec_path,)
    if recipe_path is not None:
        input_paths = input_paths + (recipe_path,)

    with output_transaction(input_paths) as prepare:
        if mode == "preview":
            sheet = build_atmosphere_preview_sheet(
                base,
                full_out,
                viz_rgb,
                flushes=flushes,
                gloss=gloss,
                droplets=droplets,
                wisps=wisps,
                occluders=occluders,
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


def _add_atmosphere_common_args(parser):
    parser.add_argument("--recipe", type=Path, help="Read raw options or the recipe in a previous JSON report")
    parser.add_argument("--spec", type=Path, help="JSON spec defining flushes, wisps, bloom, and occluders")
    parser.add_argument("--original", help="8-bit RGB/RGBA source image")
    parser.add_argument("--out", help="Output path, required on the CLI or in the recipe/spec (render: PNG)")
    parser.add_argument("--json-out", help="Report path (default: output path with .json suffix)")
    parser.add_argument("--mask", help="Optional full-canvas effect mask limiting all layers")
    parser.add_argument("--occluder", action="append", type=parse_occluder_arg,
                        help="Polygon exclusion zone 'x1,y1;x2,y2;x3,y3;...' protected from effects (repeatable)")
    parser.add_argument("--occluder-feather", type=float, help="Exclusion edge feather blur radius [0,256] (default: 4.0)")
    parser.add_argument("--blend-space", choices=("srgb", "linear"), help="Working color space (default: srgb)")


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

    atmo_p = top.add_parser("atmosphere", help="Deterministic local surface flush, rising vapor wisps, and highlight bloom")
    atmo_actions = atmo_p.add_subparsers(dest="action", required=True)
    atmo_prev = atmo_actions.add_parser("preview", help="2x2 diagnostic sheet (guides, effect map, result, split compare)")
    atmo_rend = atmo_actions.add_parser("render", help="Full-resolution lossless PNG and disk audit")
    _add_atmosphere_common_args(atmo_prev)
    _add_atmosphere_common_args(atmo_rend)
    atmo_prev.add_argument("--preview-max-dim", type=int, help="Max edge length per preview panel [64,4096] (default: 960)")
    atmo_rend.add_argument("--mask-out", help="Optional full-canvas effective atmosphere mask PNG")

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
        elif module == "atmosphere":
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
            occ_cli = args.pop("occluder")
            if occ_cli:
                existing_occ = params.get("occluders")
                if existing_occ is None:
                    existing_occ = []
                elif not isinstance(existing_occ, (list, tuple)):
                    raise ValueError("occluders must be a list of polygons")
                params["occluders"] = list(existing_occ) + list(occ_cli)
            params.update({k: v for k, v in args.items() if v is not None})
            report = run_atmosphere(params, mode, recipe_path=recipe_path, spec_path=spec_path)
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
