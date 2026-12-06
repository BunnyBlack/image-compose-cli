"""Deterministic image-compositing & curved-surface decal CLI for AI Agents.

Shipped as part of the standalone `image-compose-cli` skill.
Current subcommands:
- `decal preview`: 3D elliptical-cylinder perspective warp + 2x2 visual diagnostic + metrics JSON
- `decal render`: full-resolution lossless PNG render + alpha mask + SHA-256 audit JSON

Designed as an extensible subcommand CLI so future deterministic compositing modules
(e.g. translucent fabric scatter, multi-layer blending, Blender 3D decal projection)
can plug in without changing existing command contracts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


MAX_YAW_DEG = 35.0
MAX_PITCH_DEG = 25.0
MAX_ROLL_DEG = 30.0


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


def load_tight_decal(decal_path: Path, alpha_threshold: int = 8) -> tuple[np.ndarray, dict[str, Any]]:
    """Load RGBA decal, trim transparent margins, and return premultiplied float32 array."""
    im = Image.open(decal_path).convert("RGBA")
    arr = np.asarray(im, dtype=np.uint8)
    alpha = arr[..., 3]
    ys, xs = np.where(alpha > alpha_threshold)
    if xs.size == 0 or ys.size == 0:
        raise ValueError(f"Decal image appears completely transparent: {decal_path}")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1

    # Keep 2px transparent pad for clean edge bilinear interpolation
    h, w = arr.shape[:2]
    px0, py0 = max(0, x0 - 2), max(0, y0 - 2)
    px1, py1 = min(w, x1 + 2), min(h, y1 + 2)
    crop = arr[py0:py1, px0:px1].astype(np.float32) / 255.0

    # Measure UV horizontal mirror symmetry error before warping
    a_tight = arr[y0:y1, x0:x1, 3].astype(np.float32) / 255.0
    mirror_err = float(np.mean(np.abs(a_tight - a_tight[:, ::-1])))

    # Convert to premultiplied RGBA float32
    pre = np.empty_like(crop, dtype=np.float32)
    pre[..., 3] = crop[..., 3]
    pre[..., :3] = crop[..., :3] * crop[..., 3:4]

    meta = {
        "source_size": [w, h],
        "ink_bbox": [x0, y0, x1, y1],
        "ink_wh": [x1 - x0, y1 - y0],
        "aspect": round((x1 - x0) / max(1, (y1 - y0)), 4),
        "uv_mirror_error": round(mirror_err, 5),
    }
    return pre, meta


def forward_project(
    u: np.ndarray,
    v: np.ndarray,
    *,
    w_half: float,
    h_half: float,
    bulge: float,
    v_bulge: float,
    yaw_rad: float,
    pitch_rad: float,
    roll_rad: float,
    focal_mult: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map normalized decal UV (u, v) in [-1, 1]^2 to image coords (x, y) and front-facing cos."""
    if bulge > 1e-4:
        theta_max = bulge * (math.pi * 0.5)
        r = w_half / theta_max
        theta = u * theta_max
        x0 = r * np.sin(theta)
        z0 = r * (np.cos(theta) - 1.0)
        front_cos = np.cos(theta + yaw_rad)
    else:
        x0 = u * w_half
        z0 = np.zeros_like(u, dtype=np.float32)
        front_cos = np.full_like(u, math.cos(yaw_rad), dtype=np.float32)

    y0 = v * h_half
    if abs(v_bulge) > 1e-4:
        z0 = z0 + (v_bulge * h_half) * (1.0 - v * v)

    cyaw, syaw = math.cos(yaw_rad), math.sin(yaw_rad)
    x1 = x0 * cyaw + z0 * syaw
    z1 = z0 * cyaw - x0 * syaw
    y1 = y0

    cpitch, spitch = math.cos(pitch_rad), math.sin(pitch_rad)
    y2 = y1 * cpitch + z1 * spitch
    z2 = -y1 * spitch + z1 * cpitch

    f = max(1e-3, focal_mult * w_half)
    denom = np.maximum(f - z2, 0.25 * f)
    persp = f / denom
    xp = x1 * persp
    yp = y2 * persp

    croll, sroll = math.cos(roll_rad), math.sin(roll_rad)
    xr = xp * croll - yp * sroll + cx
    yr = xp * sroll + yp * croll + cy
    return xr, yr, front_cos


def invert_project(
    x_target: np.ndarray,
    y_target: np.ndarray,
    *,
    w_half: float,
    h_half: float,
    bulge: float,
    v_bulge: float,
    yaw_rad: float,
    pitch_rad: float,
    roll_rad: float,
    focal_mult: float,
    cx: float,
    cy: float,
    iters: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert forward_project via damped vectorized 2D Newton-Raphson."""
    croll, sroll = math.cos(roll_rad), math.sin(roll_rad)
    dx = x_target - cx
    dy = y_target - cy
    xp0 = dx * croll + dy * sroll
    yp0 = -dx * sroll + dy * croll

    u = np.clip(xp0 / max(1e-3, w_half * max(0.35, math.cos(yaw_rad))), -1.35, 1.35).astype(np.float32)
    v = np.clip(yp0 / max(1e-3, h_half * max(0.35, math.cos(pitch_rad))), -1.35, 1.35).astype(np.float32)

    eps = np.float32(1e-3)
    kw = dict(
        w_half=w_half,
        h_half=h_half,
        bulge=bulge,
        v_bulge=v_bulge,
        yaw_rad=yaw_rad,
        pitch_rad=pitch_rad,
        roll_rad=roll_rad,
        focal_mult=focal_mult,
        cx=cx,
        cy=cy,
    )

    for _ in range(iters):
        fx, fy, _ = forward_project(u, v, **kw)
        ex = fx - x_target
        ey = fy - y_target

        fx_u, fy_u, _ = forward_project(u + eps, v, **kw)
        fx_v, fy_v, _ = forward_project(u, v + eps, **kw)

        j00 = (fx_u - fx) / eps
        j10 = (fy_u - fy) / eps
        j01 = (fx_v - fx) / eps
        j11 = (fy_v - fy) / eps

        det = j00 * j11 - j01 * j10
        safe = np.abs(det) > 1e-6
        inv_det = np.where(safe, 1.0 / np.where(safe, det, 1.0), 0.0)

        du = (j11 * ex - j01 * ey) * inv_det
        dv = (-j10 * ex + j00 * ey) * inv_det

        u = np.clip(u - np.clip(du, -0.5, 0.5), -1.5, 1.5)
        v = np.clip(v - np.clip(dv, -0.5, 0.5), -1.5, 1.5)

    fx, fy, front_cos = forward_project(u, v, **kw)
    resid = np.hypot(fx - x_target, fy - y_target)
    valid = (
        (u >= -1.0)
        & (u <= 1.0)
        & (v >= -1.0)
        & (v <= 1.0)
        & (front_cos > 0.08)
        & (resid < 0.75)
    )
    return u, v, valid


def sample_premul_bilinear(pre: np.ndarray, u: np.ndarray, v: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Bilinearly sample premultiplied RGBA float32 texture at (u, v) in [-1, 1]^2."""
    h, w = pre.shape[:2]
    sx = (u + 1.0) * 0.5 * (w - 1)
    sy = (v + 1.0) * 0.5 * (h - 1)

    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(x0, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)

    wx = (sx - x0)[..., None]
    wy = (sy - y0)[..., None]

    c00 = pre[y0, x0]
    c10 = pre[y0, x1]
    c01 = pre[y1, x0]
    c11 = pre[y1, x1]

    out = (
        c00 * (1.0 - wx) * (1.0 - wy)
        + c10 * wx * (1.0 - wy)
        + c01 * (1.0 - wx) * wy
        + c11 * wx * wy
    )
    return np.where(valid[..., None], out, 0.0)


def analyze_surface(base_rgb: np.ndarray, roi: list[int], surface_mode: str) -> dict[str, Any]:
    """Estimate target surface mask, luminance stats, and optional skin-surface landmarks inside ROI."""
    x0, y0, x1, y1 = roi
    crop = base_rgb[y0:y1, x0:x1].astype(np.float32)
    ch, cw = crop.shape[:2]
    r, g, b = crop[..., 0], crop[..., 1], crop[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    if surface_mode == "generic":
        surf_mask = np.ones((ch, cw), dtype=bool)
        l_norm = luma / 255.0
        return {
            "surface_mode": "generic",
            "surface_mask": surf_mask,
            "surface_luma_median": round(float(np.median(l_norm)), 4),
            "surface_luma_p85": round(float(np.percentile(l_norm, 85)), 4),
            "surface_luma_p95": round(float(np.percentile(l_norm, 95)), 4),
            "span_width_px": round(float(cw * 0.7), 1),
            "anchor_candidates": [],
            "lower_edge_y": None,
        }

    # `skin` mode: contiguous warm-skin region + upper dip anchor candidates & lower boundary hint
    warm_skin = (luma > 120.0) & (r >= g - 4.0) & (r >= b + 4.0) & ((r - b) < 95.0)
    sy0, sy1 = int(ch * 0.22), int(ch * 0.72)
    sx0, sx1 = int(cw * 0.28), int(cw * 0.72)
    seed_mask = warm_skin[sy0:sy1, sx0:sx1]
    if np.count_nonzero(seed_mask) >= 30:
        skin_med_rgb = np.median(crop[sy0:sy1, sx0:sx1][seed_mask], axis=0)
    else:
        skin_med_rgb = np.median(crop[sy0:sy1, sx0:sx1].reshape(-1, 3), axis=0)

    dr = crop[..., 0] - skin_med_rgb[0]
    dg = crop[..., 1] - skin_med_rgb[1]
    db = crop[..., 2] - skin_med_rgb[2]
    d_luma = 0.299 * dr + 0.587 * dg + 0.114 * db
    c_r = dr - d_luma
    c_g = dg - d_luma
    c_b = db - d_luma
    chroma_dist = np.sqrt(c_r * c_r + c_g * c_g + c_b * c_b)

    skin_mask = (chroma_dist < 28.0) & (d_luma > -85.0) & (d_luma < 45.0) & (luma > 110.0)

    cy_c, cx_c = ch // 2, cw // 2
    if not skin_mask[cy_c, cx_c]:
        ys_s, xs_s = np.where(skin_mask)
        if ys_s.size > 0:
            idx = int(np.argmin((ys_s - cy_c) ** 2 + (xs_s - cx_c) ** 2))
            cy_c, cx_c = int(ys_s[idx]), int(xs_s[idx])

    visited = np.zeros((ch, cw), dtype=bool)
    if skin_mask[cy_c, cx_c]:
        stack = [(cy_c, cx_c)]
        visited[cy_c, cx_c] = True
        while stack:
            py, px = stack.pop()
            for ny, nx in ((py - 1, px), (py + 1, px), (py, px - 1), (py, px + 1)):
                if 0 <= ny < ch and 0 <= nx < cw and not visited[ny, nx] and skin_mask[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        skin_mask = visited

    if np.count_nonzero(skin_mask) > 50:
        skin_luma = luma[skin_mask] / 255.0
        l_med = float(np.median(skin_luma))
        l_p85 = float(np.percentile(skin_luma, 85))
        l_p95 = float(np.percentile(skin_luma, 95))
    else:
        l_med, l_p85, l_p95 = 0.85, 0.92, 0.96

    row_widths = skin_mask.sum(axis=1)
    valid_rows = np.where(row_widths > cw * 0.2)[0]
    span_width_px = float(np.median(row_widths[valid_rows])) if valid_rows.size > 0 else float(cw * 0.65)

    eroded = Image.fromarray((skin_mask * 255).astype(np.uint8), mode="L").filter(ImageFilter.MinFilter(15))
    interior = np.asarray(eroded) > 127
    blur_luma = np.asarray(
        Image.fromarray(np.clip(luma, 0, 255).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(10)),
        dtype=np.float32,
    )
    dip = np.maximum(0.0, blur_luma - luma)
    band = np.zeros_like(interior)
    band[int(ch * 0.08) : int(ch * 0.55), int(cw * 0.25) : int(cw * 0.75)] = True
    score = np.where(interior & band, dip, 0.0)
    anchor_candidates = []
    max_dip = float(score.max()) if score.size > 0 else 0.0
    if max_dip > 10.0:
        work = score.copy()
        for _ in range(2):
            idx = int(np.argmax(work))
            val = float(work.flat[idx])
            if val < max(10.0, max_dip * 0.55):
                break
            py, px = divmod(idx, cw)
            anchor_candidates.append({"x": int(x0 + px), "y": int(y0 + py), "score": round(val, 2)})
            work[max(0, py - 18) : min(ch, py + 19), max(0, px - 18) : min(cw, px + 19)] = 0.0

    center_x = (anchor_candidates[0]["x"] - x0) if anchor_candidates else (cw // 2)
    cx_lo, cx_hi = max(0, center_x - 8), min(cw, center_x + 9)
    col_skin = skin_mask[:, cx_lo:cx_hi].mean(axis=1) > 0.5
    start_y = (anchor_candidates[0]["y"] - y0 + 10) if anchor_candidates else int(ch * 0.35)
    lower_edge_y = y1
    for yy in range(max(0, start_y), ch):
        if not col_skin[yy]:
            lower_edge_y = y0 + yy
            break

    return {
        "surface_mode": "skin",
        "surface_mask": skin_mask,
        "surface_luma_median": round(l_med, 4),
        "surface_luma_p85": round(l_p85, 4),
        "surface_luma_p95": round(l_p95, 4),
        "span_width_px": round(span_width_px, 1),
        "anchor_candidates": anchor_candidates,
        "lower_edge_y": int(lower_edge_y),
    }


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
        m = Image.open(visible_mask_path).convert("L")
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
            pts = [((pt[0] - x0) * ss, (pt[1] - y0) * ss) for pt in poly]
            if len(pts) >= 3:
                draw.polygon(pts, fill=0)
        occ_img = occ_img.resize((cw, ch), Image.Resampling.BOX)
        if feather_px > 0:
            occ_img = occ_img.filter(ImageFilter.GaussianBlur(radius=feather_px))
        vis *= np.asarray(occ_img, dtype=np.float32) / 255.0

    return np.clip(vis, 0.0, 1.0)


def blend_decal_onto_roi(
    base_roi_u8: np.ndarray,
    premul_rgba: np.ndarray,
    vis_mask: np.ndarray,
    *,
    surface_luma_median: float,
    ink_mode: str,
    blend_space: str,
    opacity: float,
    highlight_knockout: float,
    highlight_offset: float,
    highlight_span: float,
    halo_strength: float,
    halo_radius: float,
    emissive_glow: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Composite premultiplied decal onto base ROI with adaptive highlight knockout."""
    base_f = base_roi_u8.astype(np.float32) / 255.0
    alpha = np.clip(premul_rgba[..., 3], 0.0, 1.0)
    safe_a = np.maximum(alpha, 1e-6)
    ink_rgb = np.clip(premul_rgba[..., :3] / safe_a[..., None], 0.0, 1.0)

    base_luma = 0.299 * base_f[..., 0] + 0.587 * base_f[..., 1] + 0.114 * base_f[..., 2]
    h_start = min(0.96, max(0.72, surface_luma_median + highlight_offset))
    h_end = min(0.998, h_start + max(0.02, highlight_span))
    spec = smoothstep(h_start, h_end, base_luma)

    eff_alpha = alpha * opacity * (1.0 - highlight_knockout * spec) * vis_mask
    eff_alpha = np.where(eff_alpha < 1.5e-3, 0.0, eff_alpha)

    if blend_space == "linear":
        b_work = srgb_to_linear(base_f)
        i_work = srgb_to_linear(ink_rgb)
    else:
        b_work = base_f
        i_work = ink_rgb

    if ink_mode == "normal":
        blended = i_work
    elif ink_mode == "multiply":
        blended = b_work * i_work
    elif ink_mode == "softlight":
        d = np.where(
            b_work <= 0.25,
            ((16.0 * b_work - 12.0) * b_work + 4.0) * b_work,
            np.sqrt(np.clip(b_work, 0.0, 1.0)),
        )
        blended = np.where(
            i_work <= 0.5,
            b_work - (1.0 - 2.0 * i_work) * b_work * (1.0 - b_work),
            b_work + (2.0 * i_work - 1.0) * (d - b_work),
        )
    elif ink_mode == "emissive":
        blended = b_work * i_work
    else:
        raise ValueError(f"Unsupported ink mode: {ink_mode}")

    a3 = eff_alpha[..., None]
    out_work = b_work * (1.0 - a3) + blended * a3

    final_mask = eff_alpha.copy()
    if halo_strength > 0.0 and halo_radius > 0.0:
        a_img = Image.fromarray(np.clip(alpha * 255.0, 0, 255).astype(np.uint8), mode="L")
        halo_a = np.asarray(a_img.filter(ImageFilter.GaussianBlur(radius=halo_radius)), dtype=np.float32) / 255.0
        halo_a = np.clip(halo_a - alpha, 0.0, 1.0) * halo_strength * vis_mask * (1.0 - 0.5 * spec)
        halo_a = np.where(halo_a < 2e-3, 0.0, halo_a)
        warm_tint = np.array([1.0, 0.72, 0.80], dtype=np.float32)
        if blend_space == "linear":
            warm_tint = srgb_to_linear(warm_tint)
        out_work = out_work * (1.0 - halo_a[..., None]) + (out_work * warm_tint) * halo_a[..., None]
        final_mask = np.maximum(final_mask, halo_a)

    if ink_mode == "emissive" and emissive_glow > 0.0:
        glow_src = Image.fromarray(np.clip(premul_rgba[..., :3] * 255.0, 0, 255).astype(np.uint8), mode="RGB")
        glow_blur = np.asarray(glow_src.filter(ImageFilter.GaussianBlur(radius=3.5)), dtype=np.float32) / 255.0
        if blend_space == "linear":
            glow_blur = srgb_to_linear(glow_blur)
        glow_att = emissive_glow * vis_mask[..., None] * (1.0 - 0.7 * spec[..., None])
        glow_term = glow_blur * glow_att
        glow_active = np.max(glow_term, axis=-1) > 2e-3
        out_work = np.where(
            glow_active[..., None],
            1.0 - (1.0 - out_work) * (1.0 - np.clip(glow_term, 0.0, 1.0)),
            out_work,
        )
        final_mask = np.maximum(final_mask, np.where(glow_active, np.max(glow_term, axis=-1), 0.0))

    out_srgb = linear_to_srgb(out_work) if blend_space == "linear" else np.clip(out_work, 0.0, 1.0)
    out_u8 = np.rint(out_srgb * 255.0).astype(np.uint8)

    untouched = final_mask <= 0.0
    out_u8 = np.where(untouched[..., None], base_roi_u8, out_u8)

    spec_ink = (alpha > 0.25) & (spec > 0.3)
    highlight_residual = float(np.mean(eff_alpha[spec_ink])) if np.any(spec_ink) else 0.0

    return out_u8, final_mask, {
        "highlight_luma_range": [round(h_start, 4), round(h_end, 4)],
        "highlight_residual": round(highlight_residual, 4),
    }


def render_grid_overlay(
    base_roi_u8: np.ndarray,
    roi: list[int],
    proj_kw: dict[str, Any],
    scale: int = 3,
) -> Image.Image:
    x0, y0, x1, y1 = roi
    ch, cw = y1 - y0, x1 - x0
    img = Image.fromarray(base_roi_u8, mode="RGB").resize((cw * scale, ch * scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(img)

    def to_px(ux: np.ndarray, vy: np.ndarray) -> list[tuple[float, float]]:
        xr, yr, fc = forward_project(ux, vy, **proj_kw)
        return [((float(x) - x0) * scale, (float(y) - y0) * scale) for x, y, c in zip(xr, yr, fc) if c > 0.05]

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

    p1_arr = base_roi_u8.copy().astype(np.float32)
    surf_mask = surface_info["surface_mask"]
    if surface_info["surface_mode"] == "skin":
        p1_arr[~surf_mask] = p1_arr[~surf_mask] * 0.55 + np.array([20.0, 40.0, 90.0]) * 0.45
    p1 = Image.fromarray(np.clip(p1_arr, 0, 255).astype(np.uint8), mode="RGB").resize((pw, ph), Image.Resampling.NEAREST)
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
        pts = [((pt[0] - x0) * scale, (pt[1] - y0) * scale) for pt in poly]
        if len(pts) >= 3:
            d1.polygon(pts, outline=(255, 60, 60))

    p2 = render_grid_overlay(comp_roi_u8, roi, proj_kw, scale=scale)
    alpha_u8 = np.clip(final_mask * 255.0, 0, 255).astype(np.uint8)
    p3 = Image.fromarray(np.stack([alpha_u8, alpha_u8, alpha_u8], axis=-1), mode="RGB").resize(
        (pw, ph), Image.Resampling.NEAREST
    )
    p4 = Image.fromarray(comp_roi_u8, mode="RGB").resize((pw, ph), Image.Resampling.NEAREST)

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


def run_decal(params: dict[str, Any], mode: str) -> dict[str, Any]:
    original_path = Path(params["original"])
    decal_raw = params.get("decal")
    if not decal_raw:
        raise ValueError("Missing required parameter: decal")
    decal_path = Path(decal_raw)
    out_path = Path(params["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    surface_raw = str(params.get("surface", "generic"))
    surface_mode = "skin" if surface_raw in ("skin", "abdomen") else "generic"
    yaw_deg = float(params.get("yaw", 0.0))
    pitch_deg = float(params.get("pitch", 0.0))
    roll_deg = float(params.get("roll", 0.0))
    bulge = float(params.get("bulge", 0.30))
    v_bulge = float(params.get("v_bulge", 0.04))
    focal_mult = float(params.get("focal_mult", 8.0))
    supersample = int(params.get("supersample", 4))
    opacity = float(params.get("opacity", 0.88))
    ink_mode = str(params.get("ink", "multiply"))
    blend_space = str(params.get("blend_space", "srgb"))
    highlight_knockout = float(params.get("highlight_knockout", 0.40))
    highlight_offset = float(params.get("highlight_offset", 0.04))
    highlight_span = float(params.get("highlight_span", 0.08))
    halo_strength = float(params.get("halo_strength", 0.0))
    halo_radius = float(params.get("halo_radius", 2.5))
    emissive_glow = float(params.get("emissive_glow", 0.55))
    occluder_feather = float(params.get("occluder_feather", 1.5))
    occluders = params.get("occluders", []) or []
    visible_mask_path = params.get("visible_mask")
    clip_to_surface = bool(params.get("clip_to_surface", False))
    allow_out_of_range = bool(params.get("allow_out_of_range", False))

    pose_violations = []
    if abs(yaw_deg) > MAX_YAW_DEG:
        pose_violations.append(f"|yaw|={abs(yaw_deg):.1f} > {MAX_YAW_DEG}")
    if abs(pitch_deg) > MAX_PITCH_DEG:
        pose_violations.append(f"|pitch|={abs(pitch_deg):.1f} > {MAX_PITCH_DEG}")
    if abs(roll_deg) > MAX_ROLL_DEG:
        pose_violations.append(f"|roll|={abs(roll_deg):.1f} > {MAX_ROLL_DEG}")
    if pose_violations and not allow_out_of_range:
        return {
            "status": "pose_out_of_range",
            "violations": pose_violations,
            "suggest": ["Pose exceeds 2D parametric cylinder gate; escalate to a 3D mesh decal backend."],
        }

    base_im = Image.open(original_path)
    orig_mode = base_im.mode
    if orig_mode not in ("RGB", "RGBA"):
        raise ValueError(f"Original image must be RGB or RGBA, got {orig_mode}")
    base_rgb = np.asarray(base_im.convert("RGB"), dtype=np.uint8)
    full_h, full_w = base_rgb.shape[:2]

    roi_raw = params.get("roi")
    if roi_raw is None:
        roi = [0, 0, full_w, full_h]
    else:
        if len(roi_raw) != 4:
            raise ValueError("roi must be [x0, y0, x1, y1]")
        x0 = max(0, min(full_w - 1, int(roi_raw[0])))
        y0 = max(0, min(full_h - 1, int(roi_raw[1])))
        x1 = max(x0 + 1, min(full_w, int(roi_raw[2])))
        y1 = max(y0 + 1, min(full_h, int(roi_raw[3])))
        roi = [x0, y0, x1, y1]
    x0, y0, x1, y1 = roi
    ch, cw = y1 - y0, x1 - x0

    pre_decal, decal_meta = load_tight_decal(decal_path)
    surface_info = analyze_surface(base_rgb, roi, surface_mode)

    if params.get("width_px") is not None:
        width_px = float(params["width_px"])
    else:
        width_frac = float(params.get("width_frac", 0.55))
        width_px = max(24.0, surface_info["span_width_px"] * width_frac)

    w_half = width_px * 0.5
    h_half = w_half / float(decal_meta["aspect"])

    anchor_idx = int(params.get("anchor_index", 0))
    if params.get("center") is not None:
        cx, cy = float(params["center"][0]), float(params["center"][1])
        center_source = "explicit_center"
    elif surface_mode == "skin" and surface_info["anchor_candidates"]:
        cand = surface_info["anchor_candidates"][min(anchor_idx, len(surface_info["anchor_candidates"]) - 1)]
        cx = float(cand["x"])
        lower_y = surface_info["lower_edge_y"] if surface_info["lower_edge_y"] is not None else y1
        cy = float((cand["y"] + lower_y) * 0.52)
        center_source = f"auto_anchor_{anchor_idx}"
    else:
        cx = (x0 + x1) * 0.5
        cy = (y0 + y1) * 0.5
        center_source = "roi_center"

    cx += float(params.get("dx_frac", 0.0)) * width_px
    cy += float(params.get("dy_frac", 0.0)) * width_px

    proj_kw = dict(
        w_half=w_half,
        h_half=h_half,
        bulge=bulge,
        v_bulge=v_bulge,
        yaw_rad=math.radians(yaw_deg),
        pitch_rad=math.radians(pitch_deg),
        roll_rad=math.radians(roll_deg),
        focal_mult=focal_mult,
        cx=cx,
        cy=cy,
    )

    grid_u = np.linspace(-1.0, 1.0, 21, dtype=np.float32)
    grid_v = np.linspace(-1.0, 1.0, 21, dtype=np.float32)
    uu, vv = np.meshgrid(grid_u, grid_v)
    px_g, py_g, fc_g = forward_project(uu, vv, **proj_kw)
    valid_g = fc_g > 0.05
    bx0 = max(x0, int(math.floor(float(px_g[valid_g].min()))) - 4)
    by0 = max(y0, int(math.floor(float(py_g[valid_g].min()))) - 4)
    bx1 = min(x1, int(math.ceil(float(px_g[valid_g].max()))) + 5)
    by1 = min(y1, int(math.ceil(float(py_g[valid_g].max()))) + 5)

    premul_roi = np.zeros((ch, cw, 4), dtype=np.float32)
    if bx1 > bx0 and by1 > by0:
        bw, bh = bx1 - bx0, by1 - by0
        ss = max(1, supersample)
        sub = (np.arange(ss, dtype=np.float32) + 0.5) / ss
        xs = (np.arange(bx0, bx1, dtype=np.float32)[:, None] + sub[None, :]).reshape(-1)
        ys = (np.arange(by0, by1, dtype=np.float32)[:, None] + sub[None, :]).reshape(-1)
        xx, yy = np.meshgrid(xs, ys)
        u_s, v_s, ok_s = invert_project(xx, yy, **proj_kw)
        samp = sample_premul_bilinear(pre_decal, u_s, v_s, ok_s)
        samp = samp.reshape(bh, ss, bw, ss, 4).mean(axis=(1, 3))
        premul_roi[by0 - y0 : by1 - y0, bx0 - x0 : bx1 - x0] = samp

    vis_mask = rasterize_occluders((full_h, full_w), roi, occluders, visible_mask_path, occluder_feather)
    if clip_to_surface and surface_mode == "skin":
        surf_img = Image.fromarray((surface_info["surface_mask"].astype(np.float32) * 255).astype(np.uint8), mode="L")
        if occluder_feather > 0:
            surf_img = surf_img.filter(ImageFilter.GaussianBlur(radius=occluder_feather))
        vis_mask = vis_mask * (np.asarray(surf_img, dtype=np.float32) / 255.0)

    base_roi_u8 = base_rgb[y0:y1, x0:x1]
    comp_roi_u8, final_mask, blend_diag = blend_decal_onto_roi(
        base_roi_u8,
        premul_roi,
        vis_mask,
        surface_luma_median=surface_info["surface_luma_median"],
        ink_mode=ink_mode,
        blend_space=blend_space,
        opacity=opacity,
        highlight_knockout=highlight_knockout,
        highlight_offset=highlight_offset,
        highlight_span=highlight_span,
        halo_strength=halo_strength,
        halo_radius=halo_radius,
        emissive_glow=emissive_glow,
    )

    ink_present = premul_roi[..., 3] > 0.10
    final_present = final_mask > 0.10
    surf_mask = surface_info["surface_mask"]
    surface_coverage = float(np.mean(surf_mask[final_present])) if np.any(final_present) else 0.0
    occluded_pixels = int(np.count_nonzero(ink_present & (vis_mask < 0.95)))
    occluded_ratio = float(occluded_pixels) / max(1, int(np.count_nonzero(ink_present)))

    ys_f, xs_f = np.where(final_present)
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
    if surface_mode == "skin":
        if surface_info["anchor_candidates"]:
            anchor_y = surface_info["anchor_candidates"][min(anchor_idx, len(surface_info["anchor_candidates"]) - 1)]["y"]
            anchor_gap_px = ink_top_y - anchor_y
        if surface_info["lower_edge_y"] is not None:
            lower_clearance_px = surface_info["lower_edge_y"] - ink_bot_y

    changed = np.any(comp_roi_u8 != base_roi_u8, axis=-1)
    pixels_changed_outside_alpha = int(np.count_nonzero(changed & (final_mask <= 0.0)))

    suggest = []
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
    if rendered_w < 110:
        suggest.append(f"rendered_width_px={rendered_w} is narrow; ultra-fine lines may look thin.")

    resolved_recipe = {
        "original": str(original_path),
        "decal": str(decal_path),
        "surface": surface_mode,
        "roi": roi,
        "center": [round(cx, 2), round(cy, 2)],
        "width_px": round(width_px, 2),
        "yaw": yaw_deg,
        "pitch": pitch_deg,
        "roll": roll_deg,
        "bulge": bulge,
        "v_bulge": v_bulge,
        "focal_mult": focal_mult,
        "supersample": supersample,
        "ink": ink_mode,
        "blend_space": blend_space,
        "opacity": opacity,
        "highlight_knockout": highlight_knockout,
        "highlight_offset": highlight_offset,
        "highlight_span": highlight_span,
        "halo_strength": halo_strength,
        "halo_radius": halo_radius,
        "emissive_glow": emissive_glow,
        "occluder_feather": occluder_feather,
        "occluders": occluders,
        "visible_mask": visible_mask_path,
        "clip_to_surface": clip_to_surface,
    }

    report: dict[str, Any] = {
        "status": "ok",
        "command": f"decal {mode}",
        "center_source": center_source,
        "decal_meta": decal_meta,
        "surface_info": {k: v for k, v in surface_info.items() if k != "surface_mask"},
        "metrics": {
            "rendered_bbox": [ink_left_x, ink_top_y, ink_right_x + 1, ink_bot_y + 1],
            "rendered_wh": [rendered_w, rendered_h],
            "anchor_gap_px": anchor_gap_px,
            "lower_clearance_px": lower_clearance_px,
            "surface_coverage": round(surface_coverage, 4),
            "occluded_ratio": round(occluded_ratio, 4),
            "pixels_changed_outside_alpha": pixels_changed_outside_alpha,
            **blend_diag,
        },
        "suggest": suggest,
        "recipe": resolved_recipe,
    }

    if mode == "preview":
        panel = build_four_panel_preview(
            base_roi_u8,
            comp_roi_u8,
            final_mask,
            surface_info,
            roi,
            proj_kw,
            occluders,
            scale=int(params.get("preview_scale", 3)),
        )
        panel.save(out_path)
        report["preview_path"] = str(out_path)
    elif mode == "render":
        full_out = base_rgb.copy()
        full_out[y0:y1, x0:x1] = comp_roi_u8

        full_mask = np.zeros((full_h, full_w), dtype=np.float32)
        full_mask[y0:y1, x0:x1] = final_mask
        full_changed = np.any(full_out != base_rgb, axis=-1)
        full_outside = int(np.count_nonzero(full_changed & (full_mask <= 0.0)))
        if full_outside != 0:
            raise RuntimeError(f"Lossless invariant violated: {full_outside} pixels changed outside ink alpha")

        out_im = Image.fromarray(full_out, mode="RGB")
        if orig_mode == "RGBA":
            out_im = out_im.convert("RGBA")
            out_im.putalpha(base_im.getchannel("A"))
        out_im.save(out_path)

        report["output_path"] = str(out_path)
        report["hashes"] = {
            "original_sha256": sha256_file(original_path),
            "decal_sha256": sha256_file(decal_path),
            "output_sha256": sha256_file(out_path),
        }
        report["metrics"]["full_pixels_changed_outside_alpha"] = full_outside
        report["metrics"]["total_pixels_modified"] = int(np.count_nonzero(full_changed))

        if params.get("mask_out"):
            mask_path = Path(params["mask_out"])
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.clip(full_mask * 255.0, 0, 255).astype(np.uint8), mode="L").save(mask_path)
            report["mask_out"] = str(mask_path)
        if params.get("crop_out"):
            crop_path = Path(params["crop_out"])
            crop_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(comp_roi_u8, mode="RGB").save(crop_path)
            report["crop_out"] = str(crop_path)
    else:
        raise ValueError(f"Unknown decal mode: {mode}")

    json_out = Path(params["json_out"]) if params.get("json_out") else out_path.with_suffix(".json")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["json_out"] = str(json_out)
    return report


def parse_occluder_arg(raw: str) -> list[list[float]]:
    pts = []
    for pair in raw.split(";"):
        pair = pair.strip()
        if not pair:
            continue
        x_s, y_s = pair.split(",")
        pts.append([float(x_s), float(y_s)])
    if len(pts) < 3:
        raise argparse.ArgumentTypeError("occluder polygon must have at least 3 'x,y' points separated by ';'")
    return pts


def _add_decal_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--recipe", type=Path, help="Optional JSON recipe (CLI flags override recipe fields)")
    parser.add_argument("--original", type=str, help="Original base PNG path")
    parser.add_argument("--decal", type=str, help="Transparent RGBA decal/logo PNG path")
    parser.add_argument("--surface", choices=["generic", "skin", "abdomen"], help="Surface analysis mode (default: generic)")
    parser.add_argument("--out", type=str, required=True, help="Output PNG path")
    parser.add_argument("--json-out", type=str, help="Optional JSON report path")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--center", type=float, nargs=2, metavar=("CX", "CY"))
    parser.add_argument("--anchor-index", type=int)
    parser.add_argument("--dx-frac", type=float)
    parser.add_argument("--dy-frac", type=float)
    parser.add_argument("--width-px", type=float)
    parser.add_argument("--width-frac", type=float)
    parser.add_argument("--yaw", type=float)
    parser.add_argument("--pitch", type=float)
    parser.add_argument("--roll", type=float)
    parser.add_argument("--bulge", type=float)
    parser.add_argument("--v-bulge", type=float)
    parser.add_argument("--focal-mult", type=float)
    parser.add_argument("--supersample", type=int)
    parser.add_argument("--ink", choices=["multiply", "softlight", "emissive", "normal"])
    parser.add_argument("--blend-space", choices=["srgb", "linear"])
    parser.add_argument("--opacity", type=float)
    parser.add_argument("--highlight-knockout", type=float)
    parser.add_argument("--highlight-offset", type=float)
    parser.add_argument("--highlight-span", type=float)
    parser.add_argument("--halo-strength", type=float)
    parser.add_argument("--halo-radius", type=float)
    parser.add_argument("--emissive-glow", type=float)
    parser.add_argument("--occluder", action="append", type=parse_occluder_arg, help="Polygon 'x1,y1;x2,y2;x3,y3;...'")
    parser.add_argument("--occluder-feather", type=float)
    parser.add_argument("--visible-mask", type=str)
    parser.add_argument("--clip-to-surface", action="store_true", default=None)
    parser.add_argument("--allow-out-of-range", action="store_true", default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    top = parser.add_subparsers(dest="module", required=True)

    p_decal = top.add_parser("decal", help="Curved-surface perspective decal placement (preview / render)")
    decal_sub = p_decal.add_subparsers(dest="action", required=True)

    p_prev = decal_sub.add_parser("preview", help="Generate 2x2 diagnostic preview + JSON metrics")
    _add_decal_common_args(p_prev)
    p_prev.add_argument("--preview-scale", type=int, default=3)

    p_rend = decal_sub.add_parser("render", help="Render full-resolution lossless PNG + audit JSON")
    _add_decal_common_args(p_rend)
    p_rend.add_argument("--mask-out", type=str, help="Optional full-canvas effective alpha mask PNG")
    p_rend.add_argument("--crop-out", type=str, help="Optional 1x ROI crop PNG for close inspection")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.module == "decal":
        params: dict[str, Any] = {}
        if args.recipe:
            loaded = json.loads(args.recipe.read_text(encoding="utf-8"))
            if "recipe" in loaded and isinstance(loaded["recipe"], dict):
                params.update(loaded["recipe"])
            else:
                params.update(loaded)

        arg_map = {
            "original": args.original,
            "decal": args.decal,
            "surface": args.surface,
            "out": args.out,
            "json_out": args.json_out,
            "roi": args.roi,
            "center": args.center,
            "anchor_index": args.anchor_index,
            "dx_frac": args.dx_frac,
            "dy_frac": args.dy_frac,
            "width_px": args.width_px,
            "width_frac": args.width_frac,
            "yaw": args.yaw,
            "pitch": args.pitch,
            "roll": args.roll,
            "bulge": args.bulge,
            "v_bulge": args.v_bulge,
            "focal_mult": args.focal_mult,
            "supersample": args.supersample,
            "ink": args.ink,
            "blend_space": args.blend_space,
            "opacity": args.opacity,
            "highlight_knockout": args.highlight_knockout,
            "highlight_offset": args.highlight_offset,
            "highlight_span": args.highlight_span,
            "halo_strength": args.halo_strength,
            "halo_radius": args.halo_radius,
            "emissive_glow": args.emissive_glow,
            "occluder_feather": args.occluder_feather,
            "visible_mask": args.visible_mask,
            "clip_to_surface": args.clip_to_surface,
            "allow_out_of_range": args.allow_out_of_range,
        }
        for k, v in arg_map.items():
            if v is not None:
                params[k] = v

        if args.occluder:
            params["occluders"] = args.occluder
        if args.action == "preview":
            params["preview_scale"] = args.preview_scale
        elif args.action == "render":
            if args.mask_out:
                params["mask_out"] = args.mask_out
            if args.crop_out:
                params["crop_out"] = args.crop_out

        for req in ("original", "decal", "out"):
            if not params.get(req):
                parser.error(f"Missing required parameter: --{req} (or provide in --recipe)")

        report = run_decal(params, args.action)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report.get("status") == "ok" else 2

    parser.error(f"Unknown module: {args.module}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
