#!/usr/bin/env python3
"""
OffLease Orlando Vehicle Photo Composite & Wheel-Overlap Guard (Hard Publish Gate).

Standing rule: In any vehicle studio cover, hero, or gallery composite, the background
must never overlap any part of the vehicle silhouette — especially wheels, tires, or trim.
Any composite that fails this check is blocked from going live and flagged for rebuild.

Checks for studio composites:
  1. fewer_than_2_wheels   - Fewer than 2 distinct wheel/tire contacts visible along the bottom silhouette.
  2. wheel_mask_overlap    - Studio background painted over a wheel, tire, trim, or vehicle silhouette
                             (severe wheel-zone background intrusion, hard horizontal bottom cutoff,
                             internal background bleed-through, or floating bumper with missing outer wheel).
  3. edge_clipped          - Vehicle bounding box touches/clips the frame edge.
  4. ground_tilt           - Ground line between outer wheel contacts is excessively tilted / rear-lifted.
  5. logo_missing / logo_overlapped - OffLease Orlando purple logo missing or overlapped by the vehicle.

For non-studio ("raw") lot photos, only frame-edge clipping of the car/wheel is checked and flagged as
"raw_edge_clipped" with image_type="raw". Disclosed stock photos ("STOCK PHOTO" banner) are skipped.

Modes:
  --mode auto   : Use rembg (u2net) when available, else fall back to fast OpenCV studio mask.
  --mode rembg  : Force rembg (u2net) vehicle segmentation.
  --mode fast   : Pure OpenCV studio-background mask (zero model weights, ideal for GitHub Actions CI).
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

KNOWN_STOCK_DISCLOSED = {"STK130698", "059352T", "STK8L615043", "STK030530"}
WHEEL_DEFECT_FLAGS = {"fewer_than_2_wheels", "wheel_mask_overlap", "edge_clipped"}

_REMBG_SESSION = None


def get_rembg_session(model_name: str = "u2net"):
    global _REMBG_SESSION
    if _REMBG_SESSION is None:
        from rembg import new_session
        _REMBG_SESSION = new_session(model_name)
    return _REMBG_SESSION


def infer_stock(path: str) -> str:
    p = Path(path)
    if p.parent.name in ("heroes", "heroes-tilted-backup", "live-heroes", "cardheroes", "rawheroes"):
        return p.stem.split("_")[0]
    for part in reversed(p.parts[:-1]):
        if re.match(r"^(STK[A-Z0-9]+|RST[A-Z0-9]+|[0-9]{5,7}[A-Z]?)$", part, re.I):
            return part
    m = re.match(r"^(STK[A-Z0-9]+|RST[A-Z0-9]+|[0-9]{5,7}[A-Z]?)", p.stem, re.I)
    return m.group(1) if m else p.stem


def is_non_exterior_gallery_path(path: str) -> bool:
    name = Path(path).name.lower()
    return ("_interior" in name) or ("_detail" in name)


def is_cover_path(path: str) -> bool:
    p = Path(path)
    name = p.name.lower()
    return (
        p.parent.name == "heroes"
        or name.startswith("01_")
        or name.endswith("_hero.jpg")
    )


def detect_stock_banner(rgb: np.ndarray, hsv: np.ndarray, stock: str) -> bool:
    if stock.upper() in KNOWN_STOCK_DISCLOSED:
        return True
    H, W = rgb.shape[:2]
    # Check bottom 14% and top 12% for STOCK PHOTO disclosure pills/banners
    for band_slice in (slice(int(H * 0.86), H), slice(0, int(H * 0.12))):
        band = hsv[band_slice, :]
        # 1. Dark full-width bar
        row_dark = np.mean(band[:, :, 2] < 45, axis=1)
        if np.sum(row_dark > 0.78) >= max(8, int(H * 0.035)):
            return True
        # 2. Amber/yellow bar
        row_amber = np.mean(
            (band[:, :, 0] >= 12) & (band[:, :, 0] <= 38) & (band[:, :, 1] > 110) & (band[:, :, 2] > 140),
            axis=1,
        )
        if np.sum(row_amber > 0.65) >= max(6, int(H * 0.025)):
            return True
        # 3. Pink/crimson OffLease "STOCK PHOTO - ACTUAL VEHICLE PHOTOS COMING SOON" pill at bottom center
        row_pink = np.mean(
            ((band[:, :, 0] <= 10) | (band[:, :, 0] >= 158)) & (band[:, :, 1] > 95) & (band[:, :, 2] > 120),
            axis=1,
        )
        if np.sum(row_pink > 0.28) >= max(6, int(H * 0.022)):
            return True
    return False


def detect_studio_composite(rgb: np.ndarray, hsv: np.ndarray) -> Tuple[bool, float]:
    H, W = rgb.shape[:2]
    b = max(4, min(H, W) // 40)
    borders = np.concatenate([
        hsv[:b, :int(W * 0.30)].reshape(-1, 3),
        hsv[:b, int(W * 0.70):].reshape(-1, 3),
        hsv[-b:, :].reshape(-1, 3),
        hsv[:, :b].reshape(-1, 3),
        hsv[:, -b:].reshape(-1, 3),
    ], axis=0)
    studio_frac = float(np.mean((borders[:, 1] < 32) & (borders[:, 2] > 185)))
    top_corners = np.concatenate([
        hsv[:int(H * 0.18), :int(W * 0.15)].reshape(-1, 3),
        hsv[:int(H * 0.18), int(W * 0.85):].reshape(-1, 3),
    ], axis=0)
    bot_corners = np.concatenate([
        hsv[int(H * 0.85):, :int(W * 0.15)].reshape(-1, 3),
        hsv[int(H * 0.85):, int(W * 0.85):].reshape(-1, 3),
    ], axis=0)
    top_bright = float(np.mean((top_corners[:, 1] < 32) & (top_corners[:, 2] > 195)))
    bot_bright = float(np.mean((bot_corners[:, 1] < 32) & (bot_corners[:, 2] > 180)))
    is_studio = (studio_frac >= 0.78) and (top_bright >= 0.80) and (bot_bright >= 0.72)
    return is_studio, round(studio_frac, 3)


def extract_mask_fast_studio(rgb: np.ndarray, hsv: np.ndarray) -> np.ndarray:
    """Fast OpenCV vehicle mask for white/light-gray studio composites (CI-ready, no ONNX weights)."""
    H, W = rgb.shape[:2]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Strong edges (body panels, rims, tire edges) stop background flood-fill
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)

    bg_wall = (sat < 26) & (val > 192) & (grad < 32)
    yy = np.arange(H)[:, None]
    # Soft studio floor shadow below the horizon is neutral gray with low gradient
    bg_floor = (yy > int(H * 0.58)) & (sat < 22) & (val > 110) & (grad < 16)
    bg_cand = (bg_wall | bg_floor).astype(np.uint8)

    ff = bg_cand.copy()
    mask_ff = np.zeros((H + 2, W + 2), np.uint8)
    for x in range(0, W, max(1, W // 40)):
        if ff[0, x] == 1:
            cv2.floodFill(ff, mask_ff, (x, 0), 2)
        if ff[H - 1, x] == 1:
            cv2.floodFill(ff, mask_ff, (x, H - 1), 2)
    for y in range(0, H, max(1, H // 40)):
        if ff[y, 0] == 1:
            cv2.floodFill(ff, mask_ff, (0, y), 2)
        if ff[y, W - 1] == 1:
            cv2.floodFill(ff, mask_ff, (W - 1, y), 2)

    fg = (ff != 2).astype(np.uint8)

    # Suppress top-center purple logo
    logo_zone = np.zeros_like(fg, dtype=bool)
    logo_zone[:int(H * 0.22), int(W * 0.22):int(W * 0.78)] = True
    purple = (hsv[:, :, 0] >= 115) & (hsv[:, :, 0] <= 175) & (sat > 25)
    fg[logo_zone & purple] = 0

    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    n, lab, st, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n > 1:
        best, best_area = 0, 0
        for cid in range(1, n):
            area = int(st[cid, cv2.CC_STAT_AREA])
            cy = st[cid, cv2.CC_STAT_TOP] + st[cid, cv2.CC_STAT_HEIGHT] * 0.5
            if cy < H * 0.18 and area < H * W * 0.03:
                continue
            if area > best_area:
                best_area = area
                best = cid
        if best > 0:
            fg = (lab == best).astype(np.uint8)
    return fg


def extract_mask_rembg(im: Image.Image, cache_dir: Optional[str] = None, file_hash: Optional[str] = None) -> np.ndarray:
    cache_path = None
    if cache_dir and file_hash:
        cache_path = os.path.join(cache_dir, f"{file_hash}.png")
        if os.path.exists(cache_path):
            cached = np.array(Image.open(cache_path).convert("L"))
            if cached.shape == (im.height, im.width):
                return (cached > 128).astype(np.uint8)

    from rembg import remove
    sess = get_rembg_session("u2net")
    m_pil = remove(im, session=sess, only_mask=True)
    m = (np.array(m_pil) > 128).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        main = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        m = (lab == main).astype(np.uint8)

    if cache_path:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            Image.fromarray(m * 255).save(cache_path, optimize=True)
        except Exception:
            pass
    return m


def check_logo(hsv: np.ndarray, mask: np.ndarray) -> Tuple[bool, bool, int, int]:
    """Return (logo_present, logo_overlapped, purple_count, logo_bottom_y)."""
    H, W = hsv.shape[:2]
    purple_all = (hsv[:, :, 0] >= 118) & (hsv[:, :, 0] <= 172) & (hsv[:, :, 1] > 38) & (hsv[:, :, 2] > 55)
    # 1. Top-center wall logo
    y_lo, y_hi = int(H * 0.01), int(H * 0.24)
    x_lo, x_hi = int(W * 0.22), int(W * 0.78)
    tc = purple_all[y_lo:y_hi, x_lo:x_hi]
    tc_cnt = int(tc.sum())
    if tc_cnt >= 120:
        ys = np.where(tc)[0]
        logo_bottom = y_lo + int(ys.max())
        car_in_logo_band = mask[y_lo:y_hi, x_lo:x_hi] > 0
        direct_overlap = int((car_in_logo_band & tc).sum())
        overlapped = direct_overlap > 25
        return True, overlapped, tc_cnt, logo_bottom

    # 2. Corner branded watermark (used on earlier white-studio batch)
    corners = [
        purple_all[:int(H * 0.20), :int(W * 0.30)],
        purple_all[:int(H * 0.20), int(W * 0.70):],
        purple_all[int(H * 0.78):, :int(W * 0.30)],
        purple_all[int(H * 0.78):, int(W * 0.70):],
    ]
    max_c = max(int(c.sum()) for c in corners)
    if max_c >= 60:
        return True, False, max_c, 0
    return False, False, tc_cnt, 0


def detect_wheels(m: np.ndarray, hsv: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> Tuple[List[Tuple], np.ndarray, np.ndarray]:
    """
    Detect visible wheels along the vehicle's bottom contour using TWO complementary signals:
      A. Prominent downward bumps in the bottom silhouette with dark tire pixels above them.
      B. Outer-edge dark tire/wheel-well contacts touching the bottom contour (catches 3/4 rear wheels
         that sit cleanly at the outer edge of a sloped rocker panel without a deep downward dip).
    """
    H, W = m.shape
    cw, ch = x1 - x0 + 1, y1 - y0 + 1

    prof = np.full(cw, np.nan, np.float32)
    for dx in range(cw):
        col = np.where(m[:, x0 + dx] > 0)[0]
        if len(col):
            prof[dx] = col.max()
    med = float(np.nanmedian(prof))
    p = np.nan_to_num(prof, nan=med)
    ps = cv2.GaussianBlur(p[None, :], (0, 0), sigmaX=max(1.5, cw * 0.007))[0]

    lower_y = y0 + int(ch * 0.60)
    dark_tire = (m > 0) & (hsv[:, :, 2] < 125) & (hsv[:, :, 1] < 90)

    # Signal A: bottom-profile bumps
    win = max(7, int(cw * 0.055))
    margin = max(2, int(cw * 0.01))
    raw_peaks = []
    for i in range(margin, cw - margin):
        lo = max(0, i - win)
        hi = min(cw, i + win + 1)
        if ps[i] >= ps[lo:hi].max() - 1e-4:
            a = max(0, i - 2 * win)
            b_ = min(cw, i + 2 * win + 1)
            left_min = float(ps[a:i + 1].min())
            right_min = float(ps[i:b_].min())
            if i < win:
                prom = float(ps[i] - right_min)
            elif i > cw - win:
                prom = float(ps[i] - left_min)
            else:
                prom = float(ps[i] - max(left_min, right_min))
            raw_peaks.append((i, float(ps[i]), prom))

    merged = []
    for pk in raw_peaks:
        if merged and pk[0] - merged[-1][0] <= win:
            if pk[1] > merged[-1][1] or (pk[1] == merged[-1][1] and pk[2] > merged[-1][2]):
                merged[-1] = pk
        else:
            merged.append(pk)

    prom_thresh = max(2.6, 0.0085 * ch)
    wheel_cands = []
    for px_rel, py_val, prom in merged:
        if prom < prom_thresh:
            continue
        xa = max(x0, x0 + px_rel - win // 2)
        xb = min(x1 + 1, x0 + px_rel + win // 2 + 1)
        ya = max(lower_y, int(py_val) - int(ch * 0.22))
        yb = min(H, int(py_val) + 2)
        dark_frac = float(dark_tire[ya:yb, xa:xb].sum()) / max(1, (xb - xa) * (yb - ya))
        if dark_frac >= 0.06 or (prom >= 10.0 and dark_frac >= 0.02):
            wheel_cands.append((px_rel, py_val, round(prom, 1), round(dark_frac, 2)))

    # Signal B: outer-edge dark tire clusters (for 3/4 rear wheels tucked at far left/right of car)
    # Only consider a column as "bottom tire" if dark pixels sit right on the bottom 12% of the contour
    band_h = max(8, int(ch * 0.14))
    col_tire = np.zeros(cw, dtype=np.float32)
    for dx in range(cw):
        yb = int(round(p[dx])) + 1
        ya = max(y0, yb - band_h)
        if yb > ya:
            col_tire[dx] = float(dark_tire[ya:yb, x0 + dx].sum()) / (yb - ya)
    # Smooth column tire signal and find strong dark-tire runs in outer 25% zones
    col_s = cv2.GaussianBlur(col_tire[None, :], (0, 0), sigmaX=max(2.0, cw * 0.01))[0]
    for zone_a, zone_b in [(0, int(cw * 0.24)), (int(cw * 0.76), cw)]:
        seg = col_s[zone_a:zone_b]
        if len(seg) < 6:
            continue
        # Require a solid tire run (peak >= 0.42 dark AND at least 6 columns >= 0.25 dark)
        best_rel = int(np.argmax(seg))
        if seg[best_rel] >= 0.30 and int(np.sum(seg >= 0.18)) >= max(5, int(cw * 0.02)):
            px_rel = zone_a + best_rel
            # Also require the bottom contour here is in the lower 55% of car height (not a dark roof/window)
            if p[px_rel] >= y0 + ch * 0.52:
                wheel_cands.append((px_rel, float(ps[px_rel]), round(float(seg[best_rel]) * 10.0, 1), round(float(seg[best_rel]), 2)))

    # Deduplicate into distinct wheels separated by >= 20% of car width
    distinct = []
    for wc in sorted(wheel_cands, key=lambda t: (-t[2], -t[3])):
        if all(abs(wc[0] - dw[0]) >= cw * 0.20 for dw in distinct):
            distinct.append(wc)
    distinct.sort(key=lambda t: t[0])
    return distinct, p, ps


def analyze_image(
    path: str,
    mode: str = "auto",
    check_logo_flag: bool = True,
    scan_raw: bool = True,
    cache_dir: Optional[str] = None,
) -> Dict:
    stock = infer_stock(path)
    cover = is_cover_path(path)
    try:
        raw_bytes = Path(path).read_bytes()
        file_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
        im_orig = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    except Exception as e:
        return {
            "path": path,
            "stock": stock,
            "is_cover": cover,
            "image_type": "unknown",
            "status": "error",
            "wheel_defect": False,
            "error": str(e),
            "flags": ["unreadable_image"],
        }

    orig_w, orig_h = im_orig.size
    im = im_orig.copy()
    im.thumbnail((640, 640))
    rgb = np.array(im)
    H, W = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    if detect_stock_banner(rgb, hsv, stock):
        return {
            "path": path,
            "stock": stock,
            "is_cover": cover,
            "image_type": "stock_disclosed",
            "status": "pass",
            "wheel_defect": False,
            "skipped_stock_photo": True,
            "flags": [],
            "metrics": {"orig_size": [orig_w, orig_h]},
        }

    if is_non_exterior_gallery_path(path):
        return {
            "path": path,
            "stock": stock,
            "is_cover": False,
            "image_type": "raw",
            "status": "pass",
            "wheel_defect": False,
            "flags": [],
            "metrics": {"orig_size": [orig_w, orig_h], "skipped_non_exterior": True},
        }
    is_studio, studio_frac = detect_studio_composite(rgb, hsv)

    use_rembg = False
    if mode == "rembg":
        use_rembg = True
    elif mode == "auto":
        try:
            import rembg  # noqa: F401
            use_rembg = True
        except ImportError:
            use_rembg = False

    if not is_studio:
        flags = []
        metrics = {"orig_size": [orig_w, orig_h], "studio_border_frac": studio_frac}
        if scan_raw and use_rembg:
            m = extract_mask_rembg(im, cache_dir=cache_dir, file_hash=file_hash)
            ys, xs = np.where(m > 0)
            if len(xs) > 0:
                x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                area_frac = float(m.sum()) / (H * W)
                if 0.15 <= area_frac <= 0.72:
                    left_touch = int(m[:, :2].sum())
                    right_touch = int(m[:, -2:].sum())
                    bot_touch = int(m[-2:, :].sum())
                    cw, ch = x1 - x0 + 1, y1 - y0 + 1
                    clipped_sides = []
                    if left_touch > ch * 0.28:
                        clipped_sides.append("left")
                    if right_touch > ch * 0.28:
                        clipped_sides.append("right")
                    if bot_touch > cw * 0.35:
                        clipped_sides.append("bottom")
                    metrics["bbox"] = [x0, y0, x1, y1]
                    metrics["area_frac"] = round(area_frac, 3)
                    if clipped_sides:
                        flags.append("raw_edge_clipped")
                        metrics["clipped_sides"] = clipped_sides
        return {
            "path": path,
            "stock": stock,
            "is_cover": cover,
            "image_type": "raw",
            "status": "flag" if flags else "pass",
            "wheel_defect": False,
            "flags": flags,
            "metrics": metrics,
        }

    # Studio composite mask
    m = extract_mask_rembg(im, cache_dir=cache_dir, file_hash=file_hash) if use_rembg else extract_mask_fast_studio(rgb, hsv)
    ys, xs = np.where(m > 0)
    if len(xs) < 400:
        return {
            "path": path,
            "stock": stock,
            "is_cover": cover,
            "image_type": "studio_composite",
            "status": "flag",
            "wheel_defect": True,
            "flags": ["empty_vehicle_mask"],
            "metrics": {"orig_size": [orig_w, orig_h], "studio_border_frac": studio_frac},
        }

    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    cw, ch = x1 - x0 + 1, y1 - y0 + 1
    flags = []

    # 1. Edge clipping
    clipped_edges = []
    if x0 <= 2:
        clipped_edges.append("left")
    if x1 >= W - 3:
        clipped_edges.append("right")
    if y0 <= 2:
        clipped_edges.append("top")
    if y1 >= H - 3:
        clipped_edges.append("bottom")
    if clipped_edges:
        flags.append("edge_clipped")

    # 2. Wheel detection
    distinct_wheels, p, ps = detect_wheels(m, hsv, x0, y0, x1, y1)
    if len(distinct_wheels) < 2:
        flags.append("fewer_than_2_wheels")

    # 3. Vehicle-mask overlap / background-over-wheel check
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    hull_m = np.zeros_like(m)
    cv2.drawContours(hull_m, [hull], -1, 1, -1)

    lower_y = y0 + int(ch * 0.62)
    bg_px = (hsv[:, :, 1] < 28) & (hsv[:, :, 2] > 190)
    hull_gap_lower = ((hull_m > 0) & (m == 0) & bg_px)[lower_y:y1 + 1, x0:x1 + 1]
    hull_area_lower = max(1, int(hull_m[lower_y:y1 + 1, x0:x1 + 1].sum()))
    hull_gap_ratio = float(hull_gap_lower.sum()) / hull_area_lower

    flat_bot_frac = float(np.mean(np.abs(p - y1) <= 2.0))

    m_filled = np.zeros_like(m)
    cv2.drawContours(m_filled, [cnt], -1, 1, -1)
    internal_holes = (m_filled > 0) & (m == 0) & bg_px
    internal_hole_frac = float(internal_holes.sum()) / max(1, int(m_filled.sum()))

    dark_tire = (m > 0) & (hsv[:, :, 2] < 125) & (hsv[:, :, 1] < 90)
    left_zone_dark = float(dark_tire[lower_y:y1 + 1, x0:x0 + int(cw * 0.35)].sum()) / max(1, int(cw * 0.35) * (y1 - lower_y + 1))
    right_zone_dark = float(dark_tire[lower_y:y1 + 1, x0 + int(cw * 0.65):x1 + 1].sum()) / max(1, (cw - int(cw * 0.65)) * (y1 - lower_y + 1))

    overlap_reasons = []
    # Severe lower-hull background intrusion (>22% catches missing-wheel Jeep STK753051_bad=0.262,
    # while allowing normal SUV/truck ground clearance between intact tires)
    if hull_gap_ratio > 0.22:
        overlap_reasons.append(f"severe_lower_hull_bg_gap={hull_gap_ratio:.3f}")
    if flat_bot_frac > 0.36 and len(distinct_wheels) < 2:
        overlap_reasons.append(f"hard_horizontal_cutoff={flat_bot_frac:.2f}")
    if internal_hole_frac > 0.025:
        overlap_reasons.append(f"internal_bg_bleed={internal_hole_frac:.3f}")
    if len(distinct_wheels) < 2 and left_zone_dark < 0.05 and right_zone_dark < 0.05:
        overlap_reasons.append("both_wheel_zones_no_tire")
    if len(distinct_wheels) >= 2:
        span_frac = (distinct_wheels[-1][0] - distinct_wheels[0][0]) / max(1.0, float(cw))
        if span_frac < 0.22:
            overlap_reasons.append(f"one_sided_wheels_span={span_frac:.2f}")
    if overlap_reasons:
        flags.append("wheel_mask_overlap")

    # 4. Ground-line tilt check
    tilt_deg = 0.0
    if len(distinct_wheels) >= 2:
        wl, wr = distinct_wheels[0], distinct_wheels[-1]
        dx_w = max(1.0, float(wr[0] - wl[0]))
        dy_w = float(wr[1] - wl[1])
        tilt_deg = abs(math.degrees(math.atan2(dy_w, dx_w)))
        wheel_span_frac = dx_w / max(1.0, float(cw))
        aspect = cw / max(1.0, float(ch))
        if wheel_span_frac > 0.65 and aspect < 1.55:
            if tilt_deg > 4.0:
                flags.append("ground_tilt")
        else:
            if tilt_deg > 28.0:
                flags.append("ground_tilt")

    # 5. Logo check
    logo_ok, logo_overlapped, purple_cnt, logo_bottom = check_logo(hsv, m)
    if check_logo_flag:
        if not logo_ok:
            flags.append("logo_missing")
        elif logo_overlapped:
            flags.append("logo_overlapped")

    wheel_defect = any(f in WHEEL_DEFECT_FLAGS for f in flags)

    return {
        "path": path,
        "stock": stock,
        "is_cover": cover,
        "image_type": "studio_composite",
        "status": "flag" if flags else "pass",
        "wheel_defect": wheel_defect,
        "flags": flags,
        "metrics": {
            "orig_size": [orig_w, orig_h],
            "studio_border_frac": studio_frac,
            "bbox": [x0, y0, x1, y1],
            "wheel_count": len(distinct_wheels),
            "wheels": distinct_wheels,
            "tilt_deg": round(tilt_deg, 2),
            "hull_gap_ratio": round(hull_gap_ratio, 3),
            "flat_bot_frac": round(flat_bot_frac, 3),
            "internal_hole_frac": round(internal_hole_frac, 4),
            "left_zone_dark": round(left_zone_dark, 3),
            "right_zone_dark": round(right_zone_dark, 3),
            "overlap_reasons": overlap_reasons,
            "clipped_edges": clipped_edges,
            "logo_purple_cnt": purple_cnt,
            "logo_overlapped": logo_overlapped,
        },
    }


def make_contact_sheets(flagged: List[Dict], out_dir: str, prefix: str = "flagged", per_sheet: int = 20) -> List[str]:
    if not flagged:
        return []
    os.makedirs(out_dir, exist_ok=True)
    cols = 4
    tw, th = 420, 310
    paths = []
    for s_idx in range(0, len(flagged), per_sheet):
        chunk = flagged[s_idx:s_idx + per_sheet]
        rows = math.ceil(len(chunk) / cols)
        sheet = Image.new("RGB", (cols * tw, rows * th), (245, 245, 245))
        draw = ImageDraw.Draw(sheet)
        for i, item in enumerate(chunk):
            r, c = divmod(i, cols)
            x, y = c * tw, r * th
            try:
                im = ImageOps.exif_transpose(Image.open(item["path"])).convert("RGB")
                im.thumbnail((tw - 8, th - 46))
                sheet.paste(im, (x + (tw - im.width) // 2, y + 42 + (th - 46 - im.height) // 2))
            except Exception:
                pass
            fill_c = (175, 28, 28) if item.get("wheel_defect") else (180, 110, 20)
            draw.rectangle([x, y, x + tw - 1, y + 40], fill=fill_c)
            label = f"{item['stock']} | {Path(item['path']).name}"
            fstr = ",".join(item.get("flags", []))
            draw.text((x + 6, y + 4), label[:52], fill=(255, 255, 255))
            draw.text((x + 6, y + 21), fstr[:56], fill=(255, 235, 160))
        out_p = os.path.join(out_dir, f"{prefix}_sheet_{s_idx // per_sheet + 1}.jpg")
        sheet.save(out_p, quality=85)
        paths.append(out_p)
    return paths


def collect_images(paths: List[str]) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    found = []
    for p in paths:
        if os.path.isfile(p):
            if Path(p).suffix.lower() in exts:
                found.append(p)
        elif os.path.isdir(p):
            for root, _, files in os.walk(p):
                for fn in sorted(files):
                    if Path(fn).suffix.lower() in exts:
                        found.append(os.path.join(root, fn))
    return sorted(set(found))


def main():
    ap = argparse.ArgumentParser(description="OffLease Orlando Vehicle Photo Wheel & Composite Guard")
    ap.add_argument("paths", nargs="+", help="Image files or directories to scan")
    ap.add_argument("--mode", choices=["auto", "rembg", "fast"], default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache-dir", help="Optional directory to cache rembg masks by SHA256")
    ap.add_argument("--out-json", help="Write full JSON report to this path")
    ap.add_argument("--sheets-dir", help="Write contact sheets of flagged images to this directory")
    ap.add_argument("--sheet-prefix", default="flagged")
    ap.add_argument("--no-logo-check", action="store_true", help="Skip logo presence/overlap check")
    ap.add_argument("--studio-only", action="store_true", help="Skip rembg on non-studio raw photos")
    ap.add_argument("--fail-on-flag", action="store_true", help="Exit non-zero if any composite fails (hard publish gate)")
    ap.add_argument("--fail-on-wheel-only", action="store_true", help="With --fail-on-flag, only block on wheel/overlap/clipping defects")
    ap.add_argument("--strict-all", action="store_true", help="With --fail-on-flag, also fail on raw_edge_clipped")
    args = ap.parse_args()

    files = collect_images(args.paths)
    if not files:
        print("No images found.", file=sys.stderr)
        sys.exit(0)

    results = []
    if args.workers <= 1 or len(files) <= 4:
        for f in files:
            results.append(analyze_image(f, mode=args.mode, check_logo_flag=not args.no_logo_check, scan_raw=not args.studio_only, cache_dir=args.cache_dir))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(analyze_image, f, args.mode, not args.no_logo_check, not args.studio_only, args.cache_dir): f
                for f in files
            }
            for fut in as_completed(futs):
                results.append(fut.result())
    results.sort(key=lambda r: r["path"])

    flagged = [r for r in results if r["status"] == "flag"]
    flagged_composites = [r for r in flagged if r.get("image_type") == "studio_composite"]
    flagged_wheel = [r for r in flagged_composites if r.get("wheel_defect")]
    flagged_raw = [r for r in flagged if r.get("image_type") == "raw"]
    skipped = [r for r in results if r.get("skipped_stock_photo")]

    sheets = []
    if args.sheets_dir and flagged:
        sheets = make_contact_sheets(flagged, args.sheets_dir, prefix=args.sheet_prefix)

    summary = {
        "total_scanned": len(results),
        "studio_composites": sum(1 for r in results if r.get("image_type") == "studio_composite"),
        "raw_photos": sum(1 for r in results if r.get("image_type") == "raw"),
        "skipped_stock_photos": len(skipped),
        "flagged_total": len(flagged),
        "flagged_composites": len(flagged_composites),
        "flagged_wheel_defects": len(flagged_wheel),
        "flagged_raw": len(flagged_raw),
        "flagged_stocks": sorted(set(r["stock"] for r in flagged)),
        "flagged_wheel_stocks": sorted(set(r["stock"] for r in flagged_wheel)),
        "contact_sheets": sheets,
        "results": results,
    }

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(summary, f, indent=2)

    print(
        f"Scanned {summary['total_scanned']} images "
        f"(studio={summary['studio_composites']}, raw={summary['raw_photos']}, stock_skipped={summary['skipped_stock_photos']}) | "
        f"Flagged={summary['flagged_total']} (wheel_defects={summary['flagged_wheel_defects']}, composites={summary['flagged_composites']}, raw={summary['flagged_raw']})"
    )
    for r in flagged[:60]:
        print(f"  FLAG [{r.get('image_type')}] wheel={r.get('wheel_defect')} {r['stock']} {r['path']} -> {r['flags']}")
    if len(flagged) > 60:
        print(f"  ... and {len(flagged) - 60} more (see JSON report)")

    if args.fail_on_flag:
        if args.strict_all:
            block_list = flagged
        elif args.fail_on_wheel_only:
            block_list = flagged_wheel
        else:
            block_list = flagged_composites
        if block_list:
            print(f"PUBLISH GATE BLOCKED: {len(block_list)} image(s) failed composite/wheel QC.", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
