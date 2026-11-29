# -*- coding: utf-8 -*-
"""ImageJ-style grey-value statistics for a 2D region of interest on one native slice.

Provides three complementary grey-value representations so measurements are
comparable across patients and scanners:
1. Raw DICOM pixel values (after RescaleSlope/Intercept).
2. Standardized 8-bit grey values (0-255) using a unified 1-99% slice percentile
   window (always identical regardless of the current manual W/L on screen).
3. Current display 8-bit grey values (0-255) under the viewer's active W/L.
"""
from __future__ import annotations

import numpy as np


def polygon_mask(shape, points) -> np.ndarray:
    """Boolean mask (rows, cols) of pixel centres inside a closed polygon given in (i, j)."""
    rows, cols = shape
    mask = np.zeros((rows, cols), dtype=bool)
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or len(pts) < 3:
        return mask
    lo = np.maximum(np.ceil(pts.min(axis=0)).astype(int), 0)
    hi = np.minimum(np.floor(pts.max(axis=0)).astype(int) + 1, [cols, rows])
    if np.any(hi <= lo):
        return mask
    ii = np.arange(lo[0], hi[0])[None, :].astype(float)
    jj = np.arange(lo[1], hi[1])[:, None].astype(float)
    inside = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), dtype=bool)
    on_edge = np.zeros_like(inside)
    for (x0, y0), (x1, y1) in zip(pts, np.roll(pts, -1, axis=0)):
        dx, dy = x1 - x0, y1 - y0
        if not dx and not dy:
            continue
        if dy:
            inside ^= ((y0 > jj) != (y1 > jj)) & (ii < x0 + dx * (jj - y0) / dy)
        on_edge |= ((np.abs((ii - x0) * dy - (jj - y0) * dx) <= 1e-7)
                    & (ii >= min(x0, x1)) & (ii <= max(x0, x1))
                    & (jj >= min(y0, y1)) & (jj <= max(y0, y1)))
    mask[lo[1]:hi[1], lo[0]:hi[0]] = inside | on_edge
    return mask


def polygon_area_mm2(points, spacing) -> float:
    """Geometric (shoelace) polygon area in mm², as ImageJ reports for polygon ROIs."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3:
        return 0.0
    di, dj = spacing
    x, y = pts[:, 0] * di, pts[:, 1] * dj
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def _stats_1d(values: np.ndarray, area: float, *, n_bins: int = 256, fixed_range=None) -> dict:
    values = np.asarray(values, dtype=np.float64)
    n = int(values.size)
    vmin, vmax = float(values.min()), float(values.max())
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if n > 1 else 0.0
    uniq, counts = np.unique(np.round(values, 4), return_counts=True)
    mode = float(uniq[int(np.argmax(counts))])
    if fixed_range is not None:
        r0, r1 = float(fixed_range[0]), float(fixed_range[1])
        hist, edges = np.histogram(values, bins=n_bins, range=(r0, r1))
    elif vmax > vmin:
        hist, edges = np.histogram(values, bins=n_bins, range=(vmin, vmax))
    else:
        hist, edges = np.array([n]), np.array([vmin, vmin + 1.0])
    return {
        "n_pixels": n,
        "area_mm2": area,
        "mean": mean,
        "std": std,
        "min": vmin,
        "max": vmax,
        "median": float(np.median(values)),
        "mode": mode,
        "int_den": area * mean,
        "raw_int_den": float(values.sum()),
        "histogram": hist.astype(int).tolist(),
        "bin_edges": edges.astype(float).tolist(),
    }


def slice_auto_window_255(image2d: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Map a 2D slice to 8-bit [0, 255] using the unified 1-99% percentile window."""
    arr = np.asarray(image2d, dtype=np.float64)
    p1, p99 = np.percentile(arr, (1, 99))
    ww = max(float(p99 - p1), 1e-6)
    wc = float((p99 + p1) / 2.0)
    scaled = np.clip((arr - p1) / ww * 255.0, 0.0, 255.0)
    return scaled, ww, wc


def slice_display_window_255(image2d: np.ndarray, ww: float, wc: float) -> np.ndarray:
    """Map a 2D slice to 8-bit [0, 255] using the given (ww, wc)."""
    arr = np.asarray(image2d, dtype=np.float64)
    ww = max(float(ww), 1e-6)
    lo = float(wc) - ww / 2.0
    return np.clip((arr - lo) / ww * 255.0, 0.0, 255.0)


def roi_statistics(
    image2d,
    mask,
    spacing,
    *,
    ww: float | None = None,
    wc: float | None = None,
    n_bins: int = 256,
) -> dict | None:
    """Compute raw DICOM stats, unified 1-99% auto-window 8-bit (0-255) stats, and current W/L 8-bit stats."""
    image2d = np.asarray(image2d, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != image2d.shape or not mask.any():
        return None
    di, dj = spacing
    n = int(np.count_nonzero(mask))
    area = n * float(di) * float(dj)

    raw_vals = image2d[mask]
    raw_stats = _stats_1d(raw_vals, area, n_bins=n_bins)

    norm_img, auto_ww, auto_wc = slice_auto_window_255(image2d)
    norm_vals = norm_img[mask]
    norm_stats = _stats_1d(norm_vals, area, n_bins=256, fixed_range=(0.0, 255.0))

    if ww is not None and wc is not None:
        disp_img = slice_display_window_255(image2d, ww, wc)
        disp_vals = disp_img[mask]
        disp_stats = _stats_1d(disp_vals, area, n_bins=256, fixed_range=(0.0, 255.0))
    else:
        disp_stats = dict(norm_stats)

    return {
        **raw_stats,
        "raw": raw_stats,
        "norm255": norm_stats,
        "display255": disp_stats,
        "norm255_mean": norm_stats["mean"],
        "norm255_std": norm_stats["std"],
        "norm255_min": norm_stats["min"],
        "norm255_max": norm_stats["max"],
        "norm255_median": norm_stats["median"],
        "norm255_mode": norm_stats["mode"],
        "display255_mean": disp_stats["mean"],
        "display255_std": disp_stats["std"],
        "auto_ww": auto_ww,
        "auto_wc": auto_wc,
        "pixel_spacing_mm": [float(di), float(dj)],
    }
