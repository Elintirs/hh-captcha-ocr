"""Метрики диагональной ленты на фоне капчи: наклон, контраст, резкость.

Сравнивайте реальные и сгенерированные одним и тем же скриптом:

  python measure_stripes.py ../data/real_live
  python measure_stripes.py hh_like_1000/images
"""
from __future__ import annotations

import glob
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def stripe_stats(path: Path):
    im = Image.open(path).convert('L')
    # сильное размытие убирает текст, оставляет полосы фона
    b = np.asarray(im.filter(ImageFilter.GaussianBlur(6)), dtype=np.float32)
    gy, gx = np.gradient(b)
    mag = np.hypot(gx, gy)
    thr = np.percentile(mag, 97)
    strong = mag >= thr
    if strong.sum() < 20:
        return None
    ang = (np.degrees(np.arctan2(gy[strong], gx[strong])) + 90) % 180
    a = np.radians(ang * 2)                      # круговое среднее по 180°
    dom = (math.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean())) / 2) % 180
    slope = 180 - dom if dom > 90 else dom       # наклон к горизонтали, 0..90
    contrast = float(np.percentile(b, 90) - np.percentile(b, 10))
    sharp = float(np.percentile(mag, 99))
    return slope, contrast, sharp


def edge_step(path: Path):
    """Перепад яркости и ширина фронта через разделяющую линию (в пикселях)."""
    im = Image.open(path).convert('L')
    b = np.asarray(im.filter(ImageFilter.GaussianBlur(4)), dtype=np.float32)
    gy, gx = np.gradient(b)
    mag = np.hypot(gx, gy)
    strong = mag >= np.percentile(mag, 97)
    if strong.sum() < 20:
        return None
    ang = (np.degrees(np.arctan2(gy[strong], gx[strong])) + 90) % 180
    a = np.radians(ang * 2)
    dom = (math.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean())) / 2) % 180
    th = math.radians(dom)
    normal = np.array([-math.sin(th), math.cos(th)])
    cy, cx = b.shape[0] // 2, b.shape[1] // 2
    vals = []
    for t in np.arange(-40, 40, 0.5):
        y = int(round(cy + normal[0] * t))
        x = int(round(cx + normal[1] * t))
        if 0 <= y < b.shape[0] and 0 <= x < b.shape[1]:
            vals.append(b[y, x])
    v = np.array(vals)
    lo, hi = np.percentile(v, 10), np.percentile(v, 90)
    if hi - lo < 10:
        return None
    steps = np.abs(np.diff(v))
    width = max(1, int(np.sum(steps > (hi - lo) * 0.15))) * 0.5
    return float(hi - lo), width


def report(folder: str, limit: int | None = None) -> None:
    paths = sorted(glob.glob(str(Path(folder) / '*.png')) + glob.glob(str(Path(folder) / '*.jpg')))
    if limit:
        paths = paths[:limit]
    rows = [r for r in (stripe_stats(Path(p)) for p in paths) if r]
    if not rows:
        print(f'{folder}: нет картинок')
        return
    slope = np.array([r[0] for r in rows])
    contrast = np.array([r[1] for r in rows])
    sharp = np.array([r[2] for r in rows])
    print(f'{folder}: n={len(rows)}')
    print('  наклон: медиана %.1f° (p25 %.1f, p75 %.1f)' % (
        np.median(slope), np.percentile(slope, 25), np.percentile(slope, 75)))
    print('  контраст фона: медиана %.0f (p25 %.0f, p75 %.0f)' % (
        np.median(contrast), np.percentile(contrast, 25), np.percentile(contrast, 75)))
    print('  резкость края: медиана %.1f (p25 %.1f, p75 %.1f)' % (
        np.median(sharp), np.percentile(sharp, 25), np.percentile(sharp, 75)))
    steps = [r for r in (edge_step(Path(p)) for p in paths) if r]
    if steps:
        jump = np.array([r[0] for r in steps])
        width = np.array([r[1] for r in steps])
        print('  перепад через линию: медиана %.0f (p25 %.0f, p75 %.0f)' % (
            np.median(jump), np.percentile(jump, 25), np.percentile(jump, 75)))
        print('  ширина фронта: медиана %.1f px (p25 %.1f, p75 %.1f)' % (
            np.median(width), np.percentile(width, 25), np.percentile(width, 75)))


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        report(arg)
