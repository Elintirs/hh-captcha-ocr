#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Independent synthetic "hh.ru style" captcha generator.

Calibrated against real hh captchas (data/real_live, data/real), NOT against
src/gen.py: two lowercase Russian words in a heavy bold face, wrapped along a
deep U-shaped baseline (±30-50 px), letters rotated with the tangent, over a
gray gradient with soft diagonal bands and blots, plus blur and grain.
Output: 250x90 grayscale JPEG.

Usage:
    python3 generate.py --count 1000 --out .

Fully reproducible for a given --seed.
"""

import argparse
import math
import os
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 250, 90

DEFAULT_WORDS = Path("/Users/elintir/Developer/GitHub/hh-captcha-ocr/data/words_ru.txt")
FONT_DIR = Path("/System/Library/Fonts/Supplemental")
REAL_LIVE = Path("/Users/elintir/Developer/GitHub/hh-captcha-ocr/data/real_live")

# (label, file, font size range) - ranges tuned so lowercase glyphs land at
# roughly the same pixel height as on the real captchas.
FONT_FILES = [
    ("Times New Roman Bold", "Times New Roman Bold.ttf", (29, 35)),
    ("Georgia Bold", "Georgia Bold.ttf", (27, 33)),
    ("Arial Bold", "Arial Bold.ttf", (28, 34)),
]

CYR = re.compile(r"^[а-яё]{3,15}$")
MAX_WORD = 14  # longest lowercase form in words_ru.txt

# total string length distribution, measured on 37 labeled real captchas:
# almost everything is 14-15 chars, with a thin tail on both sides
LEN_WEIGHTS = {10: 0.4, 11: 0.8, 12: 1.6, 13: 4.0, 14: 10.0,
               15: 11.0, 16: 4.5, 17: 1.6, 18: 0.8, 19: 0.4}


# --------------------------------------------------------------------------
# dictionary / labels
# --------------------------------------------------------------------------

def load_words(path: Path):
    words = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w and CYR.match(w):
                words.append(w)
    if not words:
        raise SystemExit(f"no usable words in {path}")
    return words


def pick_pairs(words, count, rng):
    """`count` unique two-word strings, total length 10..19 (mostly 14-15)."""
    pool = [w for w in words if 3 <= len(w) <= MAX_WORD]
    by_len = {}
    for w in pool:
        by_len.setdefault(len(w), []).append(w)

    targets = list(LEN_WEIGHTS)
    weights = [LEN_WEIGHTS[t] for t in targets]

    seen = set()
    pairs = []
    guard = 0
    while len(pairs) < count:
        guard += 1
        if guard > count * 2000:
            raise SystemExit("could not build enough unique pairs")
        target = rng.choices(targets, weights=weights, k=1)[0]
        lo = max(3, target - 1 - MAX_WORD)
        hi = min(MAX_WORD, target - 4)
        if lo > hi:
            continue
        a_len = rng.randint(lo, hi)
        b_len = target - 1 - a_len
        a = by_len[a_len][rng.randrange(len(by_len[a_len]))]
        b = by_len[b_len][rng.randrange(len(by_len[b_len]))]
        if rng.random() < 0.5:
            a, b = b, a
        text = f"{a} {b}"
        if len(text) != target or text in seen:
            continue
        seen.add(text)
        pairs.append(text)
    return pairs


# --------------------------------------------------------------------------
# background
# --------------------------------------------------------------------------

def make_background(rng):
    """Серый фон, разбитый 1-2 прямыми ЖЁСТКИМИ линиями на 2-3 области.

    Замерено на 43 реальных капчах:
      * перепад яркости через линию: медиана 59 (p25 46, p75 76)
      * ширина фронта: 0.5 px, то есть край практически ступенька
      * наклон линии к горизонтали: медиана 24° (p25 12, p75 44), в обе стороны
    Плюс мягкий градиент внутри областей, размытые пятна и зерно.
    """
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # база повыше: после шагов обе области должны остаться в средних серых
    bg = np.full((H, W), rng.uniform(118, 155), dtype=np.float32)

    # 1-2 линии, делящие кадр на две-три области разной яркости
    for _ in range(int(rng.choice(2, p=[0.45, 0.55])) + 1):
        # наклон как в реальных: медиана ~24°, хвост до 55-60°
        slope = float(np.clip(abs(rng.normal(25, 12)), 6, 58))
        ang = math.radians(slope * (1 if rng.random() < 0.5 else -1))
        px, py = rng.uniform(0, W), rng.uniform(-0.2 * H, 1.2 * H)
        nx, ny = -math.sin(ang), math.cos(ang)          # нормаль к линии
        d = (xx - px) * nx + (yy - py) * ny
        step = rng.uniform(42, 68) * (1 if rng.random() < 0.5 else -1)
        # резкий край: переход шириной около одного пикселя
        soft = np.clip(d + 0.5, 0.0, 1.0)
        bg += step * soft

    # мягкий перекос внутри областей, чтобы они не были плоскими
    ramp_ang = rng.uniform(0, 2 * math.pi)
    gx = (xx / (W - 1) - 0.5) * math.cos(ramp_ang)
    gy = (yy / (H - 1) - 0.5) * math.sin(ramp_ang)
    bg += rng.uniform(4, 12) * (gx + gy) / 0.7

    # размытые пятна, слабее линий
    for gh, gw, amp2, blur in (
        (int(rng.integers(5, 8)), int(rng.integers(9, 15)), rng.uniform(6, 16), rng.uniform(6.0, 9.0)),
        (int(rng.integers(3, 5)), int(rng.integers(5, 9)), rng.uniform(4, 10), rng.uniform(8.0, 12.0)),
        (int(rng.integers(8, 14)), int(rng.integers(14, 24)), rng.uniform(3, 7), rng.uniform(2.5, 4.0)),
    ):
        c = rng.normal(0, 1, (gh, gw)).astype(np.float32)
        c = np.asarray(
            Image.fromarray(((c * 40) + 128).clip(0, 255).astype(np.uint8))
            .resize((W, H), Image.BICUBIC)
            .filter(ImageFilter.GaussianBlur(blur)),
            dtype=np.float32,
        ) - 128.0
        bg += c * (amp2 / 40.0)

    bg += rng.normal(0, rng.uniform(2.0, 4.0), (H, W)).astype(np.float32)
    # лёгкое сглаживание всей картинки: текст и так размывается отдельно,
    # но линии должны остаться читаемыми как линии
    bg = np.asarray(
        Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
        .filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.1))),
        dtype=np.float32,
    )
    # не даём областям уйти в чёрное или в белое, как не бывает на реальных
    return np.clip(bg, 58, 222)


# --------------------------------------------------------------------------
# text rendering
# --------------------------------------------------------------------------

def pick_font(rng):
    # the real ones are dominated by heavy sans faces, with some serif ones
    idx = int(rng.choice(3, p=[0.25, 0.30, 0.45]))
    name, filename, size_range = FONT_FILES[idx]
    return name, FONT_DIR / filename, size_range


def glyph_bitmap(ch, font, angle, squeeze=1.0):
    """Render one glyph rotated about its own centre; return (arr, anchor)."""
    bbox = font.getbbox(ch, anchor="ls")  # relative to baseline-left
    gw = max(1, bbox[2] - bbox[0])
    gh = max(1, bbox[3] - bbox[1])
    S = int(2 * max(gw, gh) + 18)
    canvas = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(canvas)
    dx = S / 2 - (bbox[0] + bbox[2]) / 2
    dy = S / 2 - (bbox[1] + bbox[3]) / 2
    d.text((dx, dy), ch, font=font, fill=255, anchor="ls")

    if squeeze != 1.0:  # narrow the letterform, like the real captcha font
        S2 = max(2, int(round(S * squeeze)))
        canvas = canvas.resize((S2, S), Image.LANCZOS)
        dx *= S2 / S
        S = S2

    px, py = dx, dy  # baseline-left point in the unrotated canvas
    if angle:
        canvas = canvas.rotate(angle, resample=Image.BICUBIC, expand=False)
        th = math.radians(angle)
        c = S / 2
        rx = c + (px - c) * math.cos(th) + (py - c) * math.sin(th)
        ry = c - (px - c) * math.sin(th) + (py - c) * math.cos(th)
        px, py = rx, ry
    return np.asarray(canvas, dtype=np.float32) / 255.0, (px, py)


def build_text(text, font_path, size_range, rng):
    alpha = np.zeros((H, W), np.float32)

    n = len(text)
    n_spaces = text.count(" ")
    squeeze = rng.uniform(0.82, 0.92)
    size = rng.uniform(size_range[0] + 1, size_range[1] - 1)
    font = ImageFont.truetype(str(font_path), int(round(size)))
    widths = [font.getlength(ch) * squeeze for ch in text]
    natural = sum(widths)

    target = rng.uniform(0.66, 0.76) * W
    if rng.random() < 0.10:
        target = rng.uniform(0.76, 0.80) * W

    # short strings get larger letters instead of loose letter spacing
    space_pad = 0.18 * size
    if natural + space_pad * n_spaces < 0.98 * target:
        f = min(1.22, target / max(1.0, natural + space_pad * n_spaces))
        size *= f
        font = ImageFont.truetype(str(font_path), int(round(size)))
        widths = [font.getlength(ch) * squeeze for ch in text]
        natural = sum(widths)
        space_pad = 0.18 * size

    # tracking compresses letters inside words, but the word gap stays open
    track = (target - natural - space_pad * n_spaces) / max(1, n - 1 - n_spaces)
    track = float(np.clip(track, -3.2, 0.8))
    total_w = natural + track * (n - 1 - n_spaces) + space_pad * n_spaces

    margin = (W - total_w) / 2 + rng.uniform(-3, 3)
    if rng.random() < 0.04:  # deliberately slide text off one edge
        margin += rng.choice([-1, 1]) * rng.uniform(4, 8)

    # deep U-shaped baseline, as on the real captchas
    bow = rng.uniform(42, 58) * (1 if rng.random() < 0.9 else -1)
    tilt = math.tan(math.radians(rng.uniform(-7, 7)))
    half = max(total_w / 2, 1)
    cx = margin + total_w / 2
    cy = H / 2

    def baseline(x):
        t = (x - cx) / half
        return cy + bow * (1 - t * t) + tilt * (x - W / 2)

    # compute the vertical extent and centre the band in the frame
    xs = [margin + i * (total_w / max(1, n - 1)) for i in range(n)]
    ys = [baseline(x) for x in xs]
    asc = font.getmetrics()[0]
    desc = font.getmetrics()[1]
    span = (max(ys) - min(ys)) + asc + desc
    if span > H + 18:  # allow a little vertical bleed, like the real ones
        k = max(0.85, (H + 18 - asc - desc) / max(1.0, max(ys) - min(ys)))
        bow *= k
        tilt *= k
    ys = [baseline(x) for x in xs]
    cy += H / 2 - (max(ys) + min(ys)) / 2 + rng.uniform(-1.5, 1.5)

    pen = margin
    for i, ch in enumerate(text):
        x_mid = pen + widths[i] / 2
        eps = 0.75
        slope = (baseline(x_mid + eps) - baseline(x_mid - eps)) / (2 * eps)
        angle = -math.degrees(math.atan(slope)) + rng.uniform(-4.0, 4.0)

        glyph, (bx, by) = glyph_bitmap(ch, font, angle, squeeze)
        x0 = int(round(pen - bx))
        y0 = int(round(baseline(x_mid) - by + rng.uniform(-1.4, 1.4)))
        gh, gw = glyph.shape
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(W, x0 + gw), min(H, y0 + gh)
        if sx1 > sx0 and sy1 > sy0:
            sub = glyph[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
            alpha[sy0:sy1, sx0:sx1] = np.maximum(alpha[sy0:sy1, sx0:sx1], sub)
        if ch == " ":
            pen += widths[i] + space_pad
        else:
            pen += widths[i] + track

    alpha = np.asarray(
        Image.fromarray((alpha * 255).clip(0, 255).astype(np.uint8))
        .filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.6))),
        dtype=np.float32,
    ) / 255.0
    # keep the ink inside the frame vertically (a couple of px may still
    # stick out horizontally, which matches the real captchas)
    rows = np.where(alpha.max(axis=1) > 0.15)[0]
    if len(rows):
        if rows.max() > H - 2:
            dy = H - 2 - rows.max()
            alpha = np.roll(alpha, dy, axis=0)
            alpha[:max(0, dy)] = 0
        elif rows.min() < 1:
            dy = 1 - rows.min()
            alpha = np.roll(alpha, dy, axis=0)
            alpha[H - dy:] = 0

    if os.environ.get("HH_DEBUG"):
        cols = np.where(alpha.max(axis=0) > 0.15)[0]
        rows = np.where(alpha.max(axis=1) > 0.15)[0]
        print(f"  size={size:.1f} sq={squeeze:.2f} track={track:.2f} "
              f"target={target:.0f} bbox={cols.min()}..{cols.max()} "
              f"y={rows.min()}..{rows.max()}")
    return alpha


# --------------------------------------------------------------------------
# one image
# --------------------------------------------------------------------------

def render_one(text, rng, font_path, size_range):
    bg = make_background(rng)
    alpha = build_text(text, font_path, size_range, rng)

    ink = rng.uniform(10, 30)
    ink_field = ink + rng.normal(0, 2.5, (H, W)).astype(np.float32)
    img = bg * (1.0 - alpha) + np.clip(ink_field, 5, 60) * alpha

    img = img + rng.normal(0, rng.uniform(2.0, 5.0), (H, W)).astype(np.float32)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode="L")


# --------------------------------------------------------------------------
# preview contact sheet: 8 real captchas + 40 generated ones
# --------------------------------------------------------------------------

def build_preview(images, labels, out_path, real_paths, cols=5, rows=8):
    """Top: 12 real captchas (left) vs 12 generated (right).
    Bottom: 5x8 grid of the first 40 generated ones with labels."""
    tile_w, tile_h = W + 10, H + 22
    n_cmp = min(12, len(images))

    cmp_top = 30
    cmp_h = n_cmp * tile_h
    grid_top = cmp_top + cmp_h + 42
    sheet_w = max(cols * tile_w + 10, 2 * tile_w + 30)
    sheet_h = grid_top + rows * tile_h + 8
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(str(FONT_DIR / "Arial.ttf"), 15)
        hfont = ImageFont.truetype(str(FONT_DIR / "Arial Bold.ttf"), 17)
    except OSError:
        font = hfont = ImageFont.load_default()

    x_left, x_right = 10, 10 + tile_w + 20
    d.text((x_left, 6), "REAL (data/real_live)", font=hfont, fill=(240, 240, 245))
    d.text((x_right, 6), "GENERATED (this generator)", font=hfont, fill=(240, 240, 245))
    for i in range(n_cmp):
        y = cmp_top + i * tile_h
        if i < len(real_paths):
            im = Image.open(real_paths[i]).convert("L")
            sheet.paste(im.convert("RGB"), (x_left, y))
            d.rectangle([x_left - 1, y - 1, x_left + W, y + H], outline=(90, 90, 96))
            d.text((x_left + 1, y + H + 3), f"real {i + 1}", font=font, fill=(195, 195, 205))
        if i < len(images):
            sheet.paste(images[i].convert("L").convert("RGB"), (x_right, y))
            d.rectangle([x_right - 1, y - 1, x_right + W, y + H], outline=(90, 90, 96))
            d.text((x_right + 1, y + H + 3), labels[i], font=font, fill=(215, 215, 222))

    d.text((10, grid_top - 26), "GENERATED - first 40", font=hfont, fill=(240, 240, 245))
    for i, (im, lab) in enumerate(zip(images, labels)):
        r, c = divmod(i, cols)
        x = 10 + c * tile_w
        y = grid_top + r * tile_h
        sheet.paste(im.convert("L").convert("RGB"), (x, y))
        d.rectangle([x - 1, y - 1, x + W, y + H], outline=(90, 90, 96))
        d.text((x + 1, y + H + 3), lab, font=font, fill=(215, 215, 222))

    sheet.save(out_path, quality=92)
    return sheet


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--out", default=".")
    ap.add_argument("--seed", type=int, default=20251205)
    ap.add_argument("--words", default=str(DEFAULT_WORDS))
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    words = load_words(Path(args.words))
    pairs = pick_pairs(words, args.count, rng)
    assert len(set(pairs)) == len(pairs) == args.count

    np_rng = np.random.default_rng(args.seed + 1)

    lines, lengths = [], []
    fonts_used = {}
    preview_images, preview_labels = [], []

    for i, text in enumerate(pairs):
        assert len(text.split(" ")) == 2
        for w in text.split(" "):
            assert w.isalpha() and w == w.lower() and CYR.match(w)

        fname, fpath, size_range = pick_font(np_rng)
        fonts_used[fname] = fonts_used.get(fname, 0) + 1

        im = render_one(text, np_rng, fpath, size_range)
        rel = f"images/cap_{i:04d}.jpg"
        im.save(out / rel, format="JPEG", quality=int(np_rng.integers(80, 93)))
        lines.append(f"{rel}\t{text}")
        lengths.append(len(text))
        if i < 40:
            preview_images.append(im)
            preview_labels.append(text)

    (out / "labels.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if not args.no_preview and preview_images:
        real_paths = sorted(REAL_LIVE.glob("*.png"))[:12] if REAL_LIVE.exists() else []
        build_preview(preview_images, preview_labels, out / "preview.jpg", real_paths)

    print(f"generated {len(lines)} images in {out}")
    print(f"avg text length: {np.mean(lengths):.2f}  (min {min(lengths)}, max {max(lengths)})")
    print("fonts:", ", ".join(f"{k}={v}" for k, v in sorted(fonts_used.items())))


if __name__ == "__main__":
    main()
