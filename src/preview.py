"""Быстрый визуальный контроль: синтетика рядом с реальными капчами."""

import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import gen  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WORDS = (ROOT / "data/words_ru.txt").read_text(encoding="utf-8").split()


def sample_text(rng):
    while True:
        a, b = rng.choice(WORDS), rng.choice(WORDS)
        text = f"{a} {b}"
        if 10 <= len(text) <= 20:
            return text


def main(n=12, out="preview.jpg"):
    fonts = gen.available_fonts()
    rng = random.Random(7)
    real = sorted((ROOT / "data/real").glob("*.jpg"))[:n]
    rows = (n + 2) // 3
    sheet = Image.new("RGB", (3 * 260 + 20, rows * 115 * 2 + 40), "#e8e4de")
    draw = ImageDraw.Draw(sheet)
    for i, path in enumerate(real):
        sheet.paste(
            Image.open(path).convert("RGB"), (10 + (i % 3) * 260, 20 + (i // 3) * 115)
        )
        draw.text(
            (10 + (i % 3) * 260, 20 + (i // 3) * 115 + 92), path.stem, fill="black"
        )
    for i in range(n):
        text = sample_text(rng)
        img, _, _ = gen.generate_sample(text, fonts, rng)
        x, y = 10 + (i % 3) * 260, 20 + (i // 3) * 115
        sheet.paste(img.convert("RGB"), (x, y + rows * 115 + 20))
        draw.text((x, y + rows * 115 + 112), text, fill="black")
    sheet.save(out, quality=95)
    print(out)


if __name__ == "__main__":
    main(*[int(a) if a.isdigit() else a for a in sys.argv[1:]])
