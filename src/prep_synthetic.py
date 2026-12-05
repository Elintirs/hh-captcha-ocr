"""Генерация синтетического датасета в memmap (n, 90, 250) uint8 + labels.tsv.

Запуск:
  python src/prep_synthetic.py --count 60000 --seed 1 --out data/syn_train
  python src/prep_synthetic.py --count 3000 --seed 2 --out data/syn_val --holdout data/syn_train/words.txt
"""

from __future__ import annotations

import argparse
import io
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import gen  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WORDS = (ROOT / "data/words_ru.txt").read_text(encoding="utf-8").split()
FONTS = gen.available_fonts()


def make_text(rng: random.Random, holdout: set[str] | None) -> str:
    pool = WORDS
    while True:
        a = rng.choice(pool)
        b = rng.choice(pool)
        if holdout and (a in holdout or b in holdout):
            continue
        text = f"{a} {b}"
        if 10 <= len(text) <= 19:
            return text


def render(args):
    idx, text, seed = args
    rng = random.Random(seed)
    img, _, _ = gen.generate_sample(text, FONTS, rng)
    # Иногда пережимаем в JPEG: реальные капчи приходят ещё и через Telegram.
    if rng.random() < 0.35:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(70, 92))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return idx, np.asarray(img.convert("L"), dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--holdout", type=Path, help="words.txt, слова которого нельзя брать"
    )
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    holdout = (
        set(args.holdout.read_text(encoding="utf-8").split()) if args.holdout else None
    )
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    texts = [make_text(rng, holdout) for _ in range(args.count)]
    seeds = [rng.getrandbits(63) for _ in range(args.count)]

    arr = np.lib.format.open_memmap(
        args.out / "images.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(args.count, gen.FINAL_H, gen.FINAL_W),
    )
    jobs = [(i, texts[i], seeds[i]) for i in range(args.count)]
    with Pool(args.workers) as pool:
        for done, (idx, img) in enumerate(
            pool.imap_unordered(render, jobs, chunksize=32), 1
        ):
            arr[idx] = img
            if done % 2000 == 0:
                print(f"{done}/{args.count}", flush=True)
    arr.flush()
    (args.out / "labels.tsv").write_text("\n".join(texts) + "\n", encoding="utf-8")
    used = sorted({w for t in texts for w in t.split()})
    (args.out / "words.txt").write_text("\n".join(used) + "\n", encoding="utf-8")
    print(f"saved {args.count} -> {args.out}")


if __name__ == "__main__":
    main()
