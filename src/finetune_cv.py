"""Проверка потолка: дообучение на части реальных капч, оценка на отложенных.

Отвечает на вопрос «модель вообще способна выучить реальный стиль?» —
до того, как гонять часы синтетики.

  python src/finetune_cv.py runs/base/best.pt --folds 5 --steps 200
"""

from __future__ import annotations

import argparse
import io
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from model import CHARSET, CRNN, ctc_greedy, load_image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CHAR2IDX = {c: i for i, c in enumerate(CHARSET)}
R = random.Random(0)


def augment(im: Image.Image) -> Image.Image:
    w, h = im.size
    s = R.uniform(0.85, 1.15)
    im = im.resize((int(w * s), int(h * s)), Image.Resampling.BILINEAR)
    if R.random() < 0.5:
        im = im.rotate(R.uniform(-4, 4), Image.Resampling.BILINEAR, expand=False)
    canvas = Image.new("L", (w, h), int(np.asarray(im, dtype=np.float32).mean()))
    canvas.paste(
        im,
        (
            (w - im.width) // 2 + R.randint(-8, 8),
            (h - im.height) // 2 + R.randint(-6, 6),
        ),
    )
    a = np.asarray(canvas, dtype=np.float32) * R.uniform(0.85, 1.15) + R.uniform(
        -15, 15
    )
    if R.random() < 0.4:
        a += np.random.normal(0, R.uniform(1, 6), a.shape)
    if R.random() < 0.3:
        a = np.asarray(
            Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(R.uniform(0.3, 1.2))
            ),
            dtype=np.float32,
        )
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def batch(items, device):
    xs, ys, lens = [], [], []
    for path, text in items:
        im = augment(Image.open(path).convert("L"))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        xs.append(load_image(buf.getvalue())[0])
        ys.append([CHAR2IDX[c] for c in text])
        lens.append(len(text))
    flat = [i for row in ys for i in row]
    return (
        torch.stack(xs).to(device),
        torch.tensor(flat, dtype=torch.long, device=device),
        torch.tensor(lens, dtype=torch.long, device=device),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    rows = [
        r.split("\t")
        for r in (ROOT / "data/real/labels.tsv")
        .read_text(encoding="utf-8")
        .splitlines()
        if r
    ]
    items = [(ROOT / "data/real" / a, b) for a, b in rows]
    idx = list(range(len(items)))
    random.Random(1).shuffle(idx)
    folds = [idx[i :: args.folds] for i in range(args.folds)]

    total_ok = total = 0
    for k, held in enumerate(folds):
        train_items = [items[i] for i in idx if i not in held]
        test_items = [items[i] for i in held]
        model = CRNN(hidden=ck["hidden"]).to(device)
        model.load_state_dict(ck["model"])
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        ctc = nn.CTCLoss(blank=len(CHARSET), zero_infinity=True)
        model.train()
        for _ in range(args.steps):
            xs, ys, lens = batch(train_items, device)
            logits = model(xs)
            lp = logits.log_softmax(-1).transpose(0, 1)
            loss = ctc(
                lp, ys, torch.full((xs.size(0),), lp.size(0), dtype=torch.long), lens
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        ok = 0
        with torch.no_grad():
            for path, text in test_items:
                pred = ctc_greedy(model(load_image(path).to(device)))[0]
                ok += pred == text
        total_ok += ok
        total += len(test_items)
        print(
            f"фолд {k + 1}: {ok}/{len(test_items)}  loss={loss.item():.3f}", flush=True
        )

    print(f"итого после дообучения: {total_ok}/{total} = {total_ok / total:.1%}")


if __name__ == "__main__":
    main()
