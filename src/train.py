"""Обучение CRNN на синтетике, контроль по синтетике и реальным капчам."""

from __future__ import annotations

import argparse
import json
import random as _random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent))
from model import CHARSET, CRNN, IMG_H, IMG_W, ctc_greedy, load_image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CHAR2IDX = {c: i for i, c in enumerate(CHARSET)}
_R = _random.Random()


def augment(a: np.ndarray) -> np.ndarray:
    """Масштаб/поворот/яркость/шум: реальные капчи чуть мельче синтетики
    и сняты другим JPEG-ом, модель не должна зависеть от этих мелочей."""
    from PIL import Image, ImageFilter

    im = Image.fromarray(a)
    w, h = im.size
    s = _R.uniform(0.86, 1.14)
    im2 = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.BILINEAR)
    ang = _R.uniform(-2.5, 2.5)
    if abs(ang) > 0.3:
        im2 = im2.rotate(ang, Image.Resampling.BILINEAR, expand=False)
    canvas = Image.new("L", (w, h), int(np.mean(a)))
    canvas.paste(
        im2,
        (
            (w - im2.width) // 2 + _R.randint(-6, 6),
            (h - im2.height) // 2 + _R.randint(-4, 4),
        ),
    )
    out = np.asarray(canvas, dtype=np.float32) * _R.uniform(0.9, 1.1)
    out += _R.uniform(-12, 12)
    if _R.random() < 0.3:
        out += np.random.normal(0, _R.uniform(1, 4), out.shape)
    if _R.random() < 0.15:
        out = np.asarray(
            Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(_R.uniform(0.3, 0.8))
            ),
            dtype=np.float32,
        )
    return np.clip(out, 0, 255).astype(np.uint8)


class Syn(Dataset):
    def __init__(self, folder: Path, indices=None):
        self.folder = Path(folder)
        self.images = np.load(self.folder / "images.npy", mmap_mode="r")
        texts = (self.folder / "labels.tsv").read_text(encoding="utf-8").split("\n")
        self.texts = [t for t in texts if t]
        assert len(self.texts) == self.images.shape[0], "labels и images не совпадают"
        self.indices = np.arange(self.images.shape[0]) if indices is None else indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = int(self.indices[i])
        from PIL import Image as _I

        raw = augment(np.asarray(self.images[j]))
        a = (
            np.asarray(
                _I.fromarray(raw).resize((IMG_W, IMG_H), _I.Resampling.BILINEAR),
                dtype=np.float32,
            )
            / 255.0
        )
        a = (a - 0.5) / 0.5
        text = self.texts[j]
        target = torch.tensor([CHAR2IDX[c] for c in text], dtype=torch.long)
        return torch.from_numpy(a)[None], target, text


def collate(batch):
    xs = torch.stack([b[0] for b in batch])
    targets = torch.cat([b[1] for b in batch])
    lengths = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    return xs, targets, lengths, [b[2] for b in batch]


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, list[tuple[str, str]]]:
    model.eval()
    good = total = 0
    pairs = []
    for xs, _, _, texts in loader:
        logits = model(xs.to(device)).cpu()
        preds = ctc_greedy(logits)
        for p, t in zip(preds, texts, strict=True):
            good += p == t
            total += 1
            pairs.append((t, p))
    return good / max(total, 1), pairs


class Real(torch.utils.data.Dataset):
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        rows = [
            r.split("\t")
            for r in (self.folder / "labels.tsv")
            .read_text(encoding="utf-8")
            .splitlines()
            if r
        ]
        self.items = [(self.folder / a, b) for a, b in rows]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, text = self.items[i]
        target = torch.tensor([CHAR2IDX[c] for c in text], dtype=torch.long)
        return load_image(path)[0], target, text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ROOT / "data/syn_train")
    ap.add_argument("--val", type=Path, default=ROOT / "data/syn_val")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/base")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="только для быстрой проверки")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast на CUDA")
    args = ap.parse_args()

    if args.device != "auto":
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("device:", device, flush=True)
    torch.manual_seed(0)

    train_ds = Syn(args.train)
    if args.limit:
        train_ds = Syn(args.train, np.arange(min(args.limit, len(train_ds))))
    train = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
        collate_fn=collate,
        persistent_workers=args.workers > 0,
    )
    val_syn = DataLoader(
        Syn(args.val), batch_size=args.batch, num_workers=2, collate_fn=collate
    )
    real = DataLoader(
        Real(ROOT / "data/real"), batch_size=32, num_workers=0, collate_fn=collate
    )

    model = CRNN(hidden=args.hidden).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(train)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr * 3, total_steps=steps, pct_start=0.1
    )
    ctc = nn.CTCLoss(blank=len(CHARSET), zero_infinity=True)

    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "log.txt", "a", encoding="utf-8")
    best = 0.0
    best_real = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for i, (xs, targets, lengths, _) in enumerate(train):
            xs = xs.to(device)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=args.amp and device.type == "cuda"
            ):
                logits = model(xs).float()
            lp = logits.log_softmax(-1).transpose(0, 1)  # T,N,C
            loss = ctc(
                lp,
                targets,
                torch.full((xs.size(0),), lp.size(0), dtype=torch.long),
                lengths,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            running += loss.item()
            if (i + 1) % 50 == 0:
                print(
                    f"  ep{epoch} {i + 1}/{len(train)} loss={running / (i + 1):.4f} "
                    f"{(time.time() - t0) / (i + 1) * 1000:.0f} ms/batch",
                    flush=True,
                )
        acc_syn, _ = evaluate(model, val_syn, device)
        if len(real):
            acc_real, pairs = evaluate(model, real, device)
        else:
            acc_real, pairs = float("nan"), []
        msg = (
            f"epoch {epoch}: loss={running / len(train):.4f} syn={acc_syn:.3f} "
            f"real={acc_real:.3f} ({sum(p == t for t, p in pairs)}/{len(pairs)}) "
            f"{time.time() - t0:.0f}s"
        )
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()
        if acc_real >= best_real:
            best_real = acc_real
            torch.save(
                {
                    "model": model.state_dict(),
                    "hidden": args.hidden,
                    "epoch": epoch,
                    "syn_acc": acc_syn,
                    "real_acc": acc_real,
                },
                args.out / "best_real.pt",
            )
        if acc_syn > best:
            best = acc_syn
            torch.save(
                {
                    "model": model.state_dict(),
                    "hidden": args.hidden,
                    "epoch": epoch,
                    "syn_acc": acc_syn,
                    "real_acc": acc_real,
                },
                args.out / "best.pt",
            )
            (args.out / "real_errors.txt").write_text(
                "\n".join(f"{t}\t->\t{p}" for t, p in pairs if t != p), encoding="utf-8"
            )
    json.dump(
        {"params": n_params, "syn_acc": best}, open(args.out / "summary.json", "w")
    )


if __name__ == "__main__":
    main()
