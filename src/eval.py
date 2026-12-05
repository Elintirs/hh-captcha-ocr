"""Оценка чекпойнта на реальных капчах: точность, CER, покрытие по порогу.

python src/eval.py runs/base/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from model import CHARSET, CRNN, ctc_greedy, load_image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@torch.no_grad()
def predict(model, tensor):
    logits = model(tensor[None])[0]
    probs = logits.softmax(-1)
    text = ctc_greedy(logits[None])[0]
    # уверенность = средняя вероятность по символам жадного пути
    idx = logits.argmax(-1).tolist()
    confs, prev = [], None
    for t, i in enumerate(idx):
        if i != prev and i != len(CHARSET):
            confs.append(probs[t, i].item())
        prev = i
    return text, (float(np.prod(confs)) ** (1 / max(len(confs), 1)) if confs else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--data", type=Path, default=ROOT / "data/real")
    ap.add_argument("--show-all", action="store_true")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = CRNN(hidden=ckpt.get("hidden", 192))
    model.load_state_dict(ckpt["model"])
    model.eval()

    rows = [
        r.split("\t")
        for r in (args.data / "labels.tsv").read_text(encoding="utf-8").splitlines()
        if r
    ]
    results = []
    for name, truth in rows:
        text, conf = predict(model, load_image(args.data / name)[0])
        results.append((name, truth, text, conf, truth == text))

    ok = sum(r[4] for r in results)
    cer = sum(levenshtein(t, p) for _, t, p, _, _ in results) / sum(
        len(t) for _, t, _, _, _ in results
    )
    print(
        f"\n{ok}/{len(results)} = {ok / len(results):.1%} точных совпадений, CER={cer:.2%}\n"
    )
    for name, t, p, c, good in sorted(results):
        if args.show_all or not good:
            print(
                f"{'ok  ' if good else 'FAIL'} {name:14s} conf={c:.2f}  {t!r} -> {p!r}"
            )

    print("\nпорог уверенности -> сколько капч решаем сами и как часто при этом правы:")
    for thr in (0.9, 0.95, 0.97, 0.98, 0.99):
        kept = [r for r in results if r[3] >= thr]
        if not kept:
            print(f"  >= {thr}: 0/{len(results)}")
            continue
        prec = sum(r[4] for r in kept) / len(kept)
        print(
            f"  >= {thr}: покрытие {len(kept)}/{len(results)} ({len(kept) / len(results):.0%}), "
            f"precision {prec:.0%}"
        )


if __name__ == "__main__":
    main()
