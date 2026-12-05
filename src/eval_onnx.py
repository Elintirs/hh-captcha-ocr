"""Точность и задержка продового ONNX-пути (numpy + onnxruntime + pillow).

python src/eval_onnx.py models/hh_captcha.onnx
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval import levenshtein  # noqa: E402
from ocr import CaptchaOCR  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--data", type=Path, default=ROOT / "data/real")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    ocr = CaptchaOCR(args.model, threads=args.threads)
    rows = [
        r.split("\t")
        for r in (args.data / "labels.tsv").read_text(encoding="utf-8").splitlines()
        if r
    ]
    results, times = [], []
    for name, truth in rows:
        t = time.perf_counter()
        text, conf = ocr.recognize(args.data / name)
        times.append((time.perf_counter() - t) * 1000)
        results.append((name, truth, text, conf, truth == text))

    ok = sum(r[4] for r in results)
    cer = sum(levenshtein(t, p) for _, t, p, _, _ in results) / sum(
        len(t) for _, t, _, _, _ in results
    )
    times.sort()
    print(
        f"{ok}/{len(results)} = {ok / len(results):.1%}, CER={cer:.2%}, "
        f"латентность p50={times[len(times) // 2]:.1f} мс, p95={times[int(len(times) * 0.95)]:.1f} мс"
    )
    for name, t, p, c, good in sorted(results):
        if not good:
            print(f"FAIL {name:14s} conf={c:.2f}  {t!r} -> {p!r}")


if __name__ == "__main__":
    main()
