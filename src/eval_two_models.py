"""Сравнение двух ONNX-моделей распознавания на одном наборе капч.

Гоняет полный пайплайн (выпрямление, кропы, выбор варианта) с инференсом
через onnxruntime и печатает точность, скорость и расхождения между версиями.

  python src/eval_two_models.py \
      --ref C:\\hh-captcha-ocr\\paddle_ref \
      --data C:\\hh-captcha-ocr\\testsets\\hh_like_1000 \
      --model fp32=C:\\hh-captcha-ocr\\models\\rec_fp32.onnx \
      --model int8=C:\\hh-captcha-ocr\\models\\rec_int8.onnx
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def load_pipeline(ref: Path):
    os.chdir(ref)
    sys.path.insert(0, str(ref))
    import cv2  # noqa: PLC0415
    import recognition_model as rm  # noqa: PLC0415
    import recognition_pipeline as rp  # noqa: PLC0415

    return cv2, rm, rp


def onnx_predict_factory(rm, session):
    def predict(
        images, constrained=False, width_scale=1.0, batch_size=16, beam_width=0
    ):
        out = []
        for start in range(0, len(images), batch_size):
            x = np.stack(
                [
                    rm.preprocess(im, width_scale)
                    for im in images[start : start + batch_size]
                ]
            )
            probs = session.run(None, {session.get_inputs()[0].name: x})[0]
            out.extend(
                (
                    rm.decode_beam(p, beam_width)
                    if beam_width
                    else rm.decode(p, constrained)
                )
                for p in probs
            )
        return out

    return predict


def run(ref: Path, data: Path, model: Path, limit: int | None):
    cv2, rm, rp = load_pipeline(ref)
    import onnxruntime as ort  # noqa: PLC0415

    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    original = rm.predict
    rm.predict = lambda _model, images, *a, **kw: onnx_predict_factory(rm, session)(
        images, *a, **kw
    )
    recognizer = rp.Recognizer(None, "cpu")
    rows = [
        line.split("\t")
        for line in (data / "labels.tsv").read_text(encoding="utf-8").splitlines()
        if line
    ]
    if limit:
        rows = rows[:limit]
    preds, times = {}, []
    try:
        for name, truth in rows:
            raw = np.frombuffer((data / name).read_bytes(), np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            t = time.perf_counter()
            ((text, score),) = recognizer.predict([img])
            times.append((time.perf_counter() - t) * 1000)
            preds[Path(name).name] = (text.strip(), score, truth.strip())
    finally:
        rm.predict = original
    return preds, times


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", action="append", required=True, help="имя=путь к onnx")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()

    results = {}
    for spec in args.model:
        name, path = spec.split("=", 1)
        preds, times = run(args.ref, args.data, Path(path), args.limit)
        ok = sum(p[0] == p[2] for p in preds.values())
        times.sort()
        results[name] = {
            "accuracy": ok / len(preds),
            "correct": ok,
            "total": len(preds),
            "p50_ms": round(times[len(times) // 2], 1),
            "p95_ms": round(times[int(len(times) * 0.95)], 1),
            "preds": preds,
        }
        print(
            f"{name}: {ok}/{len(preds)} = {ok / len(preds):.1%}, "
            f"p50 {results[name]['p50_ms']} мс, p95 {results[name]['p95_ms']} мс",
            flush=True,
        )

    names = list(results)
    if len(names) == 2:
        a, b = names
        diff = [
            k
            for k in results[a]["preds"]
            if results[a]["preds"][k][0] != results[b]["preds"][k][0]
        ]
        better_a = sum(
            results[a]["preds"][k][0] == results[a]["preds"][k][2] for k in diff
        )
        better_b = sum(
            results[b]["preds"][k][0] == results[b]["preds"][k][2] for k in diff
        )
        print(
            f"\nрасходятся на {len(diff)} из {len(results[a]['preds'])} картинок: "
            f"{a} права в {better_a}, {b} права в {better_b}"
        )
        for k in diff[:10]:
            t = results[a]["preds"][k][2]
            print(
                f"  {k}: правда {t!r} | {a} {results[a]['preds'][k][0]!r} | {b} {results[b]['preds'][k][0]!r}"
            )

    if args.report:
        clean = {
            n: {k: v for k, v in r.items() if k != "preds"}
            | {
                "errors": [
                    {"file": f, "truth": p[2], "got": p[0]}
                    for f, p in r["preds"].items()
                    if p[0] != p[2]
                ][:50]
            }
            for n, r in results.items()
        }
        args.report.write_text(
            json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
