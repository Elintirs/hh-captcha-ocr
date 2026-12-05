"""Один и тот же набор капч через три бэкенда: paddle, ONNX fp32, ONNX int8.

  python src/eval_three.py --ref C:\\hh-captcha-ocr\\paddle_ref \
      --data C:\\hh-captcha-ocr\\testsets\\hh_like_1000 \
      --onnx-fp32 C:\\hh-captcha-ocr\\models\\rec_fp32.onnx \
      --onnx-int8 C:\\hh-captcha-ocr\\models\\rec_int8.onnx \
      --out C:\\hh-captcha-ocr\\models\\three_backends.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--onnx-fp32", type=Path, required=True)
    ap.add_argument("--onnx-int8", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    os.chdir(args.ref)
    sys.path.insert(0, str(args.ref))
    import cv2  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415
    import recognition_model as rm  # noqa: PLC0415
    import recognition_pipeline as rp  # noqa: PLC0415

    rows = [
        line.split("\t")
        for line in (args.data / "labels.tsv").read_text(encoding="utf-8").splitlines()
        if line
    ]
    if args.limit:
        rows = rows[: args.limit]
    images = []
    for name, truth in rows:
        raw = np.frombuffer((args.data / name).read_bytes(), np.uint8)
        images.append((Path(name).name, truth, cv2.imdecode(raw, cv2.IMREAD_COLOR)))

    def onnx_predict(session):
        def predict(
            imgs, constrained=False, width_scale=1.0, batch_size=16, beam_width=0
        ):
            out = []
            for start in range(0, len(imgs), batch_size):
                x = np.stack(
                    [
                        rm.preprocess(im, width_scale)
                        for im in imgs[start : start + batch_size]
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

    original = rm.predict
    results = {}
    rec = rp.Recognizer(None, "cpu")  # модели paddle строятся один раз
    backends = [("paddle", None)]
    for name, path in (("onnx_fp32", args.onnx_fp32), ("onnx_int8", args.onnx_int8)):
        backends.append(
            (name, ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]))
        )

    for name, session in backends:
        if session is None:
            rm.predict = original
        else:
            predict = onnx_predict(session)
            rm.predict = lambda _m, imgs, *a, _p=predict, **kw: _p(imgs, *a, **kw)
        preds, times = {}, []
        for fname, _truth, img in images:
            t = time.perf_counter()
            ((text, score),) = rec.predict([img])
            times.append((time.perf_counter() - t) * 1000)
            preds[fname] = text.strip()
        times.sort()
        ok = sum(preds[f] == t for f, t, _ in images)
        results[name] = {
            "correct": ok,
            "total": len(images),
            "accuracy": ok / len(images),
            "p50_ms": round(times[len(times) // 2], 1),
            "p95_ms": round(times[int(len(times) * 0.95)], 1),
            "preds": preds,
        }
        print(
            f"{name}: {ok}/{len(images)} = {ok / len(images):.1%}, "
            f"p50 {results[name]['p50_ms']} мс, p95 {results[name]['p95_ms']} мс",
            flush=True,
        )

    rm.predict = original

    names = list(results)
    print("\nпопарные расхождения:")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            diff = [
                f
                for f in results[a]["preds"]
                if results[a]["preds"][f] != results[b]["preds"][f]
            ]
            truth = {f: t for f, t, _ in images}
            a_ok = sum(results[a]["preds"][f] == truth[f] for f in diff)
            b_ok = sum(results[b]["preds"][f] == truth[f] for f in diff)
            print(
                f"  {a} vs {b}: {len(diff)} картинок, {a} прав {a_ok}, {b} прав {b_ok}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                n: {k: v for k, v in r.items() if k != "preds"} | {"preds": r["preds"]}
                for n, r in results.items()
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nсохранил предсказания: {args.out}")


if __name__ == "__main__":
    main()
