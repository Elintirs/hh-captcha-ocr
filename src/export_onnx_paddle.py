"""Экспорт распознавателя в ONNX (fp32) и int8, с проверкой на реальных капчах.

Paddle остаётся исходником: .pdparams не трогаем, fp32 ONNX тоже сохраняем.
Запуск на ПК:

  python export_onnx_paddle.py --ref C:\\hh-captcha-ocr\\paddle_ref \
      --out C:\\hh-captcha-ocr\\models --real C:\\hh-captcha-ocr\\data\\real
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def export(ref: Path, out: Path) -> tuple[Path, Path]:
    os.chdir(ref)
    sys.path.insert(0, str(ref))
    import paddle  # noqa: PLC0415
    import recognition_model as rm  # noqa: PLC0415

    weights = ref / "experiments/recognition_v2/balanced_training/best.pdparams"
    model = rm.build(str(weights))

    class Wrapper(paddle.nn.Layer):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return rm.forward(self.inner, x)

    wrapper = Wrapper(model)
    wrapper.eval()
    jit_dir = out / "rec_jit"
    jit_dir.mkdir(parents=True, exist_ok=True)
    paddle.jit.save(
        wrapper,
        str(jit_dir / "model"),
        input_spec=[paddle.static.InputSpec([None, 3, 48, 320], "float32")],
    )

    fp32 = out / "rec_fp32.onnx"
    # Paddle 3.x сохраняет PIR-модель как model.json, старый формат — model.pdmodel
    model_file = next(
        f for f in (jit_dir / "model.json", jit_dir / "model.pdmodel") if f.exists()
    )
    params_file = jit_dir / "model.pdiparams"
    import paddle2onnx  # noqa: PLC0415

    if hasattr(paddle2onnx, "export"):  # 2.x
        result = paddle2onnx.export(
            str(model_file),
            str(params_file),
            save_file=str(fp32),
            opset_version=13,
            enable_onnx_checker=True,
        )
        if isinstance(result, (bytes, bytearray)) and not fp32.exists():
            fp32.write_bytes(result)
    else:  # 1.x
        fp32.write_bytes(
            paddle2onnx.command.c_paddle_to_onnx(
                model_file=str(model_file),
                params_file=str(params_file),
                opset_version=13,
                enable_onnx_checker=True,
            )
        )
    return fp32, weights


def quantize(fp32: Path, out: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: PLC0415

    int8 = out / "rec_int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    return int8


def make_predict_onnx(session):
    """Копия rm.predict, но инференс через onnxruntime."""
    import recognition_model as rm  # noqa: PLC0415

    def predict(
        images, constrained=False, width_scale=1.0, batch_size=16, beam_width=0
    ):
        result = []
        for start in range(0, len(images), batch_size):
            x = np.stack(
                [
                    rm.preprocess(im, width_scale)
                    for im in images[start : start + batch_size]
                ]
            )
            probs = session.run(None, {session.get_inputs()[0].name: x})[0]
            result.extend(
                (
                    rm.decode_beam(p, beam_width)
                    if beam_width
                    else rm.decode(p, constrained)
                )
                for p in probs
            )
        return result

    return predict


def evaluate(ref: Path, real: Path, session) -> tuple[int, list[float], list]:
    os.chdir(ref)
    sys.path.insert(0, str(ref))
    import cv2  # noqa: PLC0415
    import recognition_model as rm  # noqa: PLC0415
    import recognition_pipeline as rp  # noqa: PLC0415

    original = rm.predict
    predict = make_predict_onnx(session)
    rec = rp.Recognizer(None, "cpu")
    # подменяем только инференс: выпрямление, кропы и декодирование остаются
    rm.predict = lambda model, images, *args, **kw: predict(images, *args, **kw)
    rows = [
        line.split("\t")
        for line in (real / "labels.tsv").read_text(encoding="utf-8").splitlines()
        if line
    ]
    ok, times, fails = 0, [], []
    try:
        for name, truth in rows:
            raw = np.frombuffer((real / name).read_bytes(), np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            t = time.perf_counter()
            ((text, score),) = rec.predict([img])
            times.append((time.perf_counter() - t) * 1000)
            good = text.strip() == truth.strip()
            ok += good
            if not good:
                fails.append((name, truth, text))
    finally:
        rm.predict = original
    return ok, times, fails


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--real", type=Path, required=True)
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    fp32 = args.out / "rec_fp32.onnx"
    if not args.skip_export:
        fp32, weights = export(args.ref, args.out)
        print(
            f"fp32: {fp32} {fp32.stat().st_size / 1e6:.1f} MB "
            f"(исходный .pdparams {weights.stat().st_size / 1e6:.1f} MB)"
        )
    int8 = quantize(fp32, args.out)
    print(f"int8: {int8} {int8.stat().st_size / 1e6:.1f} MB")

    import onnxruntime as ort

    report = {}
    for name, path in (("fp32", fp32), ("int8", int8)):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        ok, times, fails = evaluate(args.ref, args.real, sess)
        times.sort()
        report[name] = {
            "correct": ok,
            "total": len(times),
            "p50_ms": round(times[len(times) // 2], 1),
            "p95_ms": round(times[int(len(times) * 0.95)], 1),
            "errors": [{"file": f, "truth": t, "got": g} for f, t, g in fails],
        }
        print(
            f"{name}: {ok}/{len(times)} = {ok / len(times):.1%}, "
            f"p50 {report[name]['p50_ms']} мс, p95 {report[name]['p95_ms']} мс"
        )
    (args.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
