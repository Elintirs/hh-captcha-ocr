"""Экспорт чекпойнта в ONNX (fp32) и int8-вариант + проверка паритета.

python src/export_onnx.py runs/base/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from model import CRNN  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--quantize", action="store_true")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = CRNN(hidden=ckpt.get("hidden", 192)).eval()
    model.load_state_dict(ckpt["model"])
    out = args.out or args.checkpoint.with_suffix(".onnx")
    dummy = torch.zeros(1, 1, 64, 256)
    torch.onnx.export(
        model,
        dummy,
        str(out),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"{out} {out.stat().st_size / 1e6:.1f} MB")

    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime не установлен — паритет не проверен")
        return
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    x = torch.randn(2, 1, 64, 256).numpy()
    ref = model(torch.from_numpy(x)).detach().numpy()
    got = sess.run(None, {"image": x})[0]
    print(f"паритет: max|diff| = {np.abs(ref - got).max():.2e}")

    if args.quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q = out.with_name(out.stem + "_int8.onnx")
        quantize_dynamic(str(out), str(q), weight_type=QuantType.QInt8)
        print(f"{q} {q.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
