"""Продовый инференс: только numpy + onnxruntime + pillow.

from ocr import CaptchaOCR
ocr = CaptchaOCR('models/hh_captcha.onnx')
text, conf = ocr.recognize(png_bytes)
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

CHARSET = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя "
BLANK = len(CHARSET)
IMG_W, IMG_H = 256, 64


def _preprocess(data: bytes | str | Path) -> np.ndarray:
    src = io.BytesIO(data) if isinstance(data, bytes) else data
    im = Image.open(src).convert("L").resize((IMG_W, IMG_H), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    return ((a - 0.5) / 0.5)[None, None]


class CaptchaOCR:
    def __init__(self, model_path: str | Path, threads: int = 2):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(
            str(model_path), opts, providers=["CPUExecutionProvider"]
        )
        self.input = self.sess.get_inputs()[0].name

    def recognize(self, image: bytes | str | Path) -> tuple[str, float]:
        logits = self.sess.run(None, {self.input: _preprocess(image)})[0][0]
        probs = logits - logits.max(-1, keepdims=True)
        probs = np.exp(probs) / np.exp(probs).sum(-1, keepdims=True)
        idx = logits.argmax(-1)
        chars, confs, prev = [], [], None
        for t, i in enumerate(idx):
            if i != prev and i != BLANK:
                chars.append(CHARSET[int(i)])
                confs.append(float(probs[t, i]))
            prev = i
        text = "".join(chars)
        conf = float(np.exp(np.mean(np.log(np.maximum(confs, 1e-6))))) if confs else 0.0
        return text, conf


if __name__ == "__main__":
    import sys
    import time

    ocr = CaptchaOCR(sys.argv[1] if len(sys.argv) > 1 else "models/hh_captcha.onnx")
    for path in sys.argv[2:]:
        t = time.perf_counter()
        text, conf = ocr.recognize(path)
        print(
            f"{path}: {text!r} conf={conf:.3f} {(time.perf_counter() - t) * 1000:.1f} ms"
        )
