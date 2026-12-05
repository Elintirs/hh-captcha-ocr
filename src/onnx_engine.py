"""Инференс распознавателя капчи через onnxruntime — без paddle.

Повторяет пайплайн из hh-ru-captcha (выпрямление дуги, варианты кропа,
выбор ответа по уверенности), но модель читается из ONNX. Выпрямление и
кропы импортируются из сохранённой копии репозитория (--ref): там только
cv2 и numpy, paddle не нужен.

  from onnx_engine import OnnxRecognizer
  rec = OnnxRecognizer(ref=Path('paddle_ref'), model=Path('models/rec_fp32.onnx'))
  [(text, score)] = rec.predict([bgr_image])
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

RUSSIAN = " абвгдеёжзийклмнопрстуфхцчшщъыьэюя"


class OnnxRecognizer:
    def __init__(
        self, ref: Path, model: Path, config: Path | None = None, threads: int = 2
    ):
        self.ref = Path(ref).resolve()
        self.config_path = (
            Path(config)
            if config
            else (self.ref / "experiments/recognition_v2/frozen_config.json")
        )
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))

        # модули репозитория: там только cv2/numpy
        sys.path.insert(0, str(self.ref))
        import recognition_transforms as tr  # noqa: PLC0415
        from rectifier import rectify_image  # noqa: PLC0415

        self.tr = tr
        self.rectify_image = rectify_image

        keys = (
            self.ref / "PaddleOCR/models/eslav_PP-OCRv5_mobile_rec_infer"
            "/eslav_PP-OCRv5_mobile_rec_infer/ppocr_keys.txt"
        )
        self.chars = ["blank"] + keys.read_text(encoding="utf-8").splitlines() + [" "]

        import onnxruntime as ort  # noqa: PLC0415

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(model), opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    # ---- препроцессинг и декодирование ---------------------------------
    def _preprocess(
        self, image: np.ndarray, width_scale: float = 1.0, height: int = 48
    ) -> np.ndarray:
        width = min(
            320, max(8, round(height * image.shape[1] / image.shape[0] * width_scale))
        )
        resized = cv2.resize(image, (width, height)).astype("float32") / 127.5 - 1
        out = np.zeros((3, height, 320), dtype="float32")
        out[:, :, :width] = resized.transpose(2, 0, 1)
        return out

    def _char_probs(self, probs: np.ndarray, constrained: bool = False):
        probs = np.asarray(probs)
        if constrained:
            chars = ["blank"] + list(RUSSIAN)
            q = np.zeros((probs.shape[0], len(chars)), dtype="float32")
            q[:, 0] = probs[:, 0]
            for j, ch in enumerate(self.chars[1:], 1):
                lower = ch.casefold()
                if lower in RUSSIAN and len(lower) == 1:
                    q[:, chars.index(lower)] += probs[:, j]
            probs = q
        else:
            chars = self.chars
        return probs, chars

    def _decode(self, probs: np.ndarray, constrained: bool = False):
        probs, chars = self._char_probs(probs, constrained)
        indices = probs.argmax(axis=1)
        selected = (indices != 0) & np.r_[True, indices[1:] != indices[:-1]]
        text = "".join(chars[i] for i in indices[selected])
        confidence = (
            float(probs[np.where(selected)[0], indices[selected]].mean())
            if selected.any()
            else 0.0
        )
        return " ".join(text.casefold().split()), confidence

    def _decode_beam(self, probs: np.ndarray, beam_width: int = 8, top_k: int = 4):
        probs, chars = self._char_probs(probs, True)
        logp = np.log(np.maximum(probs, 1e-12))
        beams = {(): (0.0, float("-inf"))}
        add = lambda a, b: float(np.logaddexp(a, b))  # noqa: E731
        for frame in logp:
            indices = set(np.argsort(frame)[-top_k:].tolist()) | {0}
            nxt: dict[Any, tuple[float, float]] = {}

            def update(prefix, blank=None, nonblank=None, nxt=nxt):
                pb, pn = nxt.get(prefix, (float("-inf"), float("-inf")))
                nxt[prefix] = (
                    add(pb, blank) if blank is not None else pb,
                    add(pn, nonblank) if nonblank is not None else pn,
                )

            for prefix, (pb, pn) in beams.items():
                total = add(pb, pn)
                update(prefix, blank=total + float(frame[0]))
                for c in indices - {0}:
                    value = float(frame[c])
                    if prefix and c == prefix[-1]:
                        update(prefix, nonblank=pn + value)
                        update(prefix + (c,), nonblank=pb + value)
                    else:
                        update(prefix + (c,), nonblank=total + value)
            beams = dict(
                sorted(nxt.items(), key=lambda kv: add(*kv[1]), reverse=True)[
                    :beam_width
                ]
            )
        prefix, states = max(beams.items(), key=lambda kv: add(*kv[1]))
        text = " ".join("".join(chars[i] for i in prefix).split())
        score = float(np.exp(min(0.0, add(*states) / max(1, len(prefix)))))
        return text, score

    def _predict_batch(
        self, images, constrained=False, width_scale=1.0, batch_size=16, beam_width=0
    ):
        result = []
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            x = np.stack([self._preprocess(im, width_scale) for im in batch])
            probs = self.session.run(None, {self.input_name: x})[0]
            result.extend(
                (
                    self._decode_beam(p, beam_width)
                    if beam_width
                    else self._decode(p, constrained)
                )
                for p in probs
            )
        return result

    # ---- пайплайн ------------------------------------------------------
    def _choose(self, candidates, policy):
        method = policy.get("method", "confidence")
        word_bonus = policy.get("word_bonus", 0.0)

        def quality(c):
            return c[1] + word_bonus * (len(c[0].split()) == 2)

        if method == "confidence":
            return max(candidates, key=quality)
        if method == "vote":
            totals = defaultdict(float)
            for text, score in candidates:
                totals[text] += max(0.01, score)
            best = max(
                totals,
                key=lambda t: (
                    totals[t],
                    max(quality(c) for c in candidates if c[0] == t),
                ),
            )
            return max((c for c in candidates if c[0] == best), key=quality)
        if method == "longest_close":
            floor = max(quality(c) for c in candidates) - policy.get("tolerance", 0.03)
            return max(
                (c for c in candidates if quality(c) >= floor),
                key=lambda c: (len(c[0].replace(" ", "")), quality(c)),
            )
        raise ValueError("Unknown candidate selection method")

    def _predict_rectified(self, images):
        all_predictions = []
        for v in self.config["variants"]:
            prepared = []
            for image in images:
                if v.get("widen_gap", False):
                    image, _ = self.tr.widen_gap(image, extra=v.get("gap_extra", 12))
                if v.get("adaptive"):
                    image = self.tr.adaptive_crop(
                        image, v.get("minimum", 40), v.get("margin", 4)
                    )
                    if v.get("adaptive_normalize"):
                        image = cv2.resize(image, (image.shape[1], 40))
                else:
                    image = self.tr.crop_center(
                        image, v["crop"], v.get("vertical_offset", 0)
                    )
                prepared.append(image)
            all_predictions.append(
                self._predict_batch(
                    prepared,
                    v["constrained"],
                    v["scale"],
                    beam_width=v.get("beam_width", 0),
                )
            )

        policy = self.config["selection"]
        if policy["method"] == "boundary_guard":
            return [
                self._choose([p[i] for p in all_predictions], policy["base_policy"])
                for i in range(len(images))
            ]
        return [
            self._choose([pred[i] for pred in all_predictions], policy)
            for i in range(len(images))
        ]

    def predict(self, images):
        rectified = []
        for image in images:
            try:
                rectified.append(self.rectify_image(image)[0])
            except (RuntimeError, ValueError, cv2.error, np.linalg.LinAlgError):
                rectified.append(image)
        return self._predict_rectified(rectified)
