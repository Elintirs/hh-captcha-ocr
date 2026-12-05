"""HTTP-сервис распознавания капчи (PaddleOCR eslav + выпрямление).

Живёт в отдельном контейнере/процессе, поэтому основная модель в панели
не выгружается: панель просто стучится сюда.

  python src/service.py --model-dir path/to/paddle_ref --port 8061

  POST /solve   {"image": "<base64 png/jpg>"}
  -> {"text": "крюки приучите", "confidence": 0.998}

  GET /health -> {"ok": true}

  Сохраняет всё, что распознал, в --log-dir:
    images/<sha1>.png      сами картинки
    log.jsonl              предсказание, уверенность, время
    feedback.jsonl         подтверждения/исправления от панели или человека
    dataset/<sha1>.png|txt пары «картинка + верный текст» для дообучения
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent


def load_recognizer(
    model_dir: Path,
    device: str = "cpu",
    engine: str = "onnx",
    onnx_model: Path | None = None,
):
    """onnx — без paddle (быстро и легко), paddle — исходный пайплайн."""
    if engine == "onnx":
        sys.path.insert(0, str(Path(__file__).parent))
        from onnx_engine import OnnxRecognizer  # noqa: PLC0415

        model = onnx_model or (
            Path(__file__).parent.parent / "models" / "rec_fp32.onnx"
        )
        return OnnxRecognizer(ref=model_dir, model=model)

    sys.path.insert(0, str(model_dir))
    import os

    os.chdir(model_dir)  # конфиг ищет веса относительно репозитория
    from recognition_pipeline import Recognizer  # noqa: PLC0415

    return Recognizer(None, device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path("paddle_ref"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--engine",
        choices=("onnx", "paddle"),
        default="onnx",
        help="onnx — без paddle, быстро; paddle — исходный пайплайн",
    )
    ap.add_argument(
        "--onnx-model",
        type=Path,
        help="путь к ONNX-модели (по умолчанию models/rec_fp32.onnx)",
    )
    ap.add_argument("--port", type=int, default=8061)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument(
        "--lexicon",
        type=Path,
        help="словарь словоформ для правки опечаток (words_ru.txt)",
    )
    ap.add_argument(
        "--min-confidence",
        type=float,
        default=0.0,
        help="ниже порога дополнительно правим по словарю",
    )
    ap.add_argument(
        "--log-dir",
        type=Path,
        default=Path("captcha-log"),
        help="куда складывать логи, картинки и исправления",
    )
    ap.add_argument(
        "--keep-warm",
        type=float,
        default=600,
        help="сек: раз в столько прогонять пустую картинку, чтобы "
        "модель не остывала в кэше (0 — выключить)",
    )
    args = ap.parse_args()

    log_dir = args.log_dir.resolve()
    for sub in ("images", "dataset"):
        (log_dir / sub).mkdir(parents=True, exist_ok=True)

    recognizer = load_recognizer(
        args.model_dir.resolve(), args.device, args.engine, args.onnx_model
    )
    fixer = None
    if args.lexicon:
        from postcorrect import LexiconFixer

        fixer = LexiconFixer(args.lexicon)
        print(f"словарь для правки: {len(fixer.lexicon)} словоформ", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % a))

        def _json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") in ("/health", ""):
                return self._json(200, {"ok": True})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path.startswith("/feedback"):
                return self._feedback()
            if not self.path.startswith("/solve"):
                return self._json(404, {"error": "not found"})
            try:
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(size) or b"{}")
                raw = base64.b64decode(body["image"])
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("не картинка")
                started = time.perf_counter()
                ((text, score),) = recognizer.predict([image])
                out = {"text": text, "confidence": float(score)}
                if fixer is not None:
                    out["text_fixed"] = fixer.fix(text)
                out["sha1"] = hashlib.sha1(raw).hexdigest()[:16]
                out["ms"] = round((time.perf_counter() - started) * 1000)
                (log_dir / "images" / f"{out['sha1']}.png").write_bytes(raw)
                with (log_dir / "log.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **out},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                self._json(200, out)
            except Exception as exc:  # noqa: BLE001
                self._json(400, {"error": str(exc)})

        def _feedback(self):
            """Подтверждение или исправление распознанного текста.

            POST /feedback {"sha1": "...", "correct": "крюки приучите",
                            "accepted": true|false}
            Пара «картинка + верный текст» уезжает в dataset/ — из неё потом
            собирается датасет для дообучения.
            """
            try:
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(size) or b"{}")
                sha = str(body.get("sha1") or "").strip()
                if not sha or "/" in sha or "\\" in sha:
                    raise ValueError("нужен sha1 из ответа /solve")
                record = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **body}
                with (log_dir / "feedback.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                correct = " ".join(str(body.get("correct") or "").split()).lower()
                image = log_dir / "images" / f"{sha}.png"
                if correct and image.exists():
                    shutil.copy(image, log_dir / "dataset" / f"{sha}.png")
                    (log_dir / "dataset" / f"{sha}.txt").write_text(
                        correct, encoding="utf-8"
                    )
                self._json(200, {"ok": True, "saved": bool(correct and image.exists())})
            except Exception as exc:  # noqa: BLE001
                self._json(400, {"error": str(exc)})

    # первый вызов после старта всегда медленный (инициализация графа onnxruntime):
    # прогреваем сразу, чтобы первая живая капча не ждала секунду
    try:
        recognizer.predict([np.full((90, 250, 3), 130, dtype=np.uint8)])
        print("прогрев при старте: готово", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"прогрев не удался: {exc}", flush=True)

    if args.keep_warm > 0:
        import threading

        def warm() -> None:
            while True:
                time.sleep(args.keep_warm)
                try:
                    probe = np.full((90, 250, 3), 130, dtype=np.uint8)
                    recognizer.predict([probe])
                except Exception:  # noqa: BLE001
                    pass

        threading.Thread(target=warm, daemon=True).start()
        print(f"прогрев: пустая картинка каждые {args.keep_warm:.0f} с", flush=True)

    print(f"слушаю http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
