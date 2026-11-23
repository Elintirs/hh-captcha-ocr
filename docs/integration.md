# Как встроить в панель hh-applicant-tool

Модель — обычный ONNX-файл, поэтому в утилите это отдельная ветка в
`HHApplicantTool._solve_captcha`, до вызова vision-LLM. Зависимость нужна
одна: `onnxruntime` (CPU, ~15 МБ), torch для инференса не требуется.

## 1. Файлы

```
src/hh_applicant_tool/captcha_ocr.py     # копия src/ocr.py из этого репозитория
src/hh_applicant_tool/data/hh_captcha.onnx
```

В `pyproject.toml`:

```toml
[tool.poetry.dependencies]
onnxruntime = { version = "^1.20", optional = true }

[tool.poetry.extras]
captcha = ["onnxruntime"]
```

и в `packages` добавить `include` для `data/*.onnx`, чтобы файл попал в
Docker-образ и в wheel.

## 2. Конфиг

Рабочий вариант (PP-OCRv5 eslav в отдельном сервисе):

```toml
[captcha]
local_url = "http://127.0.0.1:8061"  # пусто/нет ключа — локальный OCR выключен
min_confidence = 0.97                 # ниже порога уходим на фолбэк
local_timeout = 10                    # сек на один запрос
```

Будущий вариант на своей крошке (4 МБ, ONNX) подключается тем же
`local_url`, если сервис поднять на `src/ocr.py` вместо paddle.

Поведение после ошибки:

```toml
[captcha]
on_error = "human"    # первая же неудача -> человеку
max_retries = 2       # для on_error = "retry": сколько попыток делаем сами
```

В панели это карточка «Капча» в разделе «Модели»: адрес сервиса, порог и
переключатель «при ошибке». Ошибка = hh попросил капчу снова в пределах
3 минут после нашего ответа; ответ человека сбрасывает счётчик.

Порог — это не «вера в символ», а способ не сжигать капчу: при низкой
уверенности лучше показать картинку человеку или отдать её vision-модели,
чем отправить заведомо неверный текст (hh сразу выдаёт новую капчу, и
попытка тратится).

## 3. Патч `tool.py`

```python
def _solve_captcha(self, image_data: bytes) -> str:
    if not self.captcha_manual:
        text, conf = self._local_captcha(image_data)
        if text and conf >= self.captcha_min_confidence:
            logger.debug("Капча локальной OCR: %r (%.3f)", text, conf)
            return text

    if self.ai_enabled and not self.captcha_manual and self._has_captcha_model():
        logger.debug("Try recognize CAPTCHA text via AI")
        return self.captcha_ai.recognize_text(image_data)

    if self._can_use_tkinter():
        return self.prompt_captcha_tkinter(image_data)

    return self._prompt_captcha_in_terminal(image_data)
```

```python
@cached_property
def captcha_min_confidence(self) -> float:
    section = self.config.get("captcha") or {}
    return float(section.get("min_confidence", 0.90))

def _local_captcha(self, image_data: bytes) -> tuple[str, float]:
    section = self.config.get("captcha") or {}
    name = section.get("local_model")
    if not name:
        return "", 0.0
    try:
        from .captcha_ocr import CaptchaOCR
        path = resources.files("hh_applicant_tool") / "data" / name
        with resources.as_file(path) as model_path:
            return self._captcha_ocr(str(model_path)).recognize(image_data)
    except Exception:
        logger.warning("Локальный OCR капчи недоступен", exc_info=True)
        return "", 0.0

@cached_property
def _captcha_ocr(self):
    from functools import lru_cache
    ...
```

(в реальном коде `CaptchaOCR` создаётся один раз и кэшируется по пути к
модели, сессия onnxruntime потокобезопасна).

## 4. Сбор ошибок

Сервис пишет в `--log-dir` (по умолчанию `captcha-log/`):

```
images/<sha1>.png       все распознанные картинки
log.jsonl               текст, text_fixed, confidence, ms
feedback.jsonl          подтверждения и исправления
dataset/<sha1>.png|txt  пары «картинка + верный текст»
```

Клиент в утилите (`captcha_local.py`) отправляет:

* `accepted: true` + верный текст, когда капчу ввёл человек;
* `accepted: false`, когда hh в пределах 3 минут попросил капчу снова
  (значит предыдущий ответ не приняли).

Из `dataset/` датасет собирает `src/import_panel_dataset.py`.

## 5. Что не надо делать

- Не надо удалять ветку с vision-моделью: она остаётся фолбэком, если
  hh сменит шрифт/геометрию капчи.
- Не надо держать локальную модель «на всякий случай» в памяти: ONNX-сессия
  на 4 МБ параметров поднимается за ~30 мс, это дешевле, чем любой LLM.
