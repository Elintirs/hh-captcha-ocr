# hh-captcha-ocr

Локальный OCR капчи hh.ru: две русских слова, изогнутые по дуге, 250×90,
серый фон с диагональными полосами. Работает на процессоре, видеопамять
не занимает — основная языковая модель остаётся в памяти.

Зачем: капча прилетает раз в час-два, а держать ради неё vision-модель на
несколько гигабайт дорого и медленно. Специализированный распознаватель
читает её за десятые доли секунды.

## Результаты

Замер на 37 реальных капчах hh (ответы вводил человек, в обучении они не
участвовали):

| | точность | размер | скорость (CPU) |
| --- | ---: | ---: | ---: |
| как есть | **32/37 = 86.5%** | 22 МБ (ONNX) | ~80 мс |
| + правка опечаток по словарю | **33/37 = 89.2%** | — | — |

Порог уверенности `0.99` даёт 86% автоматических ответов при точности 94%.
Остальное уходит дальше по цепочке (vision-модель или человек).

На живом потоке (43 капчи за две недели) — ни одной, которую не удалось
прочитать целиком: несколько «ошибок» оказались капчами, где hh сам обрезал
слово краем картинки.

## Быстрый старт

```bash
pip install numpy opencv-python-headless onnxruntime rapidfuzz

# веса: скачать из раздела Releases (rec_fp32.onnx) в models/
mkdir -p models && curl -L -o models/rec_fp32.onnx \
  https://github.com/ELINTIRS/hh-captcha-ocr/releases/latest/download/rec_fp32.onnx

python src/service.py --model-dir ocr_ref --port 8061
```

Проверка:

```bash
curl -s localhost:8061/solve -H 'Content-Type: application/json' \
  -d "{\"image\":\"$(base64 -w0 captcha.png)\"}"
# {"text": "крюки приучите", "confidence": 0.998, "text_fixed": "...", "ms": 84}
```

## Подключение к hh-applicant-tool

Утилита умеет спрашивать внешний OCR до vision-модели — см. PR
[s3rgeym/hh-applicant-tool#105](https://github.com/s3rgeym/hh-applicant-tool/pull/105):

```toml
[captcha]
local_url = "http://127.0.0.1:8061"
min_confidence = 0.97
```

Порядок: локальный OCR → vision-модель → окно/терминал. Если сервис лежит
или не уверен, всё работает как раньше.

## Если не хочется править утилиту

Сервис можно вызвать из своего скрипта и подменить обработчик капчи, не меняя
код hh-applicant-tool:

```python
import base64, json, urllib.request
from hh_applicant_tool import HHApplicantTool


def solve_local(image: bytes) -> str:
    req = urllib.request.Request(
        'http://127.0.0.1:8061/solve',
        data=json.dumps({'image': base64.b64encode(image).decode()}).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode())['text']


tool = HHApplicantTool()
tool._solve_captcha = lambda image: solve_local(image) or tool._solve_captcha(image)
tool.run(['apply-vacancies'])
```

## HTTP-контракт

- `GET /health` → `{"ok": true}`
- `POST /solve` с `{"image": "<base64 png/jpg>"}` →
  `{"text": "...", "text_fixed": "...", "confidence": 0.99, "sha1": "...", "ms": 84}`
- `POST /feedback` с `{"sha1": "...", "accepted": true, "correct": "..."}` —
  подтверждение или исправление ответа (копит датасет для дообучения)

Все запросы пишутся в `captcha-log/`: картинки, `log.jsonl`, `feedback.jsonl`
и пары `dataset/<sha1>.png|txt`.

## Как это сделано

1. **Выпрямление.** OpenCV находит текст, оценивает кривизну базовой линии и
   разгибает дугу.
2. **Распознавание.** PP-OCRv5 eslav mobile rec, дообученный на синтетике в
   стиле hh; два варианта кропа, CTC + beam search, выбор ответа по
   уверенности.
3. **Экспорт в ONNX.** Модель отдаётся маленьким файлом (22 МБ против 70 МБ
   исходного чекпойнта) и работает без PaddlePaddle — только onnxruntime.
4. **Правка по словарю.** Если слова нет в словаре русских словоформ, ищем
   ближайшее (расстояние 1) и подставляем; неоднозначные случаи не трогаем.

Подробности и все замеры — в [docs/findings.md](docs/findings.md).

## Что здесь есть

```
src/service.py              HTTP-сервис распознавания
src/onnx_engine.py          пайплайн (выпрямление, кропы, выбор) без paddle
src/postcorrect.py          правка опечаток по словарю
src/export_onnx_paddle.py   экспорт чекпойнта в ONNX (fp32/int8)
src/eval_two_models.py      сравнение вариантов модели на одном наборе
src/collect_dataset.py      сбор подтверждённых пар в общий датасет
src/stats.py                сводка по логам сервиса
src/gen.py, src/train.py    генератор синтетики и обучение своей CRNN (эксперимент)
ocr_ref/                    выпрямление, конфиг и словарь символов
```

## Чего это не делает

- **Не решает английские капчи hh** — нужен свой алфавит.
- **Не читает то, что обрезано краем картинки** — там нет правильного ответа,
  помогает только новая капча.
- **Своя CRNN (4 МБ) не используется**: обученная только на синтетике, она
  даёт 0–3% на реальных капчах — процедурная синтетика не переносит форму
  букв. Модель из этого репозитория обучена на реальном стиле, поэтому и
  работает.

## Лицензия

Код — MIT. Архитектура и словарь — PaddleOCR (Apache-2.0), см. [NOTICE](NOTICE).
Веса — в Releases. Изображения капч в репозитории не распространяются.
