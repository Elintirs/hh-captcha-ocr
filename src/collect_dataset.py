"""Собирает все размеченные капчи в один датасет, без дублей.

Источники (по умолчанию):
  * captcha-log/dataset  — что сервис разметил сам (accepted=True от hh);
  * захваченные панелью пары «картинка + ответ человека» (передаются --from).

Каждая пара: <sha1>.png и <sha1>.txt рядом. Уже виденные картинки (по sha256)
не копируются повторно, поэтому скрипт можно запускать сколько угодно раз.

  python src/collect_dataset.py --from D:\\hh-applicant-tool\\config\\panel-jobs\\captcha-dataset \
      --out data/collected --strict
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAIR_RE = re.compile(r"^[а-яё]{2,}(?: [а-яё]{2,})+$")


def iter_pairs(folder: Path):
    """Пары (картинка, текст) в папке или её подпапках."""
    for txt in folder.rglob("*.txt"):
        if txt.name.startswith("."):
            continue
        image = None
        for ext in (".png", ".jpg", ".jpeg"):
            candidate = txt.with_suffix(ext)
            if candidate.exists():
                image = candidate
                break
        if image is None:
            continue
        yield image, txt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--from",
        dest="sources",
        action="append",
        type=Path,
        default=[],
        help="папки с парами картинка+txt (можно несколько)",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "data/collected")
    ap.add_argument("--words", type=Path, default=ROOT / "data/words_ru.txt")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="отбрасывать тексты со словами вне словаря (чистит шум авторазметки)",
    )
    args = ap.parse_args()

    default_service = ROOT / "captcha-log" / "dataset"
    sources = list(args.sources)
    if default_service.exists() and default_service not in sources:
        sources.insert(0, default_service)
    if not sources:
        raise SystemExit(
            "нет источников: передайте --from или создайте captcha-log/dataset"
        )

    lexicon = (
        set(args.words.read_text(encoding="utf-8").split()) if args.strict else set()
    )

    out = args.out.resolve()
    images_dir = out / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.jsonl"

    seen: set[str] = set()
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.add(json.loads(line)["sha256"])

    rows, added, skipped = [], Counter(), Counter()
    for source in sources:
        if not source.exists():
            print(f"пропускаю {source}: нет папки")
            continue
        for image, txt in iter_pairs(source):
            text = " ".join(txt.read_text(encoding="utf-8").lower().split())
            if not PAIR_RE.match(text):
                skipped["не похоже на капчу"] += 1
                continue
            if lexicon and not all(w in lexicon for w in text.split()):
                skipped["слова вне словаря"] += 1
                continue
            data = image.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen:
                skipped["дубль"] += 1
                continue
            seen.add(digest)
            name = f"{digest[:16]}{image.suffix.lower()}"
            shutil.copy(image, images_dir / name)
            (images_dir / f"{digest[:16]}.txt").write_text(text, encoding="utf-8")
            record = {
                "sha256": digest,
                "image": f"images/{name}",
                "text": text,
                "source": str(source),
                "added": datetime.now().isoformat(timespec="seconds"),
            }
            with manifest_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            rows.append((record["image"], text))
            added[str(source)] += 1

    # labels.tsv всегда по всему датасету, а не только по новым парам
    records = []
    if manifest_path.exists():
        records = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    (out / "labels.tsv").write_text(
        "\n".join(f"{r['image']}\t{r['text']}" for r in records) + "\n",
        encoding="utf-8",
    )
    total = len(records)
    print(f"всего в датасете: {total}, добавлено сейчас: {len(rows)}")
    for src, n in added.items():
        print(f"  + {n} из {src}")
    for reason, n in skipped.items():
        print(f"  - {n}: {reason}")


if __name__ == "__main__":
    main()
