"""Собирает датасет из того, что панель накопила в captcha-dataset/.

Панель (см. `panel/child.py` в hh-applicant-tool) кладёт рядом с каждой
решённой капчей `<uuid>.png` и `<uuid>.txt` с введённым текстом. Здесь
это превращается в `data/real_collected/` + labels.tsv:

* нормализуем регистр и пробелы;
* выбрасываем ответы, которые не похожи на капчу (два слова, кириллица);
* опционально выбрасываем слова, которых нет в словаре hh-подобного
  словаря (`--strict`): так отсеиваются опечатки человека.

  python src/import_panel_dataset.py "C:/hh/panel-jobs/captcha-dataset" \
      --out data/real_collected --strict
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORD_RE = re.compile(r"^[а-яё]{2,}$")
PAIR_RE = re.compile(r"^[а-яё]+ [а-яё]+$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path, help="папка captcha-dataset")
    ap.add_argument("--out", type=Path, default=ROOT / "data/real_collected")
    ap.add_argument("--words", type=Path, default=ROOT / "data/words_ru.txt")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="оставить только пары, где оба слова есть в словаре",
    )
    args = ap.parse_args()

    lexicon = set()
    if args.strict:
        lexicon = set(args.words.read_text(encoding="utf-8").split())

    args.out.mkdir(parents=True, exist_ok=True)
    rows, skipped_words = [], 0
    for txt in sorted(Path(args.source).rglob("*.txt")):
        image = txt.with_suffix(".png")
        if not image.exists():
            continue
        text = " ".join(txt.read_text(encoding="utf-8").lower().split())
        if not PAIR_RE.match(text):
            continue
        if args.strict and not all(w in lexicon for w in text.split()):
            skipped_words += 1
            continue
        name = f"{txt.parent.name}_{txt.stem}.png"
        shutil.copy(image, args.out / name)
        rows.append((name, text))

    (args.out / "labels.tsv").write_text(
        "\n".join(f"{a}\t{b}" for a, b in rows) + "\n", encoding="utf-8"
    )
    print(
        f"собрано {len(rows)} пар -> {args.out}"
        + (f", отброшено по словарю: {skipped_words}" if args.strict else "")
    )


if __name__ == "__main__":
    sys.exit(main())
