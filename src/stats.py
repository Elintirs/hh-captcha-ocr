"""Сводка по работе OCR: сколько капч, точность по подтверждениям, скорость.

python src/stats.py --log-dir path/to/captcha-log
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", type=Path, default=Path("captcha-log"))
    args = ap.parse_args()

    raw = read_jsonl(args.log_dir / "log.jsonl")
    # одна и та же картинка может прийти повторно (повтор запроса, тест) —
    # считаем её один раз
    seen, solves = set(), []
    for row in raw:
        key = row.get("sha1") or row.get("ts")
        if key in seen:
            continue
        seen.add(key)
        solves.append(row)
    feedback = read_jsonl(args.log_dir / "feedback.jsonl")
    dataset = (
        list((args.log_dir / "dataset").glob("*.txt"))
        if (args.log_dir / "dataset").exists()
        else []
    )

    if not solves:
        print("Записей нет: сервис ещё не решал капчи.")
        return

    by_day = Counter(s["ts"][:10] for s in solves)
    times = sorted(s.get("ms", 0) for s in solves)
    confs = [s.get("confidence", 0) for s in solves]
    verdict = {f["sha1"]: f.get("accepted") for f in feedback if f.get("sha1")}

    confirmed = [s for s in solves if verdict.get(s["sha1"]) is True]
    rejected = [s for s in solves if verdict.get(s["sha1"]) is False]

    print(f"капч распознано: {len(solves)} за {len(by_day)} дн.")
    for day, n in sorted(by_day.items()):
        print(f"  {day}: {n}")
    print(
        f"латентность: p50 {times[len(times) // 2]} мс, p90 {times[int(len(times) * 0.9)]} мс, "
        f"максимум {times[-1]} мс"
    )
    print(
        f"уверенность: ниже 0.97 — {sum(c < 0.97 for c in confs)}, "
        f"ниже 0.99 — {sum(c < 0.99 for c in confs)}"
    )
    print(
        f"подтверждено hh: {len(confirmed)}, не принято: {len(rejected)}, "
        f"без вердикта: {len(solves) - len(confirmed) - len(rejected)}"
    )
    if confirmed or rejected:
        print(
            f"точность по вердиктам: {len(confirmed)}/{len(confirmed) + len(rejected)} "
            f"= {len(confirmed) / (len(confirmed) + len(rejected)):.0%}"
        )
    print(f"пар в датасете: {len(dataset)}")
    if rejected:
        print("\nне приняты:")
        for s in rejected:
            print(f"  {s['ts']} conf={s['confidence']:.3f} {s['text']!r}")


if __name__ == "__main__":
    main()
