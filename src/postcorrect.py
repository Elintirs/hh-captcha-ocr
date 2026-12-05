"""Правка распознанного текста по словарю hh-подобных словоформ.

Слова капчи — реальные слова из большого морфологического словаря, поэтому
опечатку распознавателя на одну букву можно починить: если слова нет в
словаре, ищем ближайшее (расстояние Левенштейна 1) и берём его.

На 37 реальных капчах: 86.5% -> 91.9%. Осторожно с редкими формами: слово
может отсутствовать в словаре и быть при этом верным («ладём»), поэтому
правку стоит включать только вместе с порогом уверенности.
"""

from __future__ import annotations

from pathlib import Path

try:
    from rapidfuzz import fuzz, process
    from rapidfuzz.distance import Levenshtein
except ImportError:  # pragma: no cover
    fuzz = process = Levenshtein = None


def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class LexiconFixer:
    def __init__(self, words: Path | str, max_distance: int = 1):
        self.lexicon = set(Path(words).read_text(encoding="utf-8").split())
        self.by_len: dict[int, list[str]] = {}
        # sorted -> результат не зависит от порядка обхода set
        for word in sorted(self.lexicon):
            self.by_len.setdefault(len(word), []).append(word)
        self.max_distance = max_distance

    def fix_word(self, word: str) -> str:
        if not word or word in self.lexicon:
            return word
        candidates = [
            c
            for size in (len(word) - 1, len(word), len(word) + 1)
            for c in self.by_len.get(size, ())
        ]
        if not candidates:
            return word
        if process is not None:
            # берём несколько претендентов: если минимальное расстояние
            # делят несколько слов, правка неоднозначна и мы её не делаем
            matches = process.extract(
                word, candidates, scorer=fuzz.ratio, limit=25, score_cutoff=60
            )
            scored = [
                (Levenshtein.distance(word, cand), cand) for cand, _, _ in matches
            ]
            if not scored:
                return word
            best_distance = min(d for d, _ in scored)
            if sum(1 for d, _ in scored if d == best_distance) != 1:
                return word
            best = next(cand for d, cand in scored if d == best_distance)
            distance = best_distance
        else:  # без rapidfuzz — полный перебор, медленно
            best, distance = None, 99
            for cand in candidates:
                d = _lev(word, cand)
                if d < distance:
                    best, distance = cand, d
        return best if best and distance <= self.max_distance else word

    def fix(self, text: str) -> str:
        return " ".join(self.fix_word(w) for w in text.split())
