"""Vote estimators over short extracted answers."""

import itertools
import math
import random
import re
import statistics
from collections import Counter
from fractions import Fraction


def canonical(answer: str | None) -> str:
    text = (answer or '').strip()
    # Unwrap only a balanced wrapper around the entire expression, repeatedly.
    while True:
        old = text
        text = text.rstrip('.').strip()
        if text.startswith('$') and text.endswith('$') and len(text) > 1:
            # An escaped dollar is content, not a math delimiter.
            inner = text[1:-1]
            if not re.search(r'(?<!\\)\$', inner):
                text = inner.strip()
        wrapper = re.match(r'^\\(?:boxed|text)\s*\{', text)
        if wrapper:
            depth = 0
            for i in range(wrapper.end() - 1, len(text)):
                if text[i] == '{' and (i == 0 or text[i - 1] != '\\'):
                    depth += 1
                elif text[i] == '}' and (i == 0 or text[i - 1] != '\\'):
                    depth -= 1
                    if depth == 0:
                        if i == len(text) - 1:
                            text = text[wrapper.end():i].strip()
                        break
        if text == old:
            break
    text = text.replace('\\left', '').replace('\\right', '')
    text = re.sub(r'\\(?:dfrac|tfrac)', r'\\frac', text)
    text = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', text)
    frac = re.fullmatch(r'([+-]?)\s*\\frac\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([+-]?\d+)\s*\}', text)
    if frac:
        numerator = int(frac.group(2)) * (-1 if frac.group(1) == '-' else 1)
        text = f'{numerator}/{frac.group(3)}'
    text = re.sub(r'(?<=\d)\s*/\s*(?=[+-]?\d)', '/', text)
    try:
        if re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+|\d+/[+-]?\d+)', text):
            return str(Fraction(text))
    except (ValueError, ZeroDivisionError):
        pass
    return re.sub(r'\s+', ' ', text)


def _validate_votes(votes: list[tuple[str | None, bool]]) -> None:
    correct = {}
    for answer, value in votes:
        key = canonical(answer)
        if key and key in correct and correct[key] != value:
            raise ValueError(f'inconsistent rewards for identical answer {key!r}')
        if key:
            correct[key] = value


def vote_score(votes: list[tuple[str | None, bool]]) -> float:
    counts = Counter(canonical(a) for a, _ in votes if canonical(a))
    if not counts:
        return 0.0
    # Correctness is a property of an answer, not a vote bucket. Conflicts indicate bad evidence.
    correct: dict[str, bool] = {}
    for answer, is_correct in votes:
        key = canonical(answer)
        if key:
            if key in correct and correct[key] != is_correct:
                raise ValueError(f'inconsistent rewards for identical answer {key!r}')
            correct[key] = is_correct
    top = max(counts.values())
    winners = [key for key, count in counts.items() if count == top]
    return sum(correct[key] for key in winners) / len(winners)


def vote_at(votes: list[tuple[str | None, bool]], n: int, seed: int = 0,
            draws: int = 2000) -> float:
    m = len(votes)
    _validate_votes(votes)
    if type(n) is not int or type(draws) is not int or not 1 <= n <= m or draws < 2000:
        raise ValueError('vote_at requires 1 <= n <= m and at least 2000 draws')
    if math.comb(m, n) <= 2000:
        samples = itertools.combinations(votes, n)
    else:
        rng = random.Random(seed)
        samples = (rng.sample(votes, n) for _ in range(draws))
    values = [vote_score(list(sample)) for sample in samples]
    return statistics.fmean(values)
