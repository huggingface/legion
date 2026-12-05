"""Task-level bootstrap summaries and paired tests."""

import math
import random
import statistics


def _beta_fraction(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta, via the continued fraction."""
    def cf(a, b, x):
        qab, qap, qam = a + b, a + 1, a - 1
        c, d = 1.0, 1.0 - qab * x / qap
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        h = d
        for m in range(1, 501):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1 + aa * d
            c = 1 + aa / c
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 + aa * d
            c = 1 + aa / c
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = c if abs(c) > 1e-300 else 1e-300
            delta = d * c
            h *= delta
            if abs(delta - 1) < 1e-14:
                break
        return h
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    factor = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                      + a * math.log(x) + b * math.log1p(-x))
    return (factor * cf(a, b, x) / a if x < (a + 1) / (a + b + 2)
            else 1 - factor * cf(b, a, 1 - x) / b)


def paired(differences: list[float], seed: int = 0, draws: int = 10000) -> dict:
    n = len(differences)
    if not n:
        raise ValueError('paired test needs at least one task')
    if any(type(d) not in (int, float) or not math.isfinite(d) for d in differences):
        raise ValueError('paired differences must be finite numbers')
    if type(draws) is not int or draws < 1:
        raise ValueError('paired draws must be a positive integer')
    mean = statistics.fmean(differences)
    se = statistics.stdev(differences) / math.sqrt(n) if n > 1 else None
    scale = max(abs(d) for d in differences)
    if se is not None and se > 1e-12 * scale:
        t = mean / se
        x = (n - 1) / (n - 1 + t * t)
        tail = .5 * _beta_fraction((n - 1) / 2, .5, x) if x < 1 else .5
        p = tail if t >= 0 else 1 - tail
    else:
        se = 0.0 if n > 1 else None
        p = .5 ** n if n > 1 and mean > 0 else 1.0
    ci = None
    if n > 1:
        rng = random.Random(seed)
        samples = sorted(statistics.fmean(rng.choices(differences, k=n)) for _ in range(draws))
        ci = [samples[int(.025 * (draws - 1))], samples[int(.975 * (draws - 1))]]
    return {'delta': mean, 'se': se, 'p_one_sided': p, 'ci95': ci, 'tasks': n}


def summary(values: list[float], seed: int = 0, draws: int = 10000) -> dict:
    """Summarize finite task values with a percentile bootstrap confidence interval."""
    if type(draws) is not int or draws < 1:
        raise ValueError('summary draws must be a positive integer')
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError('summary values must be finite numbers')
    if not values:
        return {'mean': None, 'median': None, 'ci95': None, 'tasks': 0}
    rng = random.Random(seed)
    n = len(values)
    samples = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(draws)) if n > 1 else []
    return {'mean': statistics.fmean(values), 'median': statistics.median(values),
            'ci95': [samples[int(.025 * (draws - 1))], samples[int(.975 * (draws - 1))]] if samples else None,
            'tasks': n}


def speedup(pairs: list[tuple[float, float]], seed: int = 0, draws: int = 10000) -> dict:
    """Ratio of paired latency means, with a percentile bootstrap over whole pairs."""
    if type(draws) is not int or draws < 1:
        raise ValueError('speedup draws must be a positive integer')
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for pair in pairs for v in pair):
        raise ValueError('speedup latencies must be finite non-negative numbers')

    def ratio(sample):
        baseline, arm = zip(*sample, strict=True)
        denominator = math.fsum(arm)
        value = math.fsum(baseline) / denominator if denominator > 0 else None
        return value if value is not None and math.isfinite(value) else None

    n = len(pairs)
    mean = ratio(pairs) if pairs else None
    ratios = [a / b for a, b in pairs if b > 0 and math.isfinite(a / b)]
    ci = None
    if n > 1 and mean is not None:
        rng = random.Random(seed)
        samples = [ratio(rng.choices(pairs, k=n)) for _ in range(draws)]
        # A zero-denominator resample has no finite ratio. Keep the full task count.
        if all(x is not None for x in samples):
            samples.sort()
            ci = [samples[int(.025 * (draws - 1))], samples[int(.975 * (draws - 1))]]
    return {'mean': mean, 'median': statistics.median(ratios) if ratios else None, 'ci95': ci, 'tasks': n}
