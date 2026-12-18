"""Daily one-step risk forecasts. All returns, losses and thresholds are in percentage points."""

import csv
import hashlib
import io
import math
import urllib.request
import zipfile
from pathlib import Path
from statistics import NormalDist

import numpy as np

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_daily_CSV.zip"
SECTORS = "NoDur Durbl Manuf Enrgy HiTec Telcm Shops Hlth Utils Other".split()
MODELS = ["Historical", "EWMA normal", "Filtered history"]
PORTFOLIOS = {
    "Balanced": [10] * 10,
    "Tech tilt": [5, 5, 5, 5, 50, 5, 5, 10, 5, 5],
    "Defensive": [20, 3, 5, 4, 5, 5, 3, 25, 25, 5],
}


def load(path=Path("industry.zip")):
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=90) as response:
            data = response.read()
        if not zipfile.is_zipfile(io.BytesIO(data)):
            raise ValueError("Download is not a ZIP file")
        path.write_bytes(data)
    with zipfile.ZipFile(path) as z:
        lines = z.read(z.namelist()[0]).decode("latin1").splitlines()
    start = next(
        i
        for i, line in enumerate(lines)
        if "average value weighted returns -- daily" in line.lower()
    )
    rows = csv.reader(lines[start + 1 :])
    if [s.strip() for s in next(rows)[1:]] != SECTORS:
        raise ValueError("Unexpected sector order")
    dates, values = [], []
    for row in rows:
        if not row or not row[0].strip().isdigit():
            break
        day = row[0].strip()
        if not "19850101" <= day <= "20251231":
            continue
        vals = list(map(float, row[1:]))
        if (
            len(vals) != 10
            or any(v in (-99.99, -999) or not math.isfinite(v) for v in vals)
            or (dates and day <= dates[-1])
        ):
            raise ValueError(f"Invalid data at {day}")
        dates.append(day)
        values.append(vals)
    if not dates or dates[-1] != "20251231":
        raise ValueError("Incomplete historical panel")
    return (
        np.array(dates),
        np.asarray(values),
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def forecasts(loss, window=500, alpha=0.01, decay=0.94):
    """At index t the newest observation in every estimator is t-1."""
    loss = np.asarray(loss, dtype=float)
    if not 0 < alpha < 0.5 or not 0 < decay < 1 or not 2 <= window < len(loss):
        raise ValueError("Invalid calibration settings")
    if not np.isfinite(loss).all():
        raise ValueError("Non-finite return")
    variance = np.empty(len(loss))
    variance[0] = 1.0
    for i in range(1, len(loss)):
        variance[i] = decay * variance[i - 1] + (1 - decay) * loss[i - 1] ** 2
    sigma = np.sqrt(np.maximum(variance, 1e-12))
    z = NormalDist().inv_cdf(1 - alpha)

    def tail(series):
        windows = np.lib.stride_tricks.sliding_window_view(series[:-1], window)
        k = max(1, math.ceil(alpha * window))
        largest = np.partition(windows, window - k, axis=1)[:, -k:]
        return np.array([largest.min(axis=1), largest.mean(axis=1)])

    hist = tail(loss)
    gaussian = np.array([z, NormalDist().pdf(z) / alpha])[:, None] * sigma[window:]
    filtered = tail(loss / sigma) * sigma[window:]
    return np.stack([hist, gaussian, filtered])


def likelihood(n, k, p):
    return (k * math.log(p) if k else 0) + ((n - k) * math.log1p(-p) if n != k else 0)


def coverage(hits, alpha):
    """Likelihood-ratio tests for unconditional coverage and first-order independence."""
    hits = np.asarray(hits, dtype=int)
    n, k = len(hits), int(hits.sum())

    def fitted(n, k):
        return likelihood(n, k, k / n) if n else 0

    def pval(delta):
        return math.erfc(math.sqrt(max(0, delta)))

    counts = np.bincount(2 * hits[:-1] + hits[1:], minlength=4)
    a, b, c, d = map(int, counts)
    independent = (
        None
        if min(a + b, c + d) == 0
        else pval(fitted(a + b, b) + fitted(c + d, d) - fitted(n - 1, b + d))
    )
    return pval(fitted(n, k) - likelihood(n, k, alpha)), independent


def block_interval(diff, block=20, trials=1000):
    """Paired circular moving-block bootstrap of mean score differences."""
    rng = np.random.default_rng(42)
    n = len(diff)
    starts = rng.integers(n, size=(trials, math.ceil(n / block)))
    sums = np.r_[0, np.cumsum(np.r_[diff, diff[:block]])]
    sizes = np.full(starts.shape[1], block)
    sizes[-1] = n - block * (len(sizes) - 1)
    averages = (sums[starts + sizes] - sums[starts]).sum(axis=1) / n
    return np.quantile(averages, [0.025, 0.975]).tolist()


def evaluate(dates, returns, weights, alpha=0.01, window=500):
    w = np.asarray(weights, dtype=float) / 100
    if len(w) != returns.shape[1] or not np.isclose(w.sum(), 1) or np.any(w < 0):
        raise ValueError("Weights must be nonnegative and sum to 100")
    contributions = -returns * w
    losses = contributions.sum(axis=1)
    f = forecasts(losses, window, alpha)
    mask = dates[window:] >= "19900101"
    days = dates[window:][mask]
    y = losses[window:][mask]
    result = {}
    for name, (var, es) in zip(MODELS, f[:, :, mask], strict=True):
        hits = y > var
        score = (hits.astype(float) - alpha) * (y - var)
        if name == MODELS[0]:
            baseline = score
        uc, ind = coverage(hits, alpha)
        result[name] = dict(
            breaches=int(hits.sum()),
            rate=100 * hits.mean(),
            coverage_p=uc,
            independence_p=ind,
            score=score.mean(),
            mean_var=var.mean(),
            mean_es=es.mean(),
            interval=block_interval(score - baseline),
            breach_loss=float(y[hits].mean()) if hits.any() else None,
            breach_es=float(es[hits].mean()) if hits.any() else None,
        )
    return days, y, f[:, :, mask], contributions[window:][mask], result
