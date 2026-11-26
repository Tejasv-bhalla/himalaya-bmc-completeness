"""Small re-implementations of base-R behaviour that rseismNet results depend on.

Each function mirrors a specific R function so that the Python port gives the same numbers.
Verified against the installed R by tests/test_parity_r.py.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import rankdata


def r_seq(start: float, stop: float, by: float) -> np.ndarray:
    """base::seq(from, to, by) for by > 0 (R's 1e-10 fuzz on the element count)."""
    n = (stop - start) / by
    if n < -1e-10:
        raise ValueError("wrong sign in 'by' argument")  # same failure as R
    k = int(math.floor(n + 1e-10))
    return start + np.arange(k + 1) * by


def r_round(x: float, digits: int = 0) -> float:
    """base::round. R >= 4.0 rounds to the nearest representable value (round(0.15, 1) == 0.1),
    which matches Python's built-in round, not numpy.round (which gives 0.2)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return float("nan")
    return float(round(float(x), digits))


def r_signif(x: float, digits: int = 6) -> float:
    if x == 0 or not math.isfinite(x):
        return float(x)
    return r_round(x, digits - int(math.floor(math.log10(abs(x)))) - 1)


def r_rank(x) -> np.ndarray:
    """base::rank with ties.method = 'average'."""
    return rankdata(x, method="average")


def r_median(x) -> float:
    return float(np.median(np.asarray(x, dtype=float)))


def r_sd(x) -> float:
    """stats::sd(x, na.rm = TRUE): sample SD (n-1); NA if fewer than 2 values."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.std(x, ddof=1)) if x.size >= 2 else float("nan")


def bw_nrd0(x: np.ndarray) -> float:
    """stats::bw.nrd0 (Silverman's rule of thumb), including R's fallbacks for zero spread."""
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        raise ValueError("need at least 2 data points")
    hi = float(np.std(x, ddof=1))
    q75, q25 = np.quantile(x, [0.75, 0.25])  # R type-7 quantiles == numpy default 'linear'
    lo = min(hi, (q75 - q25) / 1.34)
    if not lo:
        lo = hi or abs(x[0]) or 1.0
    return 0.9 * lo * x.size ** (-0.2)


def _bin_dist(x: np.ndarray, w: np.ndarray, xlo: float, xhi: float, n: int) -> np.ndarray:
    """C_BinDist from R's stats package: linear binning onto 2n slots (only first n used)."""
    y = np.zeros(2 * n)
    ixmin, ixmax = 0, n - 2
    xdelta = (xhi - xlo) / (n - 1)
    for xi, wi in zip(x, w):
        if not math.isfinite(xi):
            continue
        xpos = (xi - xlo) / xdelta
        ix = int(math.floor(xpos))
        fx = xpos - ix
        if ixmin <= ix <= ixmax:
            y[ix] += wi * (1 - fx)
            y[ix + 1] += wi * fx
        elif ix == -1:
            y[0] += wi * fx
        elif ix == ixmax + 1:
            y[ix] += wi * (1 - fx)
    return y


def r_density(x, from_: float, to: float, n: int = 512, bw: float | None = None,
              old_coords: bool = False):
    """stats::density.default with kernel='gaussian', bw='nrd0', ext=4, given from/to.
    Matches R >= 4.4 (old.coords = FALSE) by default.

    Returns (x_grid, density) evaluated at n points between from_ and to.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if bw is None:
        bw = bw_nrd0(x)
    n_user = n
    n = max(n, 512)
    if n > 512:
        n = 2 ** math.ceil(math.log2(n))
    lo = from_ - 4 * bw
    up = to + 4 * bw
    w = np.full(x.size, 1.0 / x.size)
    y = _bin_dist(x, w, lo, up, n)
    # R >= 4.4 default old.coords = FALSE; R < 4.4 used 2 * (up - lo)
    span = 2.0 if old_coords else (2 * n - 1) / (n - 1)
    kords = np.linspace(0, span * (up - lo), 2 * n)
    kords[n + 1 : 2 * n] = -kords[n - 1 : 0 : -1]
    kords = np.exp(-0.5 * (kords / bw) ** 2) / (bw * math.sqrt(2 * math.pi))
    conv = np.fft.ifft(np.fft.fft(y) * np.conj(np.fft.fft(kords))) * (2 * n)  # R inverse fft is unnormalised
    kords = np.maximum(0.0, conv.real[:n] / y.size)
    xords = np.linspace(lo, up, n)
    xg = np.linspace(from_, to, n_user)
    return xg, np.interp(xg, xords, kords)
