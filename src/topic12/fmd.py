"""Frequency-magnitude distribution and Mc estimators.

Line-by-line port of rseismNet R/fmd.R (commit 34264097f3c1fe3ca5f78d8ae673599903418e1c).
R quirks that affect numbers are reproduced on purpose and marked "R-compat".
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

from .rcompat import r_density, r_median, r_rank, r_round, r_seq, r_signif


def fmd(m, mbin: float = 0.1) -> dict:
    """Non-cumulative (ni) and cumulative (Ni) FMD on bins mi. Port of rseismNet::fmd."""
    m = np.asarray(m, dtype=float)
    m = m[~np.isnan(m)]
    mmin, mmax = m.min(), m.max()
    mi = r_seq(math.floor(mmin / mbin) * mbin, math.ceil(mmax / mbin) * mbin, mbin)
    breaks = np.append(mi, mmax + mbin) - mbin / 2
    ni = _r_hist_counts(m, breaks)
    Ni = np.cumsum(ni[::-1])[::-1]
    return {"mi": mi, "ni": ni, "Ni": Ni}


def _r_hist_counts(x: np.ndarray, breaks: np.ndarray) -> np.ndarray:
    """graphics::hist counts with right=TRUE, include.lowest=TRUE and R's break fuzz."""
    nb = len(breaks)
    diff_fuzz = 1e-7 * np.median(np.diff(breaks))
    fuzzy = breaks.copy()
    fuzzy[0] -= diff_fuzz  # include.lowest
    fuzzy[1:] += diff_fuzz
    # interval (b_i, b_{i+1}] ; first interval closed on the left via fuzz
    idx = np.searchsorted(fuzzy, x, side="left") - 1
    counts = np.zeros(nb - 1, dtype=int)
    ok = (idx >= 0) & (idx < nb - 1)
    np.add.at(counts, idx[ok], 1)
    return counts


def beta_mle(m, mc: float, mbin: float = 0.1) -> float:
    """Aki (1965) MLE of beta = b*ln(10). Port of rseismNet::beta.mle."""
    m = np.asarray(m, dtype=float)
    return 1.0 / (np.mean(m[m > mc - mbin / 2]) - (mc - mbin / 2))


def b_value(m, mc: float, mbin: float = 0.1) -> float:
    return beta_mle(m, mc, mbin) / math.log(10)


def mc_val(m, method: str = "mode", mbin: float = 0.1) -> float:
    """Completeness magnitude from an FMD. Port of rseismNet::mc.val.

    mode  : peak of R's Gaussian kernel density (bw.nrd0) of magnitudes, rounded to mbin.
            NOTE: not a histogram argmax.
    mbass : Amorese (2007) median-based slope change point.
    gft   : Wiemer & Wyss (2000) goodness-of-fit, R=0.05 then 0.10, else mode.
    """
    m = np.asarray(m, dtype=float)
    digits = int(round(math.log10(1 / mbin)))
    if method == "mode":
        xs, ys = r_density(m, m.min() - 1, m.max() + 1)
        return r_round(xs[int(np.argmax(ys))], digits)
    if method == "mbass":
        return _mbass(m, mbin)
    if method == "gft":
        return _gft(m, mbin)
    raise ValueError(f"unknown method {method!r}")


def _wilcox_p(x: np.ndarray, y: np.ndarray) -> float:
    """R wilcox.test(x, y, exact=FALSE, correct=TRUE)$p.value (two-sided, tie-corrected)."""
    n1, n2 = len(x), len(y)
    r = r_rank(np.concatenate([x, y]))
    w = r[:n1].sum() - n1 * (n1 + 1) / 2
    z = w - n1 * n2 / 2
    _, t = np.unique(np.concatenate([x, y]), return_counts=True)
    n = n1 + n2
    sigma = math.sqrt((n1 * n2 / 12) * ((n + 1) - np.sum(t**3 - t) / (n * (n - 1))))
    if sigma == 0:
        return float("nan")
    z = (z - math.copysign(0.5, z) if z != 0 else 0.0) / sigma
    return float(2 * min(ndtr(z), ndtr(-z)))


def _mbass(m: np.ndarray, mbin: float) -> float:
    d = fmd(m, mbin)
    mi, ni = d["mi"], d["ni"].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.log10(ni)
        sl = (lg[1:] - lg[:-1]) / (mi[1:] - mi[:-1])
    mincr = mi[1:]
    keep = np.isfinite(sl)  # R: Inf -> NA, NaN is NA, then drop
    sl, mincr = sl[keep].copy(), mincr[keep]
    N = len(sl)
    if N == 0:
        return float("nan")
    pva, tau = [], []
    n0 = None
    for _ in range(3):
        rk = r_rank(sl)
        SA = np.abs(2 * np.cumsum(rk) - np.arange(1, N + 1) * (N + 1))
        indmax = int(np.argmax(SA)) + 1  # 1-based, first max
        if indmax > 2 and indmax <= N - 2:
            p = _wilcox_p(sl[:indmax], sl[indmax:])
            if p < 0.05:
                pva.append(p)
                tau.append(indmax)
                if len(pva) > 1:  # undo previous centring (both medians taken before edits)
                    med1, med2 = r_median(sl[:n0]), r_median(sl[n0:])
                    sl[:n0] += med1
                    sl[n0:] += med2
                med1, med2 = r_median(sl[:indmax]), r_median(sl[indmax:])
                sl[:indmax] -= med1
                sl[indmax:] -= med2
                n0 = indmax
    if not pva:
        return float("nan")
    ip = np.argsort(np.asarray(pva), kind="stable")
    return r_signif(mincr[tau[ip[0]] - 1])


def _gft(m: np.ndarray, mbin: float) -> float:
    d = fmd(m, mbin)
    mi, Ni = d["mi"], d["Ni"].astype(float)
    mmin = mc_val(m, "mode", mbin)
    mscan = r_seq(mmin, m.max() - mbin, mbin)
    Rv = []
    for ms in mscan:
        sel_m = m > ms - mbin / 2
        bi = beta_mle(m[sel_m], ms, mbin) / math.log(10)
        ai = math.log10(sel_m.sum()) + bi * ms
        pred = 10 ** (ai - bi * mi)
        sel = mi > ms - mbin / 2
        Rv.append(np.sum(np.abs(Ni[sel] - pred[sel])) / np.sum(Ni[sel]))
    Rv = np.asarray(Rv)
    for thr in (0.05, 0.10):
        hit = np.nonzero(Rv <= thr)[0]
        if hit.size:
            return float(mscan[hit[0]])
    return mmin
