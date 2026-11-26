"""Generate SYNTHETIC magnitude vectors used only to compare the Python port with R's mc.val.

These are test fixtures, never data. Run once; outputs are committed.
"""

from pathlib import Path

import math

import numpy as np

OUT = Path(__file__).parent
rng = np.random.default_rng(59912)
beta = np.log(10)


def angular(n, mc, kappa):
    n_c = round(n * (kappa - beta) / kappa)
    return np.concatenate([mc - 0.05 + rng.exponential(1 / beta, n_c),
                           mc - 0.05 - rng.exponential(1 / (kappa - beta), n - n_c)])


def curved(n, mu, sigma):
    m = rng.exponential(1 / beta, n * 20)
    keep = rng.random(m.size) < 0.5 * (1 + np.vectorize(math.erf)((m - mu) / (sigma * np.sqrt(2))))
    return m[keep][:n]


cases = {
    "angular_n1000": np.round(angular(1000, 2.0, 3 * beta), 1),
    "angular_n200": np.round(angular(200, 1.5, 2 * beta), 1),
    "curved": np.round(curved(3000, 2.0, 0.4), 1),
    "small_n8": np.round(angular(8, 2.5, 3 * beta), 1),
    "small_n30": np.round(angular(30, 3.0, 3 * beta), 1),
    "unrounded_n500": angular(500, 2.2, 3 * beta),
}
for name, m in cases.items():
    np.savetxt(OUT / f"mags_{name}.csv", m, fmt="%.6f", header="m", comments="")
    print(name, len(m))
