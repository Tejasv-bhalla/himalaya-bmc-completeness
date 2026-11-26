import math

import numpy as np
import pandas as pd
import pytest

from topic12.bmc import TAIWAN_PRIOR, bmc_bayes, mc_pred_from, prior_radius


def _obs(mc, sig):
    return pd.DataFrame({"lon": [0.0] * len(mc), "lat": [0.0] * len(mc), "mc_obs": mc, "sigma_obs": sig})


def test_posterior_reference_arithmetic():
    # Handoff unit test (hypothetical values, not data)
    r = bmc_bayes(_obs([2.6], [0.4]), [2.0], [0.2])
    assert r["mc_post"][0] == pytest.approx(2.12)
    assert r["sigma_post"][0] == pytest.approx(math.sqrt(0.032))
    assert not r["prior_only"][0]


def test_posterior_equals_precision_weighted_mean():
    mo, so, mp, sp = 3.1, 0.25, 2.7, 0.18
    r = bmc_bayes(_obs([mo], [so]), [mp], [sp])
    w = (mp / sp**2 + mo / so**2) / (1 / sp**2 + 1 / so**2)
    assert r["mc_post"][0] == pytest.approx(w)
    assert r["sigma_post"][0] < min(so, sp)


@pytest.mark.parametrize("mc,sig", [(np.nan, np.nan), (2.5, np.nan), (np.nan, 0.2)])
def test_missing_observation_gives_prior_only(mc, sig):
    r = bmc_bayes(_obs([mc], [sig]), [2.0], [0.2])
    assert r["prior_only"][0]
    assert r["mc_post"][0] == 2.0 and r["sigma_post"][0] == 0.2


def test_taiwan_k5_prior_value():
    assert mc_pred_from(TAIWAN_PRIOR[5], [100.0])[0] == pytest.approx(2.807, abs=1e-3)


def test_prior_radius_matches_handoff_formula():
    p = TAIWAN_PRIOR[4]
    # independently computed: k=4, d=100 km -> Delta d = 52.4 km, R = 26.2 km
    assert prior_radius(np.array([100.0]), p, dbin=0.1)[0] == pytest.approx(26.2, abs=0.05)
    # tiny distances are floored at the half cell diagonal
    rmin = math.sqrt(2) * 0.1 / 2 * 111
    assert prior_radius(np.array([0.5]), p, dbin=0.1)[0] == pytest.approx(rmin)
