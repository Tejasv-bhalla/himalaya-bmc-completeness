import numpy as np
import pytest

from topic12.fmd import b_value, fmd, mc_val
from topic12.rcompat import bw_nrd0, r_round, r_seq


def test_r_round_matches_r_not_numpy():
    assert r_round(0.15, 1) == 0.1  # R: round(0.15, 1) == 0.1
    assert r_round(2.25, 1) == 2.2
    assert r_round(2.35, 1) == 2.4  # 2.35 is stored slightly above
    assert np.round(0.15, 1) == 0.2  # documents why numpy.round is not used


def test_r_seq_fuzz():
    s = r_seq(0.0, 0.3, 0.1)
    assert len(s) == 4 and s[-1] == pytest.approx(0.3)
    with pytest.raises(ValueError):
        r_seq(1.0, 0.5, 0.1)


def test_bw_nrd0_known_value():
    # bw.nrd0(c(1,2,3,4,5)) = 0.9*min(sd=1.5811, IQR/1.34=1.4925)*5^-0.2 = 0.97358
    assert bw_nrd0(np.array([1, 2, 3, 4, 5.0])) == pytest.approx(0.973585, abs=1e-5)


def test_fmd_counts_and_cumulative():
    m = np.array([1.0, 1.0, 1.1, 1.2, 1.2, 1.2, 1.5])
    d = fmd(m, 0.1)
    assert np.allclose(d["mi"], [1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
    assert d["ni"].tolist() == [2, 1, 3, 0, 0, 1]
    assert d["Ni"].tolist() == [7, 5, 4, 1, 1, 1]
    assert d["ni"].sum() == len(m)


def test_mode_recovers_mc_of_angular_fmd():
    # Synthetic angular FMD with true Mc = 2.0 (test fixture, not data)
    rng = np.random.default_rng(1)
    beta, kappa, mc, n = np.log(10), 3 * np.log(10), 2.0, 20000
    n_c = round(n * (kappa - beta) / kappa)
    m = np.concatenate([mc - 0.05 + rng.exponential(1 / beta, n_c),
                        mc - 0.05 - rng.exponential(1 / (kappa - beta), n - n_c)])
    m = np.round(m, 1)
    assert abs(mc_val(m, "mode") - mc) <= 0.1
    assert abs(b_value(m, mc) - 1.0) < 0.05
