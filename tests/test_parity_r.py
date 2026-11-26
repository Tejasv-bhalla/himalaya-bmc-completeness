"""Gate A check: every Python-vs-R parity check must pass.

Needs R outputs from `make reproduce-reference`; skipped if they are absent.
"""

import pandas as pd
import pytest

from topic12.paths import OUTPUTS

RESULTS = OUTPUTS / "reference_parity" / "parity_results.csv"


@pytest.mark.skipif(not RESULTS.exists(), reason="run `make reproduce-reference` first")
def test_all_parity_checks_pass():
    df = pd.read_csv(RESULTS)
    failed = df.loc[~df["pass"], "check"].tolist()
    assert not failed, f"parity failures: {failed}"
