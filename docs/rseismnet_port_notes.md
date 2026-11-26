# rseismNet → Python port: what was checked and what differs

Reference: rseismNet commit `34264097f3c1fe3ca5f78d8ae673599903418e1c` (v1.0.0, last commit
2019-07-06), run in R 4.6.2. Reproduce with `make setup-r && make reproduce-reference`.
Full results: `outputs/reference_parity/parity_report.md` (61/61 checks pass).

## How the comparison works

R prepares the inputs (the author's own example catalogue: Southern California,
Hauksson et al. 2012, 2008–2011, box 118–116°W, 33–35°N, 26,592 events, 310 CI stations)
and writes them to CSV. R and Python then run on identical rows, so parsing or random
sampling cannot hide algorithm differences. Six SYNTHETIC magnitude vectors in
`tests/fixtures/` test the Mc estimators directly.

| Component | Agreement |
|---|---|
| `bw.nrd0`, `density()` curve and peak | ≤ 5e-15 |
| `mc.val` mode / mbass / gft, `beta.mle` | identical (incl. NA cases) |
| `mc.geogr` grid / circle.cst / circle.opt | identical Mc in every cell |
| `bmc.prior` calibrated, k = 3, 4, 5 | ≤ 5e-14 |
| `bmc.bayes` | ≤ 5e-15 |
| `bmc()` wrapper with 200 bootstraps | same cells observed; all Mc within 0.1; median σ_obs 0.094 vs 0.095 (different RNGs) |

## Things in rseismNet the handoff did not mention

1. **`mode` is a kernel-density peak, not a histogram maximum.** `mc.val(method="mode")`
   takes the peak of R's Gaussian KDE (Silverman bandwidth `bw.nrd0`, 512-point grid from
   min−1 to max+1) and rounds it to `mbin`. R ≥ 4.4 changed the KDE grid (`old.coords`);
   the port follows the current default.
2. **`n.bootstrap = 0` makes the posterior equal the prior everywhere** (σ_obs is NA).
3. **R's `round()` ≠ numpy's.** `round(0.15, 1)` is 0.1 in R, 0.2 in numpy. The port uses
   Python's built-in `round`, which matches R.
4. **Local prior fit (`support="data"`)**: on the reference data R's `nls` fails for
   k = 3, 4, 5 and falls back to the calibrated prior with **k hard-coded to 4**; the
   fallback result is also nested inside the parameter list. An unguarded scipy fit
   "succeeds" with c₁ < 0, c₂ ≈ 0, which is physically meaningless. The port rejects such
   fits (D21) and falls back with the requested k, recording the reason.
5. **Calibrated prior is labelled `support="default"`** in R output.
6. **Calibrated residual line lacks parentheses** — shifts residuals by a constant, so
   σ_pred is unaffected.
7. **Possible crash**: if every grid cell has ≥ nmin events, R's `sapply` returns a matrix
   and bootstrap indexing breaks. Not reproduced in the port.
8. **Example data drift**: the SCEDC station list is now HTML with per-channel epochs; the
   example's fixed-column parsing no longer aligns, so stations are parsed by pattern.
