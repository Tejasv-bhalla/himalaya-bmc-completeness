# Magnitude of completeness in the Himalaya: a Bayesian approach

ESN-599 Seminar, Topic 12 · Department of Earth Sciences, IIT Roorkee
Tejasv · Mitul Bhale · Supervisor: Prof. Simanchal Padhy

Code that applies the Bayesian Magnitude of Completeness (BMC) method of Mignan et al. (2011, BSSA 101(3),
1371–1385, doi:10.1785/0120100223) to the earthquake catalogue of the Himalayan plate-boundary region,
using the coordinates of NCS (National Center for Seismology, India) seismic stations, from 1970 onward.

It downloads and audits the NCS and ISC catalogues, rebuilds which stations operated in each period,
defines a study band around the Himalayan frontal thrust, maps Mc for 1999–2010, 2011–2019 and
2020–2024, tests the result, and gives one regional Mc per decade for 1970–1998.

## Main results (baseline run)

- Completeness follows the station network: posterior Mc is about 2.5–2.8 around the north-western
  stations and about 4 far from stations; Nepal is the weakest sector.
- Median posterior Mc: 3.53 (1999–2010), 3.54 (2011–2019), 3.17 (2020–2024); the Arunachal sector
  improved from 4.1 to 3.1.
- The Taiwan prior transfers in shape but its σ (0.18) is too small; a calibrated prior (σ 0.29–0.34)
  passes out-of-sample tests.
- Regional ISC mb completeness improved from 4.8 (1970s) to 3.6 (2020–2024).
- The Python port agrees with the author's R package `rseismNet` in 61 of 61 checks.

The choice of Mc estimator moves values by 0.1–0.3, and the posterior σ is a lower bound.

## Quick start

Requires Python 3.12+ (developed on 3.13; the pinned versions in requirements.lock need 3.12) and `make`. R is needed only for the parity check.

```bash
make setup      # .venv with the exact versions in requirements.lock
make test       # 38 tests, about 1 s (2 skip until data/raw and the R outputs exist)
make fetch      # download raw data into data/raw/ (network; slow)
make pipeline   # rebuild every table, run and figure from data/raw/ (about 20 min, offline)
```

Raw and generated data are not in the repository. `make fetch` downloads the current provider data,
which may differ slightly from ours because catalogues are updated; a copy of our saved `data/raw/`
reproduces our numbers exactly.

## Commands

```bash
make parse | audit | stations | design | bmc | historical   # one stage and everything before it
python -m topic12.run_bmc baseline        # one BMC run (or an experiment name, or all)
make setup-r && make reproduce-reference  # install rseismNet, then R vs Python parity (61 checks)
python tools/compare_runs.py runs/<a> runs/<b>                       # determinism check
python tools/make_cell_example.py <run_id> <lon> <lat> <epoch>       # recompute one grid cell
python tools/show_results.py [run_id]     # headline numbers of a run, printed from its output files
make demo                                 # rerun the baseline live (~2 min), check it, open a results page
make demo-quick                           # results page of the presented run, without rerunning
make lock                                 # update requirements.lock to the installed versions
```

How the stages connect, what one BMC run does and where each output goes: `docs/ARCHITECTURE.md`.

## Layout

```
src/topic12/   Python package: acquisition, parsing, audits, study region, BMC port, runs, validation, figures
config/        study.yaml (region, grid, periods), bmc_baseline.yaml (BMC settings), experiments.yaml (sensitivity)
tests/         pytest suite and small fixtures
r/             R script used only for the parity check against rseismNet
tools/         run comparison, single-cell check, results summary, live demo
docs/          ARCHITECTURE.md (how the code runs), rseismnet_port_notes.md (parity with R)
research/      decision_register.csv (every study choice, with evidence), source_registry.csv, references.md
data/          raw/, interim/, processed/ are created by the pipeline; metadata/fetch_log.jsonl logs our downloads
outputs/       created by the pipeline: runs/<run_id>/ (cells.csv, priors.csv, manifest.json, figures), audits,
               sensitivity, historical, reference_parity
```

## Settings and provenance

Settings live only in `config/`; every stage reads them through `topic12.paths`. An unknown experiment
setting is an error, not silently ignored. Change a value together with an entry in
`research/decision_register.csv`.

Raw downloads are never edited and are logged with their query and SHA-256. Every run writes
`manifest.json` with the git commit, a `git_dirty` flag, the settings and the SHA-256 of every input.
Random numbers are seeded per period, so rerunning a configuration reproduces it byte for byte.

## Reference

Mignan, A., Werner, M. J., Wiemer, S., Chen, C.-C., & Wu, Y.-M. (2011). Bayesian estimation of the spatially
varying completeness magnitude of earthquake catalogs. *Bulletin of the Seismological Society of America*,
101(3), 1371–1385. Reference implementation: rseismNet (Mignan), commit 34264097.
