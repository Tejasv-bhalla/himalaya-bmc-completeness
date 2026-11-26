# How the code runs

The analysis is a pipeline of Python modules in `src/topic12/`. Each stage is started by one `make`
target, reads files written by earlier stages and writes its own files. Stages never call each other
directly, so any stage can be rerun or inspected on its own. `make` targets are chained: `make bmc`
first rebuilds every stage it depends on.

## Stages

| # | Target | Modules | Reads | Writes |
|---|---|---|---|---|
| 1 | `make fetch` (network) | `fetch_ncs`, `fetch_isc`, `fetch_stations`, `fetch_isc_phases`, `fetch_isc_mags` | provider web services | `data/raw/` (unchanged responses), `data/metadata/fetch_log.jsonl` (URL, time, SHA-256) |
| 2 | `make parse` | `parse_catalog` and the `--parse-only` mode of each fetch module | `data/raw/` | `data/processed/events_ncs.csv`, `events_isc.csv`, station tables |
| 3 | `make audit stations` | `audit`, `station_audit` | processed catalogues, ISC phase readings | NCS–ISC matching; `data/processed/stations_by_epoch.csv` |
| 4 | `make design` | `phase4_options`, `analysis_catalog`, `region` | the above, HimaTibetMap faults | `data/processed/analysis_catalog.csv`, `region_band.geojson` |
| 5 | `make bmc` | `run_bmc` → `bmc`, `fmd`; then `bmc_figures`, `validate`, `sensitivity` | analysis catalogue, stations, `config/` | `outputs/runs/<run_id>/` per run; `outputs/sensitivity/` |
| 6 | `make historical` | `historical` | processed catalogues | `outputs/historical/` (one regional Mc per decade, 1970–1998) |

`make pipeline` runs stages 2–6 from the saved raw files, with no network (about 20 minutes).
`make reproduce-reference` runs the R parity check (`r/00_reproduce_reference.R`, `topic12.parity`).

## One BMC run

`python -m topic12.run_bmc <name>` (`baseline`, an experiment from `config/experiments.yaml`, or `all`).

1. `settings(name)` merges `config/bmc_baseline.yaml` with the experiment's overrides. An unknown
   experiment or key raises an error.
2. The three periods (`study.yaml: periods.bmc_epochs`) run in parallel processes (`run_epoch`).
   Each period seeds its own generator: `np.random.default_rng([seed, first_year])`.
3. `band_grid()`: a 0.1° grid over `region.grid_box`, kept inside the study band (7,117 cells).
4. `bmc.mc_geogr()`: per cell, the distance to the k-th nearest station (`kth_nearest`), the adaptive
   radius (`prior_radius`, from the Taiwan prior as in rseismNet), the events inside it, and, with at
   least `nmin` events, `n_bootstrap` resamples of `fmd.mc_val` (MAXC by default). Mean and SD give the
   observed Mc and σ.
5. For each prior support (default, calibrated, data), `bmc.bmc_prior()` sets c1, c2, c3 and σ, and
   `bmc.bmc_bayes()` combines prior and observation as a precision-weighted average. Cells without an
   observation take the prior.
6. Writes `cells.csv` (cells × periods × supports), `priors.csv` and `manifest.json`.

`bmc.py` lists every deliberate difference from the R package at the top of the file;
`docs/rseismnet_port_notes.md` describes the parity check.

## Settings

| File | Holds |
|---|---|
| `config/study.yaml` | region band around the frontal thrust, grid extent, BMC periods, historical decades |
| `config/bmc_baseline.yaml` | seed, Mc method, mapping, grid step, k, bootstraps, nmin, prior used for maps |
| `config/experiments.yaml` | the nine sensitivity experiments, each overriding baseline keys |

All modules read these through `topic12.paths` (`band_km()`, `bmc_epochs()`, `historical_decades()`,
`grid_box()`, `load_config()`). Each choice is justified in `research/decision_register.csv`
(IDs such as D08 appear in code comments and config).

## Provenance and determinism

- Raw responses are never edited; every download is logged with its query and SHA-256.
- Every run writes `manifest.json`: run ID, git commit, `git_dirty`, Python version, settings and the
  SHA-256 of every input file (paths relative to the repository).
- Seeded random numbers make a rerun byte-identical. Compare two runs with
  `python tools/compare_runs.py runs/<a> runs/<b>` (paths relative to `outputs/`).
- `python tools/make_cell_example.py <run_id> <lon> <lat> <epoch>` recomputes one cell from the
  catalogue and checks it against the run.

## Tests

`make test` runs 38 tests in about a second: geometry and distances, the study-region polygon, Mc
estimators against fixed vectors, Bayesian combination, parsers, magnitude priority, duplicates,
config helpers, experiment validation and manifests. Tests needing downloaded data or R outputs are
skipped when those are absent.

## Adding an experiment

Add an entry under `sensitivity:` in `config/experiments.yaml` with the keys to override (any key of
`bmc_baseline.yaml`, or `drop_aftershocks`, `magnitude_column`, `station_set`), then run
`python -m topic12.run_bmc <name>`. Record the reason in the decision register.
