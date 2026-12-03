PY := .venv/bin/python

.PHONY: setup test lock setup-r fetch-reference reproduce-reference

RSEISMNET_COMMIT := 34264097f3c1fe3ca5f78d8ae673599903418e1c

setup-r:
	test -d ref/rseismNet_src || git clone -q https://github.com/amignan/rseismNet.git ref/rseismNet_src
	git -C ref/rseismNet_src checkout -q $(RSEISMNET_COMMIT)
	R CMD INSTALL --no-test-load ref/rseismNet_src

# rseismNet's own example data (Southern California; Hauksson et al. 2012), used only for Gate A.
# The catalogue hash must match the one in the fetch log; the station list is a live page and may change.
SOCAL := data/raw/reference_socal
SOCAL_CAT := hs_1981_2011_06_comb_K2_A.cat_so_SCSN_v01
fetch-reference:
	mkdir -p $(SOCAL)
	test -f $(SOCAL)/$(SOCAL_CAT) || curl -fL --retry 3 -C - -o $(SOCAL)/$(SOCAL_CAT) \
	  https://service.scedc.caltech.edu/ftp/catalogs/hauksson/Socal_DD/$(SOCAL_CAT)
	test -f $(SOCAL)/scedc_weblist.txt || curl -fL --retry 3 -o $(SOCAL)/scedc_weblist.txt \
	  https://service.scedc.caltech.edu/station/weblist.php
	echo "45bfe4fc71ddd8b82918eb1bc3377c268acefffa2cd5c31818362ba04c4c0b24  $(SOCAL)/$(SOCAL_CAT)" | shasum -a 256 -c -

# Gate A: run rseismNet on reference data, then compare the Python port with it
reproduce-reference: fetch-reference
	Rscript r/00_reproduce_reference.R
	$(PY) -m topic12.parity

# install the exact versions in requirements.lock; `make lock` updates the lock on purpose
setup:
	python3 -m venv .venv
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -r requirements.lock
	$(PY) -m pip install -q --no-deps -e .

test:
	$(PY) -m pytest -q

lock:
	$(PY) -m pip freeze --exclude-editable > requirements.lock

# ---------------------------------------------------------------- data (network; slow)
.PHONY: fetch fetch-himatibetmap
HTM_COMMIT := f2ae0dda93c0d0785f0e6b6e7f252f05989764c6

fetch-himatibetmap:
	test -d data/raw/himatibetmap/repo || git clone -q https://github.com/HimaTibetMap/HimaTibetMap data/raw/himatibetmap/repo
	git -C data/raw/himatibetmap/repo checkout -q $(HTM_COMMIT)

fetch: fetch-himatibetmap
	$(PY) -m topic12.fetch_ncs
	$(PY) -m topic12.fetch_isc
	$(PY) -m topic12.fetch_stations
	$(PY) -m topic12.fetch_isc_phases
	$(PY) -m topic12.fetch_isc_mags

# ---------------------------------------------------------------- analysis (from raw files; no network)
.PHONY: pipeline parse audit stations design bmc-runs bmc historical
BASELINE = $(shell ls -d outputs/runs/*_bmc_baseline | tail -1 | xargs basename)

parse:
	$(PY) -m topic12.fetch_ncs --parse-only
	$(PY) -m topic12.fetch_stations --parse-only
	$(PY) -m topic12.parse_catalog
	$(PY) -m topic12.fetch_isc_phases --parse-only
	$(PY) -m topic12.fetch_isc_mags --parse-only

audit: parse
	$(PY) -m topic12.audit

stations: audit
	$(PY) -m topic12.station_audit

design: stations
	$(PY) -m topic12.phase4_options
	$(PY) -m topic12.analysis_catalog

bmc-runs: design
	$(PY) -m topic12.run_bmc all

# separate target so that $(BASELINE) is expanded after the new runs exist
bmc: bmc-runs
	$(PY) -m topic12.bmc_figures $(BASELINE)
	$(PY) -m topic12.validate $(BASELINE)
	$(PY) -m topic12.sensitivity

historical: design
	$(PY) -m topic12.historical

pipeline: bmc historical

# ---------------------------------------------------------------- live demonstration
.PHONY: demo demo-quick demo-full demo-full-fast
demo:
	$(PY) tools/demo.py

demo-quick:
	$(PY) tools/demo.py --quick

# rebuild every result and all 27 figures of the paper from data/raw in a separate copy, and compare
# (about 20 minutes); demo-full-fast reuses the four slowest analyses (about 6 minutes)
demo-full:
	$(PY) tools/demo_full.py

demo-full-fast:
	$(PY) tools/demo_full.py --fast

# Report and slide builds are kept outside the repository (local.mk, git-ignored).
-include local.mk
