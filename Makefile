PY ?= python

.PHONY: synthetic ghcn figures test data all

synthetic:          ## study 1 (about 15 minutes)
	$(PY) scripts/1_synthetic.py

ghcn:               ## study 2, needs data/ghcn (see README)
	$(PY) scripts/2_ghcn.py

figures:
	$(PY) scripts/3_figures.py

test:
	$(PY) -m pytest -q tests

all: test synthetic ghcn figures

data:               ## download GHCN-M v4 (unadjusted) into data/ghcn
	mkdir -p data/ghcn
	curl -L -o data/ghcn/ghcnm.tavg.latest.qcu.tar.gz https://www.ncei.noaa.gov/pub/data/ghcn/v4/ghcnm.tavg.latest.qcu.tar.gz
	tar -xzf data/ghcn/ghcnm.tavg.latest.qcu.tar.gz -C data/ghcn
