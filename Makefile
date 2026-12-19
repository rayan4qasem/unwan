PY ?= .venv/bin/python
CITY ?= riyadh

.PHONY: setup data gazetteer exits osm-districts new-districts official roads synth train transformer eval simulate test lint typecheck serve demo label real-import real-eval all check-gold

setup:            ## install everything (uv)
	uv sync --all-extras --group dev

data:             ## download the Overture extract for the city bbox (~60 MB)
	$(PY) -m unwan.geo.download --city $(CITY)

gazetteer:        ## districts / places / streets / buildings + parser lexicons
	$(PY) -m unwan.geo.gazetteer --city $(CITY)

exits:            ## numbered motorway exits from OpenStreetMap (Overpass), added to the places
	$(PY) -m unwan.geo.exits --city $(CITY)

osm-districts:    ## districts Overture lacks, from OpenStreetMap (Overpass), matched by name
	$(PY) -m unwan.geo.osm_districts --city $(CITY)

new-districts:    ## test the OSM districts against the official boundaries (GPL-2.0, local only)
	test -f data/raw/$(CITY)/official_districts.json || $(PY) -m unwan.geo.official --city $(CITY)
	$(PY) -m unwan.eval.new_districts --city $(CITY)

official:         ## opt-in: official district boundaries (GPL-2.0) in a local build, data/official
	mkdir -p data/official && ln -sfn ../raw data/official/raw && ln -sfn ../gold data/official/gold
	UNWAN_DATA=data/official $(PY) -m unwan.geo.official --city $(CITY)
	UNWAN_DATA=data/official $(PY) -m unwan.geo.gazetteer --city $(CITY) --districts official
	@echo "use it with: UNWAN_DATA=data/official make serve"

roads:            ## road graph for routing
	$(PY) -m unwan.routing.graph --city $(CITY)

synth:            ## regenerate the committed synthetic splits (other OSes can differ slightly: float maths)
	$(PY) -m unwan.synth.dataset

train:            ## rules, CRF, BiLSTM-CRF (3 seeds)
	$(PY) -m unwan.parse.train

transformer:      ## small BERT trained from scratch (offline); see the module for CAMeLBERT
	$(PY) -m unwan.parse.hf_finetune --from-scratch

eval:             ## resolver + baselines + calibration + clarification
	$(PY) -m unwan.eval.run_resolver

simulate:         ## failed-delivery simulation + VRPTW scenarios
	$(PY) -m unwan.routing.simulate

all: data gazetteer roads synth train eval simulate

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests scripts demo
	$(PY) -m ruff format --check src tests scripts demo

typecheck:
	$(PY) -m mypy src

check-gold:       ## the challenge set and the published synthetic splits must not change silently
	sha256sum -c data/gold/CHECKSUMS.sha256 data/processed/riyadh/synth/CHECKSUMS.sha256

serve:
	$(PY) -m uvicorn unwan.api.app:app --port 8000

demo:
	$(PY) -m streamlit run demo/app.py

real-import:      ## real addresses from a Google Forms export: make real-import CSV=responses.csv
	$(PY) -m unwan.real import $(CSV) --expand

label:            ## check the pre-labelled spans of the real addresses
	$(PY) -m streamlit run demo/label.py

real-eval:        ## results on the real addresses -> reports/real/
	$(PY) -m unwan.real eval
