PY ?= .venv/bin/python
CITY ?= riyadh

.PHONY: setup data gazetteer roads synth train transformer eval simulate test lint typecheck serve demo all check-gold

setup:            ## install everything (uv)
	uv sync --all-extras --group dev

data:             ## download the Overture extract for the city bbox (~60 MB)
	$(PY) -m unwan.geo.download --city $(CITY)

gazetteer:        ## districts / places / streets / buildings + parser lexicons
	$(PY) -m unwan.geo.gazetteer --city $(CITY)

roads:            ## road graph for routing
	$(PY) -m unwan.routing.graph --city $(CITY)

synth:            ## synthetic addresses (template + noise), split by district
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

check-gold:       ## the challenge set must not change silently
	cd data/gold && sha256sum -c CHECKSUMS.sha256

serve:
	$(PY) -m uvicorn unwan.api.app:app --port 8000

demo:
	$(PY) -m streamlit run demo/app.py
