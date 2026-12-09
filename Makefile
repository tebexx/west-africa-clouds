# Linux/macOS/WSL entry points. Each target is a thin wrapper around a Python CLI,
# so everything also works on Windows by running the command directly.
PY ?= python

.PHONY: install install-all lint format test smoke download cube train-seg train-nowcast serve all

install:            ## dev tools only (fast)
	$(PY) -m pip install -e ".[dev]"

install-all:        ## full stack (satpy, torch, pysteps, ...)
	$(PY) -m pip install -e ".[dev,data,ml,nowcast,viz,service]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

test:
	pytest -m "not network"

smoke:              ## Phase 0 criterion: one SEVIRI + one CLM file
	bora-download --collection seviri --limit 1
	bora-download --collection clm --limit 1

download:
	bora-download --collection seviri
	bora-download --collection clm

cube:               ## Phase 1: build (or resume) the data cube, then summarise it
	bora-build-cube
	bora-cube-summary

train-seg:          ## Phase 2: threshold, gradient boosting and U-Net (every seed), then summary
	bora-seg-train-all

train-nowcast:      ## Phase 3
	@echo "not implemented yet (Phase 3)"; exit 1

serve:              ## Phase 4
	@echo "not implemented yet (Phase 4)"; exit 1

all: download cube train-seg train-nowcast
