# One-command entry point:  make run
PYTHON ?= python3
VENV   := .venv
PY     := $(VENV)/bin/python
STAMP  := $(VENV)/.installed

.PHONY: run test bench serve docker-build docker-run clean

$(STAMP): requirements.lock pyproject.toml
	@$(PYTHON) -c 'import sys; assert sys.version_info[:2] == (3, 12), "Python 3.12 required (set PYTHON=...)"'
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --quiet --no-deps -r requirements.lock
	touch $(STAMP)

## Build env, run the full invariant test-suite, then the end-to-end pipeline on sample data.
run: $(STAMP)
	PYTHONPATH=src $(PY) -m pytest
	PYTHONPATH=src $(PY) -m bondengine run --data data/sample --out out

test: $(STAMP)
	PYTHONPATH=src $(PY) -m pytest

bench: $(STAMP)
	PYTHONPATH=src $(PY) -m bondengine bench --bonds 20000

serve: $(STAMP)
	PYTHONPATH=src $(PY) -m bondengine serve --data data/sample

docker-build:
	docker build -t yubi-bondengine .

docker-run: docker-build
	docker run --rm yubi-bondengine

clean:
	rm -rf $(VENV) out .pytest_cache .hypothesis
