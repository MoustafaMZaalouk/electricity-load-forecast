export PYTHONPATH := src

.PHONY: test smoke run lint
test:
	python -m pytest -q
smoke:
	python -m loadfc.run --folds 1 --out /tmp/load-smoke
run:
	python -m loadfc.run
lint:
	ruff check .
