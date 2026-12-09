.PHONY: setup test ci benchmark report clean

setup:
	pip install -r requirements.txt
	pip install -e . --no-deps

test:
	python -m pytest -q

ci:            # fast configuration: whole pipeline in about a minute, writes to outputs/ci
	python -m adalloc run --config configs/ci.yaml

benchmark:     # full benchmark: regenerates results/, docs/decision_memo.md and the README tables
	python -m adalloc run --config configs/full.yaml

report:        # rebuild figures/memo/README tables from saved results only
	python -m adalloc report --config configs/full.yaml

clean:
	rm -rf data outputs .pytest_cache
