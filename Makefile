.PHONY: setup test lint run calibrate bench dedupe
setup:
	pip install -r requirements.txt && python tools/download_models.py
test:
	pytest
lint:
	ruff check identityflow tools tests run.py
run:
	python run.py --source samples/sample2.mp4
calibrate:
	python tools/calibrate_threshold.py --source samples/sample.mp4 samples/sample2.mp4
bench:
	python tools/benchmark.py --source samples/sample2.mp4
dedupe:
	python tools/dedupe_identities.py
