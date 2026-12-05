.PHONY: run test benchmark serve docker-build docker-run clean

PYTHON ?= python

run:
	$(PYTHON) -m src.cli run

test:
	$(PYTHON) -m unittest discover -s tests -v

benchmark:
	$(PYTHON) -m src.cli benchmark

serve:
	$(PYTHON) -m src.cli serve --host 0.0.0.0 --port 8000

docker-build:
	docker build -t yubi-adversarial-mm:latest .

docker-run: docker-build
	docker run --rm yubi-adversarial-mm:latest

clean:
	rm -rf __pycache__ .pytest_cache reports build dist *.egg-info

