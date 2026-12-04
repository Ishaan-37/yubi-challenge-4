IMAGE := yubi-challenge-4

.PHONY: build test bench run run-small

build:
	docker build -t $(IMAGE) .

test:
	python -m unittest discover -s tests -v

bench:
	python -m src.benchmark

run: build
	docker run --rm -e BENCH_CALLS=10000 $(IMAGE) sh -c "python -m unittest discover -s tests -v && python -m src.benchmark"

run-small: build
	docker run --rm --cpus=2 --memory=512m -e BENCH_CALLS=10000 -e BENCH_WORKERS=2 $(IMAGE) python -m src.benchmark
