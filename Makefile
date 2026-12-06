IMAGE := yubi-voiceguard

.PHONY: run docker test bench local clean

run: docker            ## one command: build + test + end-to-end run in Docker
docker:
	docker build -t $(IMAGE) .
	docker run --rm -v "$(CURDIR)/outputs:/app/outputs" $(IMAGE)

test:                  ## local test suite
	PYTHONPATH=src PYTHONHASHSEED=0 python -m pytest

local:                 ## local end-to-end run (no Docker)
	PYTHONPATH=src PYTHONHASHSEED=0 python -m voiceguard run

clean:
	rm -rf outputs data/sample data/stress artifacts .pytest_cache
