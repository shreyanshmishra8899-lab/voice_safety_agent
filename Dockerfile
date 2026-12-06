# Reproducible build: pinned base image tag + hash-locked dependencies.
FROM python:3.11.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.lock .
RUN pip install --require-hashes -r requirements.lock

COPY pyproject.toml pytest.ini ./
COPY scripts ./scripts
COPY src ./src
COPY tests ./tests
COPY data/examples ./data/examples

# Guard against CRLF line endings from a Windows checkout.
RUN sed -i 's/\r$//' scripts/entrypoint.sh && chmod +x scripts/entrypoint.sh \
    && python -m voiceguard train

# No args: run invariant tests, then the end-to-end audit + benchmark.
# With args: pass through to the CLI, e.g. `audit --input /data/calls.jsonl`.
ENTRYPOINT ["/app/scripts/entrypoint.sh"]
