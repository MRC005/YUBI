# Reproducible container: base image pinned by content digest + fully pinned dependency lock.
FROM python:3.12.8-slim-bookworm@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    HYPOTHESIS_PROFILE=ci

WORKDIR /app
COPY requirements.lock .
RUN pip install --no-deps --root-user-action=ignore -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY data ./data

RUN useradd --create-home runner && chown -R runner /app
USER runner

# Default: full test-suite, then end-to-end pipeline on the sample data.
CMD ["sh", "-c", "python -m pytest && python -m bondengine run --data data/sample --out out"]
