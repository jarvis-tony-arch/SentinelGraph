# SentinelGraph image for the streaming services (Phase 10); the API and the
# dashboard join it in Phase 11. Data is never baked in: mount ./data and
# ./results (see docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1 \
    MLFLOW_DISABLE_TELEMETRY=true

WORKDIR /app
COPY requirements.lock requirements-stream.lock ./
RUN pip install -r requirements-stream.lock
COPY pyproject.toml README.md ./
COPY configs ./configs
COPY src ./src
COPY tests/fixtures ./tests/fixtures
RUN pip install --no-deps -e . \
    && useradd --create-home --uid 1000 sentinel \
    && mkdir -p data results \
    && chown -R sentinel /app/data /app/results
USER sentinel

ENTRYPOINT ["sentinelgraph"]
CMD ["--help"]
