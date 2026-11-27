# syntax=docker/dockerfile:1

# --- Build stage: dependencies in a virtualenv, plus the embedding model -------------------
FROM python:3.11-slim AS build

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# CPU-only torch: the default wheel bundles CUDA (several GB) the server never uses.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

# Without a WORKDIR, `pip install .` runs from `/` and setuptools scans the whole filesystem.
WORKDIR /src
COPY pyproject.toml ./
COPY app ./app
RUN pip install .

# Download the embedding model at build time: a fresh container (e.g. after a free-tier
# instance spins down) then starts without fetching ~500 MB. Must match EMBEDDING_MODEL;
# pass an empty value to download at first start instead.
ARG PRELOAD_EMBEDDING_MODEL=intfloat/multilingual-e5-small
RUN mkdir -p "$HF_HOME" \
    && if [ -n "$PRELOAD_EMBEDDING_MODEL" ]; then \
        python -c "import sys; from sentence_transformers import SentenceTransformer; SentenceTransformer(sys.argv[1])" "$PRELOAD_EMBEDDING_MODEL"; \
    fi

# --- Runtime stage: no build tooling, non-root user ----------------------------------------
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/home/app/.cache/huggingface \
    PORT=8000

RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY --from=build /opt/venv /opt/venv
COPY --from=build --chown=app:app /opt/hf-cache /home/app/.cache/huggingface
COPY --chown=app:app alembic.ini ./
COPY --chown=app:app app ./app

USER app

EXPOSE 8000

# Long start period: the embedding model is loaded (or downloaded) at startup.
HEALTHCHECK --interval=10s --timeout=3s --start-period=180s --retries=5 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f\"http://localhost:{os.environ['PORT']}/health\", timeout=2)"

# Apply pending migrations, then start the API. PORT is set by Render / Railway.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port \"$PORT\" --proxy-headers --forwarded-allow-ips='*'"]
