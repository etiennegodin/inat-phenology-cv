# Hugging Face Spaces (Docker SDK) container for inat-phenology-cv
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/huggingface \
    MODEL_DEVICE=auto \
    INAT_APP_HOST=0.0.0.0 \
    PORT=7860 \
    INAT_APP_DB_PATH=/tmp/inat_app/inference.duckdb \
    INAT_APP_PHOTO_CACHE_DIR=/tmp/inat_app/photos \
    INAT_APP_SQL_DIR=/app/queries

# System libs required by Pillow / git-free wheel builds
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# HF Spaces runs containers as non-root UID 1000
RUN useradd -m -u 1000 user
WORKDIR /app

# Install submodule + app package first for better layer caching
COPY pyproject.toml README.md ./
COPY external/inat_dataset_tools ./external/inat_dataset_tools
COPY src ./src
COPY configs ./configs
COPY queries ./queries

RUN pip install --upgrade pip \
    && pip install "./external/inat_dataset_tools[client,sql]" \
    && pip install ".[app]"

RUN mkdir -p /tmp/inat_app/photos /tmp/huggingface \
    && chown -R user:user /app /tmp/inat_app /tmp/huggingface

USER user

EXPOSE 7860

CMD ["uvicorn", "plant_pheno.app:app", "--host", "0.0.0.0", "--port", "7860"]
