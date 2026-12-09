FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/var/cache/puls-events/huggingface \
    OMP_NUM_THREADS=2

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
# Garder la version verrouillée de PyTorch avec la roue Linux CPU.
RUN python -m pip install --no-deps --constraint requirements.txt \
    --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu

COPY pyproject.toml README.md ./
COPY src/ src/
RUN python -m pip install --constraint requirements.txt .

COPY data/processed/evenements_bordeaux.json data/processed/
COPY scripts/api_test.py scripts/

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "p9.api:app", "--host", "0.0.0.0", "--port", "8000"]
