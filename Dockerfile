FROM python:3.11-slim

# libgomp : requis par LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src/ src/
COPY api/ api/
COPY dashboard/ dashboard/

ENV PYTHONPATH=/app/src \
    ARTIFACTS_DIR=/app/artifacts \
    PYTHONUNBUFFERED=1

# Les artefacts (modèle, prévisions) sont montés au lancement : voir docker-compose.yml
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
