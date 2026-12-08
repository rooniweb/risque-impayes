# Image de l'API de scoring : le modèle est lu depuis artefacts/ (produit par `python -m src.pipeline`).
FROM python:3.13-slim

# LightGBM a besoin de la bibliothèque OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt

COPY src/ src/
COPY artefacts/ artefacts/

RUN useradd --create-home --uid 10001 service
USER service

ENV PYTHONUNBUFFERED=1 RISQUE_IMPAYES_ARTEFACTS=/app/artefacts
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/sante')"
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
