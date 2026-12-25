# Inference API image: FastAPI + TensorFlow (CPU) serving the kidney CT classifier.
# The model is NOT baked into the image; the Kubernetes init container downloads
# model.h5, class_indices.json and reference_stats.json from S3 into /models.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MODEL_PATH=/models/model.h5 \
    CLASS_INDICES_PATH=/models/class_indices.json \
    REFERENCE_STATS_PATH=/models/reference_stats.json

WORKDIR /app

COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

COPY src ./src
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/logs /models \
    && chown -R app:app /app /models

USER 10001
EXPOSE 8000

CMD ["uvicorn", "cnnClassifier.serving.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
