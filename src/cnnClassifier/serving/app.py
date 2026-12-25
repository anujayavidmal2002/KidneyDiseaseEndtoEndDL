"""FastAPI inference service for the kidney CT classifier.

Endpoints:
    GET  /health   liveness/readiness, reports whether the model is loaded
    POST /predict  multipart image upload -> predicted class and probabilities
    GET  /metrics  Prometheus metrics (latency, predictions, errors, input drift)

Run locally:
    uvicorn cnnClassifier.serving.app:create_app --factory --port 8000
"""
import io
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Protocol

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from cnnClassifier.monitoring.drift import (
    FEATURE_NAMES,
    DriftMonitor,
    image_features,
    load_reference,
)
from cnnClassifier.utils.image import preprocess_image

logger = logging.getLogger("cnnClassifierLogger")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@dataclass(frozen=True)
class Settings:
    model_path: Path
    class_indices_path: Path
    reference_stats_path: Path
    inference_log_path: Optional[Path]
    image_size: tuple = (224, 224)

    @classmethod
    def from_env(cls) -> "Settings":
        log_path = os.getenv("INFERENCE_LOG_PATH", "")
        return cls(
            model_path=Path(os.getenv("MODEL_PATH", "artifacts/training/model.h5")),
            class_indices_path=Path(
                os.getenv("CLASS_INDICES_PATH", "artifacts/training/class_indices.json")
            ),
            reference_stats_path=Path(
                os.getenv("REFERENCE_STATS_PATH", "artifacts/monitoring/reference_stats.json")
            ),
            inference_log_path=Path(log_path) if log_path else None,
        )


class Predictor(Protocol):
    class_names: List[str]

    def predict(self, batch: np.ndarray) -> np.ndarray:
        ...


class KerasPredictor:
    def __init__(self, model_path: Path, class_names: List[str]):
        import tensorflow as tf  # imported lazily: heavy, and not needed by unit tests

        self._model = tf.keras.models.load_model(model_path)
        self.class_names = class_names

    def predict(self, batch: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict(batch, verbose=0))


def load_class_names(path: Path) -> List[str]:
    """class_indices.json maps label -> index (as written by Keras); return labels ordered by index."""
    mapping = json.loads(Path(path).read_text())
    names: List[Optional[str]] = [None] * len(mapping)
    for label, index in mapping.items():
        names[int(index)] = label
    return [name for name in names if name is not None]


def create_app(
    settings: Optional[Settings] = None,
    predictor: Optional[Predictor] = None,
) -> FastAPI:
    """Application factory. Pass `predictor` to run without loading a Keras model (tests)."""
    settings = settings or Settings.from_env()
    registry = CollectorRegistry()

    predictions = Counter(
        "predictions", "Successful predictions by predicted label", ["label"], registry=registry
    )
    errors = Counter("prediction_errors", "Failed prediction requests", registry=registry)
    latency = Histogram(
        "inference_latency_seconds",
        "Model inference latency in seconds",
        buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5),
        registry=registry,
    )
    model_loaded = Gauge("model_loaded", "1 if a model is ready to serve", registry=registry)
    drift_psi = Gauge(
        "input_drift_psi", "PSI of live input features vs training data", ["feature"], registry=registry
    )
    drift_detected = Gauge(
        "input_drift_detected", "1 if input drift is detected on any feature", registry=registry
    )

    state = {"predictor": predictor, "monitor": None}

    if state["predictor"] is None and settings.model_path.exists():
        try:
            state["predictor"] = KerasPredictor(
                settings.model_path, load_class_names(settings.class_indices_path)
            )
            logger.info(f"model loaded from {settings.model_path}")
        except Exception as exc:  # keep the service up; /health reports the problem
            logger.exception(f"failed to load model: {exc}")
    elif state["predictor"] is None:
        logger.warning(f"model not found at {settings.model_path}; /predict will return 503")

    reference = load_reference(settings.reference_stats_path)
    if reference is not None:
        state["monitor"] = DriftMonitor(reference)
    model_loaded.set(1 if state["predictor"] is not None else 0)

    app = FastAPI(title="Kidney CT classifier", version="1.0.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "model_loaded": state["predictor"] is not None}

    @app.post("/predict")
    def predict(file: UploadFile = File(...)):
        if state["predictor"] is None:
            raise HTTPException(status_code=503, detail="model is not loaded")

        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="image too large")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError):
            raise HTTPException(status_code=400, detail="uploaded file is not a valid image")

        predictor_ = state["predictor"]
        try:
            array = preprocess_image(image, settings.image_size)
            start = time.perf_counter()
            probabilities = predictor_.predict(array[np.newaxis, ...])[0]
            latency.observe(time.perf_counter() - start)
        except Exception as exc:
            errors.inc()
            logger.exception(f"prediction failed: {exc}")
            raise HTTPException(status_code=500, detail="prediction failed")

        index = int(np.argmax(probabilities))
        label = predictor_.class_names[index]
        predictions.labels(label=label).inc()

        features = image_features(array)
        _record_drift(features, label)

        return {
            "label": label,
            "confidence": float(probabilities[index]),
            "probabilities": {
                name: float(p) for name, p in zip(predictor_.class_names, probabilities)
            },
        }

    def _record_drift(features: dict, label: str) -> None:
        if settings.inference_log_path is not None:
            settings.inference_log_path.parent.mkdir(parents=True, exist_ok=True)
            record = {"ts": time.time(), "label": label, **features}
            with open(settings.inference_log_path, "a") as f:
                f.write(json.dumps(record) + "\n")

        monitor = state["monitor"]
        if monitor is None:
            return
        report = monitor.observe(features)
        if report is not None and report.sufficient_data:
            for name in FEATURE_NAMES:
                drift_psi.labels(feature=name).set(report.psi.get(name, 0.0))
            drift_detected.set(1 if report.drifted else 0)

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app
