import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cnnClassifier.serving.app import Settings, create_app


class FakePredictor:
    class_names = ["Cyst", "Normal"]

    def predict(self, batch):
        assert batch.shape == (1, 224, 224, 3)
        return np.array([[0.2, 0.8]], dtype=np.float32)


def _png_bytes(color=(120, 60, 200)):
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), color).save(buf, format="PNG")
    return buf.getvalue()


def _settings(tmp_path):
    return Settings(
        model_path=tmp_path / "missing.h5",
        class_indices_path=tmp_path / "class_indices.json",
        reference_stats_path=tmp_path / "reference.json",  # absent: drift monitoring disabled
        inference_log_path=None,
    )


@pytest.fixture
def client(tmp_path):
    app = create_app(settings=_settings(tmp_path), predictor=FakePredictor())
    return TestClient(app)


def test_health_reports_model_loaded(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "model_loaded": True}


def test_predict_returns_label_and_probabilities(client):
    response = client.post("/predict", files={"file": ("ct.png", _png_bytes(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "Normal"
    assert body["confidence"] == pytest.approx(0.8, rel=1e-5)
    assert set(body["probabilities"]) == {"Cyst", "Normal"}


def test_predict_rejects_non_image(client):
    response = client.post("/predict", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert response.status_code == 400


def test_predict_without_model_returns_503(tmp_path):
    client = TestClient(create_app(settings=_settings(tmp_path)))
    assert client.get("/health").json()["model_loaded"] is False
    response = client.post("/predict", files={"file": ("ct.png", _png_bytes(), "image/png")})
    assert response.status_code == 503


def test_metrics_expose_prediction_counter(client):
    client.post("/predict", files={"file": ("ct.png", _png_bytes(), "image/png")})
    text = client.get("/metrics").text
    assert 'predictions_total{label="Normal"} 1.0' in text
    assert "inference_latency_seconds_count" in text
    assert "model_loaded 1.0" in text


def test_inference_log_is_written_when_configured(tmp_path):
    log_path = tmp_path / "inference.jsonl"
    settings = Settings(
        model_path=tmp_path / "missing.h5",
        class_indices_path=tmp_path / "class_indices.json",
        reference_stats_path=tmp_path / "reference.json",
        inference_log_path=log_path,
    )
    client = TestClient(create_app(settings=settings, predictor=FakePredictor()))
    client.post("/predict", files={"file": ("ct.png", _png_bytes(), "image/png")})
    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 1
    assert '"label": "Normal"' in lines[0]
