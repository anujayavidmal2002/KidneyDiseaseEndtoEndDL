import json

import numpy as np
import pytest

from cnnClassifier.monitoring.drift import (
    FEATURE_NAMES,
    DriftMonitor,
    build_reference,
    detect_drift,
    image_features,
    main,
    psi,
)


def _rows(n, mean=0.5, std=0.1, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        values = rng.normal(mean, std, size=6)
        rows.append(dict(zip(FEATURE_NAMES, values.tolist())))
    return rows


def test_image_features_are_per_channel_mean_and_std():
    image = np.zeros((4, 4, 3), dtype=np.float32)
    image[..., 0] = 1.0
    feats = image_features(image)
    assert set(feats) == set(FEATURE_NAMES)
    assert feats["mean_r"] == pytest.approx(1.0)
    assert feats["mean_g"] == pytest.approx(0.0)
    assert feats["std_r"] == pytest.approx(0.0)


def test_image_features_rejects_wrong_shape():
    with pytest.raises(ValueError):
        image_features(np.zeros((4, 4), dtype=np.float32))


def test_psi_is_zero_for_identical_distributions():
    assert psi([0.25, 0.25, 0.5], [0.25, 0.25, 0.5]) == pytest.approx(0.0, abs=1e-9)


def test_psi_grows_with_shift():
    assert psi([0.5, 0.5], [0.9, 0.1]) > psi([0.5, 0.5], [0.6, 0.4]) > 0


def test_no_drift_on_same_distribution():
    reference = build_reference(_rows(1000, seed=1))
    report = detect_drift(reference, _rows(300, seed=2))
    assert report.sufficient_data
    assert not report.drifted
    assert report.drifted_features == []


def test_drift_detected_on_shifted_distribution():
    reference = build_reference(_rows(1000, mean=0.5, seed=1))
    report = detect_drift(reference, _rows(300, mean=0.8, seed=3))
    assert report.drifted
    assert "mean_r" in report.drifted_features


def test_insufficient_data_never_reports_drift():
    reference = build_reference(_rows(1000, seed=1))
    report = detect_drift(reference, _rows(10, mean=0.9, seed=4), min_samples=50)
    assert not report.sufficient_data
    assert not report.drifted


def test_monitor_checks_every_n_requests():
    reference = build_reference(_rows(500, seed=1))
    monitor = DriftMonitor(reference, min_samples=20, check_every=10)
    reports = [monitor.observe(row) for row in _rows(30, seed=5)]
    returned = [r for r in reports if r is not None]
    assert len(returned) == 3


def test_cli_build_reference_from_image_folder(tmp_path):
    from PIL import Image

    data = tmp_path / "data" / "Normal"
    data.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(12):
        pixels = rng.integers(0, 255, size=(40, 30, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(data / f"img{i}.png")

    out = tmp_path / "out" / "reference.json"
    assert main(["build-reference", "--data", str(tmp_path / "data"), "--out", str(out)]) == 0
    reference = json.loads(out.read_text())
    assert reference["n_samples"] == 12
    assert set(reference["features"]) == set(FEATURE_NAMES)


def test_cli_check_exit_codes(tmp_path):
    reference_path = tmp_path / "reference.json"
    reference_path.write_text(json.dumps(build_reference(_rows(1000, seed=1))))

    live = tmp_path / "live.jsonl"
    live.write_text("\n".join(json.dumps(r) for r in _rows(200, mean=0.5, seed=6)))
    assert main(["check", "--reference", str(reference_path), "--live", str(live)]) == 0

    shifted = tmp_path / "shifted.jsonl"
    shifted.write_text("\n".join(json.dumps(r) for r in _rows(200, mean=0.9, seed=7)))
    assert main(["check", "--reference", str(reference_path), "--live", str(shifted)]) == 3
