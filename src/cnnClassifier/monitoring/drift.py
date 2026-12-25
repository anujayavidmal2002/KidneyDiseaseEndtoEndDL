"""Input data drift detection based on the Population Stability Index (PSI).

Every image is summarised by a small feature vector (per-channel mean and standard
deviation of the normalised pixels). A reference distribution for each feature is
learned from the training data. Live traffic is compared against that reference:
a PSI above the threshold (0.2 is the usual "significant shift" cut-off) means the
inputs no longer look like the data the model was trained on.

Usage:
    python -m cnnClassifier.monitoring.drift build-reference --data DIR --out FILE
    python -m cnnClassifier.monitoring.drift check --reference FILE --live FILE.jsonl --report FILE
        (exit code 0 = no drift, 3 = drift detected, 4 = not enough live data)
"""
import argparse
import json
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

FEATURE_NAMES = ("mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b")
DEFAULT_BINS = 10
PSI_THRESHOLD = 0.2
MIN_SAMPLES = 50
EXIT_NO_DRIFT = 0
EXIT_DRIFT = 3
EXIT_INSUFFICIENT_DATA = 4

_EPS = 1e-6
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def image_features(image: np.ndarray) -> dict:
    """Summarise an H x W x 3 image with values in [0, 1] into FEATURE_NAMES."""
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"expected an H x W x 3 image, got shape {image.shape}")
    pixels = image.reshape(-1, 3)
    values = np.concatenate([pixels.mean(axis=0), pixels.std(axis=0)])
    return {name: float(v) for name, v in zip(FEATURE_NAMES, values)}


def _bin_edges(inner: np.ndarray) -> np.ndarray:
    """Full bin edges covering the whole real line, given the inner edges."""
    return np.concatenate([[-np.inf], inner, [np.inf]])


def _proportions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(values, bins=edges)
    total = counts.sum()
    if total == 0:
        return np.full(len(counts), 1.0 / len(counts))
    return counts / total


def build_reference(rows: Sequence[Mapping[str, float]], bins: int = DEFAULT_BINS) -> dict:
    """Learn per-feature quantile bins and their training proportions."""
    if not rows:
        raise ValueError("cannot build a reference from zero samples")
    features = {}
    for name in FEATURE_NAMES:
        values = np.array([row[name] for row in rows], dtype=float)
        quantiles = np.quantile(values, np.linspace(0, 1, bins + 1))[1:-1]
        inner = np.unique(quantiles)
        edges = _bin_edges(inner)
        features[name] = {
            "edges": [float(e) for e in inner],
            "proportions": [float(p) for p in _proportions(values, edges)],
        }
    return {"n_samples": len(rows), "bins": bins, "features": features}


def load_reference(path: Path) -> Optional[dict]:
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def psi(expected: Sequence[float], actual: Sequence[float]) -> float:
    """Population Stability Index between two binned distributions."""
    e = np.clip(np.asarray(expected, dtype=float), _EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), _EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


@dataclass
class DriftReport:
    n_samples: int
    threshold: float
    sufficient_data: bool
    psi: dict = field(default_factory=dict)
    drifted_features: list = field(default_factory=list)

    @property
    def drifted(self) -> bool:
        return self.sufficient_data and bool(self.drifted_features)

    def to_dict(self) -> dict:
        return {
            "n_samples": self.n_samples,
            "threshold": self.threshold,
            "sufficient_data": self.sufficient_data,
            "drifted": self.drifted,
            "psi": self.psi,
            "drifted_features": self.drifted_features,
        }


def detect_drift(
    reference: dict,
    rows: Sequence[Mapping[str, float]],
    threshold: float = PSI_THRESHOLD,
    min_samples: int = MIN_SAMPLES,
) -> DriftReport:
    n = len(rows)
    if n < min_samples:
        return DriftReport(n_samples=n, threshold=threshold, sufficient_data=False)

    scores, drifted = {}, []
    for name, spec in reference["features"].items():
        values = np.array([row[name] for row in rows if name in row], dtype=float)
        edges = _bin_edges(np.asarray(spec["edges"], dtype=float))
        score = psi(spec["proportions"], _proportions(values, edges))
        scores[name] = score
        if score > threshold:
            drifted.append(name)
    return DriftReport(
        n_samples=n,
        threshold=threshold,
        sufficient_data=True,
        psi=scores,
        drifted_features=drifted,
    )


class DriftMonitor:
    """Keeps a rolling window of live feature vectors and checks it periodically."""

    def __init__(
        self,
        reference: dict,
        window: int = 500,
        min_samples: int = MIN_SAMPLES,
        threshold: float = PSI_THRESHOLD,
        check_every: int = 25,
    ):
        self.reference = reference
        self.min_samples = min_samples
        self.threshold = threshold
        self.check_every = check_every
        self._rows = deque(maxlen=window)
        self._seen = 0

    def observe(self, features: Mapping[str, float]) -> Optional[DriftReport]:
        """Record one request; returns a fresh report every `check_every` requests."""
        self._rows.append(dict(features))
        self._seen += 1
        if self._seen % self.check_every != 0:
            return None
        return detect_drift(self.reference, list(self._rows), self.threshold, self.min_samples)


def _read_jsonl(path: Path, last_n: Optional[int]) -> list:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows[-last_n:] if last_n else rows


def _iter_images(data_dir: Path):
    for path in sorted(data_dir.rglob("*")):
        if path.suffix.lower() in _IMAGE_EXTENSIONS:
            yield path


def _build_reference_cli(args) -> int:
    from PIL import Image

    from cnnClassifier.utils.image import preprocess_image

    size = args.image_size
    rows = []
    for path in _iter_images(Path(args.data)):
        with Image.open(path) as img:
            rows.append(image_features(preprocess_image(img, (size, size))))
        if args.max_images and len(rows) >= args.max_images:
            break
    reference = build_reference(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reference, indent=2))
    print(f"reference built from {len(rows)} images -> {out}")
    return 0


def _check_cli(args) -> int:
    reference = load_reference(Path(args.reference))
    if reference is None:
        print(f"reference file not found: {args.reference}", file=sys.stderr)
        return EXIT_INSUFFICIENT_DATA
    rows = _read_jsonl(Path(args.live), args.last_n)
    report = detect_drift(reference, rows, threshold=args.threshold, min_samples=args.min_samples)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report.to_dict(), indent=2))
    print(json.dumps(report.to_dict(), indent=2))
    if not report.sufficient_data:
        return EXIT_INSUFFICIENT_DATA
    return EXIT_DRIFT if report.drifted else EXIT_NO_DRIFT


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Input drift detection (PSI)")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build-reference", help="learn the reference distribution from images")
    build.add_argument("--data", required=True, help="directory with training images")
    build.add_argument("--out", required=True, help="output JSON path")
    build.add_argument("--image-size", type=int, default=224)
    build.add_argument("--max-images", type=int, default=0, help="0 means use all images")
    build.set_defaults(func=_build_reference_cli)

    check = sub.add_parser("check", help="compare live inference features against the reference")
    check.add_argument("--reference", required=True)
    check.add_argument("--live", required=True, help="JSON lines written by the API")
    check.add_argument("--report", help="optional output path for the JSON report")
    check.add_argument("--last-n", type=int, default=500)
    check.add_argument("--threshold", type=float, default=PSI_THRESHOLD)
    check.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    check.set_defaults(func=_check_cli)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
