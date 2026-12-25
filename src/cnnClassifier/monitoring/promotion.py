"""Decide whether a newly trained model may replace the one being served.

A candidate is promoted when its accuracy is within `tolerance` of the currently
served model (or when there is no current model yet). The decision is printed as
`promote=true|false` so a CI step can append it to $GITHUB_OUTPUT.

Usage:
    python -m cnnClassifier.monitoring.promotion --candidate scores.json --current current_scores.json
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Optional

DEFAULT_TOLERANCE = 0.01


def should_promote(candidate_accuracy: float, current_accuracy: Optional[float],
                   tolerance: float = DEFAULT_TOLERANCE) -> bool:
    if current_accuracy is None:
        return True
    return candidate_accuracy >= current_accuracy - tolerance


def _accuracy(path: Path) -> float:
    return float(json.loads(path.read_text())["accuracy"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Model promotion gate")
    parser.add_argument("--candidate", required=True, help="scores.json of the new model")
    parser.add_argument("--current", help="scores.json of the served model; omit if none exists")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    args = parser.parse_args(argv)

    candidate = _accuracy(Path(args.candidate))
    current = None
    if args.current and Path(args.current).exists():
        current = _accuracy(Path(args.current))

    promote = should_promote(candidate, current, args.tolerance)
    print(
        f"candidate accuracy={candidate:.4f} current accuracy="
        f"{'none' if current is None else f'{current:.4f}'} tolerance={args.tolerance}",
        file=sys.stderr,
    )
    print(f"promote={'true' if promote else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
