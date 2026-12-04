"""Recall vs false-reject-rate curve for the cached raw test scores.

Each candidate threshold from operating_points gives one (FRR, recall) point; this is the ROC
curve, so the area under it equals the image AUROC. The chosen threshold from
models/threshold.json is marked on the plot. Both the curve and that threshold use all test
images, so the marked point is optimistic (see reports/ for held-out figures).

Usage: python -m inspection.curve
"""

import json

import numpy as np

from inspection.config import REPORTS_DIR, THRESHOLD_PATH
from inspection.evaluate import load_scores, scores_and_labels, scores_path
from inspection.threshold import operating_points


def curve_points(scores, labels) -> tuple[list[float], list[float]]:
    """Return (frr, recall) for every candidate threshold, sorted so both axes go up."""
    points = operating_points(scores=scores, labels=labels)
    sorted_points = sorted(points, key=lambda p: (p.false_reject_rate, p.recall))
    frr = [p.false_reject_rate for p in sorted_points]
    recall = [p.recall for p in sorted_points]
    return frr, recall


def area_under_curve(frr, recall) -> float:
    """Calculate the area under the curve using the trapezoidal rule."""
    return float(np.trapezoid(recall, frr))


def main():
    import matplotlib.pyplot as plt

    data_path = scores_path("patchcore", "screw", 42)
    data = load_scores(data_path)
    scores, labels = scores_and_labels(data)
    frr, recall = curve_points(scores, labels)
    auc = area_under_curve(frr, recall)
    point = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    plt.plot(frr, recall, label="PatchCore screw, seed 42", color="blue")
    plt.plot([0, 1], [0, 1], label="Random Classifier", color="red", linestyle="--")
    plt.plot(
        [point["false_reject_rate"]],
        [point["recall"]],
        marker="o",
        markersize=8,
        color="green",
        label=f"chosen threshold {point['threshold']:.2f}",
    )
    plt.xlabel("False Reject Rate (FRR)")
    plt.ylabel("Recall")
    plt.title(f"PatchCore screw (area = {auc:.4f})")
    plt.legend()
    plt.savefig(REPORTS_DIR / "patchcore_screw_s42_recall_frr.png", dpi=150)
    print(f"Area under curve: {auc}")


if __name__ == "__main__":
    main()
