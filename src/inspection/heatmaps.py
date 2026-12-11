import json
from operator import itemgetter
from pathlib import Path

import numpy as np
from PIL import Image

from inspection.config import IMAGE_SIZE, MODEL_PATH, REPORTS_DIR, THRESHOLD_PATH
from inspection.evaluate import load_scores, scores_path
from inspection.inference import preprocess

Result = tuple[str, str, int, float]  # (path, defect_type, gt_label, score), like load_scores
COLOR_MARGIN = 0.15  # colour scale ends at threshold + COLOR_MARGIN * (threshold - vmin)


def select_cases(results: list[Result], threshold: float, n: int = 4) -> dict[str, list[Result]]:
    """
    Selects cases for each of the 4 confusion matrix categories (TP, FP, FN, TN).
    n is the maximum number of cases to keep for each category (except TP).
    For TP, it keeps the lower median of each defect type.
    For FP and TN, it keeps the n highest scores.
    For FN, it keeps the n lowest scores.
    """
    true_positive_by_type = {}
    false_positive = []
    false_negative = []
    true_negative = []
    for result in results:
        _, defect_type, gt_label, score = result
        if score >= threshold:
            if gt_label == 1:
                true_positive_by_type.setdefault(defect_type, []).append(result)
            else:
                false_positive.append(result)
        else:
            if gt_label == 1:
                false_negative.append(result)
            else:
                true_negative.append(result)
    key = itemgetter(3)
    for tp_results in true_positive_by_type.values():
        tp_results.sort(key=key, reverse=False)
    false_positive.sort(key=key, reverse=True)
    false_negative.sort(key=key, reverse=False)
    true_negative.sort(key=key, reverse=True)
    return {
        "true_positive": [
            tp_results[(len(tp_results) - 1) // 2] for tp_results in true_positive_by_type.values()
        ],
        "false_positive": false_positive[:n],
        "false_negative": false_negative[:n],
        "true_negative": true_negative[:n],
    }


def mask_path(image_path: str | Path) -> Path | None:
    """screw/test/<type>/000.png -> screw/ground_truth/<type>/000_mask.png ; None si good."""
    image_path = Path(image_path)
    if image_path.parent.name == "good":
        return None
    path = (
        image_path.parent.parent.parent
        / "ground_truth"
        / image_path.parent.name
        / f"{image_path.stem}_mask.png"
    )
    return path


def anomaly_map(session, image: np.ndarray) -> np.ndarray:
    """Return the (256, 256) anomaly map of one image, computed with ONNX Runtime."""
    return session.run(["anomaly_map"], {session.get_inputs()[0].name: image})[0][0, 0]


def main():
    import onnxruntime as ort
    from matplotlib import pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    data_path = scores_path("patchcore", "screw", 42)
    data = load_scores(data_path)
    chosen_point = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    threshold = chosen_point["threshold"]
    confusion_matrix = select_cases(
        results=data,
        threshold=threshold,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 8
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        MODEL_PATH, providers=["CPUExecutionProvider"], sess_options=options
    )
    vmin = float("inf")

    cases = {}
    for case, results in confusion_matrix.items():
        enhanced_results = []
        for path, defect_type, gt_label, score in results:
            image = preprocess(Image.open(path), IMAGE_SIZE)
            mask_path_ = mask_path(path)
            mask = None
            if mask_path_ is not None:
                mask = Image.open(mask_path_)
                mask = mask.convert("L")  # 0-255, 1 channel
                mask = mask.resize(IMAGE_SIZE, Image.Resampling.NEAREST)  # no interpolation
                mask = np.asarray(mask).astype(np.uint8)  # 0-255, 1 channel
            anomaly_map_ = anomaly_map(session, image)
            vmin = min(vmin, float(anomaly_map_.min()))
            enhanced_result = {
                "path": path,
                "defect_type": defect_type,
                "gt_label": gt_label,
                "score": score,
                "image": image,
                "anomaly_map": anomaly_map_,
                "mask": mask,
            }
            enhanced_results.append(enhanced_result)
        cases[case] = enhanced_results

    vmax = threshold + COLOR_MARGIN * (threshold - vmin)

    number_items = sum(len(results) for results in cases.values())
    fig, axes = plt.subplots(
        nrows=number_items,
        ncols=3,
        figsize=(12, 4 * number_items),
    )

    norm = TwoSlopeNorm(vmin=vmin, vcenter=threshold, vmax=vmax)
    cbar = fig.colorbar(
        plt.cm.ScalarMappable(cmap="RdBu_r", norm=norm),
        ax=axes,
        orientation="vertical",
        label="Anomaly map value (centre = score threshold)",
        extend="max",
        shrink=0.3,
    )

    cbar.ax.axhline(threshold, color="black", linestyle="--", linewidth=1)

    row_idx = 0
    for case, results in cases.items():
        for result in results:
            axes[row_idx, 0].imshow(result["image"][0].transpose(1, 2, 0))
            axes[row_idx, 0].set_title(
                f"{case} - {result['defect_type']}\nscore: {result['score']:.3f}"
            )
            axes[row_idx, 0].axis("off")

            axes[row_idx, 1].imshow(result["anomaly_map"], cmap="RdBu_r", norm=norm)
            axes[row_idx, 1].set_title("Anomaly Map")
            axes[row_idx, 1].axis("off")                

            if result["mask"] is not None:
                axes[row_idx, 1].contour(result["mask"], levels=[127], colors="lime", linewidths=1)

                axes[row_idx, 2].imshow(result["mask"], cmap="gray")
            else:
                axes[row_idx, 2].text(0.5, 0.5, "No Mask", ha="center", va="center")
            axes[row_idx, 2].set_title("Ground Truth Mask")
            axes[row_idx, 2].axis("off")

            row_idx += 1

    fig.savefig(REPORTS_DIR / "heatmaps.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
