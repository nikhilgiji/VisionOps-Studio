"""Deterministic, safe closed-loop Auto-Labeling Optimizer driven by TIDE diagnostics.

Strictly tunes inference/labeling configuration (confidence threshold, max boxes per image,
and prompt guidance) against a labeled validation subset. Never modifies source code or
model weights.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from visionops.core.evaluation.tide import compute_tide_diagnostics


def _compute_f1(precision: float, recall: float) -> float:
    if precision + recall <= 0.0:
        return 0.0
    return round((2.0 * precision * recall) / (precision + recall), 4)


def _filter_predictions(
    predictions: list[dict[str, Any]],
    *,
    box_threshold: float,
    max_boxes: int,
) -> list[dict[str, Any]]:
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pred in predictions:
        score = float(pred.get("score", 1.0))
        if score >= box_threshold:
            img_id = str(pred.get("image_id", "default"))
            by_image[img_id].append(pred)

    filtered: list[dict[str, Any]] = []
    for img_id in sorted(by_image.keys()):
        sorted_preds = sorted(
            by_image[img_id],
            key=lambda p: (-float(p.get("score", 1.0)), str(p.get("label", ""))),
        )
        filtered.extend(sorted_preds[:max_boxes])
    return filtered


def _dominant_error(counts: dict[str, int]) -> str:
    error_map = (
        ("background", "background_error"),
        ("missed", "missed_gt"),
        ("duplicate", "duplicate_error"),
        ("localization", "localization_error"),
        ("classification", "classification_error"),
    )
    best_key = "none"
    best_val = 0
    for short_name, count_key in error_map:
        v = int(counts.get(count_key, counts.get(short_name, 0)))
        if v > best_val:
            best_val = v
            best_key = short_name
    return best_key


def _prompt_suggestions_from_counts(counts: dict[str, int], text_prompt: str) -> list[str]:
    suggestions: list[str] = []
    if int(counts.get("classification_error", counts.get("classification", 0))) > 0:
        suggestions.append(
            "Classification errors detected: make class labels more specific or split visually similar classes in your prompt."
        )
    if int(counts.get("missed_gt", counts.get("missed", 0))) > 0:
        suggestions.append(
            "Missed detections remain: consider adding common synonyms to your text prompt (e.g., 'person, pedestrian') or lowering confidence threshold."
        )
    if int(counts.get("background_error", counts.get("background", 0))) > 0:
        suggestions.append(
            "Background false positives detected: tighten descriptive class names and keep a higher confidence threshold."
        )
    if int(counts.get("duplicate_error", counts.get("duplicate", 0))) > 0:
        suggestions.append(
            "Duplicate boxes detected: reduce max_boxes per image or apply tighter NMS overlap filtering."
        )
    if not suggestions:
        suggestions.append(
            f"Configuration is well-calibrated for prompt '{text_prompt or 'default'}' with zero remaining TIDE errors."
        )
    return suggestions


def optimize_autolabel_with_tide(
    ground_truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    initial_box_threshold: float = 0.30,
    initial_max_boxes: int = 50,
    initial_text_prompt: str = "",
    iou_pos: float = 0.50,
    iou_bg: float = 0.10,
    max_iterations: int = 6,
) -> dict[str, Any]:
    """Run a bounded, deterministic TIDE-guided parameter optimization loop.

    Only accepts candidate configurations that strictly improve F1 (or tie F1 with higher precision).
    """
    max_iters = max(1, min(int(max_iterations), 15))
    cur_thresh = round(max(0.05, min(0.95, float(initial_box_threshold))), 3)
    cur_max_boxes = max(1, min(500, int(initial_max_boxes)))

    def _eval(thresh: float, mboxes: int) -> dict[str, Any]:
        filtered = _filter_predictions(predictions, box_threshold=thresh, max_boxes=mboxes)
        tide = compute_tide_diagnostics(ground_truth, filtered, iou_pos=iou_pos, iou_bg=iou_bg)
        prec = float(tide.get("precision", 0.0))
        rec = float(tide.get("recall", 0.0))
        f1 = _compute_f1(prec, rec)
        return {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": f1,
            "counts": tide.get("counts", {}),
            "predictions_kept": len(filtered),
        }

    baseline = _eval(cur_thresh, cur_max_boxes)
    best_thresh = cur_thresh
    best_max_boxes = cur_max_boxes
    best_metrics = dict(baseline)

    history: list[dict[str, Any]] = [
        {
            "iteration": 0,
            "box_threshold": cur_thresh,
            "max_boxes": cur_max_boxes,
            "precision": baseline["precision"],
            "recall": baseline["recall"],
            "f1": baseline["f1"],
            "dominant_error": _dominant_error(baseline["counts"]),
            "action": "baseline",
            "kept": True,
        }
    ]

    step = 0.15
    for it in range(1, max_iters + 1):
        dom = _dominant_error(best_metrics["counts"])
        if dom == "none":
            break

        cand_thresh = best_thresh
        cand_max_boxes = best_max_boxes
        action = ""

        if dom == "background":
            cand_thresh = round(min(0.95, best_thresh + step), 3)
            action = f"raise box_threshold (+{step:.3f}) to reduce background false positives"
        elif dom == "missed":
            cand_thresh = round(max(0.05, best_thresh - step), 3)
            action = f"lower box_threshold (-{step:.3f}) to recover missed detections"
        elif dom == "duplicate":
            cand_max_boxes = max(1, int(round(best_max_boxes * 0.75)))
            cand_thresh = round(min(0.95, best_thresh + step * 0.5), 3)
            action = f"tighten max_boxes to {cand_max_boxes} and raise threshold to cut duplicates"
        else:
            # localization or classification: probe slightly higher threshold for cleaner boxes
            cand_thresh = round(min(0.95, best_thresh + step * 0.5), 3)
            action = f"probe box_threshold={cand_thresh:.3f} to improve {dom} precision"

        metrics = _eval(cand_thresh, cand_max_boxes)
        improved = (metrics["f1"] > best_metrics["f1"]) or (
            metrics["f1"] == best_metrics["f1"] and metrics["precision"] > best_metrics["precision"]
        )

        history.append(
            {
                "iteration": it,
                "box_threshold": cand_thresh,
                "max_boxes": cand_max_boxes,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "dominant_error": _dominant_error(metrics["counts"]),
                "action": action,
                "kept": improved,
            }
        )

        if improved:
            best_thresh = cand_thresh
            best_max_boxes = cand_max_boxes
            best_metrics = metrics
        else:
            step = round(step * 0.5, 4)
            if step < 0.01:
                break

    return {
        "baseline_metrics": baseline,
        "best_metrics": best_metrics,
        "f1_gain": round(best_metrics["f1"] - baseline["f1"], 4),
        "best_config": {
            "box_threshold": best_thresh,
            "max_boxes": best_max_boxes,
            "text_prompt": initial_text_prompt,
            "prompt_suggestions": _prompt_suggestions_from_counts(best_metrics["counts"], initial_text_prompt),
        },
        "iterations_run": len(history) - 1,
        "history": history,
    }
