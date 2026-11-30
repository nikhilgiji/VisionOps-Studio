"""TIDE-style Object Detection Error Diagnostics (VO-040)."""

from __future__ import annotations


def _box_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_tide_diagnostics(
    ground_truth: list[dict],
    predictions: list[dict],
    *,
    iou_pos: float = 0.5,
    iou_bg: float = 0.1,
) -> dict:
    """Classify detection errors into TP, Classification, Localization, Duplicate, Background, and Missed."""
    preds_sorted = sorted(predictions, key=lambda p: float(p.get("score", 1.0)), reverse=True)
    matched_gt: set[int] = set()

    counts = {
        "true_positive": 0,
        "classification_error": 0,
        "localization_error": 0,
        "duplicate_error": 0,
        "background_error": 0,
        "missed_gt": 0,
    }

    for pred in preds_sorted:
        p_box = pred["box_xyxy"]
        p_label = pred["label"]

        best_iou = 0.0
        best_idx = -1
        for idx, gt in enumerate(ground_truth):
            iou = _box_iou(p_box, gt["box_xyxy"])
            if iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx == -1 or best_iou < iou_bg:
            counts["background_error"] += 1
            continue

        gt_label = ground_truth[best_idx]["label"]
        if best_iou >= iou_pos:
            if p_label == gt_label:
                if best_idx not in matched_gt:
                    matched_gt.add(best_idx)
                    counts["true_positive"] += 1
                else:
                    counts["duplicate_error"] += 1
            else:
                counts["classification_error"] += 1
        else:
            if p_label == gt_label:
                counts["localization_error"] += 1
            else:
                counts["classification_error"] += 1

    counts["missed_gt"] = len(ground_truth) - len(matched_gt)
    total_gt = len(ground_truth)
    total_pred = len(predictions)
    precision = round(counts["true_positive"] / total_pred, 4) if total_pred else 0.0
    recall = round(counts["true_positive"] / total_gt, 4) if total_gt else 0.0

    return {
        "iou_pos": iou_pos,
        "iou_bg": iou_bg,
        "precision": precision,
        "recall": recall,
        "counts": counts,
    }
