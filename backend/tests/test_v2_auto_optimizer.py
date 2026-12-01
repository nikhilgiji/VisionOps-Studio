from visionops.core.evaluation.auto_optimizer import optimize_autolabel_with_tide


def test_tide_auto_optimizer_reduces_background_fp_and_improves_f1() -> None:
    gt = [
        {"image_id": "img1", "label": "person", "box_xyxy": [10, 10, 100, 100]},
        {"image_id": "img1", "label": "car", "box_xyxy": [150, 150, 250, 250]},
    ]
    preds = [
        {"image_id": "img1", "label": "person", "box_xyxy": [12, 12, 98, 98], "score": 0.92},
        {"image_id": "img1", "label": "car", "box_xyxy": [152, 152, 248, 248], "score": 0.88},
        # Low-confidence background false positives that hurt baseline F1 at 0.30
        {"image_id": "img1", "label": "person", "box_xyxy": [300, 300, 340, 340], "score": 0.32},
        {"image_id": "img1", "label": "car", "box_xyxy": [400, 400, 440, 440], "score": 0.35},
        {"image_id": "img1", "label": "person", "box_xyxy": [500, 500, 540, 540], "score": 0.38},
    ]

    res = optimize_autolabel_with_tide(
        gt,
        preds,
        initial_box_threshold=0.30,
        initial_max_boxes=50,
        initial_text_prompt="person, car",
        max_iterations=6,
    )

    assert res["best_metrics"]["f1"] > res["baseline_metrics"]["f1"]
    assert res["f1_gain"] > 0.0
    assert res["best_config"]["box_threshold"] > 0.38
    assert res["best_metrics"]["f1"] == 1.0
    assert len(res["history"]) >= 2
