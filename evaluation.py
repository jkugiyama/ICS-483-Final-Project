import os
import glob
import numpy as np
import pandas as pd
import motmetrics as mm

from scipy.optimize import linear_sum_assignment

GT_PATH = "annotations/baseline_gt.csv"
IOU_THRESHOLD = 0.5

gt = pd.read_csv(GT_PATH)

BOX_COLUMNS = ["x1", "y1", "x2", "y2"]


def iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area1 = (
        max(0, box1[2] - box1[0]) *
        max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0]) *
        max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def iou_matrix(gt_boxes, pred_boxes):

    matrix = np.zeros(
        (len(gt_boxes), len(pred_boxes))
    )

    for i, g in enumerate(gt_boxes):
        for j, p in enumerate(pred_boxes):
            matrix[i, j] = iou(g, p)

    return matrix


def evaluate(predictions):

    accumulator = mm.MOTAccumulator(auto_id=True)

    tp = fp = fn = 0

    matched_ious = []

    for frame in sorted(gt["frame"].unique()):

        gt_frame = gt[gt["frame"] == frame]

        pred_frame = predictions[
            predictions["frame"] == frame
        ]

        gt_boxes = gt_frame[BOX_COLUMNS].to_numpy()
        pred_boxes = pred_frame[BOX_COLUMNS].to_numpy()

        overlaps = iou_matrix(gt_boxes, pred_boxes)

        # Detection evaluation
        matches = []

        if overlaps.size:

            # Prioritize number of valid matches,
            # then maximize their IoU
            cost = np.where(
                overlaps >= IOU_THRESHOLD,
                1 - overlaps,
                1e6
            )

            r, c = linear_sum_assignment(cost)

            matches = [
                (i, j)
                for i, j in zip(r, c)
                if overlaps[i, j] >= IOU_THRESHOLD
            ]

        tp += len(matches)
        fp += len(pred_boxes) - len(matches)
        fn += len(gt_boxes) - len(matches)

        matched_ious.extend(
            overlaps[i, j] for i, j in matches
        )

        # Tracking evaluation:
        # predictions without valid IDs are not tracks
        tracked = pred_frame[
            pred_frame["track_id"] >= 0
        ].drop_duplicates("track_id")

        track_boxes = tracked[BOX_COLUMNS].to_numpy()

        track_ious = iou_matrix(
            gt_boxes, track_boxes
        )

        distances = 1 - track_ious

        distances[
            track_ious < IOU_THRESHOLD
        ] = np.nan

        accumulator.update(
            gt_frame["track_id"].astype(int).tolist(),
            tracked["track_id"].astype(int).tolist(),
            distances
        )

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    mh = mm.metrics.create()

    tracking_metrics = mh.compute(
        accumulator,
        metrics=[
            "idf1",
            "mota",
            "num_switches"
        ],
        name="result"
    ).iloc[0]

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": (
            np.mean(matched_ious)
            if matched_ious else 0
        ),
        "idf1": tracking_metrics["idf1"],
        "mota": tracking_metrics["mota"],
        "id_switches": int(
            tracking_metrics["num_switches"]
        )
    }


results = []

for path in sorted(glob.glob("results/*.csv")):

    experiment = os.path.basename(path).replace(
        ".csv", ""
    )

    if not experiment.startswith(
        ("bytetrack_", "botsort_")
    ):
        continue

    predictions = pd.read_csv(path)

    metrics = evaluate(predictions)
    metrics["experiment"] = experiment

    results.append(metrics)

results = pd.DataFrame(results)

runtime = pd.read_csv(
    "results/runtime_summary.csv"
)

results = results.merge(
    runtime,
    on="experiment",
    how="left"
)

results.to_csv(
    "results/final_results.csv",
    index=False
)

print(results[[
    "experiment",
    "precision",
    "recall",
    "f1",
    "idf1",
    "mota",
    "id_switches",
    "total_time"
]].round(3).to_string(index=False))