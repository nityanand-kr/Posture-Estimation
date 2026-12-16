"""Evaluate posture labels and detection coverage against hand annotations.

Ground-truth and prediction CSVs require frame,x1,y1,x2,y2,label columns.
Boxes are matched greedily by IoU, independently per frame.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ["Standing", "Sitting", "Lying down", "Bending", "Squatting / Crouching", "Unknown"]


def load_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def iou(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def evaluate(gt_rows, pred_rows, iou_threshold=0.5):
    gt_by_frame, pred_by_frame = defaultdict(list), defaultdict(list)
    for row in gt_rows:
        gt_by_frame[int(row["frame"])].append(row)
    for row in pred_rows:
        pred_by_frame[int(row["frame"])].append(row)

    confusion = Counter()
    matched_count = 0
    missed = 0
    false_positives = 0
    unknown = 0
    for frame in sorted(set(gt_by_frame) | set(pred_by_frame)):
        gt = gt_by_frame[frame]
        pred = pred_by_frame[frame]
        candidates = []
        for gi, ground in enumerate(gt):
            gbox = [float(ground[key]) for key in ("x1", "y1", "x2", "y2")]
            for pi, prediction in enumerate(pred):
                pbox = [float(prediction[key]) for key in ("x1", "y1", "x2", "y2")]
                overlap = iou(gbox, pbox)
                if overlap >= iou_threshold:
                    candidates.append((overlap, gi, pi))
        used_gt, used_pred = set(), set()
        for _, gi, pi in sorted(candidates, reverse=True):
            if gi in used_gt or pi in used_pred:
                continue
            used_gt.add(gi)
            used_pred.add(pi)
            expected = gt[gi]["label"]
            actual = pred[pi]["label"]
            confusion[(expected, actual)] += 1
            matched_count += 1
            unknown += actual == "Unknown"
        missed += len(gt) - len(used_gt)
        false_positives += len(pred) - len(used_pred)

    labels = sorted({key[0] for key in confusion} | {key[1] for key in confusion} | set(LABELS))
    matrix = {truth: {guess: confusion[(truth, guess)] for guess in labels} for truth in labels}
    per_class = {}
    for label in labels:
        tp = confusion[(label, label)]
        support = sum(confusion[(label, other)] for other in labels)
        predicted = sum(confusion[(other, label)] for other in labels)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    correct = sum(confusion[(label, label)] for label in labels)
    report = {
        "iou_threshold": iou_threshold,
        "hand_labeled_person_instances": len(gt_rows),
        "minimum_200_annotations_met": len(gt_rows) >= 200,
        "matched_person_instances": matched_count,
        "overall_accuracy_on_matched_detections": correct / matched_count if matched_count else 0.0,
        "missed_ground_truth_detections": missed,
        "unmatched_predictions": false_positives,
        "unknown_predictions_on_matched_instances": unknown,
        "per_class": per_class,
        "confusion_matrix": matrix,
        "note": "Accuracy and class metrics condition on IoU-matched detections; missed detections are reported separately.",
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("evaluation/results.json"))
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()
    result = evaluate(load_rows(args.ground_truth), load_rows(args.predictions), args.iou)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
