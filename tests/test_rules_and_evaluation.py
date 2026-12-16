import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.evaluate import evaluate
from src.posture_rules import UNKNOWN, TemporalSmoother, classify_posture, keypoint_angle


class PostureRulesTests(unittest.TestCase):
    @staticmethod
    def pose(shoulder, hip, knee, ankle):
        points = [[0.0, 0.0, 0.0] for _ in range(17)]
        for index in (5, 6):
            points[index] = [*shoulder, 0.9]
        for index in (11, 12):
            points[index] = [*hip, 0.9]
        for index in (13, 14):
            points[index] = [*knee, 0.9]
        for index in (15, 16):
            points[index] = [*ankle, 0.9]
        return points

    def test_right_angle(self):
        self.assertAlmostEqual(keypoint_angle((0, 0), (0, 1), (1, 1)), 90.0)

    def test_small_person_is_unknown(self):
        result = classify_posture([[0, 0, 0.9]] * 17, [0, 0, 40, 70])
        self.assertEqual(result.label, UNKNOWN)
        self.assertEqual(result.reason, "person_shorter_than_80px")

    def test_majority_keypoint_occlusion_is_unknown(self):
        points = self.pose((50, 30), (50, 60), (50, 80), (50, 100))
        for index in range(9):
            points[index][2] = 0.0
        result = classify_posture(points, [0, 0, 100, 200], occluded_fraction=9 / 17)
        self.assertEqual(result.label, UNKNOWN)
        self.assertEqual(result.reason, "more_than_half_occluded")

    def test_majority_smoothing(self):
        smoother = TemporalSmoother(3)
        self.assertEqual(smoother.update("Standing"), "Standing")
        smoother.update("Sitting")
        self.assertEqual(smoother.update("Standing"), "Standing")

    def test_unknown_is_not_smoothed_away(self):
        smoother = TemporalSmoother(7)
        smoother.update("Standing")
        self.assertEqual(smoother.update(UNKNOWN), UNKNOWN)

    def test_posture_rule_boundaries(self):
        box = [0, 0, 100, 200]
        cases = [
            (self.pose((50, 30), (50, 60), (50, 80), (50, 100)), "Standing"),
            (self.pose((35, 40), (55, 60), (55, 80), (55, 100)), "Bending"),
            (self.pose((70, 50), (30, 50), (30, 70), (30, 90)), "Lying down"),
            (self.pose((50, 30), (50, 60), (50, 80), (70, 60)), "Sitting"),
            (self.pose((50, 30), (50, 90), (50, 80), (50, 110)), "Squatting / Crouching"),
        ]
        for pose, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(classify_posture(pose, box).label, expected)


class EvaluationTests(unittest.TestCase):
    def test_box_match_and_missed_detection(self):
        gt = [
            {"frame": "0", "x1": "0", "y1": "0", "x2": "100", "y2": "100", "label": "Standing"},
            {"frame": "1", "x1": "0", "y1": "0", "x2": "100", "y2": "100", "label": "Sitting"},
        ]
        pred = [{"frame": "0", "x1": "2", "y1": "2", "x2": "98", "y2": "98", "label": "Standing"}]
        result = evaluate(gt, pred)
        self.assertEqual(result["hand_labeled_person_instances"], 2)
        self.assertFalse(result["minimum_200_annotations_met"])
        self.assertEqual(result["matched_person_instances"], 1)
        self.assertEqual(result["missed_ground_truth_detections"], 1)
        self.assertEqual(result["overall_accuracy_on_matched_detections"], 1.0)


if __name__ == "__main__":
    unittest.main()
