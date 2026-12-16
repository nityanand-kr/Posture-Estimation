import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

import main


class ArrayView:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def int(self):
        return self

    def numpy(self):
        return self.value

    def tolist(self):
        return self.value.tolist()


class FakePoseModel:
    def track(self, frame, **kwargs):
        keypoints = np.zeros((1, 17, 3), dtype=float)
        coordinates = {
            0: (35, 14), 5: (29, 22), 6: (41, 22),
            7: (27, 32), 8: (43, 32), 9: (25, 42), 10: (45, 42),
            11: (31, 44), 12: (39, 44), 13: (31, 61), 14: (39, 61),
            15: (31, 80), 16: (39, 80),
        }
        for index, point in coordinates.items():
            keypoints[0, index] = (*point, 0.95)
        boxes = SimpleNamespace(
            xyxy=ArrayView([[20, 5, 50, 90]]),
            id=ArrayView([7]),
        )
        pose = SimpleNamespace(data=ArrayView(keypoints))
        return [SimpleNamespace(boxes=boxes, keypoints=pose)]


class PostureVideoPipelineTests(unittest.TestCase):
    def test_synthetic_video_writes_overlay_and_prediction_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 96))
            self.assertTrue(writer.isOpened())
            for _ in range(5):
                writer.write(np.zeros((96, 64, 3), dtype=np.uint8))
            writer.release()

            with patch.object(main, "YOLO", return_value=FakePoseModel()):
                main.process_video(source, root / "output.mp4", "mock.pt", root / "predictions.csv", "cpu")

            output = cv2.VideoCapture(str(root / "output.mp4"))
            self.assertTrue(output.isOpened())
            self.assertEqual(int(output.get(cv2.CAP_PROP_FRAME_COUNT)), 5)
            self.assertEqual(int(output.get(cv2.CAP_PROP_FRAME_WIDTH)), 64)
            self.assertEqual(int(output.get(cv2.CAP_PROP_FRAME_HEIGHT)), 96)
            output.release()
            with (root / "predictions.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[0]["label"], "Standing")
            self.assertGreaterEqual(float(rows[0]["confidence"]), 0.0)


if __name__ == "__main__":
    unittest.main()
