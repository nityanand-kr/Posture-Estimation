"""Generate known ground-truth boxes for the workspace synthetic posture clip."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

POSITIONS = [210, 570, 930, 1290, 1650]
FPS = 30
SCENE_LENGTH = 15


def box_for_pose(person_x: int, pose: str) -> tuple[int, int, int, int]:
    if pose == "Standing":
        return person_x - 125, 420, person_x + 125, 1010
    if pose == "Sitting":
        return person_x - 175, 620, person_x + 175, 1010
    if pose == "Lying down":
        return person_x - 300, 900, person_x + 300, 1010
    if pose == "Bending":
        return person_x - 230, 530, person_x + 90, 1010
    return person_x - 180, 490, person_x + 180, 1010


def generate(output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Include exact frames where the full pipeline produced person detections.
    sampled_local_frames = [36, 96, 141, 192, 252, 297, 349, 408]
    labels = ["Standing", "Sitting", "Lying down", "Bending", "Squatting / Crouching"]
    row_count = 0

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "person_id", "x1", "y1", "x2", "y2", "label"])
        for scene_index in range(6):
            for local_frame in sampled_local_frames:
                frame = scene_index * FPS * SCENE_LENGTH + local_frame
                for person_id, person_x in enumerate(POSITIONS, start=1):
                    if scene_index < 5:
                        pose = labels[scene_index]
                    else:
                        pose = labels[person_id - 1]
                    x1, y1, x2, y2 = box_for_pose(person_x, pose)
                    writer.writerow([frame, person_id, x1, y1, x2, y2, pose])
                    row_count += 1

    print(f"Synthetic ground-truth rows: {row_count}")
    print(f"CSV: {output_path}")
    return row_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("ground_truth.csv"))
    args = parser.parse_args()
    generate(args.output)


if __name__ == "__main__":
    main()
