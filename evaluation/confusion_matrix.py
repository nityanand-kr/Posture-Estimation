"""Generate CSV and text views of an evaluation confusion matrix."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def write_confusion_matrix(results_path: Path, output_dir: Path) -> None:
    result = json.loads(results_path.read_text(encoding="utf-8"))
    matrix = result["confusion_matrix"]
    labels = list(matrix)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "confusion_matrix.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["actual\\predicted", *labels])
        for actual in labels:
            writer.writerow([actual, *(matrix[actual].get(predicted, 0) for predicted in labels)])

    text_path = output_dir / "confusion_matrix.txt"
    width = max([len(label) for label in labels] + [8])
    lines = [" " * (width + 2) + "  ".join(f"{label:>{width}}" for label in labels)]
    lines.append("Actual / Predicted")
    for actual in labels:
        values = "  ".join(f"{matrix[actual].get(predicted, 0):>{width}}" for predicted in labels)
        lines.append(f"{actual:<{width}}  {values}")
    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Confusion matrix CSV: {csv_path}")
    print(f"Confusion matrix text: {text_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("evaluation/results.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation"))
    args = parser.parse_args()
    write_confusion_matrix(args.results, args.output_dir)


if __name__ == "__main__":
    main()
