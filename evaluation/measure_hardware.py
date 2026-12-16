"""Record hardware and input-video metadata for a posture pipeline run."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path

import cv2


def collect_metadata(input_path: Path | None, output_path: Path) -> dict:
    metadata = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
    }

    try:
        import torch
        metadata["torch_version"] = torch.__version__
        metadata["cuda_available"] = torch.cuda.is_available()
        metadata["cuda_device_count"] = torch.cuda.device_count()
        if torch.cuda.is_available():
            metadata["cuda_devices"] = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    except Exception as error:
        metadata["torch_detection_error"] = str(error)

    if input_path:
        capture = cv2.VideoCapture(str(input_path))
        if capture.isOpened():
            metadata["input"] = str(input_path)
            metadata["input_width"] = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            metadata["input_height"] = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            metadata["source_fps"] = float(capture.get(cv2.CAP_PROP_FPS))
            metadata["frame_count"] = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_count = metadata["frame_count"]
            if frame_count > 0 and metadata["source_fps"] > 0:
                metadata["duration_seconds"] = frame_count / metadata["source_fps"]
        else:
            metadata["input_error"] = f"Could not open input video: {input_path}"
        capture.release()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"Hardware metadata: {output_path}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("evaluation/hardware_metadata.json"))
    args = parser.parse_args()
    collect_metadata(args.input, args.output)


if __name__ == "__main__":
    main()
