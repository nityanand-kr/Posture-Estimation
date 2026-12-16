"""Run person detection, pose estimation, rule classification, and video annotation."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from src.posture_rules import UNKNOWN, TemporalSmoother, classify_posture

SKELETON_EDGES = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)


def draw_pose(frame, keypoints, threshold=0.25):
    for first, second in SKELETON_EDGES:
        if keypoints[first, 2] >= threshold and keypoints[second, 2] >= threshold:
            a = tuple(np.round(keypoints[first, :2]).astype(int))
            b = tuple(np.round(keypoints[second, :2]).astype(int))
            cv2.line(frame, a, b, (70, 220, 180), 2, cv2.LINE_AA)
    for x, y, confidence in keypoints:
        if confidence >= threshold:
            cv2.circle(frame, (int(x), int(y)), 3, (20, 230, 245), -1, cv2.LINE_AA)


def find_ffmpeg_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        winget_alias = Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
        if winget_alias.is_file():
            return str(winget_alias)
    program_files_alias = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "ffmpeg" / "bin" / f"{name}.exe"
    if program_files_alias.is_file():
        return str(program_files_alias)
    return None


def preserve_source_audio(input_path: Path, output_path: Path) -> bool:
    ffmpeg = find_ffmpeg_tool("ffmpeg")
    ffprobe = find_ffmpeg_tool("ffprobe")
    if not ffmpeg or not ffprobe:
        print("Source audio not copied: ffmpeg/ffprobe is unavailable")
        return False
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(input_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0 or not probe.stdout.strip():
        return False

    temp_output = output_path.with_suffix(".muxed.tmp.mp4")
    mux = subprocess.run([
        ffmpeg, "-y", "-v", "error", "-i", str(output_path), "-i", str(input_path),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
        "-shortest", str(temp_output),
    ], capture_output=True, text=True, check=False)
    if mux.returncode != 0 or not temp_output.is_file():
        print("Source audio not copied:", mux.stderr.strip() or "muxing failed")
        temp_output.unlink(missing_ok=True)
        return False
    temp_output.replace(output_path)
    print(f"Source audio preserved: {output_path}")
    return True


def process_video(input_path: Path, output_path: Path, model_name: str, csv_path: Path, device: str | None):
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise OSError(f"Could not open input video: {input_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        raise ValueError("Input video reports an invalid FPS")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise OSError(f"Could not create output video: {output_path}")

    model = YOLO(model_name)
    smoothers = defaultdict(lambda: TemporalSmoother(7))
    frame_index = 0
    start = time.perf_counter()
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        fields = ["frame", "time_sec", "person_id", "x1", "y1", "x2", "y2", "label", "confidence", "torso_angle", "knee_angle", "reason"]
        rows = csv.DictWriter(csv_file, fieldnames=fields)
        rows.writeheader()
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                results = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], device=device, verbose=False)
                result = results[0]
                if result.boxes is not None and result.keypoints is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    track_ids = result.boxes.id.int().cpu().tolist() if result.boxes.id is not None else list(range(len(boxes)))
                    poses = result.keypoints.data.cpu().numpy()
                    for index, (box, pose) in enumerate(zip(boxes, poses)):
                        visible_fraction = float(np.count_nonzero(pose[:, 2] >= 0.25)) / 17.0
                        estimated_occlusion = 1.0 - visible_fraction
                        decision = classify_posture(pose, box, occluded_fraction=estimated_occlusion)
                        person_id = int(track_ids[index]) if index < len(track_ids) else index
                        label = smoothers[person_id].update(decision.label)
                        confidence = decision.confidence if label == decision.label else min(decision.confidence, 0.5)
                        x1, y1, x2, y2 = np.round(box).astype(int)
                        color = (50, 190, 90) if label != UNKNOWN else (120, 120, 120)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        draw_pose(frame, pose)
                        caption = f"ID {person_id} | {label} | {confidence:.2f}"
                        cv2.putText(frame, caption, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
                        rows.writerow({
                            "frame": frame_index,
                            "time_sec": f"{frame_index / fps:.4f}",
                            "person_id": person_id,
                            "x1": f"{box[0]:.2f}", "y1": f"{box[1]:.2f}",
                            "x2": f"{box[2]:.2f}", "y2": f"{box[3]:.2f}",
                            "label": label, "confidence": f"{confidence:.3f}",
                            "torso_angle": "" if decision.torso_angle is None else f"{decision.torso_angle:.2f}",
                            "knee_angle": "" if decision.knee_angle is None else f"{decision.knee_angle:.2f}",
                            "reason": decision.reason,
                        })
                writer.write(frame)
                frame_index += 1
        finally:
            capture.release()
            writer.release()
    elapsed = time.perf_counter() - start
    preserve_source_audio(input_path, output_path)
    measured_fps = frame_index / elapsed if elapsed > 0 else 0.0
    print(f"Frames: {frame_index}; input FPS: {fps:.3f}; processing FPS: {measured_fps:.3f}")
    print(f"Annotated video: {output_path}\nPredictions CSV: {csv_path}")
    return {
        "frames_processed": frame_index,
        "input_width": width,
        "input_height": height,
        "source_fps": fps,
        "processing_fps": measured_fps,
        "elapsed_seconds": elapsed,
        "hardware": get_hardware_info(),
    }


def get_hardware_info():
    import os

    hardware = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
    }
    try:
        import torch
        hardware["torch_version"] = torch.__version__
        hardware["cuda_available"] = torch.cuda.is_available()
        hardware["cuda_device_count"] = torch.cuda.device_count()
        if torch.cuda.is_available():
            hardware["cuda_devices"] = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    except Exception as error:
        hardware["torch_detection_error"] = str(error)
    return hardware


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/posture_output.mp4"))
    parser.add_argument("--predictions", type=Path, default=Path("outputs/predictions.csv"))
    parser.add_argument("--run-metadata", type=Path, default=Path("evaluation/run_metadata.json"))
    parser.add_argument("--model", default="models/yolo11n-pose.pt")
    parser.add_argument("--device", default=None, help="Ultralytics device, e.g. cpu or 0")
    args = parser.parse_args()
    metadata = process_video(args.input, args.output, args.model, args.predictions, args.device)
    metadata.update({
        "input": str(args.input),
        "output": str(args.output),
        "predictions": str(args.predictions),
        "model": args.model,
        "device": args.device or "Ultralytics default",
    })
    args.run_metadata.parent.mkdir(parents=True, exist_ok=True)
    args.run_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Run metadata: {args.run_metadata}")


if __name__ == "__main__":
    main()
