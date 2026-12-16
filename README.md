# Human Posture Estimation

This independent project implements person pose tracking with Ultralytics YOLO pose, a custom keypoint-angle rule classifier, per-track temporal voting, annotated MP4 output, CSV predictions, and IoU-based evaluation.

## Status and data provenance

A 90-second synthetic 1080p fixture with original synthesized AAC ambience is available at `data/input.mp4`. It was generated from `data/generate_synthetic_video.py` and `data/add_synthetic_audio.py`; `data/input_silent.mp4` remains the silent backup. The exact run completed all 2700 frames at 13.640 processing FPS on CPU. It is a local software-test clip, not legally licensed real-world assignment footage and not a substitute for real evaluation. Before final submission, replace it with a qualifying real video, record the exact URL and licence in `data/source.md`, and hand-label at least 200 person instances in `annotations/ground_truth.csv`.

## Setup

Use Python 3.12 in a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first inference downloads Ultralytics' `yolo11n-pose.pt` weights into `models/`. No posture/action-recognition model is used; final posture labels come from `src/posture_rules.py`.

## Run

From this directory:

```powershell
python main.py --input data/input.mp4 --output outputs/posture_output.mp4 --predictions outputs/predictions.csv
```

To request CPU explicitly, append `--device cpu`. Output dimensions and nominal FPS are copied from the input. Processing FPS is measured over the full decode/inference/annotation loop and printed at completion. If `ffmpeg` and `ffprobe` are available, the source AAC audio is preserved in the annotated MP4.

## Evaluate

`annotations/ground_truth.csv` must contain `frame,x1,y1,x2,y2,label`. Use one row per annotated person-instance, sampled across the video. Labels are `Standing`, `Sitting`, `Lying down`, `Bending`, `Squatting / Crouching`, or `Unknown`.

```powershell
python evaluation/evaluate.py --ground-truth annotations/ground_truth.csv --predictions outputs/predictions.csv --output evaluation/results.json
```

Metrics use greedy per-frame IoU matching at 0.5. Accuracy and class precision/recall/F1 are computed over matched detections; missed ground-truth detections and unmatched predictions are reported separately. `Unknown` is included in the confusion matrix and its matched-instance count is reported.

Offline checks (no model weights or videos needed):

```powershell
python -m unittest discover -s tests -v
```

## Method and assumptions

The model provides COCO-17 person keypoints and ByteTrack IDs. Torso tilt is calculated from shoulder/hip midpoints in image coordinates; knee flexion uses hip-knee-ankle angles. Rules prioritize near-horizontal torso as lying, deep knee flexion as sitting or crouching, a clearly tilted torso with straighter knees as bending, and near-vertical torso as standing. Low keypoint visibility estimates occlusion; a person box shorter than 80 px or estimated visibility below half returns `Unknown`.

Keypoints cannot reveal whether an unseen chair supports the hips. The sitting-versus-crouching rule is therefore a geometric proxy (hip height plus knee flexion), not a reliable support detector. Camera roll/perspective also changes image angles. Confidence is a heuristic product of visible-keypoint fraction and distance from rule thresholds; it is not a calibrated probability. Temporal smoothing is a seven-observation majority vote keyed by tracker ID.

## Required completion before submission

- [ ] Select and cite a qualifying video, including its licence, in `data/source.md`.
- [ ] Hand-label 200+ instances using `annotations/template.csv` and `annotations/README.md`.
- [x] Synthetic known-ground-truth evaluation produced `evaluation/results.json`.
- [x] Synthetic confusion matrices generated as `evaluation/confusion_matrix.csv` and `evaluation/confusion_matrix.txt`.
- [x] Record genuine synthetic pipeline failures in `reports/report.md`; three real-world failure timestamps remain pending.
- [x] Run `evaluation/measure_hardware.py` and the pipeline; synthetic hardware/FPS values are recorded in `run_metadata.json` and `hardware_metadata.json`.
- [x] Generate and verify the synthetic `outputs/posture_output.mp4` and `outputs/predictions.csv` pipeline artifacts.
- [ ] Replace the synthetic clip with qualifying real footage and rerun verification.

See `evaluation/README.md` for commands and `reports/report.md` for the measured-results report template.

The classifier is deliberately inspectable and should be discussed as a baseline, not a camera-invariant posture solution.
