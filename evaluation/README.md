# Posture Evaluation

Run the pipeline and evaluation from the `Posture-Estimation/` directory.

```powershell
python main.py --input data/input.mp4 --output outputs/posture_output.mp4 --predictions outputs/predictions.csv --run-metadata evaluation/run_metadata.json
python evaluation/evaluate.py --ground-truth annotations/ground_truth.csv --predictions outputs/predictions.csv --output evaluation/results.json
python evaluation/confusion_matrix.py --results evaluation/results.json --output-dir evaluation
python evaluation/measure_hardware.py --input data/input.mp4 --output evaluation/hardware_metadata.json
```

## Outputs

- `run_metadata.json`: source dimensions, FPS, processing FPS, elapsed time, model, device, and hardware.
- `results.json`: IoU metrics, 200-instance readiness flag, accuracy, per-class precision/recall/F1, confusion matrix, missed detections, and unmatched predictions.
- `confusion_matrix.csv`: machine-readable actual-versus-predicted counts.
- `confusion_matrix.txt`: plain-text matrix for reports.
- `hardware_metadata.json`: operating system, CPU, Python, and CUDA details.

Do not treat synthetic test output or template values as measured assignment results.
