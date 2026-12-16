# Manual Annotation Instructions

Use `template.csv` or copy the header into a local annotation workbook. Each row represents one person instance in one frame.

Columns:

- `frame`: zero-based source-video frame number.
- `x1,y1`: top-left person bounding-box coordinate.
- `x2,y2`: bottom-right person bounding-box coordinate.
- `label`: exactly one of `Standing`, `Sitting`, `Lying down`, `Bending`, `Squatting / Crouching`, or `Unknown`.

Requirements:

1. Label at least 200 person instances across the complete source video.
2. Sample varied frames instead of annotating only one short segment.
3. Include difficult cases such as occlusion, small people, profile views, and poor lighting when they occur.
4. Keep box coordinates in original source-video pixel coordinates.
5. Use `Unknown` only when the posture cannot be identified reliably from that view.
6. Verify frame numbers against the source video, not the annotated output video.

A 240-row synthetic known-ground-truth file is present in `ground_truth.csv`, generated from the workspace clip geometry. It is suitable for pipeline testing only. Replace it with real manually verified annotations before a real-world evaluation submission.
