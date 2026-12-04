# Models Directory

## Subdirectories

- `pretrained/`: Official legally downloadable pretrained weights fetched by `scripts/download_models.py`:
  - `yolo11n.pt`: Ultralytics YOLO11n COCO pretrained detector (`person`, `cell phone`, `bottle`, `cup`, food classes).
  - `face_landmarker.task`: Google MediaPipe Face Landmarker task bundle (478 facial/iris landmarks + blendshapes).
  - `pose_landmarker_lite.task`: Google MediaPipe Pose Landmarker Lite task bundle (upper-body/wrist/shoulder landmarks for hand-to-mouth and phone proximity analysis).
- `custom/`: Optional custom-trained models placed here after running training pipelines:
  - `seatbelt_detector.pt` (custom YOLO detector for `seatbelt` / `no_seatbelt`)
  - `smoking_detector.pt` (custom YOLO detector for `cigarette` / `vape` / smoking objects)
  - `activity_classifier.pth` (optional MobileNetV3/EfficientNet-B0 driver posture/activity classifier)
- `evaluations/`: Authentic evaluation output JSON reports generated exclusively by `training/evaluate_model.py`, `training/evaluate_events.py`, and `training/benchmark.py`.

## Model Availability Policy

- If a custom model file is not present in `models/custom/`, the backend automatically disables that optional module and surfaces `"Custom Model Required"` in the UI and API responses.
- Never place placeholder or randomly initialized weights in `models/custom/`.
