# Troubleshooting Guide

## 1. Camera Fails to Open or Shows "Unable to open camera device"

- Verify another application (Teams, Zoom, Camera app, browser tab) is not holding exclusive lock on the webcam.
- Check **Windows Settings -> Privacy & security -> Camera** and enable desktop app camera access.
- Try switching the **Camera Device** index (`0`, `1`, etc.) on the Live Monitoring toolbar or Settings page.

## 2. PyTorch Runs on CPU Instead of NVIDIA RTX 2050 GPU

- Run `.\venv\Scripts\python.exe scripts\check_environment.py`.
- If `cuda.available` is `false`, reinstall PyTorch CUDA wheels inside `venv`:
  ```bat
  .\venv\Scripts\python.exe -m pip install --force-reinstall torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
  ```
- Confirm `nvidia-smi` shows a healthy NVIDIA driver (CUDA 12.x).

## 3. Low FPS or High Latency on 8 GB RAM Laptops

- Switch **Performance Preset** in Settings to **Lightweight** (`480x360`, `yolo_imgsz=320`, `yolo_frame_skip=4`) or **Balanced**.
- Disable optional detection modules not currently needed (e.g., `smoking`, `activity_classifier`).
- Close heavy background browser tabs competing for system RAM.

## 4. "Custom Model Required" Shown on Seat Belt or Smoking Cards

- Standard COCO pretrained `yolo11n.pt` does **not** include seat belt or cigarette classes.
- Train custom models using `training/train_yolo.py` (or `training/notebooks/colab_training.ipynb`) and place the exported weights at `models/custom/seatbelt_detector.pt` and `models/custom/smoking_detector.pt`.

## 5. Offline Voice Alerts (`pyttsx3`) Do Not Speak

- Verify Windows audio output is not muted and **Mute Audio (Stationary Test)** is unchecked in Settings.
- Verify Windows Speech API (`SAPI5`) voices are installed under Windows Time & Language -> Speech.

## 6. Video Upload Fails Codec Decoding

- Ensure the video uses standard H.264/MP4V/MJPG encoding in `.mp4`, `.avi`, `.mov`, or `.mkv` and is below `DMS_MAX_UPLOAD_SIZE_MB` (default `500` MB).
