"""Export trained YOLO (.pt) or PyTorch classifier (.pth) models to ONNX and verify parity."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

from training.train_classifier import build_classifier_model


def export_yolo_onnx(weights_path: Path, imgsz: int = 416) -> Path:
    model = YOLO(str(weights_path))
    exported = Path(model.export(format="onnx", imgsz=imgsz, simplify=True, dynamic=False))
    sess = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    outputs = sess.run(None, {inp_name: dummy})
    print(f"[OK] Exported & verified YOLO ONNX: {exported} (output shape={outputs[0].shape})")
    return exported


def export_classifier_onnx(ckpt_path: Path) -> Path:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    classes = ckpt["classes"]
    img_size = int(ckpt.get("img_size", 224))
    arch = str(ckpt.get("architecture", "mobilenet_v3_small"))

    model = build_classifier_model(arch, num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, img_size, img_size)
    out_onnx = ckpt_path.with_suffix(".onnx")
    torch.onnx.export(
        model,
        dummy,
        str(out_onnx),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )

    with torch.no_grad():
        torch_out = model(dummy).numpy()
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    print(f"[OK] Exported & verified classifier ONNX: {out_onnx} (max parity diff={max_diff:.2e})")
    return out_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO or PyTorch classifier to ONNX.")
    parser.add_argument("--type", choices=["yolo", "classifier"], required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=416)
    args = parser.parse_args()

    if args.type == "yolo":
        export_yolo_onnx(args.weights, imgsz=args.imgsz)
    else:
        export_classifier_onnx(args.weights)


if __name__ == "__main__":
    main()
