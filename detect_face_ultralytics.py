#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

from model_assets import model_path


def parse_args():
    parser = argparse.ArgumentParser(description="Detect face target points with an Ultralytics YOLO face model.")
    parser.add_argument("--input", required=True, type=Path, help="Input image path.")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path. Defaults to stdout only.")
    parser.add_argument("--model", type=str, default="face_yolov8n.pt", help="Ultralytics face model path/name.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold.")
    parser.add_argument("--device", type=str, default=None, help="Ultralytics device, e.g. cpu, mps, 0.")
    parser.add_argument("--max-det", type=int, default=20, help="Maximum detections.")
    return parser.parse_args()


def box_to_target(box, width, height):
    x1, y1, x2, y2 = [float(v) for v in box]
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    face_w = max(1.0, x2 - x1)
    face_h = max(1.0, y2 - y1)
    return {
        "box": [x1, y1, x2, y2],
        "center_px": [cx, cy],
        "center_uv": [cx / max(width - 1, 1), cy / max(height - 1, 1)],
        "face_size_px": [face_w, face_h],
    }


def main():
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input image does not exist: {args.input}")

    image = Image.open(args.input).convert("RGB")
    width, height = image.size
    resolved_model = model_path(args.model, download=True)
    model = YOLO(resolved_model)
    predict_kwargs = {
        "source": str(args.input),
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "verbose": False,
    }
    if args.device:
        predict_kwargs["device"] = args.device

    results = model.predict(**predict_kwargs)
    faces = []
    if results:
        result = results[0]
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            conf = boxes.conf.detach().cpu().numpy() if boxes.conf is not None else np.ones((len(xyxy),), dtype=np.float32)
            cls = boxes.cls.detach().cpu().numpy() if boxes.cls is not None else np.zeros((len(xyxy),), dtype=np.float32)
            for index, box in enumerate(xyxy):
                item = box_to_target(box, width, height)
                item.update({
                    "confidence": float(conf[index]),
                    "class_id": int(cls[index]),
                    "target": "face",
                    "target_uv": item["center_uv"],
                })
                faces.append(item)

    faces.sort(key=lambda item: item["confidence"], reverse=True)
    payload = {
        "input": str(args.input),
        "model": resolved_model,
        "image_size": [width, height],
        "count": len(faces),
        "faces": faces,
        "primary": faces[0] if faces else None,
    }

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
