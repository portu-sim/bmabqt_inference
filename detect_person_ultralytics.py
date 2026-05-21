#!/usr/bin/env python3
import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

from model_assets import MODEL_URLS, model_path


def parse_args():
    parser = argparse.ArgumentParser(description="Detect person instance masks with an Ultralytics segmentation model.")
    parser.add_argument("--input", required=True, type=Path, help="Input image path.")
    parser.add_argument("--output", required=True, type=Path, help="Output JSON path.")
    parser.add_argument("--mask-dir", required=True, type=Path, help="Directory for per-person mask PNG files.")
    parser.add_argument("--model", default="person_yolov8n-seg.pt", type=str, help="Ultralytics segmentation model path/name.")
    parser.add_argument("--conf", type=float, default=0.3, help="Detection confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold.")
    parser.add_argument("--device", type=str, default=None, help="Ultralytics device, e.g. cpu, mps, 0.")
    parser.add_argument("--max-det", type=int, default=20, help="Maximum detections.")
    parser.add_argument("--class-id", type=int, default=0, help="Person class id.")
    parser.add_argument("--sam-model", type=Path, default=None, help="Optional SAM checkpoint path for mask refinement.")
    parser.add_argument("--sam-model-type", type=str, default="vit_b", help="SAM model type, e.g. vit_b, vit_l, vit_h.")
    parser.add_argument("--sam-device", type=str, default=None, help="SAM device. Defaults to --device, then auto.")
    parser.add_argument("--download-sam", action="store_true", help="Download the SAM checkpoint if it is missing.")
    parser.add_argument("--sam-download-url", type=str, default=MODEL_URLS["sam_vit_b_01ec64.pth"], help="SAM checkpoint download URL.")
    return parser.parse_args()


def save_mask(mask_data, image_size, output_path):
    mask = (mask_data > 0.5).astype(np.uint8) * 255
    mask_image = Image.fromarray(mask, mode="L")
    if mask_image.size != image_size:
        mask_image = mask_image.resize(image_size, Image.Resampling.LANCZOS)
        mask_image = mask_image.point(lambda p: 255 if p >= 128 else 0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask_image.save(output_path)


def download_file(url, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, open(output_path, "wb") as file:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            file.write(chunk)


def load_sam_predictor(args, image_np):
    if args.sam_model is None:
        return None, None
    args.sam_model = Path(model_path(str(args.sam_model), download=args.download_sam))
    try:
        import torch
        from segment_anything import SamPredictor, sam_model_registry
    except Exception as e:
        return None, f"segment_anything is not available: {e}"

    if not args.sam_model.exists():
        if not args.download_sam:
            return None, f"SAM model not found: {args.sam_model}"
        if not args.sam_download_url:
            return None, "SAM model is missing and no download URL was provided."
        try:
            download_file(args.sam_download_url, args.sam_model)
        except Exception as e:
            return None, f"Failed to download SAM model: {e}"

    try:
        if args.sam_device:
            device = args.sam_device
        elif args.device and args.device != "auto":
            device = args.device
        elif torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        sam = sam_model_registry[args.sam_model_type](checkpoint=str(args.sam_model))
        sam.to(device=device)
        predictor = SamPredictor(sam)
        predictor.set_image(image_np)
        return predictor, None
    except Exception as e:
        return None, f"Failed to initialize SAM: {e}"


def predict_sam_mask(predictor, box):
    masks, scores, _logits = predictor.predict(
        box=np.array(box, dtype=np.float32),
        multimask_output=True,
    )
    if masks is None or len(masks) == 0:
        return None
    best_index = int(np.argmax(scores)) if scores is not None and len(scores) else 0
    return masks[best_index].astype(np.uint8) * 255


def main():
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input image does not exist: {args.input}")

    image = Image.open(args.input).convert("RGB")
    width, height = image.size
    image_np = np.array(image)
    sam_predictor, sam_error = load_sam_predictor(args, image_np)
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
    people = []
    if results:
        result = results[0]
        boxes = result.boxes
        masks = result.masks
        if boxes is not None and masks is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            conf = boxes.conf.detach().cpu().numpy() if boxes.conf is not None else np.ones((len(xyxy),), dtype=np.float32)
            cls = boxes.cls.detach().cpu().numpy() if boxes.cls is not None else np.zeros((len(xyxy),), dtype=np.float32)
            mask_data = masks.data.detach().cpu().numpy()
            order = sorted(range(len(xyxy)), key=lambda idx: float(conf[idx]), reverse=True)
            for out_index, source_index in enumerate(order):
                class_id = int(cls[source_index])
                if class_id != args.class_id:
                    continue
                mask_path = args.mask_dir / f"person_{out_index:03d}.png"
                x1, y1, x2, y2 = [float(v) for v in xyxy[source_index]]
                sam_mask = predict_sam_mask(sam_predictor, [x1, y1, x2, y2]) if sam_predictor is not None else None
                if sam_mask is not None:
                    mask_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(sam_mask, mode="L").save(mask_path)
                    mask_source = "sam"
                else:
                    save_mask(mask_data[source_index], (width, height), mask_path)
                    mask_source = "yolo"
                people.append({
                    "index": len(people),
                    "box": [x1, y1, x2, y2],
                    "confidence": float(conf[source_index]),
                    "class_id": class_id,
                    "mask": str(mask_path),
                    "mask_source": mask_source,
                })

    payload = {
        "input": str(args.input),
        "model": resolved_model,
        "image_size": [width, height],
        "count": len(people),
        "people": people,
        "sam_error": sam_error,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
