#!/usr/bin/env python3
import argparse
import os
import urllib.request
from pathlib import Path


WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"

MODEL_URLS = {
    "face_yolov8n.pt": "https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8n.pt",
    "face_yolov8n_v2.pt": "https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8n_v2.pt",
    "face_yolov8s.pt": "https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8s.pt",
    "face_yolov8m.pt": "https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8m.pt",
    "person_yolov8n-seg.pt": "https://huggingface.co/Bingsu/adetailer/resolve/main/person_yolov8n-seg.pt",
    "person_yolov8s-seg.pt": "https://huggingface.co/Bingsu/adetailer/resolve/main/person_yolov8s-seg.pt",
    "person_yolov8m-seg.pt": "https://huggingface.co/Bingsu/adetailer/resolve/main/person_yolov8m-seg.pt",
    "sam_vit_b_01ec64.pth": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
    "sam_vit_l_0b3195.pth": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
    "sam_vit_h_4b8939.pth": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
}

DEFAULT_MODELS = (
    "face_yolov8n.pt",
    "person_yolov8n-seg.pt",
)


def model_path(name: str, download: bool = False) -> str:
    path = Path(name)
    if path.exists() or path.is_absolute() or os.sep in name:
        return str(path)

    local_path = WEIGHTS_DIR / name
    if not local_path.exists() and download:
        download_model(name)
    return str(local_path if local_path.exists() else path)


def download_file(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with urllib.request.urlopen(url) as response, tmp_path.open("wb") as file:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            file.write(chunk)
    tmp_path.replace(output_path)


def download_model(name: str) -> Path:
    if name not in MODEL_URLS:
        raise ValueError(f"Unknown managed model: {name}")
    output_path = WEIGHTS_DIR / name
    if output_path.exists():
        print(f"exists: {output_path}")
        return output_path
    print(f"download: {name}")
    download_file(MODEL_URLS[name], output_path)
    return output_path


def parse_args():
    parser = argparse.ArgumentParser(description="Download managed BMAB inference weights.")
    parser.add_argument("models", nargs="*", default=list(DEFAULT_MODELS), help="Model filenames to download.")
    parser.add_argument("--with-sam", action="store_true", help="Also download the default SAM vit_b checkpoint.")
    return parser.parse_args()


def main():
    args = parse_args()
    models = list(args.models)
    if args.with_sam and "sam_vit_b_01ec64.pth" not in models:
        models.append("sam_vit_b_01ec64.pth")
    for name in models:
        download_model(name)


if __name__ == "__main__":
    main()
