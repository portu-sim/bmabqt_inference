#!/usr/bin/env python3
import argparse
import json
import math
import platform
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from moge.model.v2 import MoGeModel


DEFAULT_MODEL = "Ruicheng/moge-2-vits-normal"


def choose_device(device_name: str) -> torch.device:
    if device_name != "auto":
        return torch.device(device_name)

    is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    if is_apple_silicon and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_rgb_image(path: Path, resize_to: int | None = None) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    if resize_to is not None:
        width, height = image.size
        scale = resize_to / max(width, height)
        if scale != 1:
            new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
            image = image.resize(new_size, Image.Resampling.LANCZOS)
    return np.asarray(image)


def to_image_tensor(image_rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.tensor(image_rgb / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)


def finite_valid_mask(depth: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        valid &= mask.astype(bool)
    return valid


def save_depth_png16(path: Path, depth: np.ndarray, valid: np.ndarray, scale: float) -> None:
    depth_mm = np.zeros(depth.shape, dtype=np.uint16)
    scaled = np.clip(depth[valid] * scale, 0, np.iinfo(np.uint16).max)
    depth_mm[valid] = scaled.astype(np.uint16)
    cv2.imwrite(str(path), depth_mm)


def colorize_depth(depth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    preview = np.zeros(depth.shape, dtype=np.uint8)
    if valid.any():
        lo, hi = np.percentile(depth[valid], [2, 98])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = float(np.nanmin(depth[valid])), float(np.nanmax(depth[valid]))
        denom = max(hi - lo, 1e-6)
        normalized = np.clip((depth - lo) / denom, 0, 1)
        preview[valid] = (normalized[valid] * 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(255 - preview, cv2.COLORMAP_TURBO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    colored_rgb[~valid] = 0
    return colored_rgb


def normal_to_png(normal: np.ndarray) -> np.ndarray:
    normal = np.nan_to_num(normal, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip((normal * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)


def save_preview(path: Path, image: np.ndarray, depth_vis: np.ndarray, normal_png: np.ndarray | None) -> None:
    panels = [image, depth_vis]
    if normal_png is not None:
        panels.append(normal_png)

    height = max(panel.shape[0] for panel in panels)
    padded = []
    for panel in panels:
        if panel.shape[0] == height:
            padded.append(panel)
            continue
        pad = np.zeros((height - panel.shape[0], panel.shape[1], 3), dtype=np.uint8)
        padded.append(np.vstack([panel, pad]))

    Image.fromarray(np.concatenate(padded, axis=1)).save(path)


def intrinsics_to_fov_degrees(intrinsics: np.ndarray) -> dict[str, float] | None:
    if intrinsics is None or intrinsics.shape != (3, 3):
        return None
    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    if fx <= 0 or fy <= 0:
        return None
    return {
        "fov_x": round(math.degrees(2 * math.atan(0.5 / fx)), 4),
        "fov_y": round(math.degrees(2 * math.atan(0.5 / fy)), 4),
    }


def export_mesh(
    output_dir: Path,
    image_rgb: np.ndarray,
    points: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    normal: np.ndarray | None,
    save_ply: bool,
    save_glb: bool,
    edge_threshold: float,
) -> None:
    import utils3d
    from moge.utils.io import save_glb, save_ply as moge_save_ply

    height, width = depth.shape
    mesh_mask = mask.copy()
    if math.isfinite(edge_threshold):
        mesh_mask &= ~utils3d.np.depth_map_edge(depth, rtol=edge_threshold)
    mesh_mask &= np.isfinite(points).all(axis=-1)

    image_float = image_rgb.astype(np.float32) / 255.0
    uv = utils3d.np.uv_map(height, width)
    if normal is None:
        faces, vertices, vertex_colors, vertex_uvs = utils3d.np.build_mesh_from_map(
            points, image_float, uv, mask=mesh_mask, tri=True
        )
        vertex_normals = None
    else:
        faces, vertices, vertex_colors, vertex_uvs, vertex_normals = utils3d.np.build_mesh_from_map(
            points, image_float, uv, normal, mask=mesh_mask, tri=True
        )

    vertices = vertices * np.array([1, -1, -1], dtype=np.float32)
    vertex_uvs = vertex_uvs * np.array([1, -1], dtype=np.float32) + np.array([0, 1], dtype=np.float32)
    if vertex_normals is not None:
        vertex_normals = vertex_normals * np.array([1, -1, -1], dtype=np.float32)

    if save_ply:
        moge_save_ply(output_dir / "pointcloud.ply", vertices, np.zeros((0, 3), dtype=np.int32), vertex_colors, vertex_normals)
    if save_glb:
        save_glb(output_dir / "mesh.glb", vertices, faces, vertex_uvs, image_rgb, vertex_normals)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MoGe-2 locally without ComfyUI.")
    parser.add_argument("--input", required=True, type=Path, help="Input image path.")
    parser.add_argument("--output_dir", required=True, type=Path, help="Directory for output files.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HuggingFace model id or local checkpoint path.")
    parser.add_argument("--device", default="auto", help='auto, cuda, cuda:0, mps, or cpu. Defaults to "auto".')
    parser.add_argument("--fov_x", type=float, default=None, help="Optional known horizontal field of view in degrees.")
    parser.add_argument("--resolution_level", type=int, default=9, help="MoGe resolution level, 0-9.")
    parser.add_argument("--num_tokens", type=int, default=None, help="Override number of ViT base tokens.")
    parser.add_argument("--resize", type=int, default=None, help="Resize longest input side before inference.")
    parser.add_argument("--fp16", action="store_true", help="Force mixed precision inference.")
    parser.add_argument("--no_fp16", action="store_true", help="Disable mixed precision inference.")
    parser.add_argument("--save_depth_png16", action="store_true", help="Save metric depth as 16-bit PNG.")
    parser.add_argument("--save_depth_npy", action="store_true", help="Save raw float32 depth as .npy.")
    parser.add_argument("--save_normal_png", action="store_true", help="Save normal map as RGB PNG.")
    parser.add_argument("--save_preview", action="store_true", help="Save side-by-side RGB/depth/normal preview.")
    parser.add_argument("--save_point_npy", action="store_true", help="Save raw float32 point map as .npy.")
    parser.add_argument("--save_mask_png", action="store_true", help="Save valid mask as PNG.")
    parser.add_argument("--save_ply", action="store_true", help="Export a colored point cloud PLY.")
    parser.add_argument("--save_glb", action="store_true", help="Export a textured GLB mesh.")
    parser.add_argument("--depth_png16_scale", type=float, default=1000.0, help="Depth PNG scale. 1000 stores meters as millimeters.")
    parser.add_argument("--mesh_edge_threshold", type=float, default=0.04, help='Mesh edge cleanup threshold. Use "inf" to disable.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input image does not exist: {args.input}")

    device = choose_device(args.device)
    use_fp16 = args.fp16 or (device.type == "cuda" and not args.no_fp16)
    if args.no_fp16:
        use_fp16 = False

    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_rgb = load_rgb_image(args.input, resize_to=args.resize)
    image_tensor = to_image_tensor(image_rgb, device)

    print(f"Loading model: {args.model}")
    print(f"Device: {device} | fp16: {use_fp16}")
    model = MoGeModel.from_pretrained(args.model).to(device).eval()

    with torch.inference_mode():
        output = model.infer(
            image_tensor,
            fov_x=args.fov_x,
            resolution_level=args.resolution_level,
            num_tokens=args.num_tokens,
            use_fp16=use_fp16,
        )

    depth = output["depth"].detach().cpu().numpy().astype(np.float32)
    points = output["points"].detach().cpu().numpy().astype(np.float32)
    mask = output.get("mask")
    mask_np = mask.detach().cpu().numpy().astype(bool) if mask is not None else finite_valid_mask(depth)
    normal_np = output["normal"].detach().cpu().numpy().astype(np.float32) if "normal" in output else None
    intrinsics = output.get("intrinsics")
    intrinsics_np = intrinsics.detach().cpu().numpy().astype(np.float32) if intrinsics is not None else None
    valid = finite_valid_mask(depth, mask_np)

    stem = args.input.stem
    if args.save_depth_png16:
        save_depth_png16(args.output_dir / f"{stem}_depth_u16.png", depth, valid, args.depth_png16_scale)
    if args.save_depth_npy:
        np.save(args.output_dir / f"{stem}_depth.npy", depth)
    if args.save_point_npy:
        np.save(args.output_dir / f"{stem}_points.npy", points)
    if args.save_mask_png:
        Image.fromarray((valid * 255).astype(np.uint8)).save(args.output_dir / f"{stem}_mask.png")

    depth_vis = colorize_depth(depth, valid)
    normal_png = normal_to_png(normal_np) if normal_np is not None else None
    if args.save_normal_png and normal_png is not None:
        Image.fromarray(normal_png).save(args.output_dir / f"{stem}_normal.png")
    if args.save_preview:
        save_preview(args.output_dir / f"{stem}_preview.png", image_rgb, depth_vis, normal_png)

    if args.save_ply or args.save_glb:
        export_mesh(
            args.output_dir,
            image_rgb,
            points,
            depth,
            valid,
            normal_np,
            save_ply=args.save_ply,
            save_glb=args.save_glb,
            edge_threshold=args.mesh_edge_threshold,
        )

    metadata = {
        "input": str(args.input),
        "model": args.model,
        "device": str(device),
        "fp16": use_fp16,
        "image_shape": list(image_rgb.shape),
        "outputs": sorted(p.name for p in args.output_dir.iterdir() if p.is_file()),
    }
    if intrinsics_np is not None:
        metadata["intrinsics"] = intrinsics_np.tolist()
        fov = intrinsics_to_fov_degrees(intrinsics_np)
        if fov is not None:
            metadata.update(fov)
    (args.output_dir / f"{stem}_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Done. Outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
