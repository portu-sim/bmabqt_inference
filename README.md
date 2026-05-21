# bmabqt_inference

`bmabqt_inference` is the isolated inference subprocess environment for `bmabqt`, keeping PyTorch and vision-model dependencies out of the main ComfyUI extension.

ComfyUI 본체나 `comfyui_bmabqt` 플러그인에 PyTorch, MoGe, YOLO, SAM 같은 무거운 추론 의존성을 직접 섞지 않기 위해 분리한 로컬 inference CLI 프로젝트입니다. `bmabqt`는 필요할 때 이 환경을 subprocess로 호출해서 이미지 기반 추론 결과를 가져오는 구조를 전제로 합니다.

기본 모델 구성은 `comfyui_bmabqt`와 맞췄습니다.

- MoGe: `Ruicheng/moge-2-vits-normal`
- Face: `Bingsu/adetailer`의 `face_yolov8n.pt`
- Person segmentation: `Bingsu/adetailer`의 `person_yolov8n-seg.pt`
- Optional SAM: `sam_vit_b_01ec64.pth`

Relight PoC 코드는 배포 대상에서 제외했습니다.

## 설치

```bash
./install.sh
```

`install.sh`는 다음 작업을 수행합니다.

- `venv/` 생성
- `requirements.txt` 설치
- `weights/face_yolov8n.pt` 다운로드
- `weights/person_yolov8n-seg.pt` 다운로드

SAM까지 함께 받고 싶으면 설치 후 다음 명령을 실행합니다.

```bash
source venv/bin/activate
python model_assets.py --with-sam
```

`venv/`, `weights/`, `outputs/`, `input.*`는 git 배포 대상에서 제외됩니다.

## MoGe 실행

```bash
source venv/bin/activate
python infer_moge2.py \
  --input ./input.jpg \
  --output_dir ./outputs \
  --model Ruicheng/moge-2-vits-normal \
  --device auto \
  --save_depth_png16 \
  --save_depth_npy \
  --save_normal_png \
  --save_preview
```

첫 실행 시 HuggingFace에서 `model.pt`가 자동 다운로드되어 캐시에 저장됩니다.

Apple Silicon Mac에서는 PyTorch MPS가 사용됩니다. `--device auto`는 Apple Silicon의 MPS, CUDA, CPU 순서로 가능한 장치를 선택합니다.

## MoGe 출력

위 명령은 입력 파일명이 `input.jpg`일 때 다음 파일을 생성합니다.

- `input_depth_u16.png`: 16-bit depth PNG. 기본값은 metric depth를 `x1000` 하여 millimeter 단위로 저장합니다.
- `input_depth.npy`: raw float32 depth map.
- `input_normal.png`: RGB normal map. 모델이 normal head를 제공할 때만 생성됩니다.
- `input_preview.png`: 원본, depth preview, normal preview를 나란히 둔 확인용 이미지.
- `input_metadata.json`: 모델, 장치, intrinsics, FoV 등 메타데이터.

추가로 point map이나 mesh가 필요하면 다음 플래그를 사용할 수 있습니다.

```bash
python infer_moge2.py \
  --input ./input.jpg \
  --output_dir ./outputs \
  --save_point_npy \
  --save_mask_png \
  --save_ply \
  --save_glb
```

## Face 검출

```bash
python detect_face_ultralytics.py \
  --input ./input.jpg \
  --output ./outputs/face.json \
  --model face_yolov8n.pt \
  --device auto
```

출력 JSON에는 얼굴별 `box`, `center_px`, `center_uv`, `face_size_px`, `confidence`와 최상위 `primary`가 포함됩니다.

## Person Mask 검출

```bash
python detect_person_ultralytics.py \
  --input ./input.jpg \
  --output ./outputs/person.json \
  --mask-dir ./outputs/person_masks \
  --model person_yolov8n-seg.pt \
  --device auto
```

SAM으로 box 기반 mask를 정제하려면 먼저 `python model_assets.py --with-sam`으로 checkpoint를 받은 뒤 다음처럼 실행합니다.

```bash
python detect_person_ultralytics.py \
  --input ./input.jpg \
  --output ./outputs/person.json \
  --mask-dir ./outputs/person_masks \
  --model person_yolov8n-seg.pt \
  --sam-model sam_vit_b_01ec64.pth \
  --download-sam \
  --device auto
```

## MoGe 주요 옵션

- `--device auto`: Apple Silicon에서는 MPS를 우선 사용하고, CUDA 가능 환경에서는 CUDA, 그 외에는 CPU로 fallback합니다. 직접 `mps`, `cuda`, `cuda:0`, `cpu`를 지정할 수도 있습니다.
- `--resize 1024`: 추론 전 입력 이미지의 긴 변을 지정한 크기로 줄입니다. 메모리가 부족할 때 유용합니다.
- `--resolution_level 0..9`: 공식 MoGe-2 API의 resolution level입니다. 높을수록 세부 묘사가 좋아질 수 있지만 느립니다.
- `--num_tokens N`: `resolution_level` 대신 사용할 ViT token 수를 직접 지정합니다.
- `--fov_x DEG`: 카메라의 horizontal FoV를 알고 있으면 지정합니다. 생략하면 MoGe가 추정합니다.
- `--fp16`: mixed precision을 강제로 사용합니다. 기본적으로 CUDA에서는 켜고, MPS/CPU에서는 끕니다.
- `--no_fp16`: mixed precision을 끕니다.
- `--depth_png16_scale 1000`: depth PNG 저장 스케일입니다. 기본값 `1000`은 meter를 millimeter로 저장합니다.

## 참고한 공식 사용법

공식 MoGe README의 최소 예제는 다음 흐름을 사용합니다.

```python
from moge.model.v2 import MoGeModel

model = MoGeModel.from_pretrained("Ruicheng/moge-2-vits-normal").to(device)
output = model.infer(input_image)
```

`output`에는 `points`, `depth`, `mask`, `normal`, `intrinsics`가 포함될 수 있습니다. 이 프로젝트는 그 결과를 PNG, NPY, PLY, GLB로 저장하는 독립 CLI 래퍼입니다.

## GitHub 배포 메모

저장소에는 코드와 설치 스크립트만 포함합니다. 모델 weight, venv, 출력 파일은 `.gitignore`로 제외합니다.
