#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT_DIR}/venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "${ROOT_DIR}"

if [ ! -d "${VENV_DIR}" ]; then
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"
python -m pip install -U pip
python -m pip install -r requirements.txt

python model_assets.py face_yolov8n.pt person_yolov8n-seg.pt

cat <<'MSG'

Install complete.

Activate the environment with:
  source venv/bin/activate

Optional SAM checkpoint download:
  python model_assets.py --with-sam
MSG
