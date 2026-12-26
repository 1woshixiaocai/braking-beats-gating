#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WORKERS="${WORKERS:-12}"
exec 9>.extra.lock
flock -n 9 || { echo 'Run already active'; exit 1; }
mode="${1:-run}"
case "$mode" in run|smoke|plan|verify|test) ;; *) exit 2;; esac
exec > >(tee -a extra.log) 2>&1
if [[ ! -x .venv/bin/python ]]; then
  "${PYTHON:-python3.10}" -m venv .venv
fi
source .venv/bin/activate
python -c "import sys; assert sys.version_info[:2]==(3,10), 'Use Python 3.10'"
if ! sha256sum -c .venv/installed.sha256 >/dev/null 2>&1; then
  python -m pip install -r study-requirements.txt
  python -m pip check
  sha256sum study-requirements.txt > .venv/installed.sha256
fi
python tests/test_supervisor.py
python selftest.py
if [[ "$mode" == test ]]; then exit 0; fi
if [[ "$mode" == plan || "$mode" == verify ]]; then python supplement.py "$mode"; exit 0; fi
mkdir -p runs_extra
if [[ ! -f runs_extra/versions.txt ]]; then python -m pip freeze >runs_extra/versions.txt; fi
python -c 'import cv2,metadrive,sklearn'
cmd=(python supplement.py "$mode")
if [[ -z "${DISPLAY:-}" ]] && command -v xvfb-run >/dev/null && command -v xauth >/dev/null; then
  xvfb-run -a "${cmd[@]}"
else
  "${cmd[@]}"
fi
