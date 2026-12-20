#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WORKERS=${WORKERS:-4}
mkdir -p runs
exec 9>runs/study.lock
flock -n 9 || { echo 'Another study process is active.'; exit 1; }
exec > >(tee -a runs/console.log) 2>&1
stage=${1:-core}
case "$stage" in
 smoke|core|junction|burden) ;;
 *) echo 'bash launch.sh [smoke|core|junction|burden]'; exit 2;;
esac
if [[ "${USE_CURRENT:-0}" != 1 ]]; then
 if [[ ! -x .venv/bin/python ]]; then "${PYTHON:-python3}" -m venv .venv; fi
 source .venv/bin/activate
 python -c 'import sys;assert (3,9)<=sys.version_info[:2]<=(3,11), "Use Python 3.10 or 3.11"'
 if ! sha256sum -c .venv/requirements.sha256 >/dev/null 2>&1; then
  python -m pip install -r study-requirements.txt
  sha256sum study-requirements.txt >.venv/requirements.sha256
 fi
fi
python -V
python tests/test_supervisor.py
python test_study.py
python -c 'import cv2,metadrive,sklearn;print("Imports OK")'
python -m pip list --format=freeze > runs/versions.txt
run_study(){
 if [[ -z "${DISPLAY:-}" ]] && command -v xvfb-run >/dev/null && command -v xauth >/dev/null; then
   xvfb-run -a python study.py "$1"
 else
   python study.py "$1"
 fi
}
run_study smoke
if [[ "$stage" != smoke ]]; then run_study "$stage"; fi
python - "$stage" <<'PY'
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import sys
stage=sys.argv[1]
root=Path('runs')
assert (root/stage/'COMPLETE').is_file()
with ZipFile('return_'+stage+'.zip','w',ZIP_DEFLATED) as z:
 for d in set(['smoke',stage]):
  for f in (root/d).glob('*'):
   if f.is_file():z.write(f)
 for f in [root/'versions.txt',root/'console.log','study.py','paired.py','study-requirements.txt']:
  z.write(f)
print('Return file: return_'+stage+'.zip')
PY

