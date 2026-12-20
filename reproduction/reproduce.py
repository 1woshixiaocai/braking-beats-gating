"""Reproduce tables and figures offline from the frozen exports."""
import hashlib, os, subprocess, sys, shutil
from pathlib import Path
if not __debug__:raise RuntimeError('Run without -O')
root=Path(__file__).resolve().parent
os.chdir(root)
os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(root/'build/mpl'))
for line in Path('checksums.sha256').read_text().splitlines():
    expected,name=line.split('  ',1)
    if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:raise RuntimeError(name)
Path('analysis/results').mkdir(exist_ok=True)
Path('paper').mkdir(exist_ok=True)
for script in ['analysis/historical','analysis/check','analysis/diagnostics','analysis/tables','analysis/figures','fair/audit','fair/display','extension/audit_extension']:
    subprocess.run([sys.executable,'-B',script+'.py'],check=True)
for name in ['controlled','effects','paired_tests','extension','tuned']:
    def norm(path):return Path(path).read_text(encoding='utf-8-sig').split()
    assert norm('paper/'+name+'.tex')==norm('expected/'+name+'.tex'),name
for name in ['angles','geometry','calibration']:
    assert Path('paper/'+name+'.pdf').read_bytes().startswith(b'%PDF')
print('PASS: four tables (five fragments) and three vector figures.')

