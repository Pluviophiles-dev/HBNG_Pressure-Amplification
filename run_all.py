from pathlib import Path
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

print('\n>>> pytest -q', flush=True)
proc = subprocess.run([sys.executable, '-m', 'pytest', '-q'], cwd=ROOT, text=True, capture_output=True, timeout=180)
pytest_text = proc.stdout + (proc.stderr if proc.stderr else '')
print(pytest_text, end='', flush=True)
(OUT / 'pytest_result.txt').write_text(pytest_text, encoding='utf-8')
(OUT / 'pytest_returncode.txt').write_text(str(proc.returncode), encoding='utf-8')
if proc.returncode != 0:
    raise SystemExit(proc.returncode)

cmd = [sys.executable, str(ROOT / 'scripts' / '09_generate_all_figures.py')]
print('\n>>>', ' '.join(map(str, cmd)), flush=True)
subprocess.check_call(cmd, cwd=ROOT)

print('\n>>> scripts/00_reproducibility_report.py', flush=True)
runpy.run_path(str(ROOT / 'scripts' / '00_reproducibility_report.py'), run_name='__main__')

print('\nComplete: figures, CSV outputs, traceability table, reproducibility report, and pytest checks generated.', flush=True)
