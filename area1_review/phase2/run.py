"""Collect only logs, summary metrics, hashes and synthetic results."""
from pathlib import Path
import tempfile, os, subprocess, sys, json, hashlib, shutil, platform
from importlib import metadata

repo = Path(__file__).resolve().parents[2]
os.chdir(repo)
out = Path(tempfile.mkdtemp(prefix='Area1-results-',dir=repo.parent))
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                  PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
os.environ.pop('PYTHONOPTIMIZE',None)
results = {}
def run(name,*args):
    with (out/(name+'.txt')).open('w') as f:
        proc = subprocess.run([sys.executable,'-B',*args],stdout=f,stderr=subprocess.STDOUT)
    results[name]=proc.returncode
    print(name,'exit',proc.returncode,flush=True)

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

paths = [Path(x) for x in ('scripts/Env2.py','experiments/execution.py','experiments/history.py',
         'experiments/financial.py','experiments/env2_adapter.py',
         'experiments/results/Env2-negative-cash/generated.csv','area1_review/phase2/checks.py')]
info = dict(python=sys.version, system=platform.system(), arch=platform.machine(),
            versions={d.name:d.version for d in metadata.distributions()},
            hashes={str(p):digest(p) for p in paths if p.exists()})
# Only compare local bytes. Never parse private market observations.
info['EXP003']={}
for name,ref in [('ohlcv.csv','5a38da515270d5fb7a0cc8710768fa745ef21fa5fc8cf7aba776f34d693c8162'),
                 ('prices.zip','fc6a54ffdb15ebd850e5ebe62ad13368011a2d2f16ff9e26b72aca0aa0e9806a')]:
    p=repo.parent/'CM52074-EXP003'/name
    info['EXP003'][name]='missing' if not p.is_file() else ('match' if digest(p)==ref else 'mismatch')
run('dependencies','-m','pip','check')
run('original','area1_review/test_review.py')
run('integration','-m','pytest','-q','-rs','-p','no:cacheprovider','tests/test_execution.py','tests/test_env2_adapter.py')
run('audit','area1_review/phase2/checks.py',str(out))
info['exit_codes']=results
(out/'summary.json').write_text(json.dumps(info,indent=2))
for name in ['original','integration','audit']:
    print((out/(name+'.txt')).read_text()[-450:])
print('Return this file:',shutil.make_archive(str(out),'zip',out))
