"""Run the final regression suite and archive results outside Git."""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REF = HERE/'reference'
os.chdir(ROOT)
if not __debug__:
    raise RuntimeError('Use Python without optimisation')
os.environ.pop('PYTHONOPTIMIZE',None)
os.environ['PYTHONDONTWRITEBYTECODE']='1'
dest = Path(tempfile.mkdtemp(prefix='Area1-final-',dir=ROOT.parent))
python = [sys.executable,'-B']
try:
    result = subprocess.run(python+['area1_review/phase2/run.py'],capture_output=True,text=True)
    (dest/'phase2.log').write_text(result.stdout+result.stderr)
    result.check_returncode()
    folder = Path(result.stdout.split('Return this file: ')[-1].strip()).with_suffix('')
    shutil.copytree(folder,dest/'regression')
    assert not any(json.loads((folder/'summary.json').read_text())['exit_codes'].values())
    assert '13 passed' in (folder/'integration.txt').read_text()
    assert 'Ran 7 tests' in (folder/'original.txt').read_text()
    checks = json.loads((folder/'checks.json').read_text())
    assert len(checks)==8 and all(c['status']=='PASS' for c in checks)
    expected = json.loads((REF/'phase2.json').read_text())
    assert [r['check'] for r in checks]==[r['check'] for r in expected]
    assert checks[2]['result']['default_coverage_removed']==['SIM00']
    assert checks[5]['result']['nonfinite_raw_rewards']==31
    print('7 original tests, 13 integration tests and 8 diagnostics passed.')
    subprocess.run(python+[str(HERE/'study.py'),str(dest)],check=True)
    for name,n in [('sensitivity',72),('selection',64),('paths',320)]:
        actual = pd.read_csv(dest/(name+'.csv'))
        assert len(actual)==n
        pd.testing.assert_frame_equal(actual,pd.read_csv(REF/(name+'.csv')),
                                      check_exact=False,rtol=1e-8,atol=1e-9)
    print('All three result tables matched the reference.')
    (dest/'status.txt').write_text('PASS\n')
except Exception:
    import traceback
    (dest/'status.txt').write_text(traceback.format_exc())
    raise
finally:
    print('Results:',shutil.make_archive(str(dest),'zip',dest))
