"""Run analyses on a temporary copy of the distributed inputs."""
import os,sys,subprocess,tempfile,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
jobs=['check_theory.py','wikimedia/run.py','wikimedia/check.py','fields/audit.py','precision/timing.py','sensitivity/wikimedia.py','sensitivity/controlled.py','sensitivity/panel_test.py','sensitivity/verify.py','precision/audit.py','panel/check.py','controlled/analyze.py','variable/run.py','stochastic/run.py','stochastic/verify.py','transfer/run.py','transfer/check.py']
def run(job,base):
 p=base/job
 print('Running',job,flush=True)
 subprocess.run([sys.executable,p.name],cwd=p.parent,check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1'))
if __name__=='__main__':
 out=root/'output'
 if out.exists():sys.exit('Move or rename output before running again.')
 out.mkdir()
 for folder in ['data','controlled','fields','panel','precision','sensitivity','stochastic','transfer','variable','wikimedia']:
  shutil.copytree(root/folder,out/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 shutil.copy2(root/'check_theory.py',out)
 for job in jobs:run(job,out)
 print('Results are in output/')
 import pandas as pd
 for ref in sorted((root/'results').glob('*.csv')):
  folder,table=ref.name.split('_',1)
  pd.testing.assert_frame_equal(pd.read_csv(ref),pd.read_csv(out/folder/table),rtol=1e-9,atol=1e-9)
  print('Verified',ref.name)
