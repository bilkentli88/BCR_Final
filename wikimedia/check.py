# Post-hoc support diagnostic; clipping preserves the original ordering of tied scores.
from pathlib import Path
import os,sys
out=Path('bounded');out.mkdir(exist_ok=True)
code=Path('run.py').read_text().replace('mc,replay=prep(m)','m=m.clip(1,10); mc,replay=prep(m)').replace('if not early or pct in budgets:', 'if False:').replace('if not early and pct==88:', 'if False:')
os.chdir(out)
exec(code)
os.chdir('..')
orig=pd.read_csv('grid.csv')
assert (orig[orig.policy=='point'].successes.values==orig[orig.policy=='mc'].successes.values).all()
assert (orig[orig.policy=='point'].successes.values==orig[orig.policy=='poisson'].successes.values).all()
for tag in ['heldout','later']:
 df=csv(tag)
 x=df.predicted_future_query_demand
 print(tag,(x>10).sum(),(x-x.clip(1,10)).sum())
 for key in ['point','mc']:
  actual=orig[(orig['sample']==tag)&(orig.policy==key)]
  new=R[(R['sample']==tag)&(R.policy==key)]
  print(key,(actual.k!=new.k).sum(),(actual.successes!=new.successes).sum())
