import pandas as pd,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
t=pd.read_csv(root/'episodes.csv.gz')
methods=['original','fixed','calibrated','trees','lookup','replay','mc','nb','poisson','oracle']
assert t.seed.nunique()==3000 and t.groupby('seed').setting.nunique().eq(6).all()
for k in methods:
 assert (t[k+'_k']*t.M<=t.net+1e-7).all() and (t[k]<=t.oracle+1e-9).all()
 if k!='oracle':
  assert t[t.setting.isin(['joint','reversal'])].groupby('seed')[k+'_k'].nunique().max()==1
for row in pd.read_csv(root/'results.csv').itertuples():
 a,b=row.contrast.split('-');group=t[t.setting==row.setting]
 assert abs(100*(group[a]-group[b]).mean()-row.pp)<1e-9
rng=np.random.default_rng(631)
res=[]
for (setting,high),g in t[t.setting.isin(['cost','joint','reversal'])].groupby(['setting',t.r>4]):
 for target in ['replay','trees','calibrated']:
  y=100*(g.mc-g[target]).values
  boot=np.concatenate([rng.choice(y,(250,len(y))).mean(1) for _ in range(20)])
  res.append([setting,'high' if high else 'low',target,len(y),y.mean(),*np.percentile(boot,[2.5,97.5])])
r=pd.DataFrame(res,columns=['setting','ratio','mc_minus','episodes','pp','lo','hi'])
r.to_csv(root/'direction.csv',index=False)
print(r[r.mc_minus=='replay'].round(3))
