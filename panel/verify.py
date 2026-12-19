import numpy as np,pandas as pd,sys
from pathlib import Path
root=Path(sys.argv[1])
d=pd.read_csv(root/'episodes.csv')
a=pd.read_csv(root/'answers.csv')
assert len(a)==5112 and len(d)==5670 and not d.duplicated(['year','rep','ratio','budget','policy']).any()
assert (d.k+d.repairs/d.ratio<=142*d.budget+1e-8).all()
assert (d.CGS<=d.accuracy+1e-8).all() and (d.CGS<=d.recall+1e-8).all()
arr=pd.read_csv(root/'arrivals.csv')
for (year,rep),g in arr.groupby(['year','rep']):
 ids=g.question_index.values
 ans=a[a.year==year].iloc[ids]
 ok=((ans.entity==ans.routed)&(ans.field==ans.retrieved)&(pd.to_numeric(ans.prediction.astype(str).str.strip().str.replace(',','',regex=False).str.rstrip('.'),errors='coerce')==ans.reference)).to_numpy()
 for row in d[(d.year==year)&(d.rep==rep)].itertuples():
  live=g.routed_rank.values<row.k
  live[np.flatnonzero(~live)[:row.capacity]]=True
  assert abs(row.CGS-(live&ok).mean())<1e-9
for row in pd.read_csv(root/'contrasts.csv').itertuples():
 scores=d[d.ratio==row.ratio].groupby('policy').CGS.mean()
 assert abs((scores.mc-scores[row.mc_minus])*100-row.pp)<1e-9
print('Verified 5,670 scores, budget feasibility and 18 paired point estimates.')
