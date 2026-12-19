import numpy as np,pandas as pd,scipy,sklearn
from scipy.special import pdtr,betainc
from scipy.stats import poisson,nbinom
from pathlib import Path
import ast
root=Path(__file__).resolve().parent
node=next(n for n in ast.parse((root/'run.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='capped')
exec(ast.unparse(node))
for m in [0.1,1,4,23,50,170]:
 for n in [0,1,5,25,120,152]:
  for a in [None,0.01,0.2,1.]:
   dist=poisson(m) if a is None else nbinom(1/a,1/(1+a*m))
   assert abs(capped(m,n,a)-dist.sf(np.arange(n)).sum())<1e-8
t=pd.read_csv(root/'episodes.csv.gz')
assert t.seed.nunique()==3000 and t.groupby('seed').size().eq(18).all()
for r in pd.read_csv(root/'results.csv').itertuples():
 a,b=r.contrast.split('-')
 g=t[t.condition==r.condition]
 assert abs(100*(g[a]-g[b]).mean()-r.pp)<1e-9
for key in ['mc','poisson','nb','calibrated','original','fixed','signal']:
 assert t[t.condition.isin(['E2','E5','E6'])].groupby(['seed','budget'])[key+'_k'].nunique().eq(1).all()
print('PASS: 144 capped demand checks, 138 contrasts, paired design and identical decisions across E2/E5/E6.')
print(np.__version__,pd.__version__,scipy.__version__,sklearn.__version__)
