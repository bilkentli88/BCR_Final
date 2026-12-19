import sys,os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
out=Path(__file__).resolve().parent
data=out.parent/'data'/'controlled'
tr=pd.read_csv(data/'train.csv')
va=pd.read_csv(data/'validation.csv')
raw=pd.read_csv(data/'validation_scores.csv')
test=pd.read_csv(data/'test.csv')
pr=pd.read_csv(data/'outcomes.csv').sort_values('unit_id')
cfg=json.loads((data/'config.json').read_text())
regions=cfg['regimes']
budgets=list(cfg['budgets'])
B=np.array(list(cfg['budgets'].values()))-240
M,V=cfg['maintenance'],cfg['repair']
st=pr.stale_success.values[:60]; ve=pr.v2_success.values[:60]
assert (pr.kind.values[:60]=='changed').all() and pr.m2_end_to_end_success.values[:60].sum()==60
stable=pr.stale_success.values[60:].sum()
shares=[(0,0),(0,1),(.2,.8),(.5,.5),(.8,.2),(1,0)]
policies=list(raw.policy.unique()[:6])
def episode(s,i):
 r=np.random.default_rng(int(s))
 z=r.gamma(1.5,1,60);p=z/z.sum()
 h=r.multinomial(120,p);u=r.multinomial(40,p)
 w=z**[.6,1,1.5][i]*r.lognormal(0,[1,.7,.5][i],60)
 d=r.multinomial(60*(i+1),w/w.sum())
 return h,u,d
ss=StandardScaler()
def features(df,fit=False):
 return np.c_[(ss.fit_transform if fit else ss.transform)(df.iloc[:,2:7]),pd.get_dummies(df.regime).values*1.]
model=PoissonRegressor(alpha=.1).fit(features(tr,True),tr.future_count)
err=np.max(abs(model.predict(features(va))-va.predicted_future_count))
assert err<1e-9
for df in (tr,va):
 regenerated=np.vstack([np.column_stack(episode(s,regions.index(r))) for s,r in df[['episode_seed','regime']].drop_duplicates().values])
 assert np.array_equal(regenerated,df[['history_count','recent_count','future_count']].values)
def boot(x):
 # Rows in D1, D2, D3 order; resample episodes within regimes, keeping budgets paired
 y=x.reshape(3,-1,3).mean(2)
 rng=np.random.default_rng(88137)
 means=np.mean([v[rng.integers(len(v),size=(10000,len(v)))].mean(1) for v in y],axis=0)
 return [x.mean(),*np.percentile(means,[2.5,97.5])]
test=test.set_index(['regime','episode_seed','budget']).reindex(pd.MultiIndex.from_tuples([(r,s,b) for i,r in enumerate(regions) for s in range(610000+i*10000,610100+i*10000) for b in budgets],names=['regime','episode_seed','budget'])).reset_index()
assert len(test)==900 and test.notna().all().all()
arch=100*(test.adaptive_CGS-test.fixed_CGS)
assert abs(arch.mean()-8.091203703703703)<1e-10
print('Forecast error and paired interval',err,boot(arch.values))
def evaluate(base,N,ties='stable'):
 result=[]
 for i,r in enumerate(regions):
  for s in range(base+10000*i,base+10000*i+N):
   h,u,d=episode(s,i)
   f=np.column_stack([h,u,h/120,u/40,np.full(60,((h/120)**2).sum())])
   X=np.c_[(f-ss.mean_)/ss.scale_,np.tile(np.eye(3)[i],(60,1))]
   p=model.predict(X)
   ix=np.argsort(-p,kind=ties)
   def score(ids,n):
    # Uniform random permutation: each unmaintained query gets verification with equal probability.
    v=d.copy(); v[ids]=0
    prob=min(1,n/max(1,v.sum()))
    return (stable*(9-3*i)+d.sum()-v.sum()+prob*(v@ve)+(1-prob)*(v@st))/240
   for name,b in zip(budgets,B):
    ks=np.arange(int(b//M)+1);ns=((b-M*ks)//V).astype(int)
    dm=np.r_[0,np.cumsum(p[ix])][ks];du=p.sum()-dm
    obj=dm+ve.mean()*np.minimum(ns,du)+st.mean()*np.maximum(du-ns,0);k=int(np.argmax(obj>=obj.max()-1e-10))
    row=dict(regime=r,seed=s,budget=name,k=k,adaptive=score(ix[:k],ns[k]),
       adaptive_cost=240+k*M+min(ns[k],d.sum()-d[ix[:k]].sum())*V)
    for j,(sm,sv) in enumerate(shares):
     m=int(sm*b//M);n=int(sv*b//V)
     ids=np.linspace(0,59,m).round().astype(int)
     row['original'+str(j)]=score(ids,n)
     row['residual'+str(j)]=score(ids,ns[m])
     row['rank'+str(j)]=score(ix[:m],ns[m])
    for m in ks:row['fixed'+str(m)]=score(ix[:m],ns[m])
    result.append(row)
 return pd.DataFrame(result)
def analyze(ties,base,N,label):
 val=evaluate(510000,80,ties)
 pred=evaluate(base,N,ties)
 check=raw[raw.policy=='poisson_horizon_controller']
 if label=='original':assert np.array_equal(check.planned_m2.values,val.k.values)
 if base==610000:
  print(ties,'adaptive realized costs matching validation, test',np.isclose(check.realized_cost,val.adaptive_cost).sum(),np.isclose(test.adaptive_cost,pred.adaptive_cost).sum())
 parts=[]
 for i,r in enumerate(regions):
  for j,b in enumerate(budgets):
   def cell(df):return df[(df.regime==r)&(df.budget==b)]
   ref=cell(test)
   old=ref.fixed_policy.unique().item()
   v=cell(val);p=cell(pred)
   def best(prefix):return v.filter(regex='^'+prefix+'[0-9]+$').mean().idxmax()
   grid=best('rank');full=best('fixed')
   suffix=str(policies.index(old))
   w=p[['regime','seed','budget','k','adaptive']].copy()
   w['locked_policy']=old;w['grid_k']=int(shares[int(grid[4:])][0]*B[j]//M);w['fixed_k']=int(full[5:])
   for col,key in [('even','original'+suffix),('even_residual','residual'+suffix),('rank_locked','rank'+suffix),('rank_grid',grid),('rank_fixed',full)]:w[col]=p[key]
   if base==610000:
    w['measured_fixed']=ref.fixed_CGS.values;w['measured_adaptive']=ref.adaptive_CGS.values
   parts.append(w)
 t=pd.concat(parts).sort_index()
 contrasts=[('combined','adaptive','even'),('residual','even_residual','even'),('ranking','rank_locked','even_residual'),('grid_reselection','rank_grid','rank_locked'),('grid_expansion','rank_fixed','rank_grid'),('volume_vs_grid','adaptive','rank_grid'),('volume_vs_all_k','adaptive','rank_fixed')]
 report=[]
 for key,x,y in contrasts:
  diff=100*(t[x]-t[y]);t[key+'_pp']=diff
  report.append([key,*boot(diff.values)])
 summary=pd.DataFrame(report,columns=['contrast','mean_pp','lo95','hi95'])
 print(label,summary.round(4).to_string(index=False))
 summary.to_csv(out/(label+'_summary.csv'),index=False)
 t.to_csv(out/(label+'_episodes.csv'),index=False)
 t.groupby(['regime','budget'],sort=False).mean(numeric_only=True).drop(columns='seed').to_csv(out/(label+'_cells.csv'))
analyze('stable',610000,100,'original')
st=np.zeros_like(st)
analyze('stable',610000,100,'strict')
ve=np.ones_like(ve)
analyze('stable',610000,100,'equal')
