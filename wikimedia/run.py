import os,sys,hashlib,json
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from pathlib import Path

import numpy as np,pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import GroupKFold,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.special import pdtr,betainc
data=Path(__file__).resolve().parents[1]/'data'/'wikimedia'
def csv(name):return pd.read_csv(data/(name+'.csv'))
ratio=2.8175294672733813
dev=pd.concat([csv('train'),csv('validation')])
u,w,t=dev[['pre90_views','pre30_views','pre7_views']].to_numpy().T
X=np.c_[np.log1p(u),np.log1p(w),np.log1p(t),w/np.maximum(u,1),t/np.maximum(w,1)]
y=dev.future_query_multiplicity.to_numpy()
p=cross_val_predict(make_pipeline(StandardScaler(),PoissonRegressor(alpha=.1,max_iter=1000)),X,y,groups=dev.qid,cv=GroupKFold(5))
alpha=max(0,(((y-p)**2-p).sum()/(p*p).sum()))
print('NB2 dispersion',alpha)
def suffix(x):return x[...,::-1].cumsum(-1)[...,::-1]
def prep(m):
 rng=np.random.default_rng(571+len(m))
 neighbors=np.argsort(abs(m[:,None]-p),axis=1,kind='stable')[:,:15]
 draws=y[neighbors[np.arange(len(m)),rng.integers(15,size=(8192,len(m)))]]
 mc=suffix(draws*(m/draws.mean(0)))
 assert np.allclose(mc.mean(0),suffix(m))
 I=rng.integers(len(p),size=draws.shape)
 replay=suffix(y[np.take_along_axis(I,np.argsort(-p[I],axis=1,kind='stable'),1)])
 return mc,replay
def capped(mu,n,alpha=None):
 # E[U 1(U<n)] + n Pr(U>=n); size-biased count minus 1 has shifted shape.
 bound=np.maximum(n,1)
 if alpha is None:
  cdf=pdtr(bound-1,mu)
  prev=pdtr(np.maximum(bound-2,0),mu)
 else:
  r=1/np.maximum(alpha,1e-7)
  p=r/(r+mu)
  cdf=betainc(r,bound,p)
  prev=betainc(r+1,np.maximum(bound-1,1),p)
 y=mu*np.where(bound>1,prev,0)+bound*(1-cdf)
 if alpha is not None:y=np.where(alpha<1e-7,capped(mu,n),y)
 y=np.where(n==0,0,y)
 assert np.all(y>=-1e-6) and np.all(y<=np.minimum(n,mu)+1e-6)
 return y
allrows=[]; contrasts=[]; diagnostics=[]; traces=[]
for tag in ['heldout','later']:
 early=tag=='heldout'
 if early:
  df=csv(tag).sort_values(['predicted_future_query_demand','event_id'],ascending=[False,True])
  budgets=[35,60,85];ref=csv('heldout_scores')
 else:
  df=csv(tag).sort_values(['predicted_demand_rank','event_id'])
  budgets=[60,88];ref=csv('predicted_grid')
 m=df.predicted_future_query_demand.to_numpy();d=df.future_query_multiplicity.to_numpy(int)
 N=len(d);assert (N,d.sum())==((58,287) if early else (109,376))
 mc,replay=prep(m)
 diagnostics.append([tag,N,df.qid.nunique(),d.sum(),m.sum(),(m-d).mean(),abs(m-d).mean(),np.sqrt(((m-d)**2).mean()),pd.Series(m).corr(pd.Series(d),method='spearman'),m.min(),m.max()])
 q=csv(tag+'_arrivals')
 index=df.set_index('event_id')
 q['qid']=q.event_id.map(index.qid)
 q['rank']=q.event_id.map(dict(zip(df.event_id,range(N))))
 assert np.array_equal(np.bincount(q['rank'],minlength=N),d)
 if early:
  q['M']=True;q['V']=q.repair.astype(bool);q['S']=q.stale.astype(bool)
 else:
  for name,field in [('maintenance','M'),('repair','V')]:
   q[field]=q.event_id.map(csv(name).set_index('event_id').success)
  q['S']=False
 ids=np.unique(q.qid,return_inverse=True)[1]
 weights=np.random.default_rng(517).multinomial(ids.max()+1,np.ones(ids.max()+1)/(ids.max()+1),5000)
 def payoff(left,n):return -59/60*left+(.95-1/60)*np.minimum(left,n)
 for pct in range(20,99):
  budget=N*pct/100; k=np.arange(int(budget)+1);n=np.floor((budget-k)*ratio+1e-12).astype(int)
  mu=suffix(m)[k];disp=alpha*suffix(m*m)[k]/mu**2
  caps={'point':np.minimum(mu,n),'poisson':capped(mu,n),'nb':capped(mu,n,disp),'mc':np.minimum(mc[:,:len(k)],n).mean(0)}
  choice={key:np.argmax(-59/60*mu+(.95-1/60)*v) for key,v in caps.items()}
  choice['replay']=payoff(replay[:,:len(k)],n).mean(0).argmax()
  choice['max']=k[-1]
  for f in [0,25,50,75]:choice['f'+str(f)]=int(np.floor(budget*f/100+1e-12))
  choice['demand_oracle']=payoff(suffix(d)[k],n).argmax()
  def score(j):
   maintained=q['rank'].values<j
   repair=(~maintained)&(np.cumsum(~maintained)<=n[j])
   return np.where(maintained,q.M,np.where(repair,q.V,q.S)).astype(int)
  values=np.array([score(j) for j in k])
  choice['outcome_oracle']=values.sum(1).argmax()
  if not early or pct in budgets:
   rr=ref.loc[np.isclose(ref.budget_fraction,pct/100)].iloc[0]
   assert choice['point']==rr.adaptive_k,(pct,choice['point'],rr.adaptive_k)
   if early:
    for f,key in zip([0,.25,.5,.75,1],['f0','f25','f50','f75','max']):
     assert np.isclose(values[choice[key]].mean(),rr[f'fixed_{f:.2f}_CGS'])
  for key,j in choice.items():
   allrows.append([tag,pct/100,pct in budgets,key,j,n[j],min(n[j],suffix(d)[j]),values[j].sum(),len(q),values[j].mean()])
  if pct not in budgets:continue
  pairs=q[['event_id','qid','query_index']].copy()
  pairs['sample']=tag;pairs['budget']=pct/100
  for key,j in choice.items():pairs[key]=values[j]
  traces.append(pairs)
  if not early and pct==88:
   orig=csv('paired')
   for col,other in [('event_id','event_id'),('query_index','query_index'),('point','adaptive_success'),('max','fixed1_success')]:
    assert np.array_equal(pairs[col],orig[other])
  for key in ['point','poisson','nb','mc','replay']:
   for refkey in ['point','max','replay']:
    if key==refkey:continue
    diff=(pairs[key]-pairs[refkey]).values
    boot=100*(weights@np.bincount(ids,weights=diff))/(weights@np.bincount(ids))
    contrasts.append([tag,pct/100,key,refkey,sum(diff>0),sum(diff<0),100*diff.mean(),*np.percentile(boot,[2.5,97.5])])
pd.concat(traces).to_csv('queries.csv',index=False)
pd.DataFrame(diagnostics,columns='sample events entities queries predicted bias MAE RMSE rho minimum maximum'.split()).to_csv('forecast.csv',index=False)
pd.DataFrame(contrasts,columns='sample budget policy comparator wins losses delta_pp lo hi'.split()).to_csv('contrasts.csv',index=False)
R=pd.DataFrame(allrows,columns='sample budget focal policy k capacity used successes queries CGS'.split())
R.to_csv('grid.csv',index=False)
F=R[R.focal & R.policy.isin(['max','replay','point','mc','poisson','nb','outcome_oracle'])]
F.to_csv('focal.csv',index=False)
print(F.pivot(index=['sample','budget'],columns='policy',values=['k','successes']).to_string())
