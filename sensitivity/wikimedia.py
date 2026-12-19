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
 for pct in range(20,99):
  B=N*pct/100;k=np.arange(int(B)+1);n=np.floor((B-k)*ratio+1e-12).astype(int)
  for name,ps,pv in [('original',1/60,.95),('strict',0,.95),('equal',0,1)]:
   def val(left):return -(1-ps)*left+(pv-ps)*np.minimum(left,n)
   def pick(v):return np.argmax(v>=v.max()-1e-10)
   F=val(suffix(m)[k]);J=val(mc[:,:len(k)]).mean(0)
   state=set();repair=0;lazy=[]
   for j in q['rank']:
    if j not in state and len(state)+1+repair/ratio<=B+1e-9:state.add(j)
    if j in state:lazy.append(2)
    elif len(state)+(repair+1)/ratio<=B+1e-9:repair+=1;lazy.append(1)
    else:lazy.append(0)
   assert len(state)+repair/ratio<=B+1e-9
   for policy,j in dict(point=pick(F),mc=pick(J),replay=pick(val(replay[:,:len(k)]).mean(0)),lazy=-1,reactive=0).items():
    if j==-1:acts=np.array(lazy);j=len(state)
    else:
     u=q['rank'].values>=j
     acts=np.where(u,np.cumsum(u)<=n[j],2)
    score=np.where(acts==2,q.M,np.where(acts==1,q.M if name=='equal' else q.V,q.S if name=='original' else False))
    allrows.append([tag,pct/100,pct in budgets,name,policy,j,len(q),score.sum(),sum(acts==0)])
t=pd.DataFrame(allrows,columns='sample budget focal mode policy k queries successes overflow'.split())
t.to_csv('wiki_results.csv',index=False)
g=t[t.focal].pivot(index=['sample','budget','mode'],columns='policy',values='successes')
print(g)
for name,v in t.groupby('mode'):
 for col in ['k','successes']:
  a=v.pivot(index=['sample','budget'],columns='policy',values=col)
  print(name,col,(a.mc!=a.point).sum())
