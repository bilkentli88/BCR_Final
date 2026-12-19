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
def generate(seed,i):
 r=np.random.default_rng(seed)
 x=int(r.integers(2)); noise=r.random(); shock=r.random()
 latent=r.gamma(1.5,1,60); q=latent/latent.sum()
 h=r.multinomial(120,q);u=r.multinomial(40,q)
 w=latent**[.6,1,1.5][i]*r.lognormal(0,[1,.7,.5][i],60)
 f=np.column_stack([h,u,h/120,u/40,np.full(60,((h/120)**2).sum())])
 p=model.predict(np.c_[(f-ss.mean_)/ss.scale_,np.tile(np.eye(3)[i],(60,1))])
 idx=np.argsort(-p,kind='stable')
 signs=[0,2*x-1,2*(x^(noise>=.75))-1,2*(x^(noise>=.5))-1,1-2*x,2*max(x,int(shock<.25))-1]
 # Common random numbers across conditions
 draws=r.choice(60,60*(i+1)+50,p=w/w.sum())
 demand=np.array([np.bincount(draws[:60*(i+1)+50*a],minlength=60) for a in signs])
 return x,p[idx],demand[:,idx],st[idx],ve[idx]
def prefix(v):
 return np.pad(v.cumsum(-1),[(0,0)]*(v.ndim-1)+[(1,0)])
def plan(p,n):
 m=prefix(p)[...,:len(n)]; left=p.sum(-1,keepdims=True)-m
 return (m+ve.mean()*np.minimum(n,left)+st.mean()*np.maximum(0,left-n)).argmax(-1)
from scipy.special import pdtr,betainc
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
def residual(p):
 return p.sum(-1,keepdims=True)-prefix(p)[...,:51]
def fit_uncertainty(i,x,cal,d):
 mu=residual(cal); actual=residual(d)
 for e in range(6):
  for bit in [0,1]:
   a=mu[x==bit,e]; y=actual[x==bit,e]
   alpha=np.maximum(0,(((y-a)**2-a).sum(0))/(a*a).sum(0))
   rng=np.random.default_rng(57200+100*i+10*(1 if e>=4 else e)+bit)
   ratios=(y/a)[rng.integers(len(a),size=512)]
   avg=ratios.mean(0)
   ratios=np.divide(ratios,avg,out=np.ones_like(ratios),where=avg>0)
   assert np.allclose(ratios.mean(0),1)
   models[i,e,bit]=alpha,ratios
def stochastic(i,x,cal,n):
 mu=residual(cal)[...,:len(n)]
 nb=np.zeros_like(mu); mc=np.zeros_like(mu)
 for e in range(6):
  for bit in [0,1]:
   alpha,ratios=models[i,e,bit]
   a=mu[x==bit,e]
   nb[x==bit,e]=capped(a,n,alpha[:len(n)])
   # Average piecewise-linear coverage using sorted scenario multipliers.
   for k,cap in enumerate(n):
    v=np.sort(ratios[:,k]); b=a[:,k]
    h=np.searchsorted(v,cap/b)
    mc[x==bit,e,k]=(np.r_[0,v.cumsum()][h]*b+(len(v)-h)*cap)/len(v)
 caps=dict(poisson=capped(mu,n),nb=nb,mc=mc)
 def best(y):
  return (-(1-st.mean())*mu+(ve.mean()-st.mean())*y).argmax(-1)
 assert np.all(mc<=np.minimum(mu,n)+1e-7)
 assert np.array_equal(best(np.minimum(mu,n)),plan(cal,n))
 return {key:best(y) for key,y in caps.items()},caps,mu
models={}

rows=[]
for stage,num in [(21,500),(22,500),(23,1000)]:
 if stage==21: scales={}
 if stage==22: lookup={}; pooled={}
 for i in range(3):
  seeds=(33 if stage==23 else stage)*100000+i*10000+np.arange(num)
  x,p,d,s,v=map(np.array,zip(*(generate(seed,i) for seed in seeds)))
  if stage!=23:d[:,4:]=d[:,1:2]
  totals=d.sum(-1)
  if stage==21:
   scales[i]=np.stack([totals[x==a].mean(0) for a in (0,1)])
   fit_uncertainty(i,x,p[:,None,:]/p.sum(1)[:,None,None]*scales[i][x,:,None],d)
   continue
  cal=p[:,None,:]/p.sum(1)[:,None,None]*scales[i][x,:,None]
  for j,b in enumerate(B):
   k=np.arange(int(b//M)+1); n=((b-M*k)//V).astype(int)
   assert (k*M+n*V<=b+1e-8).all()
   m=prefix(d)[:,:,:len(k)]; left=totals[:,:,None]-m
   def remaining(flags):
    mass=prefix(d*flags[:,None,:])
    return mass[:,:,-1:]-mass[:,:,:len(k)]
   prob=np.minimum(1,n/np.maximum(left,1))
   scores=(m+prob*remaining(v)+(1-prob)*remaining(s)+(240-totals[:,:,None])*stable/20)/240
   assert scores.min()>=0 and scores.max()<=1
   if stage==22:
    lookup[i,j]=[scores.mean(0).argmax(1),np.stack([scores[x==a].mean(0).argmax(1) for a in (0,1)])]
    pooled[j]=pooled.get(j,0)+scores.mean(0)
    continue
   fixed,bins=lookup[i,j]
   choices=dict(fixed=fixed[None,:],signal=bins[x],pooled=pooled[j].argmax(1)[None,:],
                original=plan(p,n)[:,None],calibrated=plan(cal,n),oracle=scores.argmax(2))
   data=dict(seed=seeds[:,None],regime=regions[i],budget=budgets[j],condition=np.array(['E'+str(z) for z in range(1,7)])[None,:],signal_high=x[:,None],changed=totals,forecast=scales[i][x])
   extra,caps,mu=stochastic(i,x,cal,n)
   choices.update(extra)
   def at(y):return np.take_along_axis(y,choices['calibrated'][:,:,None],axis=2)[:,:,0]
   truth=at(np.minimum(left,n))
   data['det_bias']=at(np.minimum(mu,n))-truth
   data['det_abs']=abs(data['det_bias'])
   for key in extra:
    data[key+'_switch']=extra[key]!=choices['calibrated']
    data[key+'_bias']=at(caps[key])-truth
    data[key+'_abs']=abs(data[key+'_bias'])
   for key,idx in choices.items():
    data[key+'_k']=idx
    data[key]=np.take_along_axis(scores,idx[:,:,None],axis=2)
   rows.append(pd.DataFrame({key:np.broadcast_to(np.asarray(val).reshape(np.shape(val)[:2]),totals.shape).ravel() for key,val in data.items()}))
t=pd.concat(rows,ignore_index=True)
assert len(t)==54000 and not t.duplicated(['seed','condition','budget']).any()
assert all((t.oracle>=t[c]).all() for c in choices)
t.to_csv(out/'episodes.csv.gz',index=False)
t.groupby(['condition','regime','budget']).mean(numeric_only=True).to_csv(out/'cells.csv')
res=[]
for name,g in t.groupby('condition'):
 y=g.groupby('seed').mean(numeric_only=True)
 rng=np.random.default_rng(379)
 pairs=[(a,b) for a in ('mc','nb','poisson','calibrated') for b in ('calibrated','signal','fixed','original','pooled','oracle') if a!=b]
 diff=np.stack([100*(y[a]-y[b]) for a,b in pairs],1)
 boot=sum(rng.multinomial(1000,np.full(1000,.001),5000)@part for part in np.split(diff,3))/3000
 for idx,(a,b) in enumerate(pairs):
  res.append([name,a+'-'+b,diff[:,idx].mean(),*np.percentile(boot[:,idx],[2.5,97.5])])
report=pd.DataFrame(res,columns=['condition','contrast','pp','lower','upper'])
report.to_csv(out/'results.csv',index=False)
t.groupby('condition').mean(numeric_only=True).to_csv(out/'means.csv')
print(report[report.contrast.isin(['mc-calibrated','mc-signal','nb-calibrated','poisson-calibrated'])].round(4).to_string(index=False))
