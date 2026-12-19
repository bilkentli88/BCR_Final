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
 return p.sum(-1,keepdims=True)-prefix(p)[...,:61]
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
def prefix(v):
 return np.pad(v.cumsum(-1),[(0,0)]*(v.ndim-1)+[(1,0)])
def generate(seed,i):
 r=np.random.default_rng(seed)
 latent=r.gamma(1.5,1,60); q=latent/latent.sum()
 h=r.multinomial(120,q);u=r.multinomial(40,q)
 w=latent**[.6,1,1.5][i]*r.lognormal(0,[1,.7,.5][i],60)
 f=np.column_stack([h,u,h/120,u/40,np.full(60,((h/120)**2).sum())])
 return f,w/w.sum(),r.random(7),r.random(240),r.choice(60,240,p=w/w.sum())
def outcomes(d,idx):
 left=residual(d)
 def rest(flag):return residual(d*flag[idx])
 return left,rest(ve),rest(st)
def score(y,n):
 left,v,s=y
 p=np.minimum(1,n/np.maximum(1,left))
 total=left[...,:1]
 return (total-left+p*v+(1-p)*s+(240-total)*stable/20)/240
def chosen(y,k):return y[np.arange(len(y)),k]
def fit(dist,y,i):
 m=dist[:,:60];a=y[:,:60]
 alpha=np.maximum(0,(((a-m)**2-a).sum(0))/(m*m).sum(0))
 ratio=(a/m)[np.random.default_rng(515+i).integers(len(a),size=512)]
 ratio=ratio/ratio.mean(0)
 assert np.allclose(ratio.mean(0),1)
 return alpha,np.sort(ratio.T,axis=1)
def coverage(mu,n,alpha,ratio):
 a=mu[:,:60];b=n[:,:60]
 mc=np.zeros_like(mu)
 for k,v in enumerate(ratio):
  h=np.searchsorted(v,b[:,k]/a[:,k])
  mc[:,k]=(np.r_[0,v.cumsum()][h]*a[:,k]+(len(v)-h)*b[:,k])/len(v)
 assert (mc<=np.minimum(mu,n)+1e-7).all()
 return dict(mc=mc,nb=np.pad(capped(a,b,alpha),((0,0),(0,1))),poisson=np.pad(capped(a,b),((0,0),(0,1))))
rows=[]
for i in range(3):
 for dev in [True,False]:
  seeds=(4100000 if dev else 4200000)+10000*i+np.arange(2000 if dev else 1000)
  f,_,a,noise,draws=map(np.array,zip(*(generate(seed,i) for seed in seeds)))
  X=np.c_[(f.reshape(-1,5)-ss.mean_)/ss.scale_,np.tile(np.eye(3)[i],(len(seeds)*60,1))]
  pred=model.predict(X).reshape(-1,60)
  idx=np.argsort(-pred,kind='stable',axis=1)
  rawp=np.take_along_axis(pred,idx,axis=1)
  shares=rawp/rawp.sum(1,keepdims=True)
  for name in (['development'] if dev else ['inside','budget','cost','demand','joint','reversal']):
   joint=name in ('joint','reversal')
   ux,ub,ur,um,sx,sb,sr=a.T
   x=np.where(sx<.5,0,.85)+.15*ux if joint or name=='demand' else .2+.6*ux
   b=np.where(sb<.5,.15+.15*ub,.85+.13*ub) if joint or name=='budget' else .35+.45*ub
   r=np.where(sr<.5,1+.75*ur,4.5+2.5*ur) if joint or name=='cost' else 2+2*ur
   cm=M*(.8+.4*um);cv=cm/r; net=b*(240+60*cm)-240
   grid=np.arange(61); valid=grid*cm[:,None]<=net[:,None]
   km=valid.sum(1)-1
   n=np.maximum(0,np.floor((net[:,None]-cm[:,None]*grid)/cv[:,None]))
   fractions=np.rint(km[:,None]*np.linspace(0,1,21)).astype(int)
   total=(noise<(.1+.8*(1-x if name=='reversal' else x))[:,None]).sum(1)
   d=np.take_along_axis(np.array([np.bincount(t[:l],minlength=60) for t,l in zip(draws,total)]),idx,axis=1)
   y=outcomes(d,idx)
   if dev:reg=LinearRegression().fit(x[:,None],total)
   forecast=reg.predict(x[:,None]).clip(1,239)
   mu=residual(shares*forecast[:,None]);mu[:,-1]=0
   features=np.c_[x,b,r,cm,net/cm,forecast,shares]
   bins=np.ravel_multi_index(tuple(np.clip(((v-lo)*cnt/width).astype(int),0,cnt-1) for v,lo,width,cnt in [(x,.2,.6,4),(b,.35,.45,3),(r,2,2,3)]),(4,3,3))
   if dev:
    targets=np.take_along_axis(score(y,n),fractions,axis=1)
    fixed=targets.mean(0).argmax()
    lookup=np.array([targets[bins==l].mean(0).argmax() if (bins==l).any() else fixed for l in range(36)])
    tree=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=8,random_state=490+i).fit(features,targets)
    alpha,ratio=fit(mu,y[0],i)
    trainx,trainy=x,y
    continue
   def best(z):return np.where(valid,z,-np.inf).argmax(1)
   def plan(rem,cov):return best(-(1-st.mean())*rem+(ve.mean()-st.mean())*cov)
   base=residual(rawp)
   choices=dict(original=plan(base,np.minimum(base,n)),calibrated=plan(mu,np.minimum(mu,n)),
     fixed=fractions[:,fixed],lookup=chosen(fractions,lookup[bins]),trees=chosen(fractions,tree.predict(features).argmax(1)))
   for key,cov in coverage(mu,n,alpha,ratio).items():choices[key]=plan(mu,cov)
   near=np.argpartition(abs(x[:,None]-trainx),99,axis=1)[:,:100]
   replay=np.vstack([score(tuple(z[ix] for z in trainy),caps).mean(0) for ix,caps in zip(near,n)])
   choices['replay']=best(replay)
   scores=score(y,n)
   choices['oracle']=best(scores)
   data=dict(setting=name,seed=seeds,regime=regions[i],x=x,b=b,r=r,M=cm,V=cv,net=net,changed=total,forecast=forecast)
   for key,k in choices.items():
    assert (k*cm+chosen(n,k)*cv<=net+1e-7).all()
    data[key+'_k']=k;data[key]=chosen(scores,k)
    data[key+'_switch']=k!=choices['calibrated']
   rows.append(pd.DataFrame(data))
t=pd.concat(rows,ignore_index=True)
assert t.seed.nunique()==3000 and len(t)==18000
t.to_csv(out/'episodes.csv.gz',index=False)
t.groupby('setting').mean(numeric_only=True).to_csv(out/'means.csv')
t.groupby(['setting','regime']).mean(numeric_only=True).to_csv(out/'cells.csv')
z=t[t.setting.isin(['cost','joint','reversal'])]
z.groupby(['setting',np.where(z.r<2,'low','high')]).mean(numeric_only=True).to_csv(out/'ratio.csv')
pairs=[(a,b) for a in ['mc','poisson','nb','calibrated'] for b in choices if b!=a]
rng=np.random.default_rng(373)
weights=[rng.multinomial(1000,np.full(1000,.001),5000).astype(float) for _ in range(3)]
res=[]
for name,g in t.groupby('setting'):
 diff=np.stack([100*(g[a]-g[b]) for a,b in pairs],1)
 boot=sum(w@part for w,part in zip(weights,np.split(diff,3)))/3000
 for j,(a,b) in enumerate(pairs):res.append([name,a+'-'+b,diff[:,j].mean(),*np.percentile(boot[:,j],[2.5,97.5])])
summary=pd.DataFrame(res,columns=['setting','contrast','pp','lo','hi'])
summary.to_csv(out/'results.csv',index=False)
print(summary[summary.contrast.isin(['mc-trees','mc-replay','mc-calibrated'])].round(3).to_string(index=False))
