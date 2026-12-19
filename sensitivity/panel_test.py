import numpy as np,pandas as pd
from scipy.special import expit
P=pd.read_csv('../panel/panel.csv')
A=pd.read_csv('../panel/neural/answers.csv',dtype={'prediction':str})
N=142
valid={}
for y,g in A.groupby('year'):
 assert np.array_equal(g.entity,np.repeat(np.arange(N),6)) and (g.entity==g.routed).all()
 pred=pd.to_numeric(g.prediction.str.strip().str.replace(',','',regex=False).str.rstrip('.'),errors='coerce')
 valid[y]=((g.field==g.retrieved)&(pred==g.reference)).values
def batch(y,i):
 p=np.log(P[P.year==y-5].sort_values('country')['pop'].values)
 rng=np.random.default_rng(1000*y+i)
 x=.6*(p-p.mean())/p.std()+rng.normal(size=N)
 shock=rng.normal(0,.85)
 ids=rng.permutation(np.flatnonzero(rng.random((N,6))<expit(x[:,None]+shock)))
 return x,ids
dev=[batch(y,i) for y in (1987,1992) for i in range(30)]
bins=np.linspace(-2,2,10)
X=np.stack([x for x,_ in dev])
Y=np.stack([np.bincount(ids//6,minlength=N) for x,ids in dev])
avg=np.array([Y[np.digitize(X,bins)==i].mean() for i in range(11)])
prof=np.take_along_axis(Y,np.argsort(-X,axis=1),1)
def prep(y,i):
 x,ids=batch(y,i)
 mu=avg[np.digitize(x,bins)]
 order=np.lexsort((-x,-mu))
 return np.argsort(order)[ids//6],valid[y][ids],mu[order],ids
def online(rank,B,r,L):
 state=set();rep=0;acts=[]
 frac,L=divmod(L,1000000);limit=int(int(B)*(frac or 4)/4)
 size,L=divmod(L,1000);size=max(1,size)
 for i,j in enumerate(rank):
  if L and i%L==0:
   count=min(size,limit-len(state),int(B-rep/r-len(state)+1e-10))
   state.update(range(len(state),len(state)+count))
  if L==0 and j not in state and len(state)+1+rep/r<=B+1e-10:state.add(j)
  if j in state:acts.append(2)
  elif len(state)+(rep+1)/r<=B+1e-10:rep+=1;acts.append(1)
  else:acts.append(0)
 assert len(state)+rep/r<=B+1e-9
 return np.array(acts),len(state)
def actions(rank,j,n):
 u=rank>=j
 return np.where(u,np.cumsum(u)<=n,2)
def pick(a):return np.argmax(a>=a.max()-1e-10)
base=pd.read_csv('../panel/neural/episodes.csv')
arr=pd.read_csv('../panel/neural/arrivals.csv').groupby(['year','rep'])
rows=[];tune=[]
for r in base.ratio.unique():
 for b in [.35,.6,.85]:
  B=N*b;k=np.arange(int(B)+1);n=np.floor((B-k)*r+1e-10).astype(int)
  grid=[1,2,4,8,16,32,64,128]
  grid+=[1000*m+l for m in (4,16,32,64) for l in (8,32,128)]
  grid+=[1000000*f+1000*m+l for f in (1,2,3,4) for m in (16,64,128) for l in (8,32,128)]
  train=[prep(y,i) for y in [1987,1992] for i in range(30)]
  def score(L):return np.mean([np.mean(ok&(online(rank,B,r,L)[0]>0)) for rank,ok,_,_ in train])
  scores=[score(L) for L in grid];L=grid[pick(np.array(scores))];single=grid[pick(np.array(scores[:8]))]
  tune.extend((r,b,l,v,l==L) for l,v in zip(grid,scores))
  for (y,i),g in base[(base.ratio==r)&(base.budget==b)].groupby(['year','rep']):
   rank,ok,mu,ids=prep(y,i)
   trace=arr.get_group((y,i))
   assert np.array_equal(trace.routed_rank,rank) and np.array_equal(trace.question_index,ids)
   samples=prof[np.random.default_rng(8880000+y*100+i).integers(60,size=512)]
   scen=(samples+.01)*mu/(samples.mean(0)+.01)
   F=-np.maximum(mu[::-1].cumsum()[::-1][k]-n,0)
   J=-np.maximum(scen[:,::-1].cumsum(1)[:,::-1][:,k]-n,0).mean(0)
   d,s=pick(F),pick(J)
   ref=g.set_index('policy')
   assert d==ref.k.point and s==ref.k.mc
   greedy=next((j for j in k[:-1] if F[j+1]<=F[j]+1e-10),k[-1])
   act0=actions(rank,d,n[d])
   for policy,j in dict(point=d,mc=s,replay=int(ref.k.replay),reactive=0,maximum=k[-1],greedy=greedy,lazy=-1,single=-1,periodic=-1).items():
    if j<0:act,j=online(rank,B,r,L if policy=='periodic' else single if policy=='single' else 0)
    else:act=actions(rank,j,n[j])
    m=(act>0)&ok;v=(act0>0)&ok
    assert j+(act==1).sum()/r<=B+1e-9
    if policy in ref.index: assert abs(m.mean()-ref.CGS[policy])<1e-10
    rows.append([y,i,r,b,policy,j,len(ids),sum(act==1),sum(act==0),m.mean(),np.sum(act!=act0),np.sum(m!=v),int(m.sum())-int(v.sum()),J[s]-J[d],s!=d])
D=pd.DataFrame(rows,columns='year rep ratio budget policy k requests repairs overflow CGS action_changes answer_changes net predicted changed_k'.split())
D.to_csv('panel_results.csv',index=False)
pd.DataFrame(tune,columns='ratio budget interval dev_CGS selected'.split()).to_csv('intervals.csv',index=False)
out=[]
for r,g in D.groupby('ratio'):
 w=g.pivot(index=['year','rep','budget'],columns='policy',values='CGS')
 rng=np.random.default_rng(145)
 idx=(rng.integers(30,size=(3,5000,30)).transpose(1,0,2)+np.arange(3)[None,:,None]*30).reshape(5000,90)
 for col in w:
  delta=100*(w.mc-w[col]).groupby(level=[0,1]).mean().values
  lo,hi=np.percentile(delta[idx].mean(1),[2.5,97.5])
  out.append([r,col,100*w[col].mean(),delta.mean(),lo,hi])
T=pd.DataFrame(out,columns='ratio policy CGS_pct MC_minus_policy_pp low high'.split())
T.to_csv('paired.csv',index=False)
print(T.round(4).to_string(index=False))
for (r,b),g in D[D.policy=='mc'].groupby(['ratio','budget']):
 h=g[g.changed_k]
 print(r,b,len(h),(h.predicted>1e-8).sum(),(h.answer_changes>0).sum(),(h.net>0).sum(),(h.net==0).sum(),(h.net<0).sum(),h.predicted.mean(),h.net.mean())
