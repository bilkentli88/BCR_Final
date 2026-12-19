import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import time,sys,json,hashlib,platform
import numpy as np,pandas as pd,sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from scipy.special import expit
from threadpoolctl import threadpool_limits
def start(neural=False):
 out=Path('neural' if neural else 'cpu');out.mkdir(exist_ok=True)
 meta={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'panel':hashlib.sha256(Path('panel.csv').read_bytes()).hexdigest()}
 if neural:
  import torch,transformers
  from transformers import AutoTokenizer,AutoModel,AutoModelForSeq2SeqLM
  from huggingface_hub import model_info
  device='cuda' if torch.cuda.is_available() else 'cpu'
  meta.update(torch=torch.__version__,transformers=transformers.__version__,device=device)
  def load(name,cls):
   rev=model_info(name).sha; meta[name]=rev
   return AutoTokenizer.from_pretrained(name,revision=rev),cls.from_pretrained(name,revision=rev).to(device).eval()
  tok,enc=load('sentence-transformers/all-MiniLM-L6-v2',AutoModel)
  gen,reader=load('google/flan-t5-small',AutoModelForSeq2SeqLM)
  @torch.inference_mode()
  def embed(strings):
   vs=[]
   for i in range(0,len(strings),64):
    b=tok(strings[i:i+64],return_tensors='pt',padding=True,truncation=True).to(device)
    h=enc(**b).last_hidden_state
    v=(h*b.attention_mask[:,:,None]).sum(1)
    vs.append(torch.nn.functional.normalize(v).cpu().numpy())
   return np.vstack(vs)
  @torch.inference_mode()
  def answer(q,docs):
   prompts=['Answer with the number only. Context: '+d+' Question: '+a for a,d in zip(q,docs)]
   results=[]
   for i in range(0,len(q),32):
    b=gen(prompts[i:i+32],return_tensors='pt',padding=True,truncation=True).to(device)
    results.extend(gen.batch_decode(reader.generate(**b,max_new_tokens=20,do_sample=False,num_beams=1),skip_special_tokens=True))
   return results
 panel=pd.read_csv('panel.csv')
 names=sorted(panel.country.unique());N=len(names)
 assert N==142 and not panel.duplicated(['country','year']).any()
 years=[1987,1992,1997,2002,2007]
 titles=['population in persons','life expectancy in years','GDP per capita']
 queries=['What is the current population of {}?','How many people live in {}?','What is life expectancy at birth in {}?','How many years can a newborn expect to live in {}?','What is the GDP per capita of {}?','How much gross domestic product per person does {} have?']
 phrases=['population count','people living here','number of residents','inhabitants total','life expectancy','years of life at birth','newborn expected lifespan','average lifespan','GDP per capita','gross domestic product per person','GDP per resident','income per capita']
 q=[s.format(c) for c in names for s in queries]; gold=np.tile(np.repeat(range(3),2),N)
 entity=np.repeat(np.arange(N),6)
 router=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5))
 keys=router.fit_transform(names)
 route=(router.transform(q)@keys.T).toarray().argmax(1)
 if neural:qemb=embed(q)
 else:
  clf=make_pipeline(TfidfVectorizer(ngram_range=(1,2)),LogisticRegression(C=8))
  clf.fit(phrases,np.repeat(range(3),4))
  # Route intent to an indexed field, then extract the stored value.
  intent=clf.predict(q)
 def snapshot(year):
  d=panel[panel.year==year].set_index('country').loc[names]
  return np.array([[str(int(p)),format(l,'.2f'),format(g,'.2f')] for p,l,g in zip(d['pop'],d.lifeExp,d.gdpPercap)])
 versions={}; timings=[]; evidence=[]
 for year in [1982]+years:
  vals=snapshot(year)
  docs=np.array([[f'{c} ({year}) {t}: {v}.' for t,v in zip(titles,row)] for c,row in zip(names,vals)])
  def build(row):
   return embed(list(row)) if neural else dict(enumerate(row))
  if year==1987:
   build(docs[0])
   for i in range(30):
    a=time.perf_counter_ns(); ix=build(docs[i]);b=time.perf_counter_ns()
    if neural:(ix@qemb[i*6]).argmax()
    else:ix[int(intent[i*6])]
    timings.append([i,(b-a)/1e6,(time.perf_counter_ns()-a)/1e6])
  if neural:
   indices=embed(docs.ravel().tolist()).reshape(N,3,-1)
   hit=np.einsum('ijk,ik->ij',indices[route],qemb).argmax(1)
   ans=answer(q,docs[route,hit])
  else:
   indices=[build(row) for row in docs]
   hit=intent
   ans=[indices[c][j].split(': ')[-1][:-1] for c,j in zip(route,hit)]
  def number(s):
   try:return float(str(s).strip().replace(',','').rstrip('.'))
   except ValueError:return np.nan
  versions[year]=np.array(list(map(number,ans))),vals[entity,gold].astype(float),hit
  evidence.extend(zip([year]*len(q),q,entity,route,gold,hit,docs[route,hit],ans,vals[entity,gold]))
  print('Indexed',year,flush=True)
 pd.DataFrame(evidence,columns='year question entity routed field retrieved evidence prediction reference'.split()).to_csv(out/'answers.csv',index=False)
 pd.DataFrame(timings,columns=['country_index','build_ms','build_plus_lookup_ms']).to_csv(out/'timing.csv',index=False)
 (out/'environment.json').write_text(json.dumps(meta,indent=2))
 return evaluate(out,versions,entity,route,gold,panel,names,years)
def evaluate(out,versions,entity,route,gold,panel,names,years):
 N=len(names); primary=2.8175294672733813
 costs=[primary,1.,6.];bs=[.35,.6,.85]
 def workloads(yr):
  pop=np.log(panel[panel.year==yr-5].set_index('country').loc[names]['pop'].to_numpy())
  for rep in range(30):
   r=np.random.default_rng(yr*1000+rep)
   x=.6*(pop-pop.mean())/pop.std()+r.normal(size=N)
   shock=r.normal(0,.85)
   mask=r.random((N,6))<expit(x[:,None]+shock)
   yield yr,rep,x,r.permutation(np.flatnonzero(mask))
 dev=[e for year in years[:2] for e in workloads(year)]
 bins=np.linspace(-2,2,10)
 X=np.stack([np.digitize(e[2],bins) for e in dev])
 Y=np.stack([np.bincount(entity[e[3]],minlength=N) for e in dev])
 avg=np.array([Y[X==i].mean() for i in range(11)])
 def truth(yr):
  a,new,h=versions[yr];s,old,l=versions[yr-5]
  evidence=(entity==route)&(gold==h)
  return np.array([evidence&(a==new),a==new,evidence,(a==old)&(old!=new)]),np.array([np.zeros(len(a),bool),s==new,np.zeros(len(a),bool),(s==old)&(old!=new)])
 success=np.mean([truth(yr)[0][0].mean() for yr in years[:2]])
 assert success>0
 def batch(e):
  yr,rep,x,ids=e
  mu=avg[np.digitize(x,bins)]
  order=np.lexsort((-x,-mu))
  rank=np.argsort(order)[route[ids]]
  new,old=truth(yr)
  # Counterfactual current retrieval is identical for persistent and on-demand builds.
  return rank,new[:,ids],old[:,ids],mu[order],order
 def outcomes(batch,k,n):
  rank,new,old,_,_=batch
  maintained=rank[None,:]<k[:,None]
  repair=(~maintained)&(np.cumsum(~maintained,axis=1)<=n[:,None])
  return (np.where((maintained|repair)[:,None,:],new[None,:,:],old[None,:,:]).mean(2),repair.sum(1))
 def capacity(r,b):
  k=np.arange(int(N*b)+1)
  n=np.floor((N*b-k)*r+1e-10).astype(int)
  assert (k+n/r<=N*b+1e-8).all()
  return k,n
 def select(obj):
  # Lower k wins numerical ties.
  return np.argmax(obj>=obj.max()-1e-10)
 prior=[batch(e) for e in dev]
 locked={}
 for r in costs:
  for b in bs:
   k,n=capacity(r,b)
   score=np.mean([outcomes(e,k,n)[0][:,0] for e in prior],0)
   grid=np.unique(np.rint(k[-1]*np.linspace(0,1,21)).astype(int))
   locked[r,b]=(grid[select(score[grid])],select(score))
 rows=[];logs=[]
 for year in years[2:]:
  for e in workloads(year):
   yr,rep,x,ids=e
   data=batch(e);mu,order=data[3:]
   rng=np.random.default_rng(8880000+yr*100+rep)
   draw=rng.integers(len(dev),size=512)
   # Each scenario uses one complete development window's demand gradient.
   samples=Y[np.arange(len(dev))[:,None],np.argsort(-np.stack([v[2] for v in dev]),axis=1)][draw]
   scen=(samples+.01)*mu/(samples.mean(0)+.01)
   assert np.allclose(scen.mean(0),mu)
   left=mu[::-1].cumsum()[::-1]
   rem=scen[:,::-1].cumsum(1)[:,::-1]
   logs.extend(zip([yr]*len(ids),[rep]*len(ids),range(len(ids)),ids,data[0]))
   for r in costs:
    for b in bs:
     k,n=capacity(r,b)
     point=select(-success*np.maximum(left[k]-n,0))
     mc=select(-success*np.maximum(rem[:,k]-n,0).mean(0))
     f,replay=locked[r,b]
     score,used=outcomes(data,k,n)
     for policy,j in dict(point=point,mc=mc,fixed=f,replay=replay,maximum=k[-1],reactive=0,oracle=select(score[:,0])).items():
      rows.append([yr,rep,r,b,policy,j,n[j],used[j],len(ids),*score[j]])
 d=pd.DataFrame(rows,columns='year rep ratio budget policy k capacity repairs queries CGS accuracy recall stale'.split())
 d.to_csv(out/'episodes.csv',index=False)
 pd.DataFrame(logs,columns='year rep arrival question_index routed_rank'.split()).to_csv(out/'arrivals.csv',index=False)
 d.groupby(['ratio','budget','policy']).mean(numeric_only=True).to_csv(out/'cells.csv')
 table=[]
 for r in costs:
  w=d[d.ratio==r].pivot(index=['year','rep','budget'],columns='policy',values='CGS')
  for name in ['replay','point','fixed','maximum','reactive','oracle']:
   diff=(w.mc-w[name]).groupby(level=[0,1]).mean().values.reshape(3,30)*100
   rng=np.random.default_rng(145)
   boot=np.mean([rng.choice(v,(5000,30)).mean(1) for v in diff],0)
   table.append([r,name,diff.mean(),*np.percentile(boot,[2.5,97.5])])
 report=pd.DataFrame(table,columns='ratio mc_minus pp lo hi'.split())
 report.to_csv(out/'contrasts.csv',index=False)
 print(report.round(4).to_string(index=False))
if __name__=='__main__':
 with threadpool_limits(1):start('--neural' in sys.argv)
