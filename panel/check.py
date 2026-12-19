from pathlib import Path
import tempfile,contextlib,io
import pandas as pd,numpy as np
import evaluate
panel=pd.read_csv('panel.csv');names=sorted(panel.country.unique())
tables=[];results=[];bybudget=[]
for arm in ['cpu','neural']:
 a=pd.read_csv(Path(arm+'/answers.csv'),dtype={'prediction':str})
 assert len(a)==5112
 versions={}
 for yr,g in a.groupby('year'):
  gold=g.field.values;ent=g.entity.values;route=g.routed.values
  assert np.array_equal(ent,np.repeat(np.arange(142),6)) and np.array_equal(gold,np.tile([0,0,1,1,2,2],142))
  assert np.array_equal(route,ent)
  vals=np.array([[str(int(p)),format(l,'.2f'),format(v,'.2f')] for p,l,v in panel[panel.year==yr].set_index('country').loc[names,['pop','lifeExp','gdpPercap']].values])
  assert np.array_equal(vals[ent,gold].astype(float),g.reference)
  num=pd.to_numeric(g.prediction.str.strip().str.replace(',','',regex=False).str.rstrip('.'),errors='coerce').to_numpy()
  versions[yr]=num,g.reference.values,g.retrieved.values
  if yr>=1997:
   for j in range(3):tables.append([arm,yr,j,sum(gold==j),sum((gold==j)&(gold==g.retrieved)),sum((gold==j)&(num==g.reference))])
 with tempfile.TemporaryDirectory() as temp:
  with contextlib.redirect_stdout(io.StringIO()):evaluate.evaluate(Path(temp),versions,ent,route,gold,panel,names,[1987,1992,1997,2002,2007])
  for file in ['episodes','cells','arrivals','contrasts']:
   df=pd.read_csv(Path(arm+'/'+file+'.csv'))
   pd.testing.assert_frame_equal(df,pd.read_csv(Path(temp)/(file+'.csv')),atol=1e-10,rtol=1e-10)
   if file=='episodes':d=df
  print(arm,'verified')
 t=d[d.ratio.between(2,3)]
 results.append(t.groupby('policy')[['CGS','accuracy','recall','stale']].mean().assign(arm=arm))
 bybudget.append(t.groupby(['budget','policy']).CGS.mean().unstack().assign(arm=arm))
pd.DataFrame(tables,columns=['arm','year','field','rows','right_evidence','exact']).to_csv('reader.csv',index=False)
pd.concat(results).to_csv('levels.csv')
pd.concat(bybudget).to_csv('budgets.csv')
