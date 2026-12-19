import pandas as pd,numpy as np
a=pd.read_csv('../panel/neural/answers.csv',dtype={'prediction':str});a=a[a.year>=1997].copy()
p=pd.read_csv('../panel/panel.csv').set_index(['year','country'])
names=sorted(p.index.get_level_values(1).unique())
def record(row):
 country=names[row.entity];x=p.loc[row.year,country]
 label=['population in persons','life expectancy in years','GDP per capita'][row.field]
 v=[str(int(x['pop'])),format(x.lifeExp,'.2f'),format(x.gdpPercap,'.2f')][row.field]
 return f'{country} ({row.year}) {label}: {v}.'
a['source_match']=a.apply(record,axis=1)==a.evidence
a['numeric']=pd.to_numeric(a.prediction.str.strip().str.replace(',','',regex=False).str.rstrip('.'),errors='coerce')
a['correct']=a.numeric==a.reference
a['literal']=pd.to_numeric(a.prediction.str.strip(),errors='coerce')==a.reference
assert a.source_match.all() and a.correct.sum()==2475
print(a[['source_match','correct','literal']].sum())
a[~a.correct].to_csv('numeric_errors.csv',index=False)
w=pd.read_csv('../wikimedia/queries.csv')
w=w[(w['sample']=='later')&(w.budget==.88)].copy()
w['gain']=w.point-w['max']
c=w.groupby('qid').gain.agg(['sum','size'])
G=len(c);D=w.gain.mean()
se=np.sqrt(G/(G-1)*((c['sum']-D*c['size'])**2).sum())/len(w)
print('n, clusters, discordant requests, discordant entities, nonzero clusters, SE pp, approx MDE pp',len(w),G,(w.gain!=0).sum(),w[w.gain!=0].qid.nunique(),(c['sum']!=0).sum(),100*se,280*se)
c.to_csv('clusters.csv')
d=pd.read_csv('../sensitivity/panel_results.csv');d=d[d.ratio.between(2,3)].copy()
d['success']=(d.requests*d.CGS).round()
u=d.pivot(index=['year','rep','budget'],columns='policy',values='success')
n=d[d.policy=='mc'].set_index(['year','rep','budget']).requests.sort_index()
assert n.index.equals(u.index)
i=np.random.default_rng(145).integers(30,size=(3,5000,30))+30*np.arange(3)[:,None,None]
i=i.transpose(1,0,2).reshape(5000,90)
den=n.to_numpy().reshape(-1,3).sum(1)
rows=[]
for col in ['point','replay','periodic','lazy']:
 num=(u.mc-u[col]).to_numpy().reshape(-1,3).sum(1)
 boot=100*num[i].sum(1)/den[i].sum(1)
 rows.append([col,den.sum(),num.sum(),100*num.sum()/den.sum(),*np.percentile(boot,[2.5,97.5])])
t=pd.DataFrame(rows,columns='policy total gain pp low high'.split());print(t);t.to_csv('weighted.csv',index=False)
