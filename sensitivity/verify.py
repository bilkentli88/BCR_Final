import pandas as pd,numpy as np
d=pd.read_csv('wiki_results.csv')
z=d[d['mode']=='original'].merge(pd.read_csv('../wikimedia/grid.csv'),on=['sample','budget','policy'],suffixes=['','_old'],validate='1:1')
assert len(z)==474 and (z.k==z.k_old).all() and (z.successes==z.successes_old).all()
p=pd.read_csv('panel_results.csv')
assert len(p)==7290 and not p.duplicated(['year','rep','ratio','budget','policy']).any()
assert (p.k+p.repairs/p.ratio<=142*p.budget+1e-8).all()
g=p[p.ratio.between(2,3)&(p.policy=='mc')&p.changed_k]
assert len(g)==93 and (g.predicted>1e-8).all()
assert [(g.net>0).sum(),(g.net==0).sum(),(g.net<0).sum()]==[39,40,14]
a=pd.read_csv('intervals.csv')
c=a.interval
a['quota_fraction']=np.where(c//1000000==0,1,(c//1000000)/4)
a['batch_size']=np.maximum(1,(c%1000000)//1000)
a['request_interval']=c%1000
a.rename(columns={'interval':'code'}).to_csv('schedule_grid.csv',index=False)
for key,v in [('original',-.3286),('strict',-.3339),('equal',-.6389)]:
 assert abs(pd.read_csv(key+'_summary.csv').iloc[-1].mean_pp-v)<.0001
print('Verified')
