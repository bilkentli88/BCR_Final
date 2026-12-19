import pandas as pd, json,sys,unicodedata,hashlib
from pathlib import Path
def read(name):return pd.read_csv(Path('../data/wikimedia')/(name+'.csv'),keep_default_na=False).set_index('event_id',verify_integrity=True)
d=read('later').sort_values('predicted_demand_rank')
m=read('maintenance').loc[d.index]
v=read('repair').loc[d.index]
assert len(d)==109 and d.predicted_demand_rank.is_unique
def norm(x):return ' '.join(unicodedata.normalize('NFC',x).split())
def uid(x):return json.loads(x)[1] if x else ''
rows=[]
for pos,(k,r) in enumerate(d.iterrows(),1):
 u=m.loc[k];w=v.loc[k];j=json.loads(u.raw_output)
 assert r.qid==u.qid==w.qid and r.pid==u.pid==w.pid and k==f'{r.qid}__{r.pid}__{r.event_revid}'
 assert r.stable_90d and r.complete_revision_coverage and r.event_revision_seen and r.parse_ok and not r.target_state_changed_within_90d
 op='add' if not r.old_value else 'delete' if not r.new_value else 'update'
 assert op==u.expected_operation and r.current_answer_tr==u.gold_value==w.gold
 sub=norm(j['entity'])==norm(r.trwiki_title);rel=norm(j['relation'])==norm(r.property_name)
 val=norm(j['value'])==norm(r.current_answer_tr);act=j['operation']==op
 pred=norm(w.raw_output.removeprefix('ANSWER:'))==norm(r.current_answer_tr)
 rows.append([k,pos,r.qid,r.pid,r.trwiki_title,r.property_name,r.question_tr,r.current_answer_tr,u.raw_output,w.raw_output,sub,rel,val,act,sub and rel and val and act,pred,u.success,w.success,uid(r.new_value)==r.qid,uid(r.old_value)==r.qid,j['entity']==r.property_name])
a=pd.DataFrame(rows,columns='event_id position qid pid title property question reference maintenance_raw repair_raw subject relation value operation all_fields answer original_M original_V self_after self_before property_as_entity'.split()).set_index('event_id')
print(a.iloc[:,9:].sum());print(a.groupby('pid').self_after.sum().loc[lambda t:t>0])
print(a[~a.answer][['title','position','repair_raw']])
a.to_csv('records.csv',encoding='utf-8-sig')
q=pd.read_csv('../data/wikimedia/paired.csv').join(a.drop(columns='qid'),on='event_id',validate='m:1')
assert len(q)==376
for i in ['self_after','self_before','all_fields']:
 print(q.groupby(i).agg({'qid':'size','adaptive_success':'sum','fixed1_success':'sum','difference':'sum'}))
print(q[q.original_V==False].groupby('title').agg({'qid':'size','adaptive_success':'sum','fixed1_success':'sum'}))
assert (a.original_M==(a.value&a.operation)).all() and (a.original_V==a.answer).all()
assert (q.loc[~q.original_V,'position']<=92).all()
a.loc[(~a.subject & ~a.property_as_entity)|~a.answer].to_csv('exceptions.csv',encoding='utf-8-sig')
