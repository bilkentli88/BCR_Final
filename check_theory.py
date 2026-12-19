"""Finite-support regression checks. Run with python check_theory.py and numpy."""
import itertools as it
import numpy as np
rng=np.random.default_rng(145)
bits=np.array(list(it.product(range(2),repeat=5)))
sizes=bits.sum(1)
for trial in range(2000):
 if trial%2==0:
  # Independent Bernoulli demands, ordered by probability
  prob=np.sort(rng.uniform(size=5))[::-1]
  demand=bits
  w=np.prod(np.where(bits,prob,1-prob),axis=1)
 else:
  w=rng.dirichlet(np.ones(10))
  demand=rng.integers(0,9,(10,5))
  demand=demand[:,np.argsort(-(w@demand))]
 pm,pv,ps=sorted(rng.random(3),reverse=True)
 B=rng.integers(5,30);M=rng.integers(1,6);V=rng.integers(1,6)
 n=np.maximum(0,(B-M*sizes)//V)
 U=demand@(1-bits).T
 mu=w@U
 true=w@(pm*(demand.sum(1)[:,None]-U)+pv*np.minimum(U,n)+ps*np.maximum(U-n,0))
 point=pm*(w@demand.sum(1)-mu)+pv*np.minimum(mu,n)+ps*np.maximum(mu-n,0)
 gap=np.minimum(mu,n)-w@np.minimum(U,n)
 assert np.allclose(point-true,(pv-ps)*gap)
 assert gap.min()>-1e-10
 prefix=[]
 for k in range(min(5,B//M)+1):
  j=32-2**(5-k)
  assert point[j]>=point[sizes==k].max()-1e-10
  if trial%2==0:assert true[j]>=true[sizes==k].max()-1e-10
  prefix.append(j)
 d=prefix[point[prefix].argmax()];s=prefix[true[prefix].argmax()]
 assert -1e-10<=true[s]-true[d]<=(pv-ps)*gap[d]+1e-10
 assert np.allclose(true[prefix]-true[d],(pv-ps)*(gap[d]-gap[prefix])-(point[d]-point[prefix]))
print('PASS: 1000 independent Bernoulli and 1000 general finite-support cases')
