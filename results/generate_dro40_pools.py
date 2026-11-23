import sys,time,numpy as np
from pathlib import Path
from numpy.linalg import inv,det
sys.path.insert(0,str(Path(__file__).parent))
import official_dro_40 as esa
u=esa.udp; st=np.asarray(u.stms); g=u.grid_size; rng=np.random.default_rng(20261123)
out=Path(__file__).parent

def pool_stats(kind,total,batch=500000):
 three=[]; two=[]; done=0; t0=time.perf_counter()
 while done<total:
  n=min(batch,total-done)
  x=rng.uniform(-1,1,(n,6))
  if kind=='neutral': x[:,3:]=rng.normal(0,0.12,(n,3))
  else: x[:,3:]=rng.uniform(-10,10,(n,3))
  p=np.einsum('tij,nj->tni',st[:,:3,:],x)
  p[1:]/=u.inflation_factor
  ok=np.all((p>-1)&(p<1),axis=2)
  c3=np.all(ok,axis=0); c2=np.sum(ok,axis=0)>=2
  if c3.any(): three.append(x[c3].astype(np.float32))
  if c2.any(): two.append(x[c2].astype(np.float32))
  done+=n
  if done%5000000==0: print(kind,done,'3=',sum(map(len,three)),'2of3=',sum(map(len,two)),flush=True)
 three=np.concatenate(three) if three else np.empty((0,6),np.float32)
 two=np.concatenate(two) if two else np.empty((0,6),np.float32)
 print('RESULT',kind,total,len(three),len(two),'rate3',len(three)/total,'rate2',len(two)/total,'sec',time.perf_counter()-t0,flush=True)
 return three,two
# Generate 50 million total per sampling distribution, split into 25M neutral + 25M wide.
neutral3,neutral2=pool_stats('neutral',25_000_000)
wide3,wide2=pool_stats('wide',25_000_000)
p3=np.concatenate([neutral3,wide3]); p2=np.concatenate([neutral2,wide2])
np.save(out/'dro40_pool_3of3.npy',p3); np.save(out/'dro40_pool_2of3.npy',p2)
print('COMBINED',len(p3),len(p2),flush=True)
# map initial velocity to t1 position at fixed t0 position
A=st[1,:3,3:6]; print('VELOCITY_MAP_DET',np.linalg.det(A),'COND',np.linalg.cond(A),flush=True)
# Generate 250k t0/t1 grid-cell center pairs; solve velocity exactly; retain bounds and t2 in-grid.
B=st[1,:3,:3]; states=[]; n=250_000
r0idx=rng.integers(0,g,(n,3)); r1idx=rng.integers(0,g,(n,3))
r0=(r0idx-(g//2)+0.5)*(2/g); r1=(r1idx-(g//2)+0.5)*(2/g)
v=np.linalg.solve(A,(r1-rng if False else r1).T) if False else np.linalg.solve(A,(r1-(B@r0.T).T).T).T
x=np.column_stack([r0,v]); inb=np.all((v>=-10)&(v<=10),axis=1)
p=np.einsum('tij,nj->tni',st[:,:3,:],x); p[1:]/=u.inflation_factor
ok=np.all((p>-1)&(p<1),axis=2); keep=inb & ok[2]
vec=x[keep].astype(np.float32); print('CELL_PAIR',n,'velocity_bounds',int(inb.sum()),'t2_in_grid',len(vec),'rate_t2_afterbounds',len(vec)/max(1,inb.sum()),flush=True)
if len(vec): np.save(out/'dro40_pool_cell_pairs.npy',vec)

