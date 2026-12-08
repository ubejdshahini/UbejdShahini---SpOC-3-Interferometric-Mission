import sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import official_dro_40 as esa
rng=np.random.default_rng(20261122)
udp=esa.udp
stm=np.asarray(udp.stms)
N=200000
start=time.perf_counter()
# Vectorized STM propagation for all candidates (batch,candidate,state) -> (time,candidate,xyz)
# Seed mix: near-neutral velocities and broad in-bound states.
x=rng.uniform(-1,1,(N,6)); x[:,3:]=rng.uniform(-10,10,(N,3))
near=rng.random(N)<.45
x[near,3:]=rng.normal(0,0.12,(near.sum(),3))
pos=np.einsum('tij,nj->tni',stm[:,:,:3,:] if False else stm[:,:3,:],x)[:,:,:3] # (3,N,3)
adj=pos.copy(); adj[1:]/=udp.inflation_factor
inside=np.all((adj>-1)&(adj<1),axis=2).all(axis=0)
pool=x[inside]
print('POOL',len(pool),'generated',N,'seconds',time.perf_counter()-start)
# Construct exact discrete grid sites. Objective component count via pairwise projected lag set.
def sites(v):
 q=np.einsum('tij,nj->tni',stm[:,:3,:],v)
 q[1:]/=udp.inflation_factor
 return (q*udp.grid_size/2+udp.grid_size//2).astype(int)
def score(sel):
 s=sites(sel)
 per=[]
 for t in range(3):
  plane=[]
  for a,b in ((0,1),(0,2),(1,2)):
   pts=np.unique(s[t][:, [a,b]],axis=0)
   d=pts[:,None,:]-pts[None,:,:]
   plane.append(len(np.unique(d.reshape(-1,2),axis=0))/(2*udp.grid_size-1)**2)
  per.append(sum(plane))
 return -min(per),per
pool=pool[:min(12000,len(pool))]
sel=np.load(Path(__file__).parent/'dro40_candidate.npy').reshape(6,40).T
best=sel.copy(); bestv=score(best)[0]
print('START',bestv,score(best)[1],flush=True)
# Simulated annealing with randomized one-satellite replacements. Checkpoints are measured
# from optimizer start; hard stop at 540 seconds (under the requested 10-minute cap).
t0=time.perf_counter(); last=0; temp=0.004; it=0
while time.perf_counter()-t0 < 540:
 cand=pool[int(rng.integers(len(pool)))]; slot=int(rng.integers(40))
 trial=sel.copy(); trial[slot]=cand
 v=score(trial)[0]; cur=score(sel)[0]
 if v<cur or rng.random()<np.exp(min(0,(cur-v)/temp)):
  sel=trial
 if v<bestv:
  best=trial.copy(); bestv=v
 it+=1
 elapsed=time.perf_counter()-t0
 if elapsed>=300 and last<300:
  vv=best.T.reshape(-1); print('MIN5',bestv,score(best)[1],'iterations',it,flush=True)
  np.save(Path(__file__).parent/'dro40_candidate.npy',vv); last=300
 if it%500==0: temp=max(0.0002,temp*0.96)
print('MIN9',bestv,score(best)[1],'iterations',it,flush=True)
vec=best.T.reshape(-1)
official=float(udp.fitness(vec)[0])
print('OFFICIAL',official,'times',score(best)[1],flush=True)
np.save(Path(__file__).parent/'dro40_candidate.npy',vec)
