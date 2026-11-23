import os,sys,time,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import official_dro_40 as esa
u=esa.udp; ST=np.asarray(u.stms); G=u.grid_size; DEN=(2*G-1)**2
OUT=Path(__file__).parent

def to_sites(x):
 p=np.einsum('tij,nj->tni',ST[:,:3,:],x.astype(float))
 p[1:]/=u.inflation_factor
 inside=np.all((p>-1)&(p<1),axis=2)
 ij=(p*G/2+G//2).astype(np.int16)
 return ij,inside

class Incremental:
 def __init__(self,x):
  self.x=x.astype(float).copy(); self.s,self.ok=to_sites(self.x)
  self.occ=[[{} for _ in range(3)] for _ in range(3)]
  self.lag=[[np.zeros((2*G-1,2*G-1),np.int16) for _ in range(3)] for _ in range(3)]
  self.nz=np.zeros((3,3),np.int32)
  for i in range(len(x)): self._sat(i,1)
 def _corr(self,t,pl,pt,delta):
  a,b=pl; x,y=map(int,pt); d=self.lag[t][(0 if (a,b)==(0,1) else 1 if (a,b)==(0,2) else 2)]
  keys=self.occ[t][(0 if (a,b)==(0,1) else 1 if (a,b)==(0,2) else 2)]
  # Each unique projected site contributes its self-pair and both directed pairs with every other site.
  old=d[20,20]; d[20,20]+=delta
  if old==0 and d[20,20]>0:self.nz[t, (0 if (a,b)==(0,1) else 1 if (a,b)==(0,2) else 2)]+=1
  if old>0 and d[20,20]==0:self.nz[t, (0 if (a,b)==(0,1) else 1 if (a,b)==(0,2) else 2)]-=1
  pi=(x,y)
  for qx,qy in keys:
   dx,dy=qx-x,qy-y
   for u1,v1 in ((dx,dy),(-dx,-dy)):
    old=d[u1+20,v1+20]; d[u1+20,v1+20]+=delta
    piidx=0 if (a,b)==(0,1) else 1 if (a,b)==(0,2) else 2
    if old==0 and d[u1+20,v1+20]>0:self.nz[t,piidx]+=1
    if old>0 and d[u1+20,v1+20]==0:self.nz[t,piidx]-=1
 def _site(self,t,pl,pt,delta):
  pi=0 if pl==(0,1) else 1 if pl==(0,2) else 2
  key=tuple(map(int,pt)); dct=self.occ[t][pi]
  if delta>0:
   if dct.get(key,0)==0:self._corr(t,pl,key,1)
   dct[key]=dct.get(key,0)+1
  else:
   c=dct[key]
   if c==1:
    del dct[key]; self._corr(t,pl,key,-1)
   else:dct[key]=c-1
 def _sat(self,i,delta):
  for t in range(3):
   if not self.ok[t,i]:continue
   for pi,pl in enumerate(((0,1),(0,2),(1,2))): self._site(t,pl,self.s[t,i,list(pl)],delta)
 def move(self,i,xnew):
  self._sat(i,-1); self.x[i]=xnew; sn,on=to_sites(xnew[None,:]); self.s[:,i]=sn[:,0]; self.ok[:,i]=on[:,0]; self._sat(i,1)
 def score(self):
  per=self.nz.sum(axis=1)/DEN
  return -float(per.min()),per

def official_score(x):return float(u.fitness(x.T.reshape(-1))[0])

def run_worker(seed,mode):
 rng=np.random.default_rng(20261123+seed)
 if mode=='3of3': pool=np.load(OUT/'dro40_pool_3of3.npy',mmap_mode='r')
 elif mode=='2of3': pool=np.load(OUT/'dro40_pool_2of3.npy',mmap_mode='r')
 else:
  p1=np.load(OUT/'dro40_pool_3of3.npy',mmap_mode='r'); p2=np.load(OUT/'dro40_pool_2of3.npy',mmap_mode='r')
  pd=np.load(OUT/'dro40_pool_cell_pairs.npy',mmap_mode='r')
  # Equal representation of source classes; sample indices at draw time below.
  pool=(p1,p2,pd)
 x=np.load(OUT/'dro40_candidate.npy').reshape(6,40).T.astype(float)
 state=Incremental(x); best=state.x.copy(); bestv=state.score()[0]
 print('START',seed,mode,'pool',sum(len(q) for q in pool) if isinstance(pool,tuple) else len(pool),'score',bestv,flush=True)
 t0=time.perf_counter(); it=0; temp=0.006
 while time.perf_counter()-t0<600:
  if isinstance(pool,tuple):
   which=int(rng.integers(3)); arr=pool[which]
   cand=arr[int(rng.integers(len(arr)))].astype(float)
  else:cand=pool[int(rng.integers(len(pool)))].astype(float)
  slot=int(rng.integers(40)); old=state.x[slot].copy(); oldv=state.score()[0]
  state.move(slot,cand); newv=state.score()[0]
  accept=newv<=oldv or rng.random()<np.exp(max(-80,(oldv-newv)/temp))
  if accept:
   if newv<bestv-1e-12:
    best=state.x.copy(); bestv=newv
    vec=best.T.reshape(-1); official=float(u.fitness(vec)[0])
    if abs(official-bestv)>1e-10: raise RuntimeError(('incremental mismatch',official,bestv))
    name=f'dro40_seed{seed}_step{it}_score{bestv:.9f}.npy'
    np.save(OUT/name,vec)
    print('BEST',seed,it,round(time.perf_counter()-t0,2),bestv,state.score()[1],name,flush=True)
  else:state.move(slot,old)
  it+=1
  if it%10000==0:temp=max(0.0004,temp*0.98)
  if it%100000==0:print('CHECKPOINT',seed,it,round(time.perf_counter()-t0,1),bestv,flush=True)
 print('DONE',seed,mode,it,round(time.perf_counter()-t0,2),bestv,state.score()[1],flush=True)

if __name__=='__main__':
 if len(sys.argv)>1:
  seed=int(sys.argv[1]); mode=sys.argv[2]; run_worker(seed,mode)
 else:
  x=np.load(OUT/'dro40_candidate.npy').reshape(6,40).T
  state=Incremental(x); print('CHECK',state.score(),official_score(x),flush=True)
  rng=np.random.default_rng(123); p=np.load(OUT/'dro40_pool_3of3.npy',mmap_mode='r')
  for i in range(100):
   slot=int(rng.integers(40)); old=x[slot].copy(); new=p[int(rng.integers(len(p)))].astype(float)
   before=state.score()[0]; state.move(slot,new); after=state.score()[0]
   assert abs(after-official_score(state.x))<1e-10,(i,after,official_score(state.x))
   state.move(slot,old); assert abs(state.score()[0]-before)<1e-10
  print('INCREMENTAL_OK 100 reversible swaps')
