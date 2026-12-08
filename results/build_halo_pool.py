import sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
import official_halo_40 as h
import search_dro40_numba as s
O=Path(__file__).parent;u=h.udp;ST=np.asarray(u.stms,dtype=np.float64);G=u.grid_size;K=2*G-1;rng=np.random.default_rng(20261124)
near=np.load(O/'halo_pool_near_neutral_5m.npy').astype(np.float32)
wide0=np.load(O/'halo_pool_wide_5m.npy').astype(np.float32);wide1=np.load(O/'halo_pool_wide_50m.npy').astype(np.float32)
wide=np.unique(np.concatenate([wide0,wide1]),axis=0);train=np.unique(np.concatenate([near,wide]),axis=0)
print('TRAIN_POOL_COUNTS','near',len(near),'wide',len(wide),'unique_train',len(train),flush=True)
sc=np.array([1,1,1,10,10,10],float);z=train.astype(np.float64)/sc;mean=z.mean(0);cov=np.cov(z,rowvar=False);val,vec=np.linalg.eigh(cov);order=np.argsort(val)[::-1];val=val[order];vec=vec[:,order];proj=(z-mean)@vec;lo=proj.min(0);hi=proj.max(0)
print('PCA_EIGENVALUES',val.tolist(),'PC_RANGE',list(zip(lo.tolist(),hi.tolist())),flush=True)
draws=20_000_000;bs=250_000;done=accepted=0;blocks=[];start=time.perf_counter()
while done<draws:
 n=min(bs,draws-done);co=rng.uniform(lo,hi,(n,6));x=((mean+co@vec.T)*sc).astype(np.float32)
 ok=np.all((x[:,:3]>=-1)&(x[:,:3]<=1),axis=1)&np.all((x[:,3:]>=-10)&(x[:,3:]<=10),axis=1)
 for t,m in enumerate(ST):
  if not ok.any():break
  p=(m@(x.astype(np.float64)*u.scaling_factor).T).T[:,:3]/u.scaling_factor
  if t:p/=u.inflation_factor
  ok &= np.all((p>-1)&(p<1),axis=1)
 nacc=int(ok.sum());accepted+=nacc
 if nacc:blocks.append(x[ok])
 done+=n
 if done%2_500_000==0:print('FITTED_PROGRESS',done,accepted,accepted/done,'sec',round(time.perf_counter()-start,1),flush=True)
fitted=np.concatenate(blocks) if blocks else np.empty((0,6),np.float32);np.save(O/'halo_pool_fitted_20m.npy',fitted)
print('FITTED_RESULT',draws,len(fitted),len(fitted)/draws,'seconds',round(time.perf_counter()-start,2),flush=True)

def sites_for(x):
 n=len(x);out=np.full((n,3,3),-1,np.int16)
 scaled=x.astype(np.float64)*u.scaling_factor
 for t,m in enumerate(ST):
  p=(m@scaled.T).T[:,:3]/u.scaling_factor
  if t:p/=u.inflation_factor
  good=np.all((p>-1)&(p<1),axis=1);q=((p*G/2)+G//2).astype(np.int16)
  out[good,t,0]=q[good,0]*G+q[good,1];out[good,t,1]=q[good,0]*G+q[good,2];out[good,t,2]=q[good,1]*G+q[good,2]
 return out
def diversity(name,pool):
 seen=np.zeros((3,3,G*G),bool);start=time.perf_counter()
 for a in range(0,len(pool),200000):
  q=sites_for(pool[a:a+200000])
  for t in range(3):
   for pl in range(3):
    v=q[:,t,pl];v=v[v>=0];seen[t,pl,np.unique(v)]=True
 counts=seen.sum(axis=2).tolist();print('DIVERSITY',name,'n',len(pool),'epoch_plane_counts',counts,'seconds',round(time.perf_counter()-start,2),flush=True)
 return counts

def greedy(name,pool,shortlist=20000):
 if len(pool)>shortlist:idx=rng.choice(len(pool),shortlist,replace=False)
 else:idx=np.arange(len(pool))
 cand=pool[idx];site=sites_for(cand);valid=np.all(site>=0,axis=(1,2));cand=cand[valid];site=site[valid]
 _,first=np.unique(site,axis=0,return_index=True);cand=cand[first];site=site[first];used=np.zeros(len(cand),bool)
 occ,act,ac,lag,nz=s.counts_make();chosen=[];start=time.perf_counter()
 for j in range(40):
  cid,_=s._greedy_round(site,used,occ,act,ac,lag,nz)
  if cid<0:raise RuntimeError('greedy pool exhausted '+name)
  chosen.append(cid)
 score,epochs=s._score(lag,nz);vec0=cand[np.asarray(chosen)].astype(np.float64).T.reshape(-1);official=float(u.fitness(vec0)[0]);assert official==-score
 np.save(O/f'halo_greedy_{name}.npy',vec0)
 print('GREEDY',name,'pool',len(pool),'unique_shortlist',len(cand),'score',official,'epochs',epochs.tolist(),'seconds',round(time.perf_counter()-start,2),flush=True)

for nm,pool in [('near_neutral',near),('wide',wide),('fitted',fitted)]:
 diversity(nm,pool);greedy(nm,pool)

# Exact official match on 200 random sets from the newly generated fitted pool.
if len(fitted)<40:raise RuntimeError('fitted pool has fewer than 40 candidates')
idsrng=np.random.default_rng(20261125);matches=0
for k in range(200):
 ids=idsrng.choice(len(fitted),40,replace=False);x=fitted[ids].astype(np.float64).T.reshape(-1);site=sites_for(fitted[ids]);occ,act,ac,lag,nz=s.counts_make()
 for q in site:s._apply(q,1,occ,act,ac,lag,nz)
 inc=-float(s._score(lag,nz)[0]);official=float(u.fitness(x)[0])
 if inc!=official:raise AssertionError(f'incremental parity mismatch {k}: {inc} != {official}')
 matches+=1
print('EXACT_PARITY_FITTED',matches,'/200',flush=True)
