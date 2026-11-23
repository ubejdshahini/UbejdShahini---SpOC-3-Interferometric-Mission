import sys,time,numpy as np
from pathlib import Path
sys.path.insert(0,'results'); import official_dro_40 as e
u=e.udp; st=np.asarray(u.stms,dtype=np.float64); out=Path('results')
train=np.load(out/'dro40_pool_3of3.npy').astype(np.float64)
scale=np.array([1,1,1,10,10,10],np.float64)
z=train/scale; mean=z.mean(axis=0); cov=np.cov(z,rowvar=False); val,vec=np.linalg.eigh(cov); vec=vec[:,np.argsort(val)[::-1]]
proj=(z-mean)@vec; lo=proj.min(axis=0); hi=proj.max(axis=0)
print('TRAIN',len(train),'range_min',train.min(axis=0).tolist(),'range_max',train.max(axis=0).tolist(),'PC_LO',lo.tolist(),'PC_HI',hi.tolist(),flush=True)
rng=np.random.default_rng(20261125); accepted=[]; generated=0; start=time.perf_counter(); goal=1_050_000; batch=250_000
while sum(len(q) for q in accepted)<goal:
 n=batch; coeff=rng.uniform(lo,hi,(n,6)); x=((mean+coeff@vec.T)*scale).astype(np.float32)
 keep=np.all((x[:,:3]>=-1)&(x[:,:3]<=1),axis=1)&np.all((x[:,3:]>=-10)&(x[:,3:]<=10),axis=1)
 for t,m in enumerate(st):
  if not keep.any():break
  p=(m@(x.astype(np.float64)*u.scaling_factor).T).T[:,:3]/u.scaling_factor
  if t:p/=u.inflation_factor
  keep &= np.all((p>-1)&(p<1),axis=1)
 accepted.append(x[keep]); generated+=n
 if generated%2_000_000==0: print('generated',generated,'kept',sum(len(q) for q in accepted),'yield',sum(len(q) for q in accepted)/generated,'sec',round(time.perf_counter()-start,1),flush=True)
 if time.perf_counter()-start>720: raise TimeoutError('12-minute pool-build safety cutoff')
pool=np.concatenate(accepted); np.save(out/'dro40_pool_fitted_1m.npy',pool)
print('SAVED',len(pool),'from',generated,'yield',len(pool)/generated,'seconds',round(time.perf_counter()-start,2),flush=True)
