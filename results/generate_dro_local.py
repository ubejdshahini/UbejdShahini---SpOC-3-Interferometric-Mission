import sys,glob,time
from pathlib import Path
import numpy as np
sys.path.insert(0,'results');import official_dro_40 as h
O=Path('results');u=h.udp;ST=np.asarray(u.stms,dtype=np.float64);rng=np.random.default_rng(20261204)
# five best sets by checkpoint score (dedupe set paths)
files=glob.glob(str(O/'dro40_*seed*_best_*.npz')); best_by_seed={}
for p in files:
 try:
  z=np.load(p);m=__import__('re').search(r'seed(\d+)',Path(p).name)
  if not m:continue
  seed=int(m.group(1));score=float(z['score'])
  if seed not in best_by_seed or score<best_by_seed[seed][0]:best_by_seed[seed]=(score,z['vector'])
 except:pass
elite=np.concatenate([v.reshape(6,40).T for _,v in sorted(best_by_seed.values(),key=lambda x:x[0])[:5]],axis=0).astype(np.float32)
fit=np.load(O/'dro40_pool_fitted_1m.npy',mmap_mode='r');rand=np.asarray(fit[rng.choice(len(fit),min(100000,len(fit)),False)])
base=np.concatenate([elite,rand]);print('BASES',len(elite),len(rand),flush=True)
sc=np.array([1,1,1,10,10,10],np.float32);new=[];N=len(base)
for scale in [1e-4,3e-4,1e-3,3e-3]:
 accepted=[];draws=N;bs=25000
 for a in range(0,draws,bs):
  x=base[a:a+bs].copy()+rng.normal(0,scale,(len(base[a:a+bs]),6)).astype(np.float32)*sc
  good=np.all((x[:,:3]>=-1)&(x[:,:3]<=1),axis=1)&np.all((x[:,3:]>=-10)&(x[:,3:]<=10),axis=1)
  for t,m in enumerate(ST):
   q=(m@(x.astype(np.float64)*u.scaling_factor).T).T[:,:3]/u.scaling_factor
   if t:q/=u.inflation_factor
   good &= np.all((q>-1)&(q<1),axis=1)
  if good.any():accepted.append(x[good])
 acc=np.concatenate(accepted) if accepted else np.empty((0,6),np.float32);new.append(acc);print('SCALE',scale,'draws',draws,'valid',len(acc),'yield',len(acc)/draws,flush=True)
pool=np.concatenate(new);pool=np.unique(pool,axis=0).astype(np.float32);np.save(O/'dro40_pool_local_perturb.npy',pool);print('LOCAL_UNIQUE',len(pool),flush=True)
