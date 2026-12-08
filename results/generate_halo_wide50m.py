import sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
import official_halo_40 as h
u=h.udp; O=Path(__file__).parent; st=np.asarray(u.stms,dtype=np.float64);rng=np.random.default_rng(20261124)
total=50_000_000;bs=250_000;done=0;accepted=[];twoplus=0;start=time.perf_counter()
while done<total:
 n=min(bs,total-done);x=rng.uniform(-1,1,(n,6));x[:,3:]=rng.uniform(-10,10,(n,3))
 p=np.einsum('tij,nj->tni',st[:,:3,:],x.astype(np.float64)*u.scaling_factor)/u.scaling_factor;p[1:]/=u.inflation_factor
 ok=np.all((p>-1)&(p<1),axis=2);all3=np.all(ok,axis=0);twoplus+=int((ok.sum(axis=0)>=2).sum())
 if all3.any():accepted.append(x[all3].astype(np.float32))
 done+=n
 if done%5_000_000==0:print('WIDE50_PROGRESS',done,'all3',sum(len(a) for a in accepted),'yield',sum(len(a) for a in accepted)/done,'2plus',twoplus,flush=True)
pool=np.concatenate(accepted) if accepted else np.empty((0,6),np.float32);np.save(O/'halo_pool_wide_50m.npy',pool)
print('WIDE50_RESULT',total,len(pool),len(pool)/total,twoplus,twoplus/total,'seconds',time.perf_counter()-start,flush=True)
