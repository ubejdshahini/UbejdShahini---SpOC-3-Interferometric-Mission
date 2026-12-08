import sys,time,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import official_dro_40 as esa
u=esa.udp; st=np.asarray(u.stms,dtype=np.float64); g=u.grid_size; rng=np.random.default_rng(20261124)
out=Path(__file__).parent; A=st[1,:3,3:6]; B=st[1,:3,:3]
accepted=[]; generated=0; t0=time.perf_counter(); batch=250_000; goal=210_000
while sum(len(v) for v in accepted)<goal:
 n=batch
 i0=rng.integers(0,g,(n,3)); i1=rng.integers(0,g,(n,3))
 r0=(i0-(g//2)+0.5)*(2/g); r1=(i1-(g//2)+0.5)*(2/g)
 vel=np.linalg.solve(A,(r1-(B@r0.T).T).T).T
 x=np.column_stack((r0,vel)); keep=np.all((vel>=-10)&(vel<=10),axis=1)
 for t,stm in enumerate(st):
  q=(stm@(x*u.scaling_factor).T).T[:,:3]/u.scaling_factor
  if t:q/=u.inflation_factor
  keep &= np.all((q>-1)&(q<1),axis=1)
  if not keep.any(): break
 if keep.any():accepted.append(x[keep].astype(np.float32))
 generated+=n
 if generated%1_000_000==0:
  count=sum(len(v) for v in accepted); print('generated',generated,'kept',count,'rate',count/generated,'sec',round(time.perf_counter()-t0,2),flush=True)
 if generated>=5_000_000 and sum(len(v) for v in accepted)<200_000: raise RuntimeError('failed to reach 200k within 5M generated states')
pool=np.concatenate(accepted)
np.save(out/'dro40_pool_cell_pairs_expanded.npy',pool)
print('SAVED',len(pool),'generated',generated,'yield',len(pool)/generated,'seconds',round(time.perf_counter()-t0,2),flush=True)
