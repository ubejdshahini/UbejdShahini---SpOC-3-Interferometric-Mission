import sys,time,glob
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
import search_dro40_numba as search
import official_dro_40 as e
OUT=Path(__file__).parent;u=e.udp;rng=np.random.default_rng(20261123)
states,src,sites,_=search.load_pool('fitted')
bestsets=[];bestfiles=[]
for seed in range(5):
 ps=glob.glob(str(OUT/f'dro40_fitted_seed{seed}_best_*.npz')); p=min(ps,key=lambda q:float(np.load(q)['score']));z=np.load(p);bestsets.append(states[z['selected'].astype(np.int32)]);bestfiles.append(p)
elite=np.concatenate(bestsets).astype(np.float64); uniq=np.unique(elite,axis=0);print('ELITES',len(elite),'unique',len(uniq),'files',[Path(p).name for p in bestfiles],flush=True)
scale=np.array([1,1,1,10,10,10],float);z=uniq/scale;mean=z.mean(0);cov=np.cov(z,rowvar=False);vals,vec=np.linalg.eigh(cov);vec=vec[:,np.argsort(vals)[::-1]];proj=(z-mean)@vec;lo=proj.min(0);hi=proj.max(0)
print('PCA_EIGENVALUES',vals[np.argsort(vals)[::-1]].tolist(),'PC_RANGE',list(zip(lo.tolist(),hi.tolist())),flush=True)
st=np.asarray(u.stms,dtype=np.float64);draws=50_000_000;bs=250_000;generated=0;kept=0;valid_total=0;keepgoal=3_100_000;blocks=[];started=time.perf_counter()
while generated<draws:
 n=min(bs,draws-generated);coef=rng.uniform(lo,hi,(n,6));x=((mean+coef@vec.T)*scale).astype(np.float32)
 valid=np.all((x[:,:3]>=-1)&(x[:,:3]<=1),axis=1)&np.all((x[:,3:]>=-10)&(x[:,3:]<=10),axis=1)
 for t,m in enumerate(st):
  if not valid.any():break
  p=(m@(x.astype(np.float64)*u.scaling_factor).T).T[:,:3]/u.scaling_factor
  if t:p/=u.inflation_factor
  valid &= np.all((p>-1)&(p<1),axis=1)
 nvalid=int(valid.sum());valid_total+=nvalid
 if nvalid and kept<keepgoal:
  take=np.flatnonzero(valid)[:keepgoal-kept];blocks.append(x[take]);kept+=len(take)
 generated+=n
 if generated%5_000_000==0:print('ELITE_PROGRESS',generated,'accepted',valid_total,'yield_so_far',valid_total/generated,'stored',kept,'sec',round(time.perf_counter()-started,1),flush=True)
pool=np.concatenate(blocks) if blocks else np.empty((0,6),np.float32)
if len(pool)<3_000_000:raise RuntimeError(f'only {len(pool)} kept; need 3M+')
np.save(OUT/'dro40_pool_elite_3m.npy',pool)
print('ELITE_POOL_SAVED',len(pool),'draws',generated,'accepted_total',valid_total,'yield',valid_total/generated,'seconds',round(time.perf_counter()-started,2),flush=True)
