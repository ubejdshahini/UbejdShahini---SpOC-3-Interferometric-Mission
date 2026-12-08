import sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
import official_halo_40 as h
u=h.udp; O=Path(__file__).parent; rng=np.random.default_rng(20261123)
st=np.asarray(u.stms,dtype=np.float64); phi=st[1]
vals,vecs=np.linalg.eig(phi); order=np.argsort(np.abs(vals-1)); print('HALO_PERIOD',h.period,'OBSERVATION_TIMES',[0,h.period,2*h.period],flush=True)
print('HALO_MONODROMY_EIGENVALUES',[(float(vals[i].real),float(vals[i].imag)) for i in order],flush=True)
v=vecs[:,order[0]]; basis=np.column_stack([v.real,v.imag]);
if np.linalg.norm(basis[:,1])<1e-12: basis=np.column_stack([v.real,vecs[:,order[1]].real])
print('NEUTRAL_BASIS',basis.tolist(),flush=True)
# Confirm linear state propagation and batched matrix evaluation.
q=rng.normal(size=(1000,6)); batch=np.einsum('tij,nj->tni',st[:,:3,:],q); direct=np.stack([np.asarray([h.propagate_formation((x*u.scaling_factor)[None,:],m)[0]/u.scaling_factor for x in q]) for m in st])
print('LINEAR_BATCH_MAX_ABS_ERR',float(np.max(np.abs(batch-direct))),'max_rel',float(np.max(np.abs(batch-direct)/np.maximum(1e-30,np.abs(direct)))),flush=True)

def draw_neutral(n):
 c=rng.normal(size=(n,2)); x=c@basis.T
 mp=max(float(np.max(np.abs(x[:,:3]))),1e-30); mv=max(float(np.max(np.abs(x[:,3:]))),1e-30)
 scale=np.minimum(.85/mp,9.5/mv)*rng.uniform(.25,.85,n)
 return (x*scale[:,None]).astype(np.float32)
def draw_wide(n):
 x=rng.uniform(-1,1,(n,6)); x[:,3:]=rng.uniform(-10,10,(n,3)); return x.astype(np.float32)

def sample(kind,total=5_000_000,batchsize=125_000):
 keepers=[]; c3=c2=0; n=0; started=time.perf_counter()
 while n<total:
  size=min(batchsize,total-n); x=draw_neutral(size) if kind=='near-neutral' else draw_wide(size)
  phys=np.einsum('tij,nj->tni',st[:,:3,:],x.astype(np.float64)*u.scaling_factor)/u.scaling_factor
  phys[1:]/=u.inflation_factor
  ins=np.all((phys>-1)&(phys<1),axis=2); ok3=np.all(ins,axis=0); ok2=np.sum(ins,axis=0)>=2
  c3+=int(ok3.sum());c2+=int(ok2.sum());keepers.append(x[ok3]);n+=size
  if n%1_000_000==0: print('SAMPLE_PROGRESS',kind,n,c3,c2,flush=True)
 data=np.concatenate(keepers) if keepers else np.empty((0,6),np.float32); np.save(O/f'halo_pool_{kind.replace("-","_")}_5m.npy',data)
 print('SAMPLE_RESULT',kind,'draws',total,'all3',c3,'yield3',c3/total,'2plus',c2,'yield2',c2/total,'seconds',time.perf_counter()-started,flush=True)
 return data

nearpath=O/'halo_pool_near_neutral_5m.npy'; widepath=O/'halo_pool_wide_5m.npy'
near=np.load(nearpath) if nearpath.exists() else sample('near-neutral')
wide=np.load(widepath) if widepath.exists() else sample('wide')

def exact_score(x):
 n=u.n_sat; dx=np.asarray([(x[i],x[n+i],x[2*n+i],x[3*n+i],x[4*n+i],x[5*n+i]) for i in range(n)],float); fills=[]
 for k,stm in enumerate(u.stms):
  pts=h.propagate_formation(dx*u.scaling_factor,stm)/u.scaling_factor
  if k:pts=pts/u.inflation_factor
  pts=pts[np.max(pts,axis=1)<1];pts=pts[np.min(pts,axis=1)>-1]
  ijk=((pts*u.grid_size/2)+int(u.grid_size/2)).astype(int); cube=np.zeros((u.grid_size,)*3)
  for a,b,c in ijk:cube[a,b,c]=1
  xy=np.max(cube,axis=2);xz=np.max(cube,axis=1);yz=np.max(cube,axis=0)
  cnt=[]
  for p in (xy,xz,yz):
   c=h.scipy.signal.correlate(p,p,mode='full');c[abs(c<1e-8)]=0;cnt.append(np.count_nonzero(c)/c.shape[0]/c.shape[1])
  fills.append(cnt[0]+cnt[1]+cnt[2])
 return -min(fills)

pool=np.concatenate([near,wide]);print('HALO_EXACT_VALID_POOL',len(pool),flush=True)
for k in range(200):
 ids=rng.choice(len(pool),40,replace=False); x=pool[ids].astype(np.float64).T.reshape(-1)
 a=float(u.fitness(x)[0]);b=float(exact_score(x))
 if a!=b:raise AssertionError(f'exact mismatch {k}: {a} != {b}')
print('HALO_EXACT_PARITY 200/200',flush=True)
