import sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,'results');import official_dro_40 as h,search_dro40_numba as s
O=Path('results');u=h.udp;ST=np.asarray(u.stms,dtype=np.float64);G=u.grid_size;K=2*G-1
best=np.load(O/'dro40_best_parallel.npy').reshape(6,40).T.astype(np.float32);sites=s._sites_for(best,ST[:,:3,:].copy());o,a,ac,lag,nz=s._init(np.arange(40,dtype=np.int32),sites);epoch=int(np.argmin(nz.sum(axis=1)));empty=[]
for pl in range(3):
 for idx in np.flatnonzero(lag[epoch,pl]==0):empty.append((pl,int(idx)))
print('WEAKEST_EPOCH_0BASED',epoch,'EMPTY_LAG_CELLS',len(empty),'by_plane',[int((lag[epoch,p]==0).sum()) for p in range(3)],flush=True)
# Target XY difference lags, solve target XY positions at weakest and epoch 0 using least squares.
xyempty=[idx for pl,idx in empty if pl==0];M0=ST[0,:3,:];M1=ST[epoch,:3,:];A=np.vstack([M0[0],M0[1],M1[0],M1[1]])
pinv=np.linalg.pinv(A);rng=np.random.default_rng(20261204);sig=np.array([1,1,1,10,10,10]);base=[];N=1_000_000;bs=50000
for st in range(0,N,bs):
 n=min(bs,N-st);targets=np.empty((n,4));
 for j in range(n):
  if not xyempty:break
  diff=xyempty[rng.integers(len(xyempty))];dx=diff//K-(G-1);dy=diff%K-(G-1);anchor=int(rng.integers(40));cell=sites[anchor,epoch,0];ax,ay=divmod(cell,G);tx=ax+dx;ty=ay+dy
  if not(0<=tx<G and 0<=ty<G): tx,ty=rng.integers(0,G,2)
  tx2,ty2=rng.integers(0,G,2)
  targets[j]=[(tx-G//2)*2/G,(ty-G//2)*2/G,(tx2-G//2)*2/G,(ty2-G//2)*2/G]
 x=(targets@pinv.T).astype(np.float64)
 # Add random nullspace direction so velocity/state variety is retained.
 _,_,vh=np.linalg.svd(A,full_matrices=True);null=vh[4:].T
 if null.size:x+=(rng.normal(0,.15,(n,null.shape[1]))@null.T)
 x=x.astype(np.float32);good=np.all((x[:,:3]>=-1)&(x[:,:3]<=1),axis=1)&np.all((x[:,3:]>=-10)&(x[:,3:]<=10),axis=1)
 for t,m in enumerate(ST):
  q=(m@(x.astype(np.float64)*u.scaling_factor).T).T[:,:3]/u.scaling_factor
  if t:q/=u.inflation_factor
  good &= np.all((q>-1)&(q<1),axis=1)
 # retain only states creating at least one currently missing XY difference at weak epoch
 if good.any():
  q=(M1@(x[good].astype(np.float64)*u.scaling_factor).T).T[:,:2]/u.scaling_factor
  q=((q*G/2)+G//2).astype(int);valid=np.zeros(len(q),bool)
  for cell in sites[:,epoch,0]:
   px,py=divmod(int(cell),G);dx=q[:,0]-px+G-1;dy=q[:,1]-py+G-1;ix=dx*K+dy
   ok=(ix>=0)&(ix<K*K);valid|=ok & (lag[epoch,0,np.clip(ix,0,K*K-1)]==0)
  if valid.any():base.append(x[good][valid])
 if (st+bs)%250000==0: print('PROGRESS',st+bs,sum(len(x) for x in base),flush=True)
out=np.unique(np.concatenate(base),axis=0).astype(np.float32) if base else np.empty((0,6),np.float32);np.save(O/'dro40_pool_targeted.npy',out);print('TARGETED_VALID_CANDIDATES',len(out),flush=True)
