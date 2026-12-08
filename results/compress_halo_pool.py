import sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
import official_halo_40 as h
O=Path(__file__).parent;u=h.udp;ST=np.asarray(u.stms,dtype=np.float64);G=u.grid_size
pools=[np.load(O/'halo_pool_near_neutral_5m.npy'),np.unique(np.concatenate([np.load(O/'halo_pool_wide_5m.npy'),np.load(O/'halo_pool_wide_50m.npy')]),axis=0),np.load(O/'halo_pool_fitted_20m.npy')]
names=['near-neutral','wide','fitted']; total=sum(len(p) for p in pools);allstates=[];allsites=[];allsrc=[];t0=time.perf_counter()
for source,pool in enumerate(pools):
 for a in range(0,len(pool),200000):
  x=pool[a:a+200000].astype(np.float64);scaled=x*u.scaling_factor;site=np.full((len(x),3,3),-1,np.int16)
  for t,m in enumerate(ST):
   q=(m@scaled.T).T[:,:3]/u.scaling_factor
   if t:q/=u.inflation_factor
   good=np.all((q>-1)&(q<1),axis=1);grid=((q*G/2)+G//2).astype(np.int16)
   site[good,t,0]=grid[good,0]*G+grid[good,1];site[good,t,1]=grid[good,0]*G+grid[good,2];site[good,t,2]=grid[good,1]*G+grid[good,2]
  valid=np.all(site>=0,axis=(1,2));allstates.append(x[valid].astype(np.float32));allsites.append(site[valid]);allsrc.append(np.full(int(valid.sum()),source,np.int8))
states=np.concatenate(allstates);sites=np.concatenate(allsites);src=np.concatenate(allsrc)
print('ALL_VALID',len(states),'raw_total',total,'states_mb',states.nbytes/1e6,'site_mb',sites.nbytes/1e6,flush=True)
uniq,first=np.unique(sites,axis=0,return_index=True);states=states[first];src=src[first]
np.save(O/'halo_search_sites_unique.npy',uniq);np.save(O/'halo_search_states_unique.npy',states);np.save(O/'halo_search_sources_unique.npy',src)
print('COMPRESSED',len(uniq),'source counts',np.bincount(src,minlength=3).tolist(),'seconds',time.perf_counter()-t0,flush=True)
