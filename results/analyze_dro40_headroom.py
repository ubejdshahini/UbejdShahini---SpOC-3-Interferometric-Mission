import sys,glob,time,numpy as np
from pathlib import Path
from numba import njit
sys.path.insert(0,'results')
import search_dro40_numba as s
import official_dro_40 as esa
OUT=Path('results'); states,src,sites,newids=s.load_pool('expanded')
cp=np.load(OUT/'dro40_search_seed0_best_-1.850684117_20261123_132004_234290001.npz')
ids=cp['selected'].astype(np.int32); vec=cp['vector']; assert abs(float(esa.udp.fitness(vec)[0])-float(cp['score']))<1e-12
occ,act,ac,lag,nz=s._init(ids,sites); full,epoch=s._score(lag,nz)
print('BASE',-full,epoch.tolist(),'official',esa.udp.fitness(vec)[0],flush=True)
# leave-one-out contribution, as lost nonzero autocorrelation cells at each epoch
rows=[]
for slot,cid in enumerate(ids):
 s._apply(sites[cid],-1,occ,act,ac,lag,nz); rem,repoch=s._score(lag,nz); s._apply(sites[cid],1,occ,act,ac,lag,nz)
 loss=(epoch-repoch)*1681
 rows.append((slot,int(src[cid]),float(-rem),*[float(v) for v in loss]))
print('LEAVE_ONE_OUT: slot source removed_objective cells_lost_epoch1 epoch2 epoch3')
for r in rows: print(r)

@njit(cache=True)
def scan(sites,ids,occ,act,ac,lag,nz):
 cur,ep=s._score(lag,nz); bg=0.0; bc=-1; bs=-1
 for cid in range(sites.shape[0]):
  already=False
  for j in range(40):
   if ids[j]==cid: already=True; break
  if already: continue
  for slot in range(40):
   old=ids[slot]; s._apply(sites[old],-1,occ,act,ac,lag,nz); s._apply(sites[cid],1,occ,act,ac,lag,nz)
   val,_=s._score(lag,nz); gain=val-cur
   if gain>bg+1e-15: bg=gain;bc=cid;bs=slot
   s._apply(sites[cid],-1,occ,act,ac,lag,nz);s._apply(sites[old],1,occ,act,ac,lag,nz)
 return bg,bc,bs

print('SINGLE_SWAP_SCAN_START',len(states),flush=True); t=time.perf_counter()
gain,cid,slot=scan(sites,ids.copy(),occ,act,ac,lag,nz)
print('SINGLE_SWAP_SCAN_END seconds',round(time.perf_counter()-t,2),'gain_score',gain,'gain_cells',gain*1681,'candidate_id',cid,'source',int(src[cid]) if cid>=0 else None,'replace_slot',slot,flush=True)
if cid>=0 and gain>0:
 ids2=ids.copy();ids2[slot]=cid; v2=states[ids2].astype(float).T.reshape(-1); print('SWAP_OFFICIAL',esa.udp.fitness(v2)[0],flush=True)
# unique candidate states appearing in every checkpoint of seeds 0-4
union=set(); nfiles=0
for seed in range(5):
 for p in glob.glob(str(OUT/f'dro40_search_seed{seed}_best_*.npz')):
  z=np.load(p); nfiles+=1
  for v in z['selected']:
   if int(v)<len(states): union.add(int(v))
uid=np.array(sorted(union),np.int32); np.save(OUT/'dro40_union_ids.npy',uid)
print('UNION_CHECKPOINTS',nfiles,'unique_satellite_states',len(uid),'saved dro40_union_ids.npy',flush=True)
