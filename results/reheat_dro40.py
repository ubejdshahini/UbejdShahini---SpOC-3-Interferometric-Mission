import argparse, time, sys
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0, str(Path(__file__).parent))
import search_dro40_numba as s
import official_dro_40 as esa
OUT=Path(__file__).parent

@njit(cache=True)
def multi_batch(nmoves,sites,sel,used,occ,act,ac,lag,nz,current,temp,seed):
 np.random.seed(seed); accepted=0
 for it in range(nmoves):
  r=2+np.random.randint(0,3); slots=np.empty(r,np.int32); old=np.empty(r,np.int32); new=np.empty(r,np.int32)
  for k in range(r):
   while True:
    slot=np.random.randint(0,40); duplicate=False
    for j in range(k):
     if slots[j]==slot: duplicate=True
    if not duplicate: break
   slots[k]=slot; old[k]=sel[slot]
   s._apply(sites[old[k]],-1,occ,act,ac,lag,nz); used[old[k]]=False
  valid=True
  for k in range(r):
   attempts=0
   while True:
    cid=np.random.randint(0,sites.shape[0]); attempts+=1
    if not used[cid]: break
    if attempts>10000: valid=False; break
   if not valid: break
   new[k]=cid; s._apply(sites[cid],1,occ,act,ac,lag,nz); used[cid]=True; sel[slots[k]]=cid
  v,_=s._score(lag,nz)
  if valid and (v>=current or np.random.random()<np.exp(max(-80.0,(v-current)/temp))):
   current=v; accepted+=1
  else:
   for k in range(r):
    if valid:
     s._apply(sites[new[k]],-1,occ,act,ac,lag,nz); used[new[k]]=False
    s._apply(sites[old[k]],1,occ,act,ac,lag,nz); used[old[k]]=True; sel[slots[k]]=old[k]
 return current,accepted

def logline(seed,elapsed,best,temp,accepted,attempted):
 line=f'{time.strftime("%Y-%m-%d %H:%M:%S")} seed={seed} elapsed_min={elapsed/60:.2f} best={-best:.12f} temp={temp:.7g} acceptance={accepted/max(1,attempted):.6f}\n'
 with open(OUT/'reheat_log.txt','a',encoding='utf8') as f: f.write(line); f.flush()
 print(line.rstrip(),flush=True)

def worker(seed,minutes):
 procstart=time.perf_counter(); states,src,sites,_=s.load_pool('fitted')
 key={row.tobytes():i for i,row in enumerate(states)}
 vec=np.load(OUT/'dro40_best_-1.887566924.npy').astype(np.float32).reshape(6,40).T
 ids=np.array([key[r.tobytes()] for r in vec],np.int32)
 current=s.python_score_ids(ids,sites); selected=ids.copy(); best=current; bestids=ids.copy()
 occ,act,ac,lag,nz=s._init(ids,sites); used=np.zeros(len(states),np.bool_); used[ids]=True
 # Compile once before beginning the timed search.
 warm=ids.copy(); wu=used.copy(); wo,wa,wac,wl,wn=s._init(warm,sites); c,_=s._score(wl,wn); multi_batch(1,sites,warm,wu,wo,wa,wac,wl,wn,c,.01,seed+10000)
 deadline=procstart+minutes*60-2; temp=.02; accepted=attempted=0; moves=0; nextlog=60; nextcp=300
 while time.perf_counter()<deadline:
  nmove=2000; current,a=multi_batch(nmove,sites,selected,used,occ,act,ac,lag,nz,current,temp,seed+moves+1); moves+=nmove; accepted+=a; attempted+=nmove
  now,_=s._score(lag,nz)
  if now>best+1e-15: best=now; bestids=selected.copy()
  elapsed=time.perf_counter()-procstart
  if elapsed>=nextlog:
   logline(seed,elapsed,best,temp,accepted,attempted); nextlog+=60
  if elapsed>=nextcp and -best < -1.8875669244497324-1e-12:
   vec=states[bestids].astype(np.float64).T.reshape(-1); p=OUT/f'dro40_reheat_seed{seed}_best_{-best:.9f}_{time.strftime("%Y%m%d_%H%M%S")}.npy'
   np.save(p,vec); nextcp+=300
  temp=max(.002,temp*.99992)
 official=float(esa.udp.fitness(states[bestids].astype(np.float64).T.reshape(-1))[0])
 _,eps=s._score(*s._init(bestids,sites)[3:])
 assert float(official)==-best
 if -best < -1.8875669244497324-1e-12:
  np.save(OUT/f'dro40_reheat_seed{seed}_best_{-best:.9f}_final.npy',states[bestids].astype(np.float64).T.reshape(-1))
 logline(seed,time.perf_counter()-procstart,best,temp,accepted,attempted)
 print('DONE',seed,'official',official,'epoch_sums',eps.tolist(),'source',np.bincount(src[bestids],minlength=4).tolist(),'moves_per_sec',moves/max(1,time.perf_counter()-procstart),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,required=True); p.add_argument('--minutes',type=float,default=10); a=p.parse_args(); worker(a.seed,a.minutes)
