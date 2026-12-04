import argparse, glob, os, sys, time
SCRIPT_START=time.perf_counter()
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0,str(Path(__file__).parent))
import official_dro_40 as esa
U=esa.udp; G=U.grid_size; K=2*G-1; DEN=K
OUT=Path(__file__).parent; ST=np.asarray(U.stms,dtype=np.float64)
PLANES=((0,1),(0,2),(1,2))

@njit(cache=True)
def _nz_add(lag,nz,t,pair,idx,delta):
 old=lag[t,pair,idx]
 lag[t,pair,idx]=old+delta
 if old==0 and old+delta>0: nz[t,pair]+=1
 elif old>0 and old+delta==0: nz[t,pair]-=1

@njit(cache=True)
def _change(occ,active,acount,lag,nz,t,pl,p,delta):
 c=occ[t,pl,p]
 if delta==1:
  if c==0:
   px=p//G; py=p%G; zidx=(G-1)*K+(G-1)
   _nz_add(lag,nz,t,pl,zidx,1)
   for k in range(acount[t,pl]):
    q=active[t,pl,k]; qx=q//G; qy=q%G
    dx=px-qx+G-1; dy=py-qy+G-1
    _nz_add(lag,nz,t,pl,dx*K+dy,1)
    _nz_add(lag,nz,t,pl,(2*(G-1)-dx)*K+(2*(G-1)-dy),1)
   active[t,pl,acount[t,pl]]=p; acount[t,pl]+=1
  occ[t,pl,p]=c+1
 else:
  if c==1:
   px=p//G; py=p%G
   for k in range(acount[t,pl]):
    q=active[t,pl,k]
    if q==p: continue
    qx=q//G; qy=q%G
    dx=px-qx+G-1; dy=py-qy+G-1
    _nz_add(lag,nz,t,pl,dx*K+dy,-1)
    _nz_add(lag,nz,t,pl,(2*(G-1)-dx)*K+(2*(G-1)-dy),-1)
   zidx=(G-1)*K+(G-1); _nz_add(lag,nz,t,pl,zidx,-1)
   for k in range(acount[t,pl]):
    if active[t,pl,k]==p:
     acount[t,pl]-=1; active[t,pl,k]=active[t,pl,acount[t,pl]]; break
   occ[t,pl,p]=0
  else: occ[t,pl,p]=c-1

@njit(cache=True)
def _apply(cand,sgn,occ,active,acount,lag,nz):
 for t in range(3):
  for pl in range(3):
   point=int(cand[t,pl])
   if point>=0: _change(occ,active,acount,lag,nz,t,pl,point,sgn)

@njit(cache=True)
def _score(lag,nz):
 best=1e9; sums=np.empty(3,np.float64)
 for t in range(3):
  a=nz[t,0]/DEN/DEN; b=nz[t,1]/DEN/DEN; c=nz[t,2]/DEN/DEN
  v=(a+b)+c; sums[t]=v
  if v<best: best=v
 return best,sums

@njit(cache=True)
def _init(ids,sites):
 occ=np.zeros((3,3,G*G),np.int16); active=np.full((3,3,40),-1,np.int16); acount=np.zeros((3,3),np.int16)
 lag=np.zeros((3,3,K*K),np.int16); nz=np.zeros((3,3),np.int32)
 for cid in ids: _apply(sites[cid],1,occ,active,acount,lag,nz)
 return occ,active,acount,lag,nz

@njit(cache=True)
def _greedy_round(sites,used,occ,active,acount,lag,nz):
 bestid=-1; best=-1.0; bestsum=-1.0
 for cid in range(sites.shape[0]):
  if used[cid]: continue
  _apply(sites[cid],1,occ,active,acount,lag,nz)
  v,ss=_score(lag,nz); tsum=ss[0]+ss[1]+ss[2]
  if v>best+1e-15 or (abs(v-best)<=1e-15 and tsum>bestsum): bestid=cid; best=v; bestsum=tsum
  _apply(sites[cid],-1,occ,active,acount,lag,nz)
 if bestid>=0:
  _apply(sites[bestid],1,occ,active,acount,lag,nz); used[bestid]=True
 return bestid,best

@njit(cache=True)
def _greedy_round_candidates(sites,candidates,used,occ,active,acount,lag,nz):
 bestid=-1; best=-1.0; bestsum=-1.0
 for jj in range(candidates.shape[0]):
  cid=int(candidates[jj])
  if used[cid]: continue
  _apply(sites[cid],1,occ,active,acount,lag,nz); v,ss=_score(lag,nz); tsum=ss[0]+ss[1]+ss[2]
  if v>best+1e-15 or (abs(v-best)<=1e-15 and tsum>bestsum):bestid=cid;best=v;bestsum=tsum
  _apply(sites[cid],-1,occ,active,acount,lag,nz)
 if bestid>=0:_apply(sites[bestid],1,occ,active,acount,lag,nz);used[bestid]=True
 return bestid,best

@njit(cache=True)
def _ruin_once_candidates(sites,candidates,selected,used,occ,active,acount,lag,nz,current):
 r=3+np.random.randint(0,6); utility=np.empty(40,np.float64)
 for j in range(40):
  cid=selected[j];_apply(sites[cid],-1,occ,active,acount,lag,nz);v,_=_score(lag,nz);utility[j]=current-v;_apply(sites[cid],1,occ,active,acount,lag,nz)
 slots=np.argsort(utility)[:r].copy();oldids=np.empty(r,np.int32)
 for k in range(r):
  slot=slots[k];oldids[k]=selected[slot];_apply(sites[oldids[k]],-1,occ,active,acount,lag,nz);used[oldids[k]]=False;selected[slot]=-1
 fillok=True
 for k in range(r):
  cid,_=_greedy_round_candidates(sites,candidates,used,occ,active,acount,lag,nz)
  if cid<0:fillok=False;break
  selected[slots[k]]=cid
 v,_=_score(lag,nz)
 if fillok and v>=current:return v,True
 for k in range(r):
  cid=selected[slots[k]]
  if cid>=0:_apply(sites[cid],-1,occ,active,acount,lag,nz);used[cid]=False
 for k in range(r):
  selected[slots[k]]=oldids[k];_apply(sites[oldids[k]],1,occ,active,acount,lag,nz);used[oldids[k]]=True
 return current,False

@njit(cache=True)
def _rng_seed(seed): np.random.seed(seed)

@njit(cache=True)
def _sa_batch(nmoves,sites,selected,used,occ,active,acount,lag,nz,current,temp,seed):
 np.random.seed(seed)
 accepted=0
 for it in range(nmoves):
  slot=np.random.randint(0,40); new=np.random.randint(0,sites.shape[0])
  if used[new]: continue
  old=selected[slot]
  _apply(sites[old],-1,occ,active,acount,lag,nz); used[old]=False
  _apply(sites[new],1,occ,active,acount,lag,nz); used[new]=True; selected[slot]=new
  v,_=_score(lag,nz)
  if v>=current or np.random.random()<np.exp(max(-80.0,(v-current)/temp)):
   current=v; accepted+=1
  else:
   _apply(sites[new],-1,occ,active,acount,lag,nz); used[new]=False
   _apply(sites[old],1,occ,active,acount,lag,nz); used[old]=True; selected[slot]=old
 return current,accepted

@njit(cache=True)
def _ruin_once(sites,selected,used,occ,active,acount,lag,nz,current):
 r=3+np.random.randint(0,6); utility=np.empty(40,np.float64)
 for j in range(40):
  cid=selected[j]; _apply(sites[cid],-1,occ,active,acount,lag,nz); v,_=_score(lag,nz); utility[j]=current-v; _apply(sites[cid],1,occ,active,acount,lag,nz)
 order=np.argsort(utility); slots=order[:r].copy(); oldids=np.empty(r,np.int32)
 for k in range(r):
  slot=slots[k]; oldids[k]=selected[slot]; _apply(sites[oldids[k]],-1,occ,active,acount,lag,nz); used[oldids[k]]=False; selected[slot]=-1
 newids=np.empty(r,np.int32); fillok=True
 for k in range(r):
  bestid=-1; best=-1.0; bestsum=-1.0
  for cid in range(sites.shape[0]):
   if used[cid]: continue
   _apply(sites[cid],1,occ,active,acount,lag,nz); v,ss=_score(lag,nz); tsum=ss[0]+ss[1]+ss[2]
   if v>best+1e-15 or (abs(v-best)<=1e-15 and tsum>bestsum): bestid=cid; best=v; bestsum=tsum
   _apply(sites[cid],-1,occ,active,acount,lag,nz)
  if bestid<0: fillok=False; break
  newids[k]=bestid; _apply(sites[bestid],1,occ,active,acount,lag,nz); used[bestid]=True; selected[slots[k]]=bestid
 v,_=_score(lag,nz)
 if fillok and v>=current:
  return v,True
 # revert new additions and restore old selections
 for k in range(r):
  cid=selected[slots[k]]
  if cid>=0: _apply(sites[cid],-1,occ,active,acount,lag,nz); used[cid]=False
 for k in range(r):
  selected[slots[k]]=oldids[k]; _apply(sites[oldids[k]],1,occ,active,acount,lag,nz); used[oldids[k]]=True
 return current,False

@njit(cache=True)
def _sites_for(states,stms):
 n=states.shape[0]; out=np.full((n,3,3),-1,np.int16)
 for i in range(n):
  for t in range(3):
   xyz=np.empty(3,np.int16); valid=True
   for a in range(3):
    val=0.0
    for j in range(6): val+=stms[t,a,j]*states[i,j]
    if t>0: val=val/1.23
    if val<=-1.0 or val>=1.0: valid=False
    xyz[a]=int(val*G/2+G//2)
   if valid:
    out[i,t,0]=xyz[0]*G+xyz[1]; out[i,t,1]=xyz[0]*G+xyz[2]; out[i,t,2]=xyz[1]*G+xyz[2]
 return out

def load_pool(group='current'):
 a=np.load(OUT/'dro40_pool_3of3.npy').astype(np.float32); b0=np.load(OUT/'dro40_pool_cell_pairs.npy').astype(np.float32)
 if group in ('expanded','fitted','elite','local','multicluster','targeted'):
  b1=np.load(OUT/'dro40_pool_cell_pairs_expanded.npy').astype(np.float32)
  b=np.concatenate((b0,b1)); newmask=np.r_[np.zeros(len(a)+len(b0),bool),np.ones(len(b1),bool)]
  if group in ('fitted','elite','local','multicluster','targeted'):
   fit=np.load(OUT/'dro40_pool_fitted_1m.npy').astype(np.float32)
   b=np.concatenate((b,fit)); newmask=np.r_[newmask,np.zeros(len(fit),bool)]
   if group in ('elite','local','multicluster','targeted'):
    elite=np.load(OUT/'dro40_pool_elite_3m.npy').astype(np.float32)
    b=np.concatenate((b,elite)); newmask=np.r_[newmask,np.zeros(len(elite),bool)]
    if group=='local':
     local=np.load(OUT/'dro40_pool_local_perturb.npy').astype(np.float32)
     b=np.concatenate((b,local)); newmask=np.r_[newmask,np.zeros(len(local),bool)]
    if group=='multicluster':
     local=np.load(OUT/'dro40_pool_local_perturb.npy').astype(np.float32)
     cluster=np.load(OUT/'dro40_pool_multicluster.npy').astype(np.float32)
     b=np.concatenate((b,local,cluster)); newmask=np.r_[newmask,np.zeros(len(local)+len(cluster),bool)]
    if group=='targeted':
     local=np.load(OUT/'dro40_pool_local_perturb.npy').astype(np.float32)
     targeted=np.load(OUT/'dro40_pool_targeted.npy').astype(np.float32)
     b=np.concatenate((b,local,targeted)); newmask=np.r_[newmask,np.zeros(len(local)+len(targeted),bool)]
 else:
  b=b0; newmask=np.zeros(len(a)+len(b),bool)
 states=np.concatenate((a,b))
 if group in ('fitted','elite','local','multicluster','targeted'):
  extra=len(elite) if group in ('elite','local') else 0
  src=np.concatenate((np.r_[np.zeros(228927,np.int8),np.ones(len(a)-228927,np.int8)],np.full(len(b)-len(fit)-extra,2,np.int8),np.full(len(fit),3,np.int8),np.full(extra,4,np.int8)))
 else:
  src=np.concatenate((np.r_[np.zeros(228927,np.int8),np.ones(len(a)-228927,np.int8)],np.full(len(b),2,np.int8)))
 incumbent=np.load(OUT/'dro40_best_parallel.npy').reshape(6,40).T.astype(np.float32)
 keys={row.tobytes():i for i,row in enumerate(states)}; extras=[]
 for row in incumbent:
  key=row.tobytes()
  if key not in keys:
   keys[key]=len(states)+len(extras); extras.append(row)
 if extras:
  states=np.concatenate((states,np.asarray(extras,np.float32)))
  src=np.r_[src,np.full(len(extras),3,np.int8)]
 sites=_sites_for(states,ST[:,:3,:].copy())
 valid=np.all(sites>=0,axis=(1,2)); newids=np.flatnonzero(valid & newmask); states=states[valid]; src=src[valid]; sites=sites[valid]
 return states,src,sites,newids

def counts_make():
 return (np.zeros((3,3,G*G),np.int16),np.full((3,3,40),-1,np.int16),np.zeros((3,3),np.int16),np.zeros((3,3,K*K),np.int16),np.zeros((3,3),np.int32))

def python_score_ids(ids,sites):
 occ,act,ac,lag,nz=counts_make()
 for cid in ids: _apply(sites[int(cid)],1,occ,act,ac,lag,nz)
 return _score(lag,nz)[0]

def greedy_start(states,src,sites,seconds=240):
 n=len(states); used=np.zeros(n,np.bool_); ids=[]; occ,act,ac,lag,nz=counts_make(); start=time.perf_counter()
 while len(ids)<40 and time.perf_counter()-start<seconds:
  cid,_=_greedy_round(sites,used,occ,act,ac,lag,nz)
  if cid<0: raise RuntimeError('pool exhausted in greedy build')
  ids.append(cid); print('GREEDY',len(ids),round(time.perf_counter()-start,2),-float(_score(lag,nz)[0]),flush=True)
 if len(ids)<40: raise TimeoutError(f'greedy incomplete after {time.perf_counter()-start:.1f}s')
 return np.asarray(ids,np.int32)

def checkpoint(seed,ids,score,iteration,elapsed,states,group='current'):
 ts=time.strftime('%Y%m%d_%H%M%S')
 p=OUT/f'dro40_{group}_seed{seed}_best_{score:.9f}_{ts}_{iteration}.npz'
 chosen=np.asarray(ids,np.int32); vec=states[chosen].astype(np.float64).T.reshape(-1)
 np.savez(p,selected=chosen,vector=vec,score=float(score),iteration=int(iteration),elapsed=float(elapsed))
 return p

def best_checkpoint(seed,group='current'):
 paths=glob.glob(str(OUT/f'dro40_{group}_seed{seed}_best_*.npz'))
 if not paths:return None
 vals=[]
 for p in paths:
  z=np.load(p); vals.append((float(z['score']),p,z['selected'].copy(),int(z['iteration'])))
 return min(vals,key=lambda x:x[0])

def log_line(seed,group,elapsed,best,moves,temp=None,acceptance=None):
 extra='' if temp is None else f' temp={temp:.8g} acceptance={acceptance:.6f}'
 text=f'{time.strftime("%Y-%m-%d %H:%M:%S")} seed={seed} group={group} elapsed_min={elapsed/60:.2f} best={-best:.12f} moves_per_sec={moves:.2f}{extra}\n'
 logpath=OUT/('elite_search_log.txt' if group=='elite' else 'search_log.txt')
 fd=os.open(logpath,os.O_APPEND|os.O_CREAT|os.O_WRONLY)
 try: os.write(fd,text.encode('utf-8'))
 finally: os.close(fd)
 print(text.rstrip(),flush=True)

def run_worker(seed,minutes,process_start,group):
 states,src,sites,newids=load_pool(group); n=len(states)
 # Warm JIT signatures before the bounded search clock; cached signatures make this quick after validation.
 _rng_seed(seed); dummy=np.array([0],np.int32); occ,act,ac,lag,nz=counts_make(); _apply(sites[0],1,occ,act,ac,lag,nz); _score(lag,nz); _apply(sites[0],-1,occ,act,ac,lag,nz); ds=np.full((41,3,3),220,np.int16); di=np.arange(40,dtype=np.int32); du=np.zeros(41,np.bool_); du[di]=True; do,da,dc,dl,dn=_init(di,ds); _rng_seed(seed); _ruin_once(ds,di,du,do,da,dc,dl,dn,_score(dl,dn)[0])
 if group=='elite':
  dcand=np.arange(41,dtype=np.int32); _ruin_once_candidates(ds,dcand,di,du,do,da,dc,dl,dn,_score(dl,dn)[0])
 cp=best_checkpoint(seed,group)
 if cp:
  _,path,selected,iteration=cp; print('RESUME',seed,path,'score',-python_score_ids(selected,sites),flush=True)
  current=python_score_ids(selected,sites)
 else:
  shared=best_checkpoint(99,group) if seed!=99 else None
  if shared:
   _,path,selected,iteration=shared; print('WARM_START',seed,path,'score',-python_score_ids(selected,sites),flush=True)
  elif group=='elite':
   vec=np.load(OUT/'dro40_best_-1.887566924.npy').astype(np.float32).reshape(6,40).T
   lookup={row.tobytes():i for i,row in enumerate(states)}
   selected=np.asarray([lookup[row.tobytes()] for row in vec],np.int32);iteration=0
  else:
   selected=np.load(OUT/'dro40_greedy_start.npy').astype(np.int32); iteration=0
  current=python_score_ids(selected,sites)
 occ,act,ac,lag,nz=_init(selected,sites); used=np.zeros(n,np.bool_); used[selected]=True
 cur,_=_score(lag,nz); current=cur; best=cur; bestids=selected.copy(); t0=time.perf_counter(); deadline=process_start+max(0.0,minutes*60-2.0)
 lastlog=0; lastcheckpoint=300; moves=0; accepted=0; sa_proposals=0; temp=.003; rng=np.random.default_rng(seed+20261123)
 while time.perf_counter()<deadline:
  t=time.perf_counter(); elapsed=t-process_start
  if elapsed-lastlog>=60:
   log_line(seed,group,elapsed,best,moves/max(1e-9,t-t0),temp,accepted/max(1,sa_proposals)); lastlog=elapsed
  # Do at least one ruin-and-recreate attempt before settling into swaps; avoid starting a long refill near the hard stop.
  if group=='elite' and (iteration==0 or (iteration-1)%200000==0) and deadline-time.perf_counter()>40:
   shortlist=rng.integers(0,n,size=2048,dtype=np.int32)
   v,ok=_ruin_once_candidates(sites,shortlist,selected,used,occ,act,ac,lag,nz,current)
   if ok: current=v
   moves+=1; iteration+=1
  elif iteration%2500==0 and n<500000 and deadline-time.perf_counter()>40:
   v,ok=_ruin_once(sites,selected,used,occ,act,ac,lag,nz,current)
   if ok: current=v
   moves+=1; iteration+=1
  else:
   if group=='elite':
    elapsed_now=time.perf_counter()-process_start; frac=min(1.0,elapsed_now/(minutes*60.0)); temp=max(.0003,.003*(.1**frac))
   current,a=_sa_batch(1000,sites,selected,used,occ,act,ac,lag,nz,current,temp,seed+iteration)
   moves+=1000; accepted+=a;sa_proposals+=1000; iteration+=1000
   now=_score(lag,nz)[0]
   if now>best+1e-15: best=now; bestids=selected.copy()
   if group!='elite':temp=max(.0002,temp*.999)
  now=_score(lag,nz)[0]
  if now>best+1e-15: best=now; bestids=selected.copy()
  elapsed=time.perf_counter()-process_start
  if elapsed>=lastcheckpoint:
   checkpoint(seed,bestids,-best,iteration,elapsed,states,group); lastcheckpoint+=300
 if lastlog<minutes*60: log_line(seed,group,time.perf_counter()-process_start,best,moves/max(1e-9,time.perf_counter()-t0),temp,accepted/max(1,sa_proposals))
 p=checkpoint(seed,bestids,-best,iteration,time.perf_counter()-process_start,states,group)
 vector=states[bestids].astype(np.float64).T.reshape(-1); official=float(U.fitness(vector)[0]); assert official==-best
 print('DONE',seed,'elapsed',round(time.perf_counter()-process_start,2),'best',-best,'official',official,'epochs',_score(*_init(bestids,sites)[3:])[1].tolist(),'source_counts',np.bincount(src[bestids],minlength=5).tolist(),'moves_per_sec',moves/max(1,time.perf_counter()-t0),'acceptance',accepted/max(1,sa_proposals),'temp',temp,'checkpoint',p,flush=True)

def validate(states,sites,sets=200,candidate_ids=None):
 rng=np.random.default_rng(5501); t0=time.perf_counter(); candidates=np.arange(len(states),dtype=np.int32) if candidate_ids is None else np.asarray(candidate_ids,np.int32); n=len(candidates)
 for k in range(sets):
  ids=rng.choice(candidates,40,replace=False).astype(np.int32)
  got=python_score_ids(ids,sites)
  x=states[ids].astype(np.float64).T.reshape(-1)
  want=float(U.fitness(x)[0])
  if -got!=want: raise AssertionError(f'official parity failed set={k} incremental={got:.17g} official={want:.17g}')
 print(f'OFFICIAL_PARITY {sets}/{sets} exact; seconds={time.perf_counter()-t0:.2f}',flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['validate','greedy','worker','bench'],required=True); ap.add_argument('--seed',type=int,default=0); ap.add_argument('--minutes',type=float,default=5.0); ap.add_argument('--group',choices=['current','expanded','fitted','elite','local','multicluster','targeted'],default='current'); a=argparse.ArgumentParser(); a.add_argument('--mode',choices=['validate','greedy','worker','bench'],required=True); a.add_argument('--seed',type=int,default=0); a.add_argument('--minutes',type=float,default=5.0); a.add_argument('--group',choices=['current','expanded','fitted','elite','local','multicluster','targeted'],default='current'); a=ap.parse_args()
 if a.mode=='worker':
  run_worker(a.seed,a.minutes,SCRIPT_START,a.group)
  raise SystemExit(0)
 st=time.perf_counter(); states,src,sites,newids=load_pool(a.group); print('POOL',len(states),'source counts',np.bincount(src,minlength=4).tolist(),'load_sec',time.perf_counter()-st,flush=True)
 if a.mode=='validate': validate(states,sites)
 elif a.mode=='greedy':
  # Greedy build hard-stops before 5 minutes including initialization/compilation.
  if time.perf_counter()-st>240: raise TimeoutError('setup consumed greedy time budget')
  ids=greedy_start(states,src,sites,seconds=min(240,300-(time.perf_counter()-st)))
  score=python_score_ids(ids,sites); old=np.load(OUT/'dro40_best_parallel.npy').reshape(6,40).T.astype(np.float32)
  # Retain the prior full vector if it is objectively better than the greedy construction.
  old_ids=[]; lookup={row.tobytes():i for i,row in enumerate(states)}
  for row in old: old_ids.append(lookup.get(row.tobytes(),-1))
  if min(old_ids)>=0 and python_score_ids(np.array(old_ids,np.int32),sites)>score: ids=np.asarray(old_ids,np.int32); score=python_score_ids(ids,sites)
  np.save(OUT/'dro40_greedy_start.npy',ids); print('GREEDY_DONE score',-score,'seconds',time.perf_counter()-st,flush=True)
 elif a.mode=='bench':
  ids=np.load(OUT/'dro40_greedy_start.npy'); used=np.zeros(len(states),np.bool_); used[ids]=True; occ,act,ac,lag,nz=_init(ids,sites); cur,_=_score(lag,nz); t0=time.perf_counter()
  cur,accepted=_sa_batch(20000,sites,ids,used,occ,act,ac,lag,nz,cur,.003,a.seed)
  dt=time.perf_counter()-t0; print('NUMBA_MOVES',20000,'seconds',dt,'moves_per_second',20000/dt,'accepted',accepted,flush=True)
