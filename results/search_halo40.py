import argparse,sys,time,os
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
import official_halo_40 as h
import search_dro40_numba as s
O=Path(__file__).parent;u=h.udp;SCRIPT_START=time.perf_counter()

def greedy_fresh(seed,states,sites,src):
 rng=np.random.default_rng(seed+20261125); groups=[np.flatnonzero(src==i) for i in range(3)]
 fit=groups[2]; take=min(20000,len(fit)); fids=rng.choice(fit,take,False) if take<len(fit) else fit
 cand=np.unique(np.concatenate([groups[0],groups[1],fids])).astype(np.int32)
 rng.shuffle(cand); sub=sites[cand];used=np.zeros(len(cand),bool);occ,act,ac,lag,nz=s.counts_make(); chosen=[]
 for j in range(40):
  cid,_=s._greedy_round(sub,used,occ,act,ac,lag,nz)
  if cid<0:raise RuntimeError('greedy shortlist exhausted')
  chosen.append(cand[cid])
 ids=np.asarray(chosen,np.int32);score,epochs=s._score(lag,nz);vec=states[ids].astype(float).T.reshape(-1)
 official=float(u.fitness(vec)[0]);assert official==-score
 print('GREEDY_START',seed,'shortlist',len(cand),'score',official,'epochs',epochs.tolist(),'sources',np.bincount(src[ids],minlength=3).tolist(),flush=True)
 return ids

def logline(path,seed,elapsed,best,temp,accepted,attempted,moves,dt):
 line=f'{time.strftime("%Y-%m-%d %H:%M:%S")} seed={seed} elapsed_min={elapsed/60:.2f} best={-best:.12f} temp={temp:.8g} acceptance={accepted/max(1,attempted):.6f} moves_per_sec={moves/max(dt,1e-9):.2f}\n'
 fd=os.open(path,os.O_APPEND|os.O_CREAT|os.O_WRONLY)
 try:os.write(fd,line.encode())
 finally:os.close(fd)
 print(line.rstrip(),flush=True)

def save_checkpoint(seed,ids,score,iteration,elapsed,states,runname):
 p=O/f'halo_{runname}_seed{seed}_best_{score:.9f}_{time.strftime("%Y%m%d_%H%M%S")}_{iteration}.npz'
 np.savez(p,selected=np.asarray(ids,np.int32),vector=states[ids].astype(float).T.reshape(-1),score=float(score),iteration=int(iteration),elapsed=float(elapsed))
 return p

def worker(seed,minutes,runname,resume=False):
 tproc=time.perf_counter();states=np.load(O/'halo_search_states_unique.npy');sites=np.load(O/'halo_search_sites_unique.npy');src=np.load(O/'halo_search_sources_unique.npy');n=len(states)
 # Warm both compiled update paths before the run clock is spent on optimization.
 di=np.arange(40,dtype=np.int32);ds=np.full((41,3,3),220,np.int16);du=np.zeros(41,bool);du[di]=True;oo,aa,ac,ll,nn=s._init(di,ds);s._ruin_once(ds,di,du,oo,aa,ac,ll,nn,s._score(ll,nn)[0]);s._ruin_once_candidates(ds,np.arange(41,dtype=np.int32),di,du,oo,aa,ac,ll,nn,s._score(ll,nn)[0])
 elapsed_offset=0.;iteration=0;cp=None
 if resume:
  import glob
  paths=glob.glob(str(O/f'halo_{runname}_seed{seed}_best_*.npz'))
  if paths:
   # Among equal best scores, resume from the checkpoint with the greatest
   # elapsed search time so continuation does not repeat already completed time.
   cp=min(paths,key=lambda p:(float(np.load(p)['score']),-float(np.load(p)['elapsed'])));z=np.load(cp);ids=z['selected'].astype(np.int32);iteration=int(z['iteration']);elapsed_offset=float(z['elapsed']);print('RESUME',seed,Path(cp).name,'score',float(z['score']),'elapsed',elapsed_offset,flush=True)
  else:ids=greedy_fresh(seed,states,sites,src)
 else:ids=greedy_fresh(seed,states,sites,src)
 occ,act,acount,lag,nz=s._init(ids,sites);used=np.zeros(n,bool);used[ids]=True;cur,_=s._score(lag,nz);best=cur;bestids=ids.copy()
 if resume and cp:
  checkpoint_score=float(np.load(cp)['score']);
  if abs(-cur-checkpoint_score)>1e-12:raise AssertionError(f'checkpoint/site score mismatch seed={seed}: {-cur} vs {checkpoint_score}')
  best=max(cur,-checkpoint_score);bestids=ids.copy()
 deadline=tproc+max(0.,minutes*60-elapsed_offset-2);temp=.003;accepted=attempted=moves=0;nextlog=(int(elapsed_offset//60)+1)*60;next_ruin=100000;nextcheckpoint=(int(elapsed_offset//300)+1)*300;last_s=time.perf_counter();rng=np.random.default_rng(seed+99017+iteration)
 while time.perf_counter()<deadline:
  elapsed=elapsed_offset+time.perf_counter()-tproc
  frac=min(1.0,elapsed/(minutes*60));temp=max(.0003,.003*(.1**frac))
  if moves>=next_ruin and deadline-time.perf_counter()>30:
   shortlist=rng.integers(0,n,size=2048,dtype=np.int32);cur,ok=s._ruin_once_candidates(sites,shortlist,ids,used,occ,act,acount,lag,nz,cur);moves+=1;iteration=moves;next_ruin+=100000
  else:
   cur,a=s._sa_batch(1000,sites,ids,used,occ,act,acount,lag,nz,cur,temp,seed+moves+1);moves+=1000;iteration=moves;accepted+=a;attempted+=1000
  now,_=s._score(lag,nz)
  if now>best+1e-15:best=now;bestids=ids.copy()
  elapsed=elapsed_offset+time.perf_counter()-tproc
  if elapsed>=nextlog:
   nowtime=time.perf_counter();logline(O/f'{runname}_log.txt',seed,elapsed,best,temp,accepted,attempted,moves,nowtime-last_s);last_s=nowtime;nextlog+=60
  if minutes>5 and elapsed>=nextcheckpoint:
   cpout=save_checkpoint(seed,bestids,-best,iteration,elapsed,states,runname);print('CHECKPOINT',seed,round(elapsed,1),-best,cpout.name,flush=True);nextcheckpoint+=300
 vector=states[bestids].astype(float).T.reshape(-1);official=float(u.fitness(vector)[0]);assert official==-best
 elapsed=elapsed_offset+time.perf_counter()-tproc
 occ,act,acount,lag,nz=s._init(bestids,sites);epochs=s._score(lag,nz)[1].tolist();mix=np.bincount(src[bestids],minlength=3).tolist();score=-best
 path=save_checkpoint(seed,bestids,score,iteration,elapsed,states,runname)
 logline(O/f'{runname}_log.txt',seed,elapsed,best,temp,accepted,attempted,moves,time.perf_counter()-last_s)
 print('DONE',seed,'score',official,'epochs',epochs,'sources',mix,'moves_per_sec',moves/max(1,time.perf_counter()-tproc),'acceptance',accepted/max(1,attempted),'temp',temp,'file',path.name,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--minutes',type=float,default=5);p.add_argument('--runname',default='quick');p.add_argument('--resume',action='store_true');a=p.parse_args();worker(a.seed,a.minutes,a.runname,a.resume)
