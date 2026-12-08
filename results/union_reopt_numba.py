import sys,time,glob
from pathlib import Path
import numpy as np
sys.path.insert(0,'results')
import search_dro40_numba as s
import official_dro_40 as esa
OUT=Path('results')

def best_checkpoint(seed):
 paths=glob.glob(str(OUT/f'dro40_search_seed{seed}_best_*.npz'))
 vals=[]
 for p in paths:
  z=np.load(p); vals.append((float(z['score']),p,z['selected'].copy()))
 return min(vals,key=lambda q:q[0])

def run(seed,minutes=3):
 tproc=time.perf_counter(); fullstates,src,fullsites,newids=s.load_pool('expanded')
 union=np.load(OUT/'dro40_union_ids.npy').astype(np.int32)
 # Include the exact best one-swap candidate from the complete pool scan.
 union=np.unique(np.r_[union,403443]).astype(np.int32)
 states=fullstates[union]; sites=fullsites[union]; source=src[union]
 remap={int(old):i for i,old in enumerate(union)}
 val,path,oldids=best_checkpoint(seed); selected=np.array([remap[int(i)] for i in oldids],np.int32)
 occ,act,ac,lag,nz=s._init(selected,sites); used=np.zeros(len(union),bool);used[selected]=True
 current,_=s._score(lag,nz);best=current;bestids=selected.copy();temp=.003; moves=0;accepted=0;sa_props=0;iteration=0
 start=time.perf_counter(); deadline=tproc+minutes*60-2; nextlog=60
 print('UNION_START',seed,'pool',len(union),'from',Path(path).name,'score',-best,flush=True)
 while time.perf_counter()<deadline:
  elapsed=time.perf_counter()-tproc
  if elapsed>=nextlog:
   print('MIN',seed,round(elapsed/60,2),'score',-best,'moves_s',round(moves/max(1,elapsed-start),1),'temp',temp,'acceptance',round(accepted/max(1,sa_props),4),flush=True);nextlog+=60
  if iteration%2500==0 and deadline-time.perf_counter()>35:
   current,ok=s._ruin_once(sites,selected,used,occ,act,ac,lag,nz,current);moves+=1;iteration+=1
  else:
   current,a=s._sa_batch(1000,sites,selected,used,occ,act,ac,lag,nz,current,temp,seed+iteration)
   accepted+=a;sa_props+=1000;moves+=1000;iteration+=1000;temp=max(.0002,temp*.999)
  val,_=s._score(lag,nz)
  if val>best+1e-15:best=val;bestids=selected.copy()
 vector=states[bestids].astype(np.float64).T.reshape(-1)
 official=float(esa.udp.fitness(vector)[0]);assert official==-best,(official,-best)
 counts=np.bincount(source[bestids],minlength=4).tolist();out=OUT/f'dro40_union_seed{seed}_best_{official:.9f}.npz'
 np.savez(out,vector=vector,selected=union[bestids],objective=official,source_counts=counts)
 print('UNION_DONE',seed,'elapsed',round(time.perf_counter()-tproc,2),'score',official,'epoch',s._score(lag,nz)[1].tolist(),'source',counts,'moves',moves,'acceptance',accepted/max(1,sa_props),'temp',temp,'file',out.name,flush=True)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--minutes',type=float,default=3);a=p.parse_args();run(a.seed,a.minutes)
