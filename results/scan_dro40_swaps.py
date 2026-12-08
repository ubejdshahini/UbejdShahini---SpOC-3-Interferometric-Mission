import sys,time,argparse
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0,str(Path(__file__).parent))
import search_dro40_numba as s
OUT=Path(__file__).parent

@njit(cache=True)
def scan(sites,ids,occ,act,ac,lag,nz,start,end):
 cur,_=s._score(lag,nz); bg=0.0; bc=-1; bs=-1; checked=0
 for cid in range(start,end):
  inside=False
  for j in range(40):
   if ids[j]==cid: inside=True; break
  if inside: continue
  for slot in range(40):
   old=ids[slot]; s._apply(sites[old],-1,occ,act,ac,lag,nz); s._apply(sites[cid],1,occ,act,ac,lag,nz)
   v,_=s._score(lag,nz); gain=v-cur
   if gain>bg+1e-15: bg=gain;bc=cid;bs=slot
   s._apply(sites[cid],-1,occ,act,ac,lag,nz); s._apply(sites[old],1,occ,act,ac,lag,nz)
  checked+=1
 return bg,bc,bs,checked,cid+1

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);p.add_argument('--workers',type=int,default=5);p.add_argument('--minutes',type=float,default=12);a=p.parse_args()
 starttime=time.perf_counter();states,src,sites,_=s.load_pool('fitted')
 vec=np.load(OUT/'dro40_best_-1.887566924.npy').astype(np.float32).reshape(6,40).T; lookup={r.tobytes():i for i,r in enumerate(states)}; ids=np.array([lookup[r.tobytes()] for r in vec],np.int32)
 occ,act,ac,lag,nz=s._init(ids,sites); n=len(states); lo=n*a.worker//a.workers; hi=n*(a.worker+1)//a.workers
 t=time.perf_counter(); result=scan(sites,ids.copy(),occ,act,ac,lag,nz,lo,hi)
 np.savez(OUT/f'swap_scan_{a.worker}.npz',gain=result[0],candidate=result[1],slot=result[2],checked=result[3],nextid=result[4],start=lo,end=hi,elapsed=time.perf_counter()-t,score=-s._score(*s._init(ids,sites)[3:])[0])
 print('SCAN_DONE',a.worker,'range',lo,hi,'gain',result[0],'candidate',result[1],'slot',result[2],'checked',result[3],'nextid',result[4],'seconds',time.perf_counter()-t,flush=True)
