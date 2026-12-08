import sys, time, os, argparse, glob, tempfile
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0,str(Path(__file__).parent))
import official_halo_40 as h
import search_dro40_numba as s
O=Path(__file__).parent; U=h.udp; DEN=1681

@njit
def metrics(lag,nz,tie):
    counts=np.empty(3,np.int64)
    for e in range(3):
        counts[e]=nz[e,0]+nz[e,1]+nz[e,2]
    low=min(counts[0],counts[1],counts[2])
    if not tie:return low,0
    # Sum of two weakest epochs, integer cell-count units.
    total=counts[0]+counts[1]+counts[2]; high=max(counts[0],counts[1],counts[2])
    return low,total-high

@njit
def eqprior(a,n,x):
    for i in range(n):
        if a[i]==x:return True
    return False

@njit
def propose(sites,ids,used,occ,act,ac,lag,nz,best_cells,best_tie,temp,seed,tie):
    np.random.seed(seed); r=np.random.random(); k=1 if r<.60 else (2 if r<.85 else 3)
    slots=np.empty(k,np.int32); repl=np.empty(k,np.int32); n=len(sites)
    for j in range(k):
        slots[j]=np.random.randint(0,40)
        while eqprior(slots,j,slots[j]):slots[j]=np.random.randint(0,40)
        repl[j]=np.random.randint(0,n);tries=0
        while used[repl[j]] or eqprior(repl,j,repl[j]):
            repl[j]=np.random.randint(0,n);tries+=1
            if tries>10000:return best_cells,best_tie,False
    for j in range(k):s._apply(sites[ids[slots[j]]],-1,occ,act,ac,lag,nz);used[ids[slots[j]]]=False
    for j in range(k):s._apply(sites[repl[j]],1,occ,act,ac,lag,nz);used[repl[j]]=True
    c,t=metrics(lag,nz,tie); d=(c-best_cells)+(t-best_tie)*.15 if tie else c-best_cells
    # Temperature is normalized fill score: one cell == 1/1681.
    accept=d>=0 or np.random.random()<np.exp((d/DEN)/max(temp,1e-12))
    if accept:
        for j in range(k):ids[slots[j]]=repl[j]
        return c,t,True
    for j in range(k):s._apply(sites[repl[j]],-1,occ,act,ac,lag,nz);used[repl[j]]=False
    for j in range(k):s._apply(sites[ids[slots[j]]],1,occ,act,ac,lag,nz);used[ids[slots[j]]]=True
    return best_cells,best_tie,False

def better(c,t,bc,bt,tie):return c>bc or (tie and c==bc and t>bt)
def cp_paths(name,seed):return glob.glob(str(O/f'{name}_seed{seed}_best_*.npz'))
def atomic_checkpoint(name,seed,states,ids,c,t,elapsed,iteration,tie):
    final=O/f'{name}_seed{seed}_best_{c}_{t}_{int(elapsed*10)}.npz'
    fd,tmp=tempfile.mkstemp(prefix=f'.{name}_seed{seed}_',suffix='.tmp',dir=O);os.close(fd)
    try:
        with open(tmp,'wb') as f:np.savez(f,selected=ids,vector=states[ids].astype(float).T.reshape(-1),cells=int(c),tie_cells=int(t),score=-c/DEN,elapsed=float(elapsed),iteration=int(iteration),tiebreak=bool(tie))
        os.replace(tmp,final)
    except: 
        if os.path.exists(tmp):os.remove(tmp)
        raise
    return final

def log(path,seed,elapsed,score,pps,accepted,props,temp,tie,lastimp):
    line=(f'{time.strftime("%Y-%m-%d %H:%M:%S")} seed={seed} elapsed_min={elapsed/60:.2f} best={score:.12f} '
          f'proposals_per_sec={pps:.2f} accepted_moves={accepted} proposals={props} acceptance={accepted/max(props,1):.6f} '
          f'temp={temp:.8g} tiebreak_cells={tie} last_improvement_min={lastimp/60:.2f}\n')
    with open(path,'a',encoding='utf-8') as f:f.write(line);f.flush();os.fsync(f.fileno())

def log_path(name,seed):
    return O/(f'halo_v2_log_seed{seed}.txt' if name.startswith('halo_v2') else f'{name}_log.txt')

def run(seed,minutes,name,tie=False,poolfile='halo_search_states_unique.npy',start_npz=None,resume=False,cpsec=300):
    states=np.load(O/poolfile);sites=np.load(O/'halo_search_sites_unique.npy');n=len(states);old=None;elapsed0=0.
    if resume:
        paths=cp_paths(name,seed)
        if paths:old=max((np.load(p) for p in paths),key=lambda z:(int(z['cells']),int(z['tie_cells']) if tie else 0))
    if old is not None:
        ids=old['selected'].astype(np.int32);elapsed0=float(old['elapsed'])
    elif start_npz:ids=np.load(start_npz)['selected'].astype(np.int32)
    else:ids=np.random.default_rng(seed+9001).choice(n,40,False).astype(np.int32)
    if len(np.unique(ids))!=40:raise ValueError('start set is not 40 unique IDs')
    used=np.zeros(n,bool);used[ids]=True;occ,act,ac,lag,nz=s._init(ids,sites);c,t=metrics(lag,nz,tie)
    vec=states[ids].astype(float).T.reshape(-1);official=float(U.fitness(vec)[0]);assert abs(-c/DEN-official)<1e-12 and round(abs(official)*DEN)==c,(official,c/DEN,c)
    if old is not None:
        assert c==int(old['cells']) and (not tie or t==int(old['tie_cells']))
        old_official=float(U.fitness(old['vector'])[0]);assert abs(float(old['score'])-old_official)<1e-12 and round(abs(old_official)*DEN)==int(old['cells'])
    bc,bt=c,t;bestids=ids.copy();props=accepted=0;lastimp=0.;start=time.perf_counter();lastlog=start;lastcp=0.;temp=.001;elapsed=0.
    # Compile move updater before timed loop.
    did=ids.copy();du=used.copy();oo,aa,ac0,ll,nn=s._init(did,sites);dc,dt=metrics(ll,nn,tie);propose(sites,did,du,oo,aa,ac0,ll,nn,dc,dt,.001,seed+3,tie)
    log(log_path(name,seed),seed,0.,-bc/DEN,0.,0,0,temp,bt,0.)
    while time.perf_counter()-start < minutes*60-2:
        elapsed=time.perf_counter()-start;frac=elapsed/max(minutes*60,1);temp=max(.0003,.001*(.3**frac))
        nc,nt,ok=propose(sites,ids,used,occ,act,ac,lag,nz,c,t,temp,seed+props+17,tie);props+=1;accepted+=int(ok);c,t=nc,nt
        if better(c,t,bc,bt,tie):bc,bt=c,t;bestids=ids.copy();lastimp=elapsed
        now=time.perf_counter();elapsed=now-start
        if now-lastlog>=60:
            log(log_path(name,seed),seed,elapsed,-bc/DEN,props/max(now-start,1e-9),accepted,props,temp,bt,lastimp);lastlog=now
        if elapsed-lastcp>=cpsec:
            paths=cp_paths(name,seed)
            oldkey=max(((int(np.load(p)['cells']),int(np.load(p)['tie_cells']) if tie else 0) for p in paths),default=(-1,-1))
            if better(bc,bt,*oldkey,tie) or (bc,bt)==oldkey:
                if better(bc,bt,*oldkey,tie):atomic_checkpoint(name,seed,states,bestids,bc,bt,elapsed,props,tie)
            lastcp=elapsed
    elapsed=time.perf_counter()-start
    official=float(U.fitness(states[bestids].astype(float).T.reshape(-1))[0]);assert abs(-bc/DEN-official)<1e-12 and round(abs(official)*DEN)==bc
    paths=cp_paths(name,seed);oldkey=max(((int(np.load(p)['cells']),int(np.load(p)['tie_cells']) if tie else 0) for p in paths),default=(-1,-1))
    if better(bc,bt,*oldkey,tie) or not paths:out=atomic_checkpoint(name,seed,states,bestids,bc,bt,elapsed,props,tie)
    else:out=max(paths,key=lambda p:(int(np.load(p)['cells']),int(np.load(p)['tie_cells']) if tie else 0))
    log(log_path(name,seed),seed,elapsed,-bc/DEN,props/max(elapsed,1e-9),accepted,props,temp,bt,lastimp)
    return dict(seed=seed,score=official,cells=bc,tie_cells=bt,accepted=accepted,proposals=props,pps=props/max(elapsed,1e-9),last_improve_min=lastimp/60,file=Path(out).name)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--minutes',type=float,default=2);p.add_argument('--runname',default='halo_v2_smoke');p.add_argument('--tiebreak',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--start-npz');p.add_argument('--poolfile',default='halo_search_states_unique.npy');p.add_argument('--checkpoint-sec',type=float,default=300);a=p.parse_args();print('RESULT',run(a.seed,a.minutes,a.runname,a.tiebreak,a.poolfile,a.start_npz,a.resume,a.checkpoint_sec),flush=True)
