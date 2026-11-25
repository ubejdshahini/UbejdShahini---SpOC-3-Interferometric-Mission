import glob,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import official_halo_40 as h
DEN=1681
best=None
for p in glob.glob(str(Path(__file__).parent/'halo*_seed*_best_*.npz')):
 try:
  z=np.load(p); v=z['vector']; score=float(h.udp.fitness(v)[0]); cells=round(abs(score)*DEN)
  if best is None or cells>best[0]:best=(cells,score,p,v)
 except Exception as e: print('SKIP',p,str(e))
if best is None: raise SystemExit('No Halo checkpoint found')
cells,score,p,v=best
assert abs(float(h.udp.fitness(v)[0])-score)<1e-12
print('best_integer_weakest_epoch_cells',cells)
print('official_score',score)
print('checkpoint',p)
