# HANDOFF: SpOC 3 Interferometric Mission (written 2026-11-25)

## Goal
Solve all 3 levels of the ESA SpOC 3 Interferometric Mission. The professor wants
top 3 on the ESA leaderboard for each level. Deadline: 8 December 2026.
Course: Algorithm Design and Analysis.

## Best verified scores (official evaluators, exact)
| Level | Score | Vector file |
|---|---|---|
| Beginner (DRO, 5 sat, 11x11) | -0.142857142857143 (63/441, the maximum) | results/best_x_robust.npy |
| DRO 40 sat, 21x21 | -1.887566924449732 | results/dro40_best_-1.887566924.npy |
| Halo 40 sat, 21x21 | -1.580606781677573 | results/halo_halo30_seed3_best_-1.580606782_20261123_221652_98859970.npz |
Full-precision copies (JSON and TXT, with README): results/final/
Leaderboard (screenshots): DRO top 3 = -1.923, -1.922, -1.92 (4th -1.915, 5th -1.911,
6th -1.738). Halo top 3 = -1.596, -1.595, -1.57 (4th -1.568).
Gap: DRO 0.032 to 3rd place; Halo is already above 3rd, 0.0144 short of 2nd.
Ceiling for 40 satellites: -2.7858 = -3*1561/1681 (probably not reachable).

## Objective
-min over the 3 epochs of (sum over planes XY, XZ, YZ of filled lag cells / total
cells). Grid 21x21 gives 41x41 = 1681 lag cells. Positions at epochs 2 and 3 are
divided by 1.23 before the grid crop. Decision vector: all x, then all y, all z,
vx, vy, vz (length 6N). Positions are linear in the initial state (fixed STMs).
Official evaluators (unchanged): results/esa_evaluation.py (Beginner),
results/official_dro_40.py, results/official_halo_40.py.

## Key scripts
- benchmark.py: PyGMO benchmark (Beginner). SGA reached the maximum in 5/5 seeds.
- results/search_dro40_numba.py: validated numba incremental-fitness search (DRO).
- results/search_halo40.py: validated Halo search.
- results/search_halo_v2.py: multi-satellite swaps, --tiebreak, atomic checkpoints,
  resume. Parity test 200/200 passed; resume test passed. Not yet used in a long run.
- results/run_halo_v2.ps1 and results/verify_halo_best.py: written by the previous
  agent but NEVER TESTED. Do a 30-second dry run before trusting them.
- results/build_halo_pool.py, compress_halo_pool.py: Halo pool building.

## What worked
- Near-neutral seeding from the monodromy matrix (null direction of Phi(T)-I).
- Incremental fitness with numba (about 1,163x faster than NumPy). Exact match to
  the official evaluators on 200/200 random sets.
- Fitted-PCA sampling pool: in-grid yield 0.034% -> 10.5% (DRO), 9.15% Halo (1.83M
  candidates). This gave the big jumps (DRO -1.85 -> -1.8876, Halo -> -1.5806).

## What did not help
- More run time on the same pool: plateaus within about 20 minutes.
- Elite refit rounds on DRO (gain 0), reheat and 2-4 satellite moves on DRO (none),
  union of seed checkpoints (-1.853). DE-family algorithms stalled on Beginner;
  CMA-ES stops early on flat starts.

## Open ideas (not tried yet)
1. Local perturbation pool: perturb elite satellites' 6D states at several scales.
2. Multi-cluster sampling (k-means 5-20 Gaussians) instead of one PCA ellipsoid.
3. Targeted filling: build candidates that land in the still-empty lag cells of the
   weakest epoch (derive the state from cells at 2 epochs, check the third).
4. Partial pool (in-grid at only 2 of 3 times). More seeds (seed spread about 0.02).

## Pitfalls
- GitHub rejects files over 100 MB: never commit *pool*.npy files.
  Branch new-branch is pushed. Never push branch backup-before-fix (holds a 114 MB file).
- Use integer cell counts for decisions, floats only for display; verify with
  abs(diff) < 1e-12 plus round(abs(score)*1681).
- Earlier agents stopped because of a "10-minute rule". Say explicitly how long a run
  may take, run it in the background with flushed logs, and check the logs.
- VS Code git output opens a pager: press q to leave it.
- Unknown: whether the ESA platform still accepts submissions, and how the professor
  counts rank (threshold or live rank).

## Environment
Conda env spoc3: heyoka 3.2.0, pygmo 2.19.7, numpy 1.26.4, numba 0.68.1.
Ryzen 5 7535HS (12 threads): use 5 workers and OMP_NUM_THREADS=1, MKL_NUM_THREADS=1.
Evaluation is about 5 ms per candidate with the official code.

## Status
No run is active. The 90-minute Halo v2 run was NOT started.
## Launcher and verifier handoff (2026-12-03)

The 90-minute Halo v2 run is **NOT STARTED**. The launcher was tested in its 30-second dry-run mode: it launched all five workers, wrote one flushed startup line per seed, had empty stderr files, and stopped all workers. The `spoc3` environment Python path is selected from `CONDA_PREFIX` (with this machine's environment path as fallback). The verifier was run successfully and selected the prior best checkpoint at 2,657 weakest-epoch cells, official score -1.5806067816775728.

To start from an activated `spoc3` PowerShell terminal in the repository root:

```powershell
.\results\run_halo_v2.ps1
```

Seeds 0 and 1 start from their best legacy checkpoints on the existing pool unless a v2 checkpoint exists to resume. Seeds 2 and 3 start fresh; seed 4 starts fresh with `--tiebreak`. The elite PCA refit was skipped as requested; the existing validated Halo site-signature pool is used. Each worker writes flushed metrics to `results/halo_v2_log_seed<N>.txt`, checkpoints every five minutes using atomic writes and strict integer-cell improvement, and can resume from its v2 checkpoints. The launcher monitors scores and stops the workers if every seed has been flat for 20 minutes.

After the run, verify the best checkpoint with:

```powershell
python .\results\verify_halo_best.py
```

The launcher dry run and verifier are confirmed working. Search v2's earlier parity/resume smoke checks are documented above; the full requested plain/tiebreak smoke matrix was not completed before this handoff. The long run remains user-started and must not be assumed to have run.
