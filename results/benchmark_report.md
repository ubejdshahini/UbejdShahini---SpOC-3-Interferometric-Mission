# Interferometric Mission Benchmark Report

- **Project:** UbejdShahini---SpOC-3-Interferometric-Mission
- **Work started:** 2026-11-18 20:46:49 +01:00, read from the computer clock
- **Machine:** AMD Ryzen 5 7535HS, 12 threads (user supplied)
- **Python:** 3.11.17
- **PyGMO:** 2.19.7
- **heyoka:** 3.2.0
- **Conda environment:** `spoc3`

## Decision log

- **2026-11-18 20:46:49 +01:00 - Eight algorithms:** Used `sade`, `de1220`, `de`, `pso`, `cmaes`, `sga`, `abc`, and `gwo` as requested to compare several evolutionary optimizer families on the same objective.
- **2026-11-18 20:46:49 +01:00 - Two stages:** Stage 1 screens all eight algorithms; Stage 2 will allocate more evaluations and seeds to the top three. Stage 2 requires user approval and has not started.
- **2026-11-18 20:46:49 +01:00 - Five workers:** Chosen for concurrent jobs on the supplied 6-core/12-thread system, leaving capacity for the OS and coordination.
- **2026-11-18 20:46:49 +01:00 - Timing estimate:** The user supplied a timing figure of 5.3 ms/evaluation. Stage 1 has 800,000 requested evaluations, giving 70.7 minutes on one worker and an idealized 14.1 minutes with five workers. The measured `explore.py` timing on 2026-11-18 was 21.5 ms/evaluation (50 samples), showing that the supplied estimate does not describe the observed random-sampling run. Stage 1 did not complete, so no full-stage runtime was measured.

## Configuration

### Stage 1

- **ALGOS:** `sade`, `de1220`, `de`, `pso`, `cmaes`, `sga`, `abc`, `gwo`
- **SEEDS:** `range(5)`
- **BUDGET:** 20,000 evaluations per job
- **Workers:** 5
- **Started:** 2026-11-18 20:53:41 +01:00
- **Status:** Interrupted at the user's request before completion. The five workers were confirmed stopped by 2026-11-18 22:22:02 +01:00; the exact process exit time was not captured. Elapsed time at that observation was 1 hour 28 minutes 21 seconds.

### Stage 2

- **ALGOS:** Top 3 from Stage 1
- **SEEDS:** `range(10)`
- **BUDGET:** 50,000 evaluations per job
- **Workers:** 5
- **Status:** Not started; awaiting Stage 1 completion and user approval.

## Stage 1 partial results

The log contains 20 of 40 completed jobs. Each completed job used exactly 20,000 evaluations. The best logged objective was `-0.02040816`. Per-algorithm statistics below cover only these five completed jobs per algorithm; Stage 1 is incomplete.

| Algorithm | Best | Mean | Std. dev. |
|---|---:|---:|---:|
| sade | -0.02040816 | -0.02040816 | 0.00000000 |
| de1220 | -0.02040816 | -0.01768707 | 0.00544218 |
| de | -0.02040816 | -0.02040816 | 0.00000000 |
| pso | -0.02040816 | -0.00952381 | 0.00544218 |

The 20 recorded job values comprise thirteen `-0.02040816` results and seven `-0.00680272` results. All four completed algorithms reached the same best value, `-0.02040816` (9/441), though their individual seeds did not all match.

## Diagnosis and fixes

- The run had completed the five seeds each for `sade`, `de1220`, `de`, and `pso`. The five active jobs when stopped were `cmaes` seeds 0 through 4; no later algorithm had logged a completion.
- A bounded CMA-ES probe reproduced the failure: the initial population of 50 had only one unique fitness, `-0.0`; one `evolve()` call returned immediately with the evaluation count unchanged at 50. PyGMO reports CMA-ES default stopping tolerances `ftol=1e-6`, `xtol=1e-6`. The flat initial fitness and immediate stop are consistent with CMA-ES stopping on its convergence criteria. The old outer loop then called `evolve()` repeatedly without any evaluation progress, so the job never left the loop.
- Updated `benchmark.py` to break when an `evolve()` call does not increase the evaluation count, use one generation per evolve call so the 15-minute deadline is checked at each generation, and report cut-short jobs with reason, evaluation count, objective, and elapsed time. Only full-budget jobs contribute to comparison statistics or the saved best solution.
- Confirmed the guard with short single-job probes: `sade` used exactly 500 evaluations; `cmaes` returned `no_eval_progress` after its initial 50 evaluations (0.064 seconds for the job) instead of spinning. No Stage 1 restart was made.
- The first smoke-test run completed but its plot raised a Matplotlib `labels` argument error. The code was changed to `tick_labels`; the rerun completed and created its plot.

## Objective and solution checks

The problem has 30 variables: 15 initial position coordinates bounded by `[-1, 1]` and 15 velocity coordinates bounded by `[-10, 10]`. The grid is 11 by 11. The objective projects in-grid satellites onto XY, XZ, and YZ planes, counts nonzero autocorrelation cells, sums the three fill factors at each observation, and returns the negative of the smallest sum across the three observation times. The fill factors are discrete multiples of `1/441` because each autocorrelation has shape 21 by 21.

| Saved solution | Objective | Time | Satellites inside | XY fill | XZ fill | YZ fill |
|---|---:|---:|---:|---:|---:|---:|
| `results/best_x.npy` (from `solve.py`) | -0.00680272 | 1 | 5 | 0.04761905 | 0.04761905 | 0.04761905 |
| | | 2 | 1 | 0.00226757 | 0.00226757 | 0.00226757 |
| | | 3 | 1 | 0.00226757 | 0.00226757 | 0.00226757 |
| `results/best_x_benchmark.npy` (500-evaluation smoke test) | -0.00680272 | 1 | 5 | 0.02040816 | 0.03854875 | 0.04761905 |
| | | 2 | 1 | 0.00226757 | 0.00226757 | 0.00226757 |
| | | 3 | 1 | 0.00226757 | 0.00226757 | 0.00226757 |

The Stage 1 champion vector was not saved: the script writes it only after all jobs finish. `results/best_x_benchmark.npy` is from the small smoke test, not Stage 1.

The `explore.py` run used 50 random samples with seed 0. It reported best `-0.0000`, mean `0.0000`, and 0.0215 seconds/evaluation; all 50 scores were exactly zero. For the same samples, all five satellites were inside at time 1, none were inside at time 2, and 48 of 50 samples had none inside at time 3. This explains why random sampling is flat at zero: the minimum-over-time objective sees an empty formation at the middle observation. The optimized saved solutions keep one satellite inside at times 2 and 3. The common `-0.02040816` Stage 1 best is a discrete plateau value; its vector is unavailable because Stage 1 was interrupted before saving.

## Final conclusion

Stage 1 is incomplete, so there is no final winning algorithm or Stage 1 best solution file. The current `results/best_x_benchmark.npy` is only the smoke-test solution. Stage 2 has not started and remains pending approval.
