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

## Follow-up investigation (2026-11-19 18:38 +01:00)

- Fitness confirmation: `fitness_impl` returns `[-min(fill_factor)]`, so it maximizes the worst of the three per-time sums. It propagates `dx0 * 1e-4` with each STM and divides the result by `1e-4` before scoring. At `t=0` positions are cropped outside `[-1,1]`; at later observations they are first divided by `1.23`, then cropped. Thus the later raw relative positions can extend to about `Â±1.23` before cropping. Grid indices are formed by scaling positions by `grid_size/2`, shifting by `int(grid_size/2)`, then converting to integers.
- Decision bounds are dimensionless CR3BP relative coordinates: position genes `[-1,1]` become initial offsets `[-1e-4,1e-4]` in normalized length units; velocity genes `[-10,10]` become `[-1e-3,1e-3]` in normalized velocity units. The implementation applies the same `1e-4` factor to all six state components and reverses it after propagation. In physical units, these correspond to the CR3BP characteristic length/time scales.
- For the mothership orbit with period `T=5.3810363394`, the STM monodromy matrix is the final matrix in `self.stms` (the initial STM at time zero is identity). Its eigenvalues are `1Â±1.0114e-5 i`, `0.565100Â±0.825022 i`, and `-0.393126Â±0.919484 i`. The smallest singular value of `Phi(T)-I` is numerically zero; a corresponding unit right singular direction is approximately `[0, 0.219933, 0, 0.975515, 0, 0]` (state order x,y,z,vx,vy,vz), with the other singular values starting at `0.5399`. The near-unit eigenpair has residual norm about `1.01e-5`.
- Seeded 200-sample quick comparison (RNG seed 20261119): each near-neutral satellite state was sampled as a combination of the real and imaginary parts of the near-unit eigenvector, then scaled to satisfy initial position/velocity bounds. All five satellites remained in-grid at all three observations in all 200 cases (mean 5/5); objective best/mean/median were `-0.08390023 / -0.05521542 / -0.05215420`. For 200 plain uniform samples over the decision bounds, mean all-time survivors was `0/5`; mean in-grid counts by observation were `5.00, 0.015, 0.025`. All objectives were zero (best/mean/median `0 / 0 / 0`).
- This was a short investigation only; Stage 1 was not restarted and Stage 2 was not run.




## Seeded-population quick benchmark (2026-11-19 19:15 +01:00)

- Population initialization now samples five independent satellite states from the near-neutral Floquet eigenspace. For each satellite, draw two independent N(0,1) coefficients for the real and imaginary parts of the eigenvector whose eigenvalue is closest to 1. Multiply the resulting state by min(0.85/max(abs(position)), 9.5/max(abs(velocity))) and then by U(0.25, 0.85). This bounds initial position genes by +/-0.85 and velocity genes by +/-9.5. A NumPy generator seeded by the job seed makes the population reproducible; candidates are added with PyGMO population.push_back.
- CMA-ES with its default sigma0=0.5 made one generation from the seeded population, then encountered a flat all-zero population and stopped with no evaluation progress at 100 evaluations. Probes of sigma0 values found 0.001 retained objective diversity and improvement. The no-progress guard and 15-minute per-job limit remain active; CMA-ES now uses sigma0=0.001.
- Requested quick run: BUDGET=5000, seeds 0 and 1, algorithms sade and cmaes. All four jobs completed the full budget. Best by algorithm: sade -0.08843537 (seed 0; mean -0.08616780); cmaes -0.11564626 (seed 1; mean -0.11337868). No full run was started.
- With five satellites, each projected autocorrelation has at most 5*4+1=21 nonzero lag cells: at most 20 ordered off-diagonal pairs plus the central zero-lag cell. Thus a per-time upper bound on summed fill is 3*21/441, and the objective lower bound is -63/441 = -0.14285714. This is an upper bound on achievable fill, not proof it is simultaneously attained across all three projections and times. The existing results/best_x.npy evaluates to -0.00680272 (5, 1, and 1 satellites in-grid at the three observations), far from this bound.


## Stage 2 seeded benchmark (2026-11-19 19:41 +0100)

- Configuration: algorithms=sade, de1220, de, pso, cmaes_s0.001, cmaes_s0.01, cmaes_s0.1, sga, abc, gwo; seeds=[0, 1, 2, 3, 4]; budget=50000; workers=5; initialization=near-neutral.
- Runtime planning estimate: 2500000 evaluations at 5 ms each across 5 ideal workers = 41.7 minutes.
- Resumable results are recorded per job in results/stage2_jobs.csv; the benchmark log is results/benchmark_log.txt.
- Best-vector verification: saved only after a full-budget job; saved objective=-0.142857142857; reevaluated objective=-0.142857142857.
- Boxplot: results/benchmark_boxplot.png. Overall elapsed: approximately 16.3 minutes including the interrupted first pass and resume (the final resumed invocation took 3.69 minutes).

| Algorithm | Best | Mean | Std. dev. | Full jobs |
|---|---:|---:|---:|---:|
| sga | -0.14285714 | -0.14285714 | 0.00000000 | 5 |
| de | -0.11564626 | -0.11564626 | 0.00000000 | 5 |
| de1220 | -0.11564626 | -0.11564626 | 0.00000000 | 5 |
| sade | -0.11564626 | -0.11564626 | 0.00000000 | 5 |
| pso | -0.11111111 | -0.10748299 | 0.00181406 | 5 |
| abc | -0.09297052 | -0.09115646 | 0.00222176 | 5 |
| gwo | -0.08390023 | -0.07755102 | 0.00462496 | 5 |
| cmaes_s0.001 | n/a | n/a | n/a | 0 |
| cmaes_s0.01 | n/a | n/a | n/a | 0 |
| cmaes_s0.1 | n/a | n/a | n/a | 0 |

- Cut-short jobs: 15. They remain resumable and are excluded from statistics.

- The 200-sample six-component random-seed probe drew six independent U(-1, 1) gene components per satellite and multiplied each state by a shared U(0.01, 0.1) amplitude. It averaged 2.355 of 5 satellites in-grid at all three observations; mean in-grid counts by observation were 5.000, 4.060, and 2.715. No sample retained all five at every observation, so this seed type was rejected and the run used only near-neutral samples.
- ABC uses a 16-member seeded population because one bee-colony generation evaluates 2*population_size candidates. Starting at 16 and using 1,562 generations gives exactly 50,000 evaluations. A one-generation probe confirmed the 32-evaluation increment.
- SGA reached -0.14285714, equal to the -63/441 theoretical lower bound, confirming this bound is attainable for the objective. The saved full-budget champion was re-evaluated with a matching objective.
- The resumable CSV contains 35 distinct full-budget jobs and 15 distinct cut-short CMA-ES jobs. The initial interrupted pass and resumed pass each record the cut-short CMA-ES attempts, so there are 30 cut-short attempt rows.



## Independent ESA validation (2026-11-19 21:40 +0100)

- Downloaded the official ESA evaluation source unchanged to results/esa_evaluation.py.
- Evaluated results/best_x_benchmark.npy with ESA's udp.fitness: -0.142857142857143. The project evaluator returns the same value; difference is 0.
- Robustness check used RNG seed 20261119 and independent Gaussian noise per gene, with standard deviation equal to relative_noise times that gene's decision-bound scale (1 for each position gene, 10 for each velocity gene); perturbed values were not clipped. Score-preservation means equality to the baseline within 1e-12.
- Relative noise 1e-6: 0/100 preserved the score; perturbed-score range -0.13378685 to -0.09297052.
- Relative noise 1e-4: 0/100 preserved the score; perturbed-score range -0.13378685 to -0.07936508.
- Saved the XY, XZ, and YZ satellite projections for all three observation times, with the scored grid shown, to results/esa_best_solution_grid.png.
\n\n## Fragility diagnosis (2026-11-19 21:51 +0100)

- Re-evaluated results/best_x_benchmark.npy with the unchanged ESA evaluator: -0.142857142857143.
- Noise used independent standard-normal perturbations, scaled by the relative level times each gene's bound scale (1 for 15 position genes, 10 for 15 velocity genes); no clipping. Each score-preservation fraction is out of 100 using a 1e-12 equality tolerance. RNG seed: 20261119.

| Relative noise | All genes | Positions only | Velocities only |
|---:|---:|---:|---:|
| 1e-09 | 4/100 | 0/100 | 52/100 |
| 1e-08 | 1/100 | 0/100 | 23/100 |
| 1e-07 | 0/100 | 0/100 | 3/100 |

- The position-only results were 0/100 at all levels. Velocity-only preservation fell from 52/100 at 1e-9 to 23/100 at 1e-8 and 3/100 at 1e-7, indicating velocity genes dominate local sensitivity for this vector.
- Boundary margin is distance to the nearest transition in the evaluator's actual integer grid mapping, divided by nominal cell width 2/11. Positions at t>0 are divided by the 1.23 inflation factor before measuring. No coordinate is within 1e-3 cell widths of a transition. Coordinates numerically equal to zero (absolute value <1e-12) are reported separately; zero is the center of the evaluator's central cell.

| Time index | Satellite | x margin (cell widths) | y margin | z margin | Coordinates at 0 | <1e-3 boundary |
|---:|---:|---:|---:|---:|---|---|
| 0 | 1 | 0.999980 | 0.484884 | 0.163835 | - | - |
| 0 | 2 | 1.000000 | 0.179444 | 1.000000 | z | - |
| 0 | 3 | 1.000000 | 0.418025 | 0.102548 | - | - |
| 0 | 4 | 0.999998 | 0.240748 | 0.339880 | - | - |
| 0 | 5 | 0.999998 | 0.084755 | 1.000000 | z | - |
| 1 | 1 | 0.999975 | 0.044415 | 0.416912 | - | - |
| 1 | 2 | 0.999999 | 0.480133 | 0.222769 | - | - |
| 1 | 3 | 1.000000 | 0.221110 | 0.443960 | - | - |
| 1 | 4 | 0.999999 | 0.056278 | 0.434026 | - | - |
| 1 | 5 | 0.727924 | 0.197598 | 1.000000 | z | - |
| 2 | 1 | 0.999982 | 0.044047 | 0.011209 | - | - |
| 2 | 2 | 1.000000 | 0.480136 | 0.042021 | - | - |
| 2 | 3 | 1.000000 | 0.221103 | 0.186531 | - | - |
| 2 | 4 | 0.999999 | 0.056254 | 0.851231 | - | - |
| 2 | 5 | 0.518639 | 0.421321 | 1.000000 | z | - |

- Full-vector relative-noise robustness at 1e-7, using the same 100 Gaussian perturbations for each SGA seed (RNG seed 20261120):

| SGA seed | Score-preserving samples | Mean perturbed objective |
|---:|---:|---:|
| 0 | 0/100 | -0.11455782 |
| 1 | 70/100 | -0.13950113 |
| 2 | 1/100 | -0.11174603 |
| 3 | 13/100 | -0.11818594 |
| 4 | 10/100 | -0.12126984 |

- SGA seed 1 was most robust (highest score-preserving fraction, 70/100); saved its vector as results/best_x_robust.npy. ESA re-evaluation: -0.142857142857143. results/best_x_benchmark.npy was left unchanged (SHA-256 verified).
- Reproduction versions: heyoka 3.2.0; pygmo 2.19.7; numpy 1.26.4.


## Grid-boundary and autocorrelation diagnostic (2026-11-19 22:07 +0100)

- On best_x_robust.npy, position-only Gaussian noise at relative 1e-9 (100 samples; gene scale 1 for positions and zero for velocities) produced min/median/max score -0.142857142857143 / -0.142857142857143 / -0.142857142857143.

| Score | Samples |
|---:|---:|
| -0.142857142857143 | 100 |

- All samples retained -63/441; none dropped by one cell to 62/441 or collapsed. All nine time/plane fill components stayed at 21 nonzero lag cells in every sample:

| Time index | Plane | Changed samples | Delta distribution |
|---:|---|---:|---|
| 0 | XY | 0/100 | {0: 100} |
| 0 | XZ | 0/100 | {0: 100} |
| 0 | YZ | 0/100 | {0: 100} |
| 1 | XY | 0/100 | {0: 100} |
| 1 | XZ | 0/100 | {0: 100} |
| 1 | YZ | 0/100 | {0: 100} |
| 2 | XY | 0/100 | {0: 100} |
| 2 | XZ | 0/100 | {0: 100} |
| 2 | YZ | 0/100 | {0: 100} |

- Margin correction: the earlier table was incorrect. It omitted zero from the transition set and divided by nominal 2/11 width rather than the actual local cell width. The evaluator computes (points * 11/2) + 5 before integer truncation, so transitions include zero; edge cells also have widths 3/11 and 1/11. Correct margin is nearest-transition distance divided by the width of the containing cell; it cannot exceed 0.5. Observations after t=0 include the 1.23 inflation adjustment. near flags coordinates below 1e-3 local cell widths; zero marks absolute coordinate below 1e-12.

Corrected margins for prior best_x_benchmark.npy:

| Time index | Satellite | x | y | z | zero coordinates | near boundary |
|---:|---:|---:|---:|---:|---|---|
| 0 | 1 | 1.9973726e-05 | 0.48488387 | 0.16383504 | - | x |
| 0 | 2 | 3.5088442e-07 | 0.17944396 | 1.6570159e-18 | z | x,z |
| 0 | 3 | 4.8963204e-07 | 0.41802502 | 0.10254798 | - | x |
| 0 | 4 | 1.6111257e-06 | 0.2407479 | 0.33988034 | - | x |
| 0 | 5 | 1.8853041e-06 | 0.084754586 | 1.7431669e-18 | z | x,z |
| 1 | 1 | 2.4751336e-05 | 0.044414913 | 0.41691185 | - | x |
| 1 | 2 | 7.9843608e-07 | 0.48013319 | 0.22276866 | - | x |
| 1 | 3 | 3.9808002e-07 | 0.22111043 | 0.29597362 | - | x |
| 1 | 4 | 1.3098584e-06 | 0.056278047 | 0.43402621 | - | x |
| 1 | 5 | 0.27207588 | 0.39519691 | 4.2844059e-20 | z | z |
| 2 | 1 | 1.8203181e-05 | 0.044047009 | 0.011209095 | - | x |
| 2 | 2 | 3.5196169e-08 | 0.48013607 | 0.042020812 | - | x |
| 2 | 3 | 3.9806931e-07 | 0.22110299 | 0.18653116 | - | x |
| 2 | 4 | 1.3098657e-06 | 0.056253575 | 0.14876878 | - | x |
| 2 | 5 | 0.48136108 | 0.42132087 | 1.4644102e-18 | z | z |

Margins for best_x_robust.npy:

| Time index | Satellite | x | y | z | zero coordinates | near boundary |
|---:|---:|---:|---:|---:|---|---|
| 0 | 1 | 0.058912084 | 0.26292718 | 0.35136299 | - | - |
| 0 | 2 | 3.188361e-06 | 0.39526224 | 0.24485409 | - | x |
| 0 | 3 | 5.5179954e-07 | 0.44131845 | 0.45503378 | - | x |
| 0 | 4 | 8.2255394e-05 | 0.062815231 | 0.49730816 | - | x |
| 0 | 5 | 1.6727636e-06 | 0.39407942 | 0.068232766 | - | x |
| 1 | 1 | 0.48588835 | 0.16947642 | 0.36597137 | - | - |
| 1 | 2 | 2.5921675e-06 | 0.069367325 | 0.1448652 | - | x |
| 1 | 3 | 0.325571 | 0.012214695 | 0.256941 | - | - |
| 1 | 4 | 0.00010428382 | 0.32126268 | 0.48679531 | - | x |
| 1 | 5 | 1.3599742e-06 | 0.24061125 | 0.30123644 | - | x |
| 2 | 1 | 0.32734643 | 0.19679601 | 0.16615907 | - | - |
| 2 | 2 | 2.5921714e-06 | 0.069415754 | 0.29751853 | - | x |
| 2 | 3 | 0.19322673 | 0.35222055 | 0.38662081 | - | - |
| 2 | 4 | 7.5507018e-05 | 0.31972974 | 0.48372267 | - | x |
| 2 | 5 | 1.359978e-06 | 0.24063665 | 0.1992867 | - | x |

- The benchmark vector has exact zero z coordinates for satellites 2 and 5 at t=0 and satellite 5 at t=1 and t=2; these are grid transitions. The robust vector has no exact-zero coordinates, though several x coordinates are within 1e-3 cell widths of a transition.

- Pair-lag audit for best_x_robust.npy:

| Time index | Plane | Distinct sites | Unique nonzero lag cells | Repeated nonzero lag cells | Zero-lag multiplicity | Raw half-cell edges |
|---:|---|---:|---:|---:|---:|---:|
| 0 | XY | 5 | 20 | 0 | 5 | 0 |
| 0 | XZ | 5 | 20 | 0 | 5 | 0 |
| 0 | YZ | 5 | 20 | 0 | 5 | 0 |
| 1 | XY | 5 | 20 | 0 | 5 | 0 |
| 1 | XZ | 5 | 20 | 0 | 5 | 0 |
| 1 | YZ | 5 | 20 | 0 | 5 | 0 |
| 2 | XY | 5 | 20 | 0 | 5 | 0 |
| 2 | XZ | 5 | 20 | 0 | 5 | 0 |
| 2 | YZ | 5 | 20 | 0 | 5 | 0 |

- All nine projections have five distinct satellite sites and 20 unique nonzero directed lag vectors, with no repeated nonzero lag cells; the zero-lag multiplicity of five is the expected self-pair tie. No raw pair difference lies on a half-cell edge. The evaluator's autocorrelation uses integer lag centers, so discrete lags are not on cell edges.

## 40-satellite DRO leaderboard prototype (2026-11-22)

- Saved the two official platform evaluator scripts unchanged as `results/official_dro_40.py` and `results/official_halo_40.py`. They downloaded successfully. Their configurations specify 40 satellites, grid size 21, three observations, and inflation 1.23. SHA-256 hashes: DRO `0C40B8C3D5AF0B7DF001C102862715F661785A3BBDECE2ABAF8C8849190BC133`; Halo `07E8028080676757DE3DD18C837EFE07F6E0AE4C140808EB78AB147BFDDFE8EC`.
- Propagation is linear in the initial relative state for this evaluator: at every observation it applies a fixed state-transition matrix to the 6-component perturbation. A batched NumPy `einsum` propagated 200,000 candidate states in 0.0673 s, about 0.34 microseconds per candidate for propagation alone (not scoring). This follows from the evaluator's variational equations and `stm @ dx0.T` implementation.
- Candidate pool: generated 200,000 states with broad in-bounds positions and a 45% near-neutral-velocity component; 892 passed the evaluator's strict inside-grid test at all three observations. The pool and vectorized propagated positions use the official STM and later-epoch inflation adjustment.
- Greedy initialization plus swap search gave -1.3700178465 (official evaluator agreement). Continued simulated annealing over pool replacements from that candidate produced:

| Elapsed search time | Official objective | Epoch 1 fill sum | Epoch 2 fill sum | Epoch 3 fill sum (weakest) | Against -1.92 |
|---:|---:|---:|---:|---:|---|
| 5 min | -1.3950029744 | 1.4199881023 | 1.4342653183 | 1.3950029744 | Missed by 0.5249970256 |
| 9 min (within 10-minute limit) | -1.4021415824 | 1.4140392623 | 1.4378346222 | 1.4021415824 | Missed by 0.5178584176 |

- The final vector is saved as `results/dro40_candidate.npy`. The exact official DRO UDP returned `-1.4021415823914336`, identical to the prototype score. Epoch 3 is the bottleneck. The score is below the supplied -1.92 third-place target, so this search does not achieve top three.
- The 9-minute annealing search was a prototype rather than a full 10-minute wall-clock run; the preceding greedy stage took about 95 seconds. Reaching -1.92 will require a substantially richer feasible pool and/or stronger search. No Halo optimization was run; its official evaluator was saved as requested.


## Expanded DRO pools and five-seed annealing (2026-11-22)

- Generated **50,000,000** initial states in two streamed batches (25M each), using the same DRO STM and evaluator bounds. Near-neutral sampling used independent uniform position genes in [-1,1] and normal velocity genes with sigma 0.12; wide sampling used uniform velocities in [-10,10].

| Sampling | Generated | Inside at all 3 epochs | Yield | Inside at 2+ of 3 epochs | Yield |
|---|---:|---:|---:|---:|---:|
| Near-neutral | 25,000,000 | 228,927 | 0.9157% | 1,656,342 | 6.6254% |
| Wide | 25,000,000 | 8,613 | 0.03445% | 162,690 | 0.65076% |
| Combined distinct pool | 50,000,000 | 237,540 | 0.47508% | 1,819,032 | 3.6381% |

- Saved candidate arrays in `dro40_pool_3of3.npy` and `dro40_pool_2of3.npy`. The second pool means a candidate is in-grid at two or all three observation times. The high near-neutral yield confirms it is the useful sampling distribution here; wide sampling produced far fewer feasible candidates.
- The map from initial relative velocity to t=1 position with initial relative position fixed is the 3x3 upper-right block of the t=1 STM. It is invertible: determinant -0.42092455 and condition number 66.06. Sampling 250,000 random pairs of t=0/t=1 grid-cell centers, solving for velocity, then enforcing [-10,10] velocity bounds left 241,857 states; 20,680 also stayed in-grid at t=2 (8.5505% of velocity-bounded states). Saved those states in `dro40_pool_cell_pairs.npy` and included them in the mixed search worker.
- Numba is not installed in `spoc3`. Implemented an incremental NumPy/Python updater that changes the projection occupancy and autocorrelation lag counts for one satellite at a time. It matched the official evaluator on the incumbent and on 100 reversible random swaps before the search.
- Ran five parallel simulated-annealing workers for 600 seconds each. Seeds 0 and 1 used the all-three-time pool; seeds 2 and 3 used the two-of-three pool; seed 4 sampled from both pools and the cell-pair states. Every new per-seed incumbent vector was saved under a unique filename; earlier vectors were not overwritten.

| Seed | Pool method | Best objective at 10 min | Epoch 1 sum | Epoch 2 sum | Epoch 3 sum | Official verification |
|---:|---|---:|---:|---:|---:|---|
| 0 | All 3 times | **-1.5163593099** | 1.51873885 | 1.51873885 | 1.51635931 | Exact match |
| 1 | All 3 times | -1.4985127900 | 1.49851279 | 1.49851279 | 1.50208209 | Exact match at each saved incumbent |
| 2 | At least 2 times | -1.4021415824 | No improvement | No improvement | No improvement | Start vector |
| 3 | At least 2 times | -1.4021415824 | No improvement | No improvement | No improvement | Start vector |
| 4 | Mixed plus cell-pair states | -1.4937537180 | 1.49613325 | 1.52944676 | 1.49375372 | Exact match at each saved incumbent |

- Best vector: `dro40_best_parallel.npy`. Official DRO evaluator result: **-1.516359309934563**. Its weakest epoch is epoch 3 (sum 1.51635931). Relative to the supplied -1.92 top-three cutoff, it is short by 0.40364069. It also does not beat the supplied repo baseline -1.7067 (short by 0.19034069); no 40-satellite baseline vector with that score was present among the inspected `results/*.npy` files. The two-of-three-only search seeds did not improve this starting vector in their allotted runs; the all-three-time pool produced the best result in this comparison.
- Worker logs are in `dro40_worker0.log` through `dro40_worker4.log`; the generation and search implementations are `generate_dro40_pools.py` and `search_dro40_incremental.py`.

## Numba incremental search dry run (2026-11-23)

- Installed Numba 0.68.1 and llvmlite 0.50.0 in `spoc3`; NumPy remains 1.26.4. Numba compilation was available, so no C/Rust fallback was needed.
- Throughput benchmark, same one-satellite proposal/update/score path: Python/NumPy updater **64.76 proposals/s** (500 proposals in 7.7206 s); warmed compiled updater/search **75,321 proposals/s** (20,000 in 0.26553 s), about **1,163x faster**. During five concurrent workers, measured rates were about 63,000–64,000 proposals/s per seed.
- Correctness gate before search: the compiled incremental objective matched `results/official_dro_40.py` **exactly on 200/200 random 40-satellite sets** from the search pool. The updater applies the evaluator’s epoch-by-epoch cropping, exact integer grid conversion, projection occupancy and nonzero autocorrelation-lag counting. Validation took 2.30 s.
- The candidate inputs were the 237,540 previously generated all-three-time states plus 20,680 cell-pair states. Rechecking with the evaluator’s exact floating-point propagation and strict crop retained **19,033** of the cell-pair states, giving a search pool of **256,573** (228,927 near-neutral, 8,613 wide, and 19,033 cell-pair). The 1,647 removed cell-pair states did not remain inside at all three epochs after their stored float32 conversion.
- The all-candidate greedy construction scored the full pool at each of 40 insertions and completed in 37.7 s with objective -1.7412254610. A separate 30-second resume smoke run improved to -1.8007138608; the following 30-second restart loaded that checkpoint successfully. Checkpoints contain the best chromosome and selected pool IDs and use unique score/timestamp filenames; workers automatically resume the best checkpoint for their seed. `--minutes` sets a hard deadline, and the script now reserves two seconds for the final checkpoint write.
- Five seeds ran concurrently with `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `NUMBA_NUM_THREADS=1`. They used ruin-and-recreate (remove 3–8 least-useful satellites and greedily refill) and simulated-annealing swaps. At each greedy refill, candidate additions are scored on the same worst-epoch objective. Results logged to `search_log.txt`:

| Seed | 1 min | 2 min | 5 min |
|---:|---:|---:|---:|
| 0 | -1.8292682927 | -1.8387864366 | **-1.8471148126** |
| 1 | -1.8197501487 | -1.8256989887 | -1.8364069007 |
| 2 | -1.8197501487 | -1.8268887567 | -1.8423557406 |
| 3 | -1.8173706127 | -1.8233194527 | -1.8268887567 |
| 4 | -1.8090422368 | -1.8185603807 | -1.8411659726 |
| Spread (worst minus best) | 0.0202260559 | 0.0202260559 | 0.0202260559 |

- Best five-minute vector saved separately as `dro40_numba_best_-1.847114813.npy`; official evaluation returned **-1.8471148126115406**. Per-epoch fill sums: **1.8494943486, 1.8518738846, 1.8471148126**; epoch 3 is weakest. It beats the supplied -1.7067 baseline by 0.1404148126 but misses the -1.92 top-three cutoff by **0.0728851874**.
- Best-vector source counts are **3 near-neutral, 26 wide, 11 cell-pair, 0 carried-forward incumbent**. The search favored the wide-source states despite their lower generation yield.
- Each worker’s search loop stopped at 300 s; its final checkpoint write completed at 300.01–300.02 s. The script was then adjusted to stop search two seconds before `--minutes` so future runs, including longer ones, leave margin for saving and finish within the requested wall-clock cap.
- Main script: `results/search_dro40_numba.py`. Per-seed stdout/stderr are `results/numba_worker0.log`–`numba_worker4.log` and corresponding `.err` files. All five seed checkpoints are retained separately. No multi-hour run was started.

## DRO expanded-pool long-run comparison (2026-11-23)

- Added 213,911 constructive t0/t1 cell-pair states (after exact all-three-epoch validity checks) to the current pool for seeds 3–4. The expanded pool had 470,484 states total; seeds 0–2 used the 256,573-state current pool. Before searching the new states, the incremental objective matched the official DRO evaluator exactly on 200/200 random 40-satellite sets sampled only from the new candidates.
- Ran five workers with one OMP/MKL/Numba thread each, `--minutes 150`, per-minute flushed logs and unique five-minute checkpoints. The monitor reported at 15, 30 and 45 minutes. It stopped all workers at 57 minutes because all five seeds had been flat for at least 20 minutes; the most recent improvement was seed 3 at 13:02, and stop time was 13:22:07.

| Seed | Pool group | Final best | Moves/s at stop |
|---:|---|---:|---:|
| 0 | Current | **-1.8506841166** | 65,120 |
| 1 | Current | -1.8364069007 | 65,482 |
| 2 | Current | -1.8423557406 | 65,270 |
| 3 | Expanded | -1.8471148126 | 64,694 |
| 4 | Expanded | -1.8423557406 | 64,630 |

- At 30 minutes the current-pool group led (best -1.8506841 versus -1.8423557). At 45 minutes the current-pool group still led (best -1.8506841 versus -1.8471148). Best overall vector is `dro40_longrun_best_-1.850684117.npy`; official `results/official_dro_40.py` returned **-1.8506841165972632**. Epoch fill sums are **1.8518738846, 1.8506841166, 1.8530636526** (epoch 2 weakest). Its 40 states came from **4 near-neutral, 28 wide, 8 cell-pair** candidates. The score remains 0.0693158834 short of -1.92.
- Detailed minute logs: `search_log.txt`; 15-minute monitor summaries and flat-stop record: `longrun_monitor.log`; individual worker output/checkpoint files remain under `results/`.

## DRO follow-up: pool, union, headroom and reheat (2026-11-23)

All runs were capped at 10 minutes or less. The best vector is saved separately as `dro40_best_-1.887566924.npy`; the per-seed search checkpoint and complete 40-row leave-one-out analysis are also retained. No existing better vector was overwritten.

### Earlier 57-minute run: curve and stop diagnostics

The old worker logs captured score and move rate, but not acceptance counts. The logged temperature schedule reaches its floor of 0.0002; the exact historical acceptance rate cannot be recovered from those logs.

| Seed | Last improvement (local time) | Best at 5 min | 10 min | 20 min | 30 min | 45 min |
|---:|---|---:|---:|---:|---:|---:|
| 0 | 12:50:04 | -1.847114812612 | -1.847114812612 | -1.847114812612 | -1.850684116597 | -1.850684116597 |
| 1 | 12:26:04 | -1.836406900654 | -1.836406900654 | -1.836406900654 | -1.836406900654 | -1.836406900654 |
| 2 | 12:26:04 | -1.842355740631 | -1.842355740631 | -1.842355740631 | -1.842355740631 | -1.842355740631 |
| 3 | 13:02:04 | -1.830458060678 | -1.836406900654 | -1.842355740631 | -1.842355740631 | -1.847114812612 |
| 4 | 12:33:04 | -1.841165972635 | -1.842355740631 | -1.842355740631 | -1.842355740631 | -1.842355740631 |

At the 13:22:07 stop, every seed was at the 0.0002 temperature floor. Acceptance rate was not logged by that run.

### Union re-optimization

The 60 checkpoints from five seeds contained 324 unique satellite states. Adding the best full-pool single-swap state gave a 325-state union. Five 3-minute starts using SA plus ruin-and-recreate reached **-1.853063652588**, verified by the official evaluator. The best union set had 4 near-neutral, 27 wide, and 9 cell-pair satellites. Other seed scores were -1.842355740631, -1.842355740631, -1.847114812612, and -1.844735276621.

### Fitted wide pool and 10-minute search

A PCA coordinate box was fitted to the 237,540 all-three-time states, with velocities scaled by 10 before fitting. Uniform resampling inside that region kept **1,055,263 of 10,000,000** candidates (10.5526%); the earlier wide sampler's 0.034% yield is about 310 times lower. The resulting search pool had 1,525,747 candidates total, including the prior expanded pool. The fitted states had already passed the strict all-three-time crop used by the evaluator.

The best of five 10-minute SA searches was seed 3 at **-1.887566924450**. Scores by seed were:

| Seed | Best score | Moves/s at stop | Source counts (neutral, wide, cell-pair, fitted) |
|---:|---:|---:|---|
| 0 | -1.864961332540 | 60,271 | 1, 0, 2, 37 |
| 1 | -1.875669244497 | 59,899 | 0, 0, 1, 39 |
| 2 | -1.872099940512 | 60,266 | 0, 0, 2, 38 |
| 3 | **-1.887566924450** | 60,158 | 0, 0, 2, 38 |
| 4 | -1.873289708507 | 60,269 | 1, 0, 3, 36 |

The five-seed spread was 0.022605591910. The best vector was verified exactly by `results/official_dro_40.py`: objective **-1.8875669244497324**, epoch fill sums **1.888756692445, 1.888756692445, 1.887566924450**. Epoch 3 is weakest. The -1.92 target is 0.032433075550 score units, or about 54.5 autocorrelation cells, away.

### Headroom on the best vector

The 40 leave-one-out contributions are in `dro40_headroom.csv`. Removing one satellite costs 70–134 cells at epoch 1, 74–134 at epoch 2, and 82–128 at epoch 3 (means 103.7, 103.65, and 104.7 cells). An exhaustive scan checked every candidate in the 1,525,747-state pool against all 40 one-satellite replacements. The best single-swap gain was **0 cells**; no one-satellite swap improved the best vector.

### Reheat with multi-satellite moves

Five independent 10-minute runs started from the same best fitted-pool vector. Each proposal replaced 2–4 satellites; temperature started at 0.02 and cooled to about 0.0124. All five stopped at **-1.887566924450**, with no improvement. At stop, acceptance ranged from 41.06% to 41.09%; throughput was about 19.8k multi-satellite proposals/s. Each final vector matched the official evaluator and retained the same epoch sums and source mix as the fitted-pool best.

Logs and implementation files: `fitted_seed*.out`, `reheat_log.txt`, `reheat_seed*.out`, `swap_scan_*.out`, `generate_fitted_pool.py`, `reheat_dro40.py`, and `scan_dro40_swaps.py`.

## Halo preparation and elite-refit DRO follow-up (2026-11-23)

### Halo evaluator comparison and diagnostics

`official_halo_40.py` and `official_dro_40.py` share the same STM construction, formation propagation, cropping, grid projection, autocorrelation, and fitness implementation. Their active problem configuration differs: DRO has its own reference initial condition and period 2.6905181697222775; Halo uses initial state `[1.0829551779304256, -6.92328e-27, -0.20231744561698364, 9.78888e-15, -0.20102644884016105, 2.47449e-14]` and period 2.383491010514447. Both use 40 satellites, 21-cell grids, three observations at 0, one period, and two periods, mu 0.01215058560962404, state scale 1e-4, and inflation 1.23.

The one-period Halo monodromy matrix is the STM at observation 1. Its eigenvalues are **0.9999592044, 1.0000407973, 0.8399574742, 1.1905364625, and -0.6776971256 ± 0.7353411493i**. The near-unit real pair supplies a nearly neutral direction. The position map is linear in the six-component initial relative state because propagation is `Phi(t) * dx0`; a batched versus direct calculation over 1,000 random states differed by at most 4.27e-14 in normalized coordinates.

On a 5M draw for each distribution, the near-neutral sampler (coefficients in the near-unit eigenspace, scaled to the decision bounds) kept **5,000,000/5,000,000** inside at all three observations. Wide sampling (uniform position and velocity genes over their bounds) kept **88/5,000,000 (0.00176%)** at all three observations and **3,186/5,000,000 (0.06372%)** at two or more. An independent scorer matching the official grid conversion and correlation path agreed exactly with `official_halo_40.py` on **200/200 random 40-satellite sets**.

### Search ideas 2b and 2c

- **2b, target empty lag cells:** At the current weakest observation, enumerate missing 2D autocorrelation difference vectors in each projection. Choose a target grid cell pair that realizes a missing lag, then use the observation STM to solve for an initial state that places a satellite at the target cell. Keep only states satisfying bounds and all-time crops, and rank by the exact worst-epoch objective. This focuses candidate generation on complementing the current set instead of sampling the full state volume.
- **2c, refine around cell transitions:** The objective is constant within each grid-cell assignment, so a local gradient is zero almost everywhere. Use the observation STM to map initial-state perturbations into cell coordinates, then try perturbations at 0.1, 0.25, 0.5, 1, and 2 local cell widths along the strongest mapped directions and boundary normals. Score each perturbation with the exact evaluator; favor moves that cross a useful boundary while keeping the other observations in-grid. Neither 2b nor 2c was run in this turn.

The earlier reheat run’s rate dropped from about 65k one-satellite proposals/s to about 20k multi-satellite proposals/s because each reheat proposal changed 2–4 satellites, requiring several incremental removals/additions and an objective evaluation, plus rollback when rejected. In satellite-change equivalents, 20k proposals/s is roughly 60k changes/s. The larger elite pool also increases random memory access; the new one-satellite search measured about 43k–50k proposals/s.

### Earlier fitted-pool run score curves

| Seed | 2 min | 5 min | 8 min | 10 min |
|---:|---:|---:|---:|---:|
| 0 | -1.860202260559 | -1.863771564545 | -1.864961332540 | -1.864961332540 |
| 1 | -1.854253420583 | -1.867340868531 | -1.873289708507 | -1.875669244497 |
| 2 | -1.864961332540 | -1.868530636526 | -1.872099940512 | -1.872099940512 |
| 3 | -1.849494348602 | -1.868530636526 | -1.885187388459 | -1.887566924450 |
| 4 | -1.860202260559 | -1.867340868531 | -1.872099940512 | -1.873289708507 |

### Elite PCA pool and 10-minute search

The elite PCA fit used the 200 satellites in the five final fitted-pool best sets (200 unique states). From 50,000,000 draws, **6,841,919** states passed all three-time crops, a **13.6838% yield**. Stored 3,100,000 new candidates in `dro40_pool_elite_3m.npy`, preserving the existing fitted pool. The combined pool had **4,625,747** states and matched the official DRO evaluator exactly on **200/200 random 40-satellite sets**.

Five 10-minute seeds started from the best vector, used one-satellite SA proposals cooled from 0.003 to about 0.0003, and ran sampled greedy ruin-and-recreate using a 2,048-candidate shortlist. Scores at minutes 2, 5, 8, and 10 were unchanged for all seeds:

| Seed | 2 min | 5 min | 8 min | 10 min | Final acceptance | Final temperature | Moves/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | -1.887566924450 | -1.887566924450 | -1.887566924450 | -1.887566924450 | 0.5385% | 0.000302328 | 49,706 |
| 1 | -1.887566924450 | -1.887566924450 | -1.887566924450 | -1.887566924450 | 0.5307% | 0.000302329 | 49,603 |
| 2 | -1.887566924450 | -1.887566924450 | -1.887566924450 | -1.887566924450 | 0.5323% | 0.000302323 | 49,291 |
| 3 | -1.887566924450 | -1.887566924450 | -1.887566924450 | -1.887566924450 | 0.5394% | 0.000302313 | 49,623 |
| 4 | -1.887566924450 | -1.887566924450 | -1.887566924450 | -1.887566924450 | 0.5297% | 0.000302329 | 49,666 |

All five final vectors were checked against `results/official_dro_40.py`. They retain epoch fill sums **1.888756692445, 1.888756692445, 1.887566924450** and source mix **2 cell-pair, 38 fitted-pool**. No seed was still improving at minute 10, so these results do not call for a 30-minute extension.

Logs and scripts: `halo_diagnostics.py`, `halo_pool_near_neutral_5m.npy`, `halo_pool_wide_5m.npy`, `generate_elite_pool.py`, `dro40_pool_elite_3m.npy`, `elite_search_log.txt`, and `elite_seed*.out`.

## HALO pool and search (2026-11-23)

### Pool preparation

The official Halo and DRO evaluators use the same propagation, grid, and objective implementation; the reference orbit and period differ. The Halo period is 2.383491010514447. The one-period monodromy eigenvalues are 0.9999592044090274, 1.0000407972512324, 0.8399574741899789, 1.19053646253749, and -0.6776971256279954 ± 0.7353411493419575i. The three observation positions are linear in the initial state through the state transition matrices; direct and batched propagation agreed to 4.3e-14 maximum absolute error on 1,000 random states.

Near-neutral sampling produced 5,000,000/5,000,000 states in-grid at all epochs. Wide sampling yielded 88/5,000,000 in-grid at all epochs (0.00176%); an additional 50,000,000 draws yielded 803 (0.001606%). The combined unique wide pool has 891 states. Fitting a 6D PCA region to the near-neutral and wide hits, then drawing 20,000,000 samples, produced 1,831,004 all-epoch in-grid states (9.15502%). The combined search pool was deduplicated by site signature to 1,820,064 entries: 398 near-neutral, 891 wide, and 1,818,775 fitted-PCA.

Distinct grid cells covered per plane at epochs 0/1/2 (plane order XY, XZ, YZ):

- Near-neutral (5,000,000 states): [31,3,31] / [25,4,25] / [25,4,25].
- Wide (891 states): [376,296,294] / [377,87,296] / [378,239,242].
- Fitted PCA (1,831,004 states): [441,418,425] / [441,123,378] / [441,365,354].

Greedy 40-satellite true-objective scores were -0.07317073170731705 for near-neutral, -1.399762046400952 for wide, and -1.4616299821534802 for fitted PCA. Near-neutral was evaluated on its deduplicated 20,000-state shortlist (111 unique site signatures); the other greedy scores used their pools (fitted PCA on a 20,000-signature shortlist).

The 200-random-set exact-match test passed 200/200 for new Halo pool states against `official_halo_40.py`. A separate incremental compiled-objective test on fitted-PCA states also passed 200/200. The evaluator comparison uses exact floating-point equality.

### Fresh-start quick search (5 seeds × 5 min)

Each seed built a fresh greedy start, then used ruin-and-recreate and SA cooled from 0.003 to 0.0003. Best scores and source counts [near-neutral, wide, fitted PCA]:

- Seed 0: -1.544913741820345; [0,0,40].
- Seed 1: -1.544913741820345; [0,0,40].
- Seed 2: -1.549672813801309; [0,0,40].
- Seed 3: -1.542534205830; [0,0,40].
- Seed 4: -1.527067221892; [0,1,39].

All quick-run bests were checked with the official evaluator. The best was below -1.0, so the authorized 30-minute run proceeded.

### 30-minute Halo run (5 seeds)

The run used the combined pool, per-minute flushed logging, resumable per-seed checkpoints every five minutes, and a two-second reserve. Score checkpoints (lower is better):

| Seed | 5 min | 10 min | 20 min | 30 min |
|---:|---:|---:|---:|---:|
| 0 | -1.544913741820 | -1.544913741820 | -1.553242117787 | -1.559190957763 |
| 1 | -1.544913741820 | -1.544913741820 | -1.546103509816 | -1.560380725758 |
| 2 | -1.549672813801 | -1.549672813801 | -1.552052349792 | -1.565139797739 |
| 3 | -1.542534205830 | -1.542534205830 | -1.575847709697 | **-1.580606781678** |
| 4 | -1.527067221892 | -1.527067221892 | -1.562760261749 | -1.566329565735 |

Final per-epoch fill sums (epochs 0/1/2), source mix [near-neutral, wide, fitted PCA], and official score:

- Seed 0: [1.559190957763, 1.559190957763, 1.561570493754]; [0,0,40]; -1.559190957763.
- Seed 1: [1.577037477692, 1.560380725758, 1.560380725758]; [0,0,40]; -1.560380725758.
- Seed 2: [1.586555621654, 1.565139797739, 1.567519333730]; [0,0,40]; -1.565139797739.
- Seed 3: [1.600832837597, 1.580606781678, 1.582986317668]; [0,0,40]; **-1.580606781678**.
- Seed 4: [1.572278405711, 1.566329565735, 1.569898869720]; [0,0,40]; -1.566329565735.

The best seed is 0.010606781678 past the -1.57 target. All five final checkpoints independently matched `official_halo_40.py` exactly. The seeds continued improving into the final minutes, so the all-seeds-flat-for-15-minutes stop condition did not occur. Best vectors and pool artifacts were saved as separate files; no better vector was overwritten. Logs are in `results/halo30_log.txt`; the search implementation is `results/search_halo40.py`.

## Final vectors and Halo continuation (2026-11-24)

### Saved final vectors

Saved flat JSON arrays and Python-list TXT files in `results/final/`. TXT serialization uses Python `repr()`; JSON uses round-trip float precision. Reloading both formats reproduced each original float64 vector exactly, and the reloaded vectors passed their official evaluators:

- Beginner: 30 values; `results/esa_evaluation.py` score -0.142857142857143.
- DRO: 240 values; `results/official_dro_40.py` score -1.887566924449732.
- Halo: 240 values; `results/official_halo_40.py` score -1.580606781677573.

`results/final/README.md` documents the six contiguous decision-vector blocks: all dx values, then dy, dz, dvx, dvy, and dvz, grouped by satellite within each block.

### Halo continuation and flat-stop

Resumed all five seeds from their best saved checkpoints. Resume selection was adjusted so equal-score checkpoints select the greatest elapsed time; this prevented seed 0 from repeating time from an older tied checkpoint. Each seed ran about 20 minutes more, stopping when all five had been flat for 20 minutes, before the authorized 60-minute continuation cap. Scores did not improve during continuation. At stop, best scores were:

| Seed | Best score | Total elapsed in run | Official verification |
|---:|---:|---:|---|
| 0 | -1.559190957763 | 50 min | exact match |
| 1 | -1.560380725758 | 50 min | exact match |
| 2 | -1.565139797739 | 50 min | exact match |
| 3 | **-1.580606781678** | 50 min | exact match |
| 4 | -1.566329565735 | 50 min | exact match |

The 15-minute progress report showed the same five scores. All preserved best checkpoints were independently checked against `results/official_halo_40.py`. Per-minute logs are in `results/halo30_log.txt`; continuation stdout and stderr are in `results/halo60_seed*.out` and `results/halo60_seed*.err`. All workers were stopped after the flat rule triggered.

## DRO fitted-pool baseline (2026-12-04)

Ran two batches of five fresh 10-minute seeds using `search_dro40_numba.py --group fitted`. The loaded pool contained 1,525,747 valid states; fitted-PCA yield is 10.5% as measured in the earlier pool generation. Across seeds 20–29, best score was -1.893515764426 and median was -1.872694824509. Last logged improvements ranged from minute 5 to the 9.97-minute final log; several seeds were improving at cutoff. Every worker emitted an official-score verification in its DONE line. No existing best was replaced.

## DRO experiment A: local perturbation pool (2026-12-04)

Perturbed 200 satellites collected from the five best DRO sets plus 100,000 random in-grid fitted-pool states. Gaussian noise was applied in scaled coordinates (velocity coordinates scaled by 10) at sigma 0.0001/0.0003/0.001/0.003. All-three-epoch yield by scale was: sigma 0.0001, 99,120/100,200 (98.9222%); 0.0003, 97,221/100,200 (97.0270%); 0.001, 90,406/100,200 (90.2255%); 0.003, 73,142/100,200 (72.9960%). The merged loader pool was 4,985,636 states. Exact incremental parity against `official_dro_40.py` passed 200/200. Five 10-minute seeds scored -1.857822724569, -1.859012492564, -1.873289708507, -1.875669244497, and -1.863771564545; best -1.875669244497, median -1.863771564545. Last logged improvement times were minutes 7, 9.97, 9.97, 8, and 9.97. All five workers verified their final vector with the official evaluator.

### DRO experiment B: multi-cluster Gaussian pool (2026-12-04)

`scikit-learn` was unavailable in `spoc3` (`ModuleNotFoundError`), so used NumPy Lloyd k-means (k=10, 100,000 fitted-pool training states, 30 iterations) and fit a Gaussian per cluster. The 20M draw produced 13,077,035 all-three-epoch candidates (65.3852% yield) before deduplication. Candidate pool is float32. Exact-match and search remain to be completed.

### DRO experiment B: multi-cluster result (2026-12-04)

NumPy k-means with 10 clusters generated 13,077,035 all-three-epoch valid candidates from 20M draws (65.3852% yield); 200/200 random-set incremental parity checks passed. However, the five-worker search on the 18,678,693-state merged pool did not complete: workers encountered `LLVM ERROR: Unable to allocate section memory!` and `out of memory` during large concurrent pool loads. The incomplete search scores are not reported as a seed batch. All workers were stopped. The scikit-learn attempt also failed because the package is not installed; NumPy k-means was used for pool generation.

## DRO search update (2026-12-04)

Best verified DRO vector from today's baseline is `results/dro40_fitted_seed25_best_-1.893515764_20261204_001606_32181000.npz`: official score -1.893515764425937, corresponding to 3,183 weakest-epoch cells. It is saved as `results/final/dro_best.json` and `results/final/dro_best.txt`; both reloads pass `official_dro_40.py` and match the score within 1e-12. The previous final vector was preserved as `dro_prev_-1.887567.json/.txt`.

Baseline: ten fresh seeds on the 1,525,747-state fitted pool; best -1.893515764426, median -1.872694824509. Local perturbation: best -1.875669244497, median -1.863771564545, worse than the baseline median; scale yields are recorded in the preceding local-pool section. Multi-cluster: 20M samples yielded 13,077,035 all-epoch candidates (65.3852%), and 200/200 parity passed, but concurrent search failed from memory exhaustion at the 18.68M merged pool; no completed seed scores. A targeted pool was generated (3,471,056 bytes; 200/200 parity passed), but its five-seed search was interrupted before results. No existing best vector was overwritten.

## DRO 45-minute fresh-seed run (2026-12-04)

Ran five fresh seeds (40–44) with `search_dro40_numba.py --group fitted --minutes 45`, using the existing fitted pool (no pool construction). All five workers completed below the 85% RAM guard; peak observed RAM use stayed below 65%. Final scores and last logged best-improvement times: seed 40, -1.882807852469 (minute 23); seed 41, -1.875669244497 (minute 37.01); seed 42, -1.892325996431 (minute 44.97); seed 43, -1.889946460440 (minute 36.01); seed 44, -1.898274836407 (minute 40.01). Best was seed 44, with 3,191 weakest-epoch cells; median score was -1.889946460440. Each final vector matched the official DRO evaluator. The best vector was saved to `results/final/dro_best.json/.txt`; the previous best was preserved as `dro_prev_-1.893516.json/.txt`. No Halo or Beginner files were changed.

## DRO 150-minute fitted-pool run (2026-12-05)

Ran five workers using the unchanged validated search on the existing fitted pool; seeds 50–52 were fresh, seed 53 resumed from seed 44's best checkpoint, and seed 54 from seed 42's. RAM remained below the 85% guard. Final verified scores / last logged improvement minute: seed 50 -1.894705532421 / 114.02; seed 51 -1.891136228435 / 60.01; seed 52 -1.900654372397 / 144.03; seed 53 -1.898274836407 / resumed incumbent (no improvement); seed 54 -1.894705532421 / 138.02. Best: seed 52, -1.900654372397 (3,195 weakest-epoch cells); median: -1.894705532421. Seed 52's final vector matched `official_dro_40.py`. Saved as `results/final/dro_best.json/.txt` and reloaded with exact official score; the prior final files were preserved as `dro_prev_-1.898275.json/.txt`. No other level was changed.

## 2026-12-05 — DRO continuous-state search

- Added `results/search_dro40_cont.py`; the validated `search_dro40_numba.py` was not modified. The incremental updater matched `official_dro_40.py` on 200/200 random 40-satellite vectors, including after 2–3 continuous moves per set. Every verified vector had 240 values.
- The first worker launch stopped before proposals on a scale-broadcast shape error. A second launch was stopped after detecting that the initial new loop cooled temperature per proposal rather than per 1,000 proposals. Both issues were corrected before the measured experiment; the five-seed runs used the validated cooling cadence. A separate initial/fitted-pool test batch ran 10 minutes per seed.
- 10-minute experiment, seeds 65–69: best -1.900654372397 (3,195 cells); median -1.894705532421 (3,185 cells); all five stayed at their warm-start scores for the full 10 minutes. The median is 37 cells above the stated baseline median -1.872695, meeting the numeric 8-cell gate, though this short run showed no gain attributable to continuous moves.
- Fitted-pool diversity: 1,052,342 distinct (t0,t1,t2) cell triples among 1,055,263 valid candidates. This is above 500,000, so no targeted cell-pair pool was built.
- Authorized 90-minute run, seeds 70–74: final scores by seed were 70: -1.904223676383 (3,201 cells), 71: -1.901844140393 (3,197), 72: -1.913741820345 (3,217), 73: -1.898274836407 (3,191), 74: -1.908982748364 (3,209). Best -1.913741820345; median -1.904223676383. Last improvements were about minute 53.9, 54.2, 30.9, none, and 26.7, respectively. Proposal rates were 6.70k, 6.74k, 6.67k, 6.70k, and 6.66k/s; accepted proposals were logged separately. Peak observed RAM stayed below 73%.
- Seed 72 best has epoch fill sums [3217, 3217, 3217]. It verified with the official evaluator at -1.9137418203450327 (3,217 weakest-epoch cells). Final vector saved to `results/final/dro_best.json` and `.txt`, both reloaded and verified (240 values, exact same official score). Prior final files preserved as `results/final/dro_prev_-1.900654.json` and `.txt`.

## 2026-12-05 — DRO small-scale continuous refinement

- Checked for leftover Python workers: none. Free RAM 5.37 GB; disk 53.07 GB; 6 physical cores, so used 5 workers. Peak observed RAM during the run stayed around 66%, below the 85% limit.
- Kept the existing search logic and validated updater intact; added optional `--checkpoint` and `--small-scales` controls. Seeds 80–82 used new RNG seeds from prior pool-based checkpoint starts. Seeds 83–84 resumed the seed 72 best checkpoint with continuous perturbation scales of 0.05, 0.1, 0.2, and 0.3 grid cell; pool swaps remained enabled.
- Stopped at minute 63 when all five seeds had been flat for at least 25 minutes. Final official scores/cells and last improvement: seed 80 -1.906603212374 / 3,205 (about minute 36.3); seed 81 -1.911362284355 / 3,213 (about minute 37.0); seed 82 -1.908982748364 / 3,209 (no improvement); seed 83 -1.913741820345 / 3,217 (no improvement); seed 84 -1.913741820345 / 3,217 (no improvement). Median -1.911362284355; best -1.913741820345. Proposal rates at stop were about 5.2k/s for all five; accepted counts were logged separately.
- Scanned and verified the best checkpoint with `results/official_dro_40.py`: 240 values, -1.9137418203450327, 3,217 weakest-epoch cells. This ties the current best and is not strictly better, so `results/final/dro_best.json/.txt` and the preserved previous vector were left unchanged.
