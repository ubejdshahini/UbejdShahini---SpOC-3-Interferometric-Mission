"""Parallel benchmark of PyGMO algorithms on the interferometric mission problem."""
import os
import sys

# Set these before NumPy (and any library that may load a threaded BLAS) is imported.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import multiprocessing as mp
import time
import numpy as np
import pygmo as pg
import matplotlib.pyplot as plt

from src.problem import udp as UDP

POP_SIZE = 50
CHUNK = 1
WORKERS = 5
MAX_JOB_SECONDS = 15 * 60
ALGOS = ["sade", "de1220", "de", "pso", "cmaes", "sga", "abc", "gwo"]
SEEDS = list(range(5))
BUDGET = 20_000


def make(name, seed, generations):
    """Return a PyGMO algorithm configured for this evolve call."""
    ctors = {
        "sade": lambda: pg.sade(gen=generations, memory=True, seed=seed),
        "de1220": lambda: pg.de1220(gen=generations, memory=True, seed=seed),
        "de": lambda: pg.de(gen=generations, seed=seed),
        "pso": lambda: pg.pso(gen=generations, memory=True, seed=seed),
        "cmaes": lambda: pg.cmaes(gen=generations, memory=True, force_bounds=True, seed=seed),
        "sga": lambda: pg.sga(gen=generations, seed=seed),
        "abc": lambda: pg.bee_colony(gen=generations, seed=seed),
        "gwo": lambda: pg.gwo(gen=generations, seed=seed),
    }
    return pg.algorithm(ctors[name]())


def run_job(job):
    """Run one job, stopping on no progress or its wall-clock deadline."""
    name, seed, budget = job
    started = time.perf_counter()
    prob = pg.problem(UDP)
    pop = pg.population(prob, POP_SIZE, seed=seed)
    algo = make(name, seed, CHUNK)
    cut_reason = None
    while pop.problem.get_fevals() < budget:
        if time.perf_counter() - started >= MAX_JOB_SECONDS:
            cut_reason = "time_limit"
            break
        before = pop.problem.get_fevals()
        remaining = budget - pop.problem.get_fevals()
        generations = min(CHUNK, remaining // POP_SIZE)
        if generations < 1:
            raise RuntimeError(f"Cannot spend exact remaining budget: {remaining}")
        if generations != CHUNK:
            # The last partial chunk is sized to hit the exact evaluation budget.
            algo = make(name, seed, generations)
        pop = algo.evolve(pop)
        after = pop.problem.get_fevals()
        if after <= before:
            cut_reason = "no_eval_progress"
            break
        if time.perf_counter() - started >= MAX_JOB_SECONDS:
            cut_reason = "time_limit"
            break
    evaluations = pop.problem.get_fevals()
    if evaluations > budget:
        raise RuntimeError(f"{name} seed={seed} used {evaluations}, expected {budget}")
    if evaluations < budget and cut_reason is None:
        cut_reason = "incomplete_budget"
    return name, seed, float(pop.champion_f[0]), pop.champion_x, time.perf_counter() - started, evaluations, cut_reason


def run_stage(algos, seeds, budget, workers=WORKERS):
    jobs = [(name, seed, budget) for name in algos for seed in seeds]
    result_map = {name: [] for name in algos}
    best_overall = (np.inf, None, None)
    durations = []
    cut_short = []
    with mp.Pool(processes=workers) as pool:
        for done, (name, seed, objective, x, elapsed, evaluations, cut_reason) in enumerate(
            pool.imap_unordered(run_job, jobs), start=1
        ):
            durations.append(elapsed)
            if cut_reason is None and evaluations == budget:
                result_map[name].append(objective)
                if objective < best_overall[0]:
                    best_overall = (objective, name, x)
                state = "complete"
            else:
                cut_short.append((name, seed, objective, evaluations, cut_reason))
                state = f"cut_short reason={cut_reason}"
            print(
                f"finished={done}/{len(jobs)} algo={name} seed={seed} "
                f"objective={objective:.8f} elapsed={elapsed:.2f}s evals={evaluations} "
                f"status={state}",
                flush=True,
            )
    return result_map, best_overall, jobs, durations, cut_short


def report_summary(algos, result_map):
    print("\n=== SUMMARY (lower objective is better) ===", flush=True)
    print(f"{'algo':8s} {'best':>14s} {'mean':>14s} {'std':>14s}", flush=True)
    for name in sorted((key for key in algos if result_map[key]), key=lambda key: min(result_map[key])):
        values = np.asarray(result_map[name])
        print(f"{name:8s} {values.min():14.8f} {values.mean():14.8f} {values.std():14.8f}", flush=True)
    for name in algos:
        if not result_map[name]:
            print(f"{name:8s} {'NO COMPLETE RUNS':>44s}", flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--algos", nargs="+", default=ALGOS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    args = parser.parse_args()
    algos, seeds, budget = args.algos, args.seeds, args.budget
    os.makedirs("results", exist_ok=True)
    log = open("results/benchmark_log.txt", "a", buffering=1, encoding="utf-8")
    import contextlib
    class Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, value):
            for stream in self.streams:
                stream.write(value)
                stream.flush()
        def flush(self):
            for stream in self.streams:
                stream.flush()
    console = sys.__stdout__
    with log, contextlib.redirect_stdout(Tee(console, log)), contextlib.redirect_stderr(Tee(sys.__stderr__, log)):
        started = time.perf_counter()
        print(f"Config: ALGOS={algos}, SEEDS={seeds}, BUDGET={budget}, WORKERS={WORKERS}", flush=True)
        result_map, best_overall, _, durations, cut_short = run_stage(algos, seeds, budget)
        report_summary(algos, result_map)
        if best_overall[1] is not None:
            objective, name, x = best_overall
            np.save("results/best_x_benchmark.npy", x)
            print(f"\nBEST: {name} objective={objective:.8f} (saved to results/best_x_benchmark.npy)", flush=True)
        else:
            print("\nBEST: no full-budget job completed; no benchmark solution saved", flush=True)
        plotted = [name for name in algos if result_map[name]]
        if plotted:
            plt.figure(figsize=(10, 5))
            plt.boxplot([result_map[name] for name in plotted], tick_labels=plotted)
            plt.ylabel("objective f (lower is better)")
            plt.title(f"Algorithm comparison, {budget} evaluations, {len(seeds)} seeds")
            plt.tight_layout()
            plt.savefig("results/benchmark_boxplot.png", dpi=150)
        if cut_short:
            print(f"Jobs cut short: {len(cut_short)} (details are in each job's completion line above).", flush=True)
        print(f"Stage elapsed: {time.perf_counter() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
