"""Parallel benchmark of PyGMO algorithms on the interferometric mission problem."""
import os
import sys

# Set these before NumPy (and any library that may load a threaded BLAS) is imported.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import multiprocessing as mp
import csv
import json
import time
import numpy as np
import pygmo as pg
import matplotlib.pyplot as plt

from src.problem import udp as UDP

POP_SIZE = 50
CHUNK = 1
WORKERS = 5
MAX_JOB_SECONDS = 15 * 60
ALGOS = ["sade", "de1220", "de", "pso", "cmaes_s0.001", "cmaes_s0.01", "cmaes_s0.1", "sga", "abc", "gwo"]
SEEDS = list(range(5))
BUDGET = 50_000
CSV_PATH = "results/stage2_jobs.csv"
NEAR_NEUTRAL_POSITION_AMPLITUDE = (0.25, 0.85)
NEAR_NEUTRAL_VELOCITY_LIMIT = 9.5


def seeded_candidate(rng):
    """Sample five satellite states in the near-neutral Floquet subspace.

    Each satellite gets independent N(0, 1) coefficients on the real and
    imaginary parts of the eigenvector whose eigenvalue is closest to 1.
    Its state is scaled by a U(0.25, 0.85) factor so initial position genes stay
    within +/-0.85 and velocity genes within +/-9.5.
    """
    eigenvalues, eigenvectors = np.linalg.eig(UDP.stms[-1])
    idx = int(np.argmin(np.abs(eigenvalues - 1)))
    basis = np.column_stack((eigenvectors[:, idx].real, eigenvectors[:, idx].imag))
    states = rng.normal(size=(UDP.n_sat, 2)) @ basis.T
    for i in range(UDP.n_sat):
        pos_peak = np.max(np.abs(states[i, :3]))
        vel_peak = np.max(np.abs(states[i, 3:]))
        scale = min(0.85 / max(pos_peak, 1e-15), NEAR_NEUTRAL_VELOCITY_LIMIT / max(vel_peak, 1e-15))
        scale *= rng.uniform(*NEAR_NEUTRAL_POSITION_AMPLITUDE)
        states[i] *= scale
    return np.concatenate([states[:, j] for j in range(6)])


def make_seeded_population(prob, seed, pop_size=POP_SIZE):
    """Build and fitness-evaluate a reproducible near-neutral population."""
    rng = np.random.default_rng(seed)
    pop = pg.population(prob, 0, seed=seed)
    for _ in range(pop_size):
        pop.push_back(seeded_candidate(rng))
    return pop


def make(name, seed, generations):
    """Return a PyGMO algorithm configured for this evolve call."""
    ctors = {
        "sade": lambda: pg.sade(gen=generations, memory=True, seed=seed),
        "de1220": lambda: pg.de1220(gen=generations, memory=True, seed=seed),
        "de": lambda: pg.de(gen=generations, seed=seed),
        "pso": lambda: pg.pso(gen=generations, memory=True, seed=seed),
        "cmaes_s0.001": lambda: pg.cmaes(gen=generations, sigma0=0.001, memory=True, force_bounds=True, seed=seed),
        "cmaes_s0.01": lambda: pg.cmaes(gen=generations, sigma0=0.01, memory=True, force_bounds=True, seed=seed),
        "cmaes_s0.1": lambda: pg.cmaes(gen=generations, sigma0=0.1, memory=True, force_bounds=True, seed=seed),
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
    pop_size = 16 if name == "abc" else POP_SIZE
    pop = make_seeded_population(prob, seed, pop_size)
    evals_per_gen = 2 * pop_size if name == "abc" else pop_size
    algo = make(name, seed, CHUNK)
    cut_reason = None
    while pop.problem.get_fevals() < budget:
        if time.perf_counter() - started >= MAX_JOB_SECONDS:
            cut_reason = "time_limit"
            break
        before = pop.problem.get_fevals()
        remaining = budget - pop.problem.get_fevals()
        generations = min(CHUNK, remaining // evals_per_gen)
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


CSV_FIELDS = ["algo", "seed", "budget", "evaluations", "objective", "elapsed", "status", "cut_reason", "x_json"]


def load_completed(algos, seeds, budget):
    requested = {(name, seed) for name in algos for seed in seeds}
    completed = {}
    try:
        with open(CSV_PATH, newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                key = (row["algo"], int(row["seed"]))
                if key in requested and int(row["budget"]) == budget and row["status"] == "complete" and int(row["evaluations"]) == budget:
                    completed[key] = row
    except FileNotFoundError:
        pass
    return completed


def append_job_csv(result, budget):
    name, seed, objective, x, elapsed, evaluations, cut_reason = result
    is_complete = cut_reason is None and evaluations == budget
    row = {
        "algo": name, "seed": seed, "budget": budget, "evaluations": evaluations,
        "objective": f"{objective:.17g}", "elapsed": f"{elapsed:.6f}",
        "status": "complete" if is_complete else "cut_short",
        "cut_reason": cut_reason or "",
        "x_json": json.dumps(np.asarray(x).tolist(), separators=(",", ":")),
    }
    new_file = not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()


def run_stage(algos, seeds, budget, workers=WORKERS):
    all_jobs = [(name, seed, budget) for name in algos for seed in seeds]
    resumed = load_completed(algos, seeds, budget)
    result_map = {name: [] for name in algos}
    best_overall = (np.inf, None, None)
    for (name, seed), row in resumed.items():
        objective = float(row["objective"])
        result_map[name].append(objective)
        if objective < best_overall[0]:
            best_overall = (objective, name, np.asarray(json.loads(row["x_json"]), dtype=float))
    jobs = [job for job in all_jobs if (job[0], job[1]) not in resumed]
    durations = [float(row["elapsed"]) for row in resumed.values()]
    cut_short = []
    print(f"Resuming: {len(resumed)} full-budget jobs already recorded in {CSV_PATH}; {len(jobs)} jobs remain.", flush=True)
    if not jobs:
        return result_map, best_overall, all_jobs, durations, cut_short

    with mp.Pool(processes=workers) as pool:
        iterator = pool.imap_unordered(run_job, jobs)
        done_now = 0
        next_report = time.perf_counter() + 600
        while done_now < len(jobs):
            timeout = max(0.1, next_report - time.perf_counter())
            try:
                result = iterator.next(timeout=timeout)
            except mp.TimeoutError:
                best_text = "none" if best_overall[1] is None else f"{best_overall[0]:.8f} ({best_overall[1]})"
                print(f"PROGRESS jobs_done={len(resumed) + done_now}/{len(all_jobs)} best_so_far={best_text}", flush=True)
                next_report = time.perf_counter() + 600
                continue
            name, seed, objective, x, elapsed, evaluations, cut_reason = result
            append_job_csv(result, budget)
            durations.append(elapsed)
            done_now += 1
            if cut_reason is None and evaluations == budget:
                result_map[name].append(objective)
                if objective < best_overall[0]:
                    best_overall = (objective, name, x)
                state = "complete"
            else:
                cut_short.append((name, seed, objective, evaluations, cut_reason))
                state = f"cut_short reason={cut_reason}"
            print(
                f"finished={len(resumed) + done_now}/{len(all_jobs)} algo={name} seed={seed} "
                f"objective={objective:.8f} elapsed={elapsed:.2f}s evals={evaluations} "
                f"status={state} csv={CSV_PATH}",
                flush=True,
            )
    return result_map, best_overall, all_jobs, durations, cut_short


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
    from datetime import datetime
    from zoneinfo import ZoneInfo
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
        print(f"Config: ALGOS={algos}, SEEDS={seeds}, BUDGET={budget}, WORKERS={WORKERS}, INIT=near-neutral", flush=True)
        result_map, best_overall, _, durations, cut_short = run_stage(algos, seeds, budget)
        report_summary(algos, result_map)
        verified_objective = None
        if best_overall[1] is not None:
            objective, name, x = best_overall
            np.save("results/best_x_benchmark.npy", x)
            verified_objective = float(UDP.fitness(x)[0])
            print(f"\nBEST: {name} objective={objective:.8f} (saved from full-budget job)", flush=True)
            print(f"VERIFY: reevaluated objective={verified_objective:.12f} match={abs(verified_objective - objective) < 1e-12}", flush=True)
        else:
            print("\nBEST: no full-budget job completed; no benchmark solution saved", flush=True)
        plotted = [name for name in algos if result_map[name]]
        if plotted:
            plt.figure(figsize=(max(10, len(plotted) * 1.2), 5))
            plt.boxplot([result_map[name] for name in plotted], tick_labels=plotted)
            plt.ylabel("objective f (lower is better)")
            plt.title(f"Algorithm comparison, {budget} evaluations, {len(seeds)} seeds")
            plt.xticks(rotation=30, ha="right")
            plt.tight_layout()
            plt.savefig("results/benchmark_boxplot.png", dpi=150)
            plt.close()
        if cut_short:
            print(f"Jobs cut short: {len(cut_short)} (details are in each job's completion line above).", flush=True)
        elapsed_total = time.perf_counter() - started
        print(f"Stage elapsed: {elapsed_total:.2f}s", flush=True)

        timestamp = datetime.now(ZoneInfo("Europe/Budapest")).strftime("%Y-%m-%d %H:%M %z")
        rows = []
        for name in algos:
            if result_map[name]:
                values = np.asarray(result_map[name])
                rows.append((float(values.min()), name, float(values.mean()), float(values.std()), len(values)))
        rows.sort()
        report = [
            "",
            "",
            f"## Stage 2 seeded benchmark ({timestamp})",
            "",
            f"- Configuration: algorithms={', '.join(algos)}; seeds={seeds}; budget={budget}; workers={WORKERS}; initialization=near-neutral.",
            f"- Runtime planning estimate: {len(algos) * len(seeds) * budget} evaluations at 5 ms each across {WORKERS} ideal workers = {len(algos) * len(seeds) * budget * 0.005 / WORKERS / 60:.1f} minutes.",
            f"- Resumable results are recorded per job in {CSV_PATH}; the benchmark log is results/benchmark_log.txt.",
            f"- Best-vector verification: saved only after a full-budget job; saved objective={best_overall[0]:.12f}; reevaluated objective={verified_objective:.12f}." if best_overall[1] is not None else "- No full-budget job completed; no best vector was saved.",
            f"- Boxplot: results/benchmark_boxplot.png. Stage elapsed: {elapsed_total / 60:.2f} minutes.",
            "",
            "| Algorithm | Best | Mean | Std. dev. | Full jobs |",
            "|---|---:|---:|---:|---:|",
        ]
        for best, name, mean, std, count in rows:
            report.append(f"| {name} | {best:.8f} | {mean:.8f} | {std:.8f} | {count} |")
        for name in algos:
            if not result_map[name]:
                report.append(f"| {name} | n/a | n/a | n/a | 0 |")
        if cut_short:
            report.extend(["", f"- Cut-short jobs: {len(cut_short)}. They remain resumable and are excluded from statistics."])
        with open("results/benchmark_report.md", "a", encoding="utf-8") as report_file:
            report_file.write("\n".join(report) + "\n")
        print("Updated results/benchmark_report.md", flush=True)


if __name__ == "__main__":
    main()
