"""Continuous-state DRO search; standalone so the validated search stays untouched."""
import argparse, os, re, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import search_dro40_numba as base

OUT = Path(__file__).parent
POOL_PATH = OUT / "dro40_pool_fitted_1m.npy"
LOG = OUT / "dro40_cont_log.txt"

def state_sites(x):
    return base._sites_for(np.asarray(x, dtype=np.float64).reshape(1, 6), base.ST[:, :3, :].copy())[0]

def count_score(lag, nz):
    # Integer comparison unit: number of distinct filled lag cells in weakest epoch.
    sums = np.asarray(nz, dtype=np.int64).sum(axis=1)
    return int(sums.min()), sums

def score_states(states, sites):
    occ, active, acount, lag, nz = base.counts_make()
    for site in sites:
        base._apply(site, 1, occ, active, acount, lag, nz)
    return count_score(lag, nz), (occ, active, acount, lag, nz)

def vector(states):
    return np.asarray(states, dtype=np.float64).T.reshape(-1)

def official_check(states, expected_cells=None):
    x = vector(states)
    if x.size != 240:
        raise AssertionError(f"decision vector length {x.size}, expected 240")
    official = float(base.U.fitness(x)[0])
    if expected_cells is not None and round(abs(official) * 1681) != expected_cells:
        raise AssertionError(f"cell count mismatch: evaluator={round(abs(official)*1681)} incremental={expected_cells}")
    return official

def load_pool():
    states = np.load(POOL_PATH, mmap_mode="r").astype(np.float32)
    sites = base._sites_for(states, base.ST[:, :3, :].copy())
    valid = np.all(sites >= 0, axis=(1, 2))
    states = np.asarray(states[valid], dtype=np.float32)
    sites = np.asarray(sites[valid], dtype=np.int16)
    return states, sites

def validate(nsets=200):
    pool, psites = load_pool()
    rng = np.random.default_rng(20261205)
    tested = 0
    # 200 independent random 40-sets, with 2 or 3 continuous moves applied and
    # the incremental count checked against the official evaluator after each.
    for k in range(nsets):
        ids = rng.choice(len(pool), 40, replace=False)
        states = pool[ids].astype(np.float64)
        sites = psites[ids].copy()
        expected, counts = score_states(states, sites)
        official = official_check(states, expected[0])
        if official != -base._score(counts[3], counts[4])[0]:
            raise AssertionError("official score mismatch before continuous moves")
        move_count = 2 + k % 2
        for m in range(move_count):
            slot = int(rng.integers(40))
            accepted = False
            for _ in range(100):
                trial = states[slot].copy()
                # Exercise the same RMS displacement range (0.2–1 grid cell).
                target = float(rng.uniform(.2, 1.0)) * (2.0 / base.G) / np.sqrt(9.0)
                sens = np.sqrt(np.sum(base.ST[:3, :3, :] ** 2, axis=(0, 1)))
                sens[sens < 1e-12] = 1.0
                sigmas = target / sens
                trial += rng.normal(size=6) * sigmas
                if np.any(np.abs(trial[:3]) > 1.0) or np.any(np.abs(trial[3:]) > 10.0):
                    continue
                newsite = state_sites(trial)
                if np.any(newsite < 0):
                    continue
                if any(np.array_equal(trial, states[j]) for j in range(40) if j != slot):
                    continue
                base._apply(sites[slot], -1, *counts)
                base._apply(newsite, 1, *counts)
                states[slot] = trial
                sites[slot] = newsite
                accepted = True
                break
            if not accepted:
                continue
            cells, sums = count_score(counts[3], counts[4])
            official = official_check(states, cells)
            inc_score = -base._score(counts[3], counts[4])[0]
            if official != inc_score or round(abs(official) * 1681) != cells:
                raise AssertionError(f"score mismatch at set={k} move={m}: {official} vs {inc_score}")
        tested += 1
    print(f"OFFICIAL_PARITY {tested}/{nsets}; includes 2–3 continuous moves per set; vector length=240", flush=True)

def source_starts():
    # Use diverse best vectors from the most recent fresh fitted-pool seeds.
    names = [
        "dro40_fitted_seed50_best_-1.894705532_20261205_034241_373448000.npz",
        "dro40_fitted_seed51_best_-1.891136228_20261205_041739_455389000.npz",
        "dro40_fitted_seed52_best_-1.900654372_20261205_041739_450548000.npz",
        "dro40_fitted_seed53_best_-1.898274836_copied_from_44.npz",
        "dro40_fitted_seed54_best_-1.894705532_20261205_041241_584068000.npz",
    ]
    starts = []
    for name in names:
        p = OUT / name
        if not p.exists():
            continue
        with np.load(p) as z:
            starts.append(np.asarray(z["vector"], dtype=np.float64).reshape(6, 40).T)
    if len(starts) < 5:
        raise FileNotFoundError("Could not load five fitted-pool seed checkpoints for warm starts")
    return starts

def append_log(text, path):
    with open(path, "a", encoding="utf-8", buffering=1) as f:
        f.write(text + "\n"); f.flush(); os.fsync(f.fileno())

def save_best(seed, states, cells, sums, path):
    score = -cells / 1681.0
    prior = existing_best_cells(seed)
    if cells <= prior:
        for old in OUT.glob(f"dro40_cont_seed{seed}_best_*.npz"):
            m = re.search(r"_best_(\d+)_", old.name)
            if m and int(m.group(1)) == prior:
                return old
    ts = time.strftime("%Y%m%d_%H%M%S")
    out = OUT / f"dro40_cont_seed{seed}_best_{cells}_{ts}.npz"
    tmp = out.with_suffix(".npz.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, vector=vector(states), cells=int(cells), score=float(score), epoch_cells=np.asarray(sums, dtype=np.int64), seed=int(seed))
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, out)
    return out

def existing_best_cells(seed):
    vals = []
    for p in OUT.glob(f"dro40_cont_seed{seed}_best_*.npz"):
        m = re.search(r"_best_(\d+)_", p.name)
        if m: vals.append(int(m.group(1)))
    return max(vals, default=-1)

def run_seed(seed, minutes, start, pool, poolsites, log_path, small_scales=False):
    rng = np.random.default_rng(seed + 917331)
    states = np.asarray(start, dtype=np.float64).copy()
    sites = base._sites_for(states, base.ST[:, :3, :].copy())
    if np.any(sites < 0):
        raise ValueError(f"seed {seed} warm start contains an out-of-grid state")
    (current, sums), counts = score_states(states, sites)
    verified = official_check(states, current)
    if round(abs(verified) * 1681) != current:
        raise AssertionError("warm start official verification failed")
    best = current; best_states = states.copy(); best_sums = sums.copy()
    deadline = time.monotonic() + minutes * 60.0
    last_log = time.monotonic(); last_improve = 0.0; last_checkpoint = time.monotonic() + 300
    proposals = accepted = 0; temp = .003
    sens = np.sqrt(np.sum(base.ST[:3, :3, :] ** 2, axis=(0, 1))); sens[sens < 1e-12] = 1.0
    # Default scales remain unchanged; refinement runs may select 0.05–0.3 cell.
    scale_cells = [.05, .1, .2, .3] if small_scales else [.2, .4, .7, 1.0]
    cell_sigmas = (np.asarray(scale_cells)[:, None] * (2.0 / base.G) / np.sqrt(9.0)) / sens[None, :]
    while time.monotonic() < deadline:
        proposals += 1
        if rng.random() < .5:
            # Pool swap.
            j = int(rng.integers(len(pool)))
            candidate = pool[j].astype(np.float64)
            newsite = poolsites[j]
            slot = int(rng.integers(40))
            if any(np.array_equal(candidate, states[q]) for q in range(40) if q != slot):
                continue
        else:
            # Local continuous proposal, with the same linear STM propagation.
            slot = int(rng.integers(40))
            scale = int(rng.integers(4))
            candidate = states[slot] + rng.normal(size=6) * cell_sigmas[scale]
            if np.any(np.abs(candidate[:3]) > 1.0) or np.any(np.abs(candidate[3:]) > 10.0):
                continue
            newsite = state_sites(candidate)
            if np.any(newsite < 0) or any(np.array_equal(candidate, states[q]) for q in range(40) if q != slot):
                continue
        oldsite = sites[slot].copy()
        base._apply(oldsite, -1, *counts)
        base._apply(newsite, 1, *counts)
        newcells, newsums = count_score(counts[3], counts[4])
        delta = newcells - current
        # Official score units: integer cell delta / 1681, temperature is normalized score.
        accept = delta >= 0 or rng.random() < np.exp(max(-80.0, (delta / 1681.0) / temp))
        if accept:
            states[slot] = candidate.copy(); sites[slot] = newsite.copy()
            current = newcells; sums = newsums; accepted += 1
            if current > best:
                best = current; best_states = states.copy(); best_sums = sums.copy(); last_improve = time.monotonic() - (deadline - minutes * 60)
        else:
            base._apply(newsite, -1, *counts)
            base._apply(oldsite, 1, *counts)
        now = time.monotonic(); elapsed = now - (deadline - minutes * 60)
        if now - last_log >= 60:
            msg = f"{time.strftime('%Y-%m-%d %H:%M:%S')} seed={seed} elapsed_min={elapsed/60:.2f} best={-best/1681:.12f} cells={best} epoch_cells={best_sums.tolist()} proposals_per_sec={proposals/max(elapsed,1e-9):.2f} accepted={accepted} acceptance={accepted/max(proposals,1):.6f} temp={temp:.7g} last_improve_min={(elapsed-last_improve)/60:.2f}"
            append_log(msg, log_path); print(msg, flush=True); last_log = now
        if now >= last_checkpoint:
            prior = existing_best_cells(seed)
            if best > prior:
                save_best(seed, best_states, best, best_sums, log_path)
            last_checkpoint += 300
        # Match the validated search's cooling cadence: once per 1,000 proposals.
        if proposals % 1000 == 0:
            temp = max(.0002, temp * .999)
    elapsed = minutes * 60
    path = save_best(seed, best_states, best, best_sums, log_path)
    official = official_check(best_states, best)
    msg = f"DONE seed={seed} minutes={minutes} best={-best/1681:.12f} cells={best} official={official:.15f} epoch_cells={best_sums.tolist()} proposals_per_sec={proposals/max(elapsed,1e-9):.2f} accepted={accepted} last_improve_min={(elapsed-last_improve)/60:.2f} checkpoint={path.name}"
    append_log(msg, log_path); print(msg, flush=True)
    return best, path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["validate", "worker"], required=True)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--start", type=int, default=0); p.add_argument("--log", default=str(LOG))
    p.add_argument("--checkpoint", default=None); p.add_argument("--small-scales", action="store_true")
    a = p.parse_args()
    if a.mode == "validate":
        validate(200); return
    pool, poolsites = load_pool(); starts = source_starts()
    if a.checkpoint:
        with np.load(a.checkpoint) as z:
            start = np.asarray(z["vector"], dtype=np.float64).reshape(6, 40).T
    else:
        start = starts[a.start]
    best, path = run_seed(a.seed, a.minutes, start, pool, poolsites, Path(a.log), a.small_scales)
    print(f"FINAL seed={a.seed} best={-best/1681:.12f} cells={best} checkpoint={path}", flush=True)

if __name__ == "__main__": main()
