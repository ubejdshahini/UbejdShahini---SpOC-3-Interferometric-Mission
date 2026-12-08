"""Verify DRO checkpoints created by run_dro_many.ps1 and promote a strict best."""
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FINAL = HERE / "final"
OLD_BEST_CELLS = 3217

sys.path.insert(0, str(HERE))
import official_dro_40 as official


def main():
    run_logs = sorted(HERE.glob("dro_many_log_seed*.txt"))
    if not run_logs:
        raise SystemExit("No dro_many per-seed logs found; nothing to verify.")
    seeds = set()
    for log in run_logs:
        match = re.fullmatch(r"dro_many_log_seed(\d+)\.txt", log.name)
        if match:
            seeds.add(int(match.group(1)))
    candidates = []
    for seed in sorted(seeds):
        pattern = str(HERE / f"dro40_cont_seed{seed}_best_*.npz")
        for path in sorted(glob.glob(pattern)):
            with np.load(path) as data:
                if "vector" not in data:
                    raise ValueError(f"Checkpoint lacks 'vector': {path}")
                vector = np.asarray(data["vector"], dtype=np.float64).reshape(-1)
                stored_cells = int(data["cells"]) if "cells" in data else None
            if vector.size != 240:
                raise ValueError(f"Expected 240 decision values, got {vector.size}: {path}")
            score = float(official.udp.fitness(vector)[0])
            cells = round(abs(score) * 1681)
            if stored_cells is not None and cells != stored_cells:
                raise AssertionError(f"Checkpoint cell count mismatch: {path}: stored={stored_cells}, official={cells}")
            candidates.append({"path": Path(path), "vector": vector, "score": score, "cells": cells, "seed": seed})

    if not candidates:
        raise SystemExit("No checkpoint files were found for the logged run seeds.")
    candidates.sort(key=lambda row: (row["cells"], -row["score"]), reverse=True)
    print("rank\tseed\tcells\tofficial_score\tcheckpoint")
    for rank, row in enumerate(candidates[:5], 1):
        print(f"{rank}\t{row['seed']}\t{row['cells']}\t{row['score']:.15f}\t{row['path'].name}")

    best = candidates[0]
    print(f"BEST cells={best['cells']} official_score={best['score']:.15f} vector_values={best['vector'].size}")
    if best["cells"] <= OLD_BEST_CELLS:
        print(f"UNCHANGED: best has {best['cells']} cells; promotion requires strictly more than {OLD_BEST_CELLS}.")
        return

    old_json = FINAL / "dro_best.json"
    old_txt = FINAL / "dro_best.txt"
    previous_json = FINAL / "dro_prev_-1.913742.json"
    previous_txt = FINAL / "dro_prev_-1.913742.txt"
    if not old_json.is_file() or not old_txt.is_file():
        raise FileNotFoundError("Current final DRO JSON/TXT files must exist before promotion.")
    if previous_json.exists() or previous_txt.exists():
        raise FileExistsError("A dro_prev_-1.913742 destination already exists; refusing to overwrite it.")

    values = [float(x) for x in best["vector"]]
    temp_json = FINAL / "dro_best.json.tmp"
    temp_txt = FINAL / "dro_best.txt.tmp"
    temp_json.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp_txt.write_text("".join(repr(value) + "\n" for value in values), encoding="utf-8")

    # Read both temporary files back and verify before moving the current final aside.
    loaded_json = np.asarray(json.loads(temp_json.read_text(encoding="utf-8")), dtype=np.float64)
    loaded_txt = np.asarray([float(line) for line in temp_txt.read_text(encoding="utf-8").splitlines()], dtype=np.float64)
    if loaded_json.size != 240 or loaded_txt.size != 240:
        raise AssertionError("Serialized decision vector must contain 240 values.")
    score_json = float(official.udp.fitness(loaded_json)[0])
    score_txt = float(official.udp.fitness(loaded_txt)[0])
    if abs(score_json - best["score"]) >= 1e-12 or abs(score_txt - best["score"]) >= 1e-12:
        raise AssertionError(f"Temporary-file score verification failed: JSON={score_json}, TXT={score_txt}, expected={best['score']}")
    if round(abs(score_json) * 1681) != best["cells"] or round(abs(score_txt) * 1681) != best["cells"]:
        raise AssertionError("Temporary files do not reproduce the best integer cell count.")

    os.replace(old_json, previous_json)
    os.replace(old_txt, previous_txt)
    os.replace(temp_json, old_json)
    os.replace(temp_txt, old_txt)
    print(f"PROMOTED score={score_json:.15f} cells={best['cells']} json={old_json} txt={old_txt}")
    print(f"RELOADED official scores: JSON={score_json:.15f} TXT={score_txt:.15f}; abs_diff={abs(score_json-score_txt):.3g}")


if __name__ == "__main__":
    main()
