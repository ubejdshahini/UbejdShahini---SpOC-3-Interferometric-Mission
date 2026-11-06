import time
import numpy as np
import pygmo as pg
import problem


def main():
    prob = pg.problem(problem.udp)
    print(prob)

    lb, ub = prob.get_bounds()
    print("dimension:", len(lb))

    rng = np.random.default_rng(0)
    scores = []
    t0 = time.time()
    for _ in range(50):
        x = rng.uniform(lb, ub)
        scores.append(prob.fitness(x)[0])
    dt = (time.time() - t0) / 50

    print(f"time per evaluation: {dt:.4f} s")
    print(f"random scores: best={min(scores):.4f}  mean={np.mean(scores):.4f}")


if __name__ == "__main__":
    main()
