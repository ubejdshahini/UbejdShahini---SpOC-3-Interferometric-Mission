import numpy as np
import pygmo as pg
import problem


def main():
    prob = pg.problem(problem.udp)

    algo = pg.algorithm(pg.sade(gen=200))
    algo.set_verbosity(10)

    pop = pg.population(prob, size=100, seed=1)
    pop = algo.evolve(pop)

    print("best f:", pop.champion_f)
    np.save("results/best_x.npy", pop.champion_x)


if __name__ == "__main__":
    main()
