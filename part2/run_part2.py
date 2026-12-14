"""Run all four algorithms. Usage: python run_part2.py [time_limit_seconds] [names...]"""
import csv, os, sys, time
import numpy as np
from tsplib_io import read, tour_length
from nearest_neighbor import nearest_neighbor
from genetic import genetic
from brute_force import brute_force
from branch_and_bound import branch_and_bound

OPTIMAL = {"ali535": 202339, "att48": 10628, "att532": 27686, "d198": 15780, "d493": 35002,
           "d657": 48912, "d1291": 50801, "d1655": 62128, "fl1400": 20127, "fl3795": 28772,
           "fnl4461": 182566, "gr431": 171414, "pa561": 2763, "pcb3038": 137694,
           "pla7397": 23260728, "rat575": 6773, "rl11849": 923288}
POPULATION, GENERATIONS, MUTATION = 30, 100, 0.2
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def timed(f, *args):
    start = time.perf_counter()
    result = f(*args)
    return result, time.perf_counter() - start


def check(tour, n):
    assert np.array_equal(np.sort(tour), np.arange(n)), "not a valid tour"


def main():
    limit = float(sys.argv[1]) if len(sys.argv) > 1 else 60
    names = sys.argv[2:] or list(OPTIMAL)
    # compile every function on a tiny example, so it is not counted in the times
    P = np.random.default_rng(0).random((8, 2)) * 100
    M = np.zeros((1, 1), np.int64)
    nearest_neighbor(8, 0, P, M, 0); genetic(8, 0, P, M, 4, 2)
    brute_force(8, 0, P, M, 5); branch_and_bound(8, 0, P, M, 30)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    path = os.path.join(ROOT, "results", "part2.csv")
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow("name n optimal nn nn_s ga ga_s bf bf_s bf_done bb bb_s bb_done".split())
        for name in names:
            n, kind, P, M = read(os.path.join(ROOT, "part2", "tsplib", name + ".tsp"))
            nn, nn_s = timed(nearest_neighbor, n, kind, P, M, 0)
            ga, ga_s = timed(genetic, n, kind, P, M, POPULATION, GENERATIONS, MUTATION)
            (bf, bf_len, bf_done), bf_s = timed(brute_force, n, kind, P, M, limit)
            (bb, bb_len, bb_done), bb_s = timed(branch_and_bound, n, kind, P, M, limit)
            for t in (nn, ga, bf, bb):
                check(t, n)
            row = [name, n, OPTIMAL[name], tour_length(nn, kind, P, M), round(nn_s, 4),
                   tour_length(ga, kind, P, M), round(ga_s, 2), bf_len, round(bf_s, 2), int(bf_done),
                   bb_len, round(bb_s, 2), int(bb_done)]
            out.writerow(row)
            f.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
