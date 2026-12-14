"""Color all 32 benchmark graphs, check every answer, write results/part1.csv."""
import csv, os, sys, time
import numpy as np
from graphs import BENCHMARKS, load
from coloring import solve, greedy_clique

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data")
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000


def coloring_graph(bench):
    """The benchmark graph itself. graphs.load returns the vertex cover graph,
    which for DIMACS benchmarks is the complement of the original graph."""
    A = load(bench, DATA)
    if not bench[0].startswith("graph"):
        A = ~A
        np.fill_diagonal(A, False)
    return A


for _ in range(2):                              # compile before timing
    g = coloring_graph(BENCHMARKS[1]); solve(g, 50); greedy_clique(g, 2, 1)
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
with open(os.path.join(ROOT, "results", "part1.csv"), "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["name", "n", "edges", "lower", "colors", "dsatur", "seconds"])
    for bench in BENCHMARKS:
        name, n, opt_mvc = bench[:3]
        A = coloring_graph(bench)
        # known maximum clique of DIMACS graphs = n - optimal MVC (teacher's table)
        lower = greedy_clique(A, 2000, 1) if name.startswith("graph") else n - opt_mvc
        start = time.perf_counter()
        color, k, first = solve(A, STEPS, 1, lower)
        secs = time.perf_counter() - start
        u, v = np.nonzero(A)
        assert (color[u] != color[v]).all(), name + ": two neighbours share a color"
        assert len(set(color.tolist())) == k >= lower
        out.writerow([name, n, len(u) // 2, lower, k, first, round(secs, 3)])
        f.flush()
        print(f"{name:16s} n={n:4d} lower={lower:4d} colors={k:4d} dsatur={first:4d} time={secs:.2f}s", flush=True)
