"""DSR: DSATUR, Shrink and Repair - graph coloring.

1. DSATUR builds a first valid coloring.
2. Shrink: delete one color and give its vertices other colors (this makes conflicts).
3. Repair: change one vertex color at a time until no conflict is left (with a tabu rule).
A conflict = an edge whose two ends have the same color.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def dsatur(A):
    """Color next the vertex that sees the most different colors."""
    n = A.shape[0]
    deg = A.sum(1)
    color = np.full(n, -1)
    seen = np.zeros((n, n), np.bool_)       # seen[v, c]: a neighbour of v has color c
    sat = np.zeros(n, np.int64)
    for _ in range(n):
        v = -1
        for u in range(n):
            if color[u] < 0 and (v < 0 or sat[u] > sat[v] or (sat[u] == sat[v] and deg[u] > deg[v])):
                v = u
        c = 0
        while seen[v, c]:
            c += 1
        color[v] = c
        for u in range(n):
            if A[v, u] and not seen[u, c]:
                seen[u, c] = True
                sat[u] += 1
    return color


@njit(cache=True)
def repair(A, color, k, max_steps, seed):
    """Try to remove all conflicts using k colors. Changes color in place."""
    np.random.seed(seed)
    n = A.shape[0]
    same = np.zeros((n, k), np.int64)       # same[v, c]: neighbours of v with color c
    for v in range(n):
        for u in range(n):
            if A[v, u]:
                same[v, color[u]] += 1
    conflicts = 0
    for v in range(n):
        conflicts += same[v, color[v]]
    conflicts //= 2
    tabu = np.zeros((n, k), np.int64)
    best_seen = conflicts
    for step in range(1, max_steps + 1):
        if conflicts == 0:
            return True
        best_d, bv, bc, ties, bad = 1 << 40, -1, -1, 0, 0
        for v in range(n):
            old = color[v]
            if same[v, old] == 0:
                continue
            bad += 1
            for c in range(k):
                if c == old:
                    continue
                d = same[v, c] - same[v, old]
                # tabu moves are allowed only if they give a new record
                if tabu[v, c] > step and conflicts + d >= best_seen:
                    continue
                if d < best_d:
                    best_d, bv, bc, ties = d, v, c, 1
                elif d == best_d:
                    ties += 1
                    if np.random.randint(ties) == 0:
                        bv, bc = v, c
        if bv < 0:
            continue
        old = color[bv]
        for u in range(n):
            if A[bv, u]:
                same[u, old] -= 1
                same[u, bc] += 1
        color[bv] = bc
        conflicts += best_d
        tabu[bv, old] = step + int(0.6 * bad) + np.random.randint(10)
        best_seen = min(best_seen, conflicts)
    return conflicts == 0


@njit(cache=True)
def shrink(A, color, k):
    """Remove the smallest color; give its vertices the color with fewest conflicts."""
    n = color.size
    count = np.zeros(k, np.int64)
    for v in range(n):
        count[color[v]] += 1
    gone = np.argmin(count)
    new = color.copy()
    for v in range(n):
        if color[v] == gone:
            new[v] = -1
        elif color[v] == k - 1:              # rename the last color to the removed one
            new[v] = gone
    for v in range(n):
        if new[v] < 0:
            used = np.zeros(k - 1, np.int64)
            for u in range(n):
                if A[v, u] and new[u] >= 0:
                    used[new[u]] += 1
            new[v] = np.argmin(used)
    return new


def solve(A, max_steps=100_000, seed=1, lower=1):
    """Return (colors array, number of colors, number of colors after DSATUR)."""
    best = dsatur(A)
    k = first = int(best.max()) + 1
    while k > max(lower, 1):
        trial = shrink(A, best, k)
        if not repair(A, trial, k - 1, max_steps, seed):
            break
        best, k = trial, k - 1
    return best, k, first


@njit(cache=True)
def greedy_clique(A, restarts, seed):
    """Lower bound: any clique of size s needs s colors."""
    np.random.seed(seed)
    n = A.shape[0]
    best = 1
    for _ in range(restarts):
        cand = np.ones(n, np.bool_)
        size = 0
        while True:
            pick, ties = -1, 0
            for v in range(n):
                if cand[v]:
                    ties += 1
                    if np.random.randint(ties) == 0:
                        pick = v
            if pick < 0:
                break
            size += 1
            cand &= A[pick]
        best = max(best, size)
    return best
