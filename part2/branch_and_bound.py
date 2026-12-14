"""Branch and Bound with the Held-Karp 1-tree lower bound.

1-tree = minimum spanning tree of cities 1..n-1 plus the 2 cheapest edges of city 0.
Every tour is a 1-tree, so the cheapest 1-tree is a lower bound.
City penalties (pi) push the 1-tree towards degree 2 everywhere.
If a branch's bound >= best tour found, the branch is cut.
To branch, take a city of degree > 2 and forbid / force its tree edges.
"""
import time
import numpy as np
from numba import njit
from tsplib_io import dist, tour_length
from nearest_neighbor import nearest_neighbor
from genetic import neighbour_lists, two_opt

FORCED, BANNED = -1e9, 1e12


@njit(cache=True)
def one_tree(pi, state, kind, P, M):
    """state[i, j]: 0 free, 1 forced, -1 banned. Returns (cost, parent, two ends of city 0, degree)."""
    n = pi.size
    key = np.full(n, np.inf)
    parent = np.full(n, -1)
    done = np.zeros(n, np.bool_)
    deg = np.zeros(n, np.int64)
    total = 0.0
    key[1] = 0.0
    done[0] = True
    for _ in range(n - 1):
        u, low = -1, np.inf
        for v in range(1, n):
            if not done[v] and key[v] < low:
                u, low = v, key[v]
        done[u] = True
        if parent[u] >= 0:
            p = parent[u]
            s = state[u, p]
            total += (dist(u, p, kind, P, M) + pi[u] + pi[p]) if s >= 0 else BANNED
            deg[u] += 1
            deg[p] += 1
        for v in range(1, n):
            if not done[v]:
                s = state[u, v]
                c = FORCED if s == 1 else (BANNED if s == -1 else dist(u, v, kind, P, M) + pi[u] + pi[v])
                if c < key[v]:
                    key[v], parent[v] = c, u
    ends = np.array([-1, -1])
    for k in range(2):
        best, low = -1, np.inf
        for v in range(1, n):
            if k == 1 and v == ends[0]:
                continue
            s = state[0, v]
            c = FORCED if s == 1 else (BANNED if s == -1 else dist(0, v, kind, P, M) + pi[v])
            if c < low:
                best, low = v, c
        ends[k] = best
        total += (dist(0, best, kind, P, M) + pi[0] + pi[best]) if state[0, best] >= 0 else BANNED
        deg[0] += 1
        deg[best] += 1
    return total, parent, ends, deg


def branch_and_bound(n, kind, P, M, limit):
    """Return (tour, length, finished)."""
    start = time.perf_counter()
    timed_out = lambda: time.perf_counter() - start > limit
    # first upper bound: Nearest Neighbor + 2-opt
    best_tour = two_opt(nearest_neighbor(n, kind, P, M, 0), neighbour_lists(n, kind, P, M), kind, P, M)
    best = tour_length(best_tour, kind, P, M)
    state = np.zeros((n, n), np.int8)

    def bound(pi, iterations):
        """Improve penalties (subgradient). Returns the best (bound, tree, pi)."""
        top, step = None, None
        for _ in range(iterations):
            cost, parent, ends, deg = one_tree(pi, state, kind, P, M)
            if cost > 1e11:                               # no tour possible here
                return None
            forced_kept = sum(1 for a, b in np.argwhere(np.triu(state) == 1)
                              if parent[a] == b or parent[b] == a or (a == 0 and b in ends)) if n <= 500 else -1
            if forced_kept >= 0 and forced_kept < np.count_nonzero(np.triu(state) == 1):
                return None                               # forced edges make a small loop
            value = cost - 2 * pi.sum()
            if top is None or value > top[0]:
                top = (value, parent, ends, deg, pi.copy())
            gap = deg - 2
            if not gap.any() or value > best - 1 or timed_out():
                break
            if step is None:
                step = 1.0 * (best - value) / max(1, (gap * gap).sum())
            pi = pi + step * gap
            step *= 0.93
        return top

    def set_edge(a, b, value, log):
        log.append((a, b, state[a, b]))
        state[a, b] = state[b, a] = value

    def search(pi, iterations):
        nonlocal best, best_tour
        if timed_out():
            return
        node = bound(pi, iterations)
        if node is None or node[0] > best - 1 + 1e-6 or timed_out():
            return                                        # pruned
        value, parent, ends, deg, pi = node
        edges = [(v, int(parent[v])) for v in range(1, n) if parent[v] >= 0] + [(0, int(e)) for e in ends]
        if (deg == 2).all():                              # the 1-tree is a tour
            adj = [[] for _ in range(n)]
            for a, b in edges:
                adj[a].append(b)
                adj[b].append(a)
            tour, prev = [0], -1
            while len(tour) < n:
                here = tour[-1]
                tour.append(adj[here][0] if adj[here][0] != prev else adj[here][1])
                prev = here
            length = tour_length(np.array(tour), kind, P, M)
            if length < best:
                best, best_tour = length, np.array(tour)
            return
        city = max((v for v in range(n) if deg[v] > 2), key=lambda v: deg[v])
        free = [b if a == city else a for a, b in edges if city in (a, b)]
        free = sorted((v for v in free if state[city, v] == 0), key=lambda v: dist(city, v, kind, P, M))
        have = int((state[city] == 1).sum())
        e1 = free[0]
        e2 = free[1] if len(free) > 1 else None
        choices = [([], [e1])]                            # (force, ban)
        if have == 0 and e2 is not None:
            choices += [([e1], [e2]), ([e1, e2], [])]
        else:
            choices += [([e1], [])]
        for force, ban in reversed(choices):
            log = []
            for v in ban:
                set_edge(city, v, -1, log)
            for v in force:
                set_edge(city, v, 1, log)
            for c in [city] + force:                      # 2 forced edges: ban the rest
                if (state[c] == 1).sum() == 2:
                    for v in np.flatnonzero(state[c] == 0):
                        if v != c:
                            set_edge(c, int(v), -1, log)
            if all((state[c] == 1).sum() <= 2 for c in [city] + force):
                search(pi, 30)
            for a, b, old in reversed(log):
                state[a, b] = state[b, a] = old

    if n <= 1000:
        search(np.zeros(n), 200)
    else:                       # too big to finish: compute bounds until the limit
        while not timed_out():
            bound(np.zeros(n), 1000)
    return best_tour, best, not timed_out()
