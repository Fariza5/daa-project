"""Genetic Algorithm with 2-opt improvement.

Population : tours started from different cities with Nearest Neighbor
Selection  : tournament of 3
Crossover  : order crossover (OX)
Mutation   : reverse a random segment (probability = mutation rate)
Improvement: 2-opt on each child, trying only the 10 nearest neighbours
Survival   : a child replaces the worst tour if it is better and not a copy
"""
import numpy as np
from numba import njit
from tsplib_io import dist, tour_length
from nearest_neighbor import nearest_neighbor

K = 10


@njit(cache=True)
def neighbour_lists(n, kind, P, M):
    k = min(K, n - 1)
    near = np.zeros((n, k), np.int64)
    d = np.zeros(n)
    for i in range(n):
        for j in range(n):
            d[j] = dist(i, j, kind, P, M)
        d[i] = 1e18
        near[i] = np.argsort(d, kind="mergesort")[:k]
    return near


@njit(cache=True)
def reverse(t, pos, i, j):
    """Reverse the circular segment t[i..j] (or the other side, if shorter)."""
    n = t.size
    length = (j - i) % n + 1
    if 2 * length > n:
        i, j, length = (j + 1) % n, (i - 1) % n, n - length
    for _ in range(length // 2):
        a, b = t[i], t[j]
        t[i], t[j] = b, a
        pos[b], pos[a] = i, j
        i = (i + 1) % n
        j = (j - 1) % n


@njit(cache=True)
def two_opt(t, near, kind, P, M):
    n = t.size
    pos = np.zeros(n, np.int64)
    for i in range(n):
        pos[t[i]] = i
    queue = t.copy()                        # cities still worth checking
    queued = np.ones(n, np.bool_)
    head, count = 0, n
    while count > 0:
        a = queue[head]
        head = (head + 1) % n
        count -= 1
        queued[a] = False
        for direction in (1, -1):
            i = pos[a]
            b = t[(i + direction) % n]
            ab = dist(a, b, kind, P, M)
            moved = False
            for c in near[a]:
                ac = dist(a, c, kind, P, M)
                if ac >= ab:
                    break
                j = pos[c]
                d = t[(j + direction) % n]
                gain = ab + dist(c, d, kind, P, M) - ac - dist(b, d, kind, P, M)
                if gain > 0:
                    if direction == 1:
                        reverse(t, pos, (i + 1) % n, j)
                    else:
                        reverse(t, pos, i, (j - 1) % n)
                    for v in (a, b, c, d):
                        if not queued[v]:
                            queue[(head + count) % n] = v
                            queued[v] = True
                            count += 1
                    moved = True
                    break
            if moved:
                break
    return t


@njit(cache=True)
def order_crossover(p1, p2):
    n = p1.size
    i, j = np.random.randint(n), np.random.randint(n)
    if i > j:
        i, j = j, i
    child = np.empty(n, np.int64)
    used = np.zeros(n, np.bool_)
    for k in range(i, j + 1):
        child[k] = p1[k]
        used[p1[k]] = True
    w = (j + 1) % n
    for s in range(n):
        v = p2[(j + 1 + s) % n]
        if not used[v]:
            child[w] = v
            w = (w + 1) % n
    return child


@njit(cache=True)
def evolve(pop, fit, near, generations, rate, kind, P, M, seed):
    np.random.seed(seed)
    size, n = pop.shape
    for _ in range(generations):
        for _ in range(size):
            parents = [0, 0]
            for p in range(2):
                best = np.random.randint(size)
                for _ in range(2):
                    r = np.random.randint(size)
                    if fit[r] < fit[best]:
                        best = r
                parents[p] = best
            child = order_crossover(pop[parents[0]], pop[parents[1]])
            if np.random.random() < rate:
                i, j = np.random.randint(n), np.random.randint(n)
                if i > j:
                    i, j = j, i
                child[i:j + 1] = child[i:j + 1][::-1].copy()
            two_opt(child, near, kind, P, M)
            f = tour_length(child, kind, P, M)
            worst = np.argmax(fit)
            if f < fit[worst] and not np.any(fit == f):
                pop[worst] = child
                fit[worst] = f
    return pop[np.argmin(fit)]


def genetic(n, kind, P, M, population=30, generations=100, rate=0.2, seed=1):
    near = neighbour_lists(n, kind, P, M)
    starts = np.random.default_rng(seed).choice(n, size=min(population, n), replace=False)
    pop = np.array([nearest_neighbor(n, kind, P, M, s) for s in starts])
    fit = np.array([tour_length(t, kind, P, M) for t in pop])
    return evolve(pop, fit, near, generations, rate, kind, P, M, seed)
