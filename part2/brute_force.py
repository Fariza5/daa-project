"""Brute Force: try every order of the cities. O(n!)."""
import time
import numpy as np
from numba import njit
from tsplib_io import dist, tour_length


@njit(cache=True)
def next_permutation(a):
    i = a.size - 2
    while i >= 0 and a[i] >= a[i + 1]:
        i -= 1
    if i < 0:
        return False
    j = a.size - 1
    while a[j] <= a[i]:
        j -= 1
    a[i], a[j] = a[j], a[i]
    a[i + 1:] = a[i + 1:][::-1].copy()
    return True


@njit(cache=True)
def try_batch(tour, best_tour, best, kind, P, M, count):
    for _ in range(count):
        length = tour_length(tour, kind, P, M)
        if length < best:
            best = length
            best_tour[:] = tour
        if not next_permutation(tour[1:]):   # city 0 stays first
            return best, True
    return best, False


def brute_force(n, kind, P, M, limit):
    """Return (tour, length, finished)."""
    tour, best_tour = np.arange(n), np.arange(n)
    best, done = 10 ** 15, False
    batch = max(1, 2_000_000 // n)
    start = time.perf_counter()
    while not done and time.perf_counter() - start < limit:
        best, done = try_batch(tour, best_tour, best, kind, P, M, batch)
    return best_tour, best, done
