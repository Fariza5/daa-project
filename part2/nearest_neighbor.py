"""Nearest Neighbor: always go to the closest city not yet visited. O(n^2)."""
import numpy as np
from numba import njit
from tsplib_io import dist


@njit(cache=True)
def nearest_neighbor(n, kind, P, M, start):
    tour = np.arange(n)
    tour[0], tour[start] = start, 0         # tour[k:] = unvisited cities
    for k in range(1, n):
        here = tour[k - 1]
        best, best_d = k, dist(here, tour[k], kind, P, M)
        for j in range(k + 1, n):
            d = dist(here, tour[j], kind, P, M)
            if d < best_d:
                best, best_d = j, d
        tour[k], tour[best] = tour[best], tour[k]
    return tour
