"""Read TSPLIB files and compute distances exactly as TSPLIB defines them."""
import math
import numpy as np
from numba import njit

TYPES = {"EUC_2D": 0, "CEIL_2D": 1, "ATT": 2, "GEO": 3, "EXPLICIT": 4}


def read(path):
    """Return (n, type_code, coords, matrix)."""
    lines = open(path).read().split("\n")
    info, i = {}, 0
    while i < len(lines) and not lines[i].strip().endswith("SECTION"):
        if ":" in lines[i]:
            k, v = lines[i].split(":", 1)
            info[k.strip()] = v.strip()
        i += 1
    n, kind = int(info["DIMENSION"]), TYPES[info["EDGE_WEIGHT_TYPE"]]
    section = lines[i].strip()
    numbers = []
    for line in lines[i + 1:]:
        parts = line.split()
        if not parts:
            continue
        if parts[0][0].isalpha():
            break
        numbers += [float(x) for x in parts]
    coords, M = np.zeros((n, 2)), np.zeros((1, 1), np.int64)
    if kind == 4:
        assert section == "EDGE_WEIGHT_SECTION" and info["EDGE_WEIGHT_FORMAT"] == "LOWER_DIAG_ROW"
        M = np.zeros((n, n), np.int64)
        it = iter(numbers)
        for r in range(n):
            for c in range(r + 1):
                M[r, c] = M[c, r] = int(next(it))
    else:
        coords = np.ascontiguousarray(np.array(numbers).reshape(n, 3)[:, 1:])
        if kind == 3:                       # GEO: degrees.minutes -> radians
            deg = np.trunc(coords)
            coords = 3.141592 * (deg + 5.0 * (coords - deg) / 3.0) / 180.0
    return n, kind, coords, M


@njit(cache=True, inline="always")
def dist(i, j, kind, P, M):
    if kind == 4:
        return M[i, j]
    if kind == 3:
        q1 = math.cos(P[i, 1] - P[j, 1])
        q2 = math.cos(P[i, 0] - P[j, 0])
        q3 = math.cos(P[i, 0] + P[j, 0])
        return int(6378.388 * math.acos(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)) + 1.0)
    dx, dy = P[i, 0] - P[j, 0], P[i, 1] - P[j, 1]
    if kind == 2:
        r = math.sqrt((dx * dx + dy * dy) / 10.0)
        t = int(r + 0.5)
        return t + 1 if t < r else t
    d = math.sqrt(dx * dx + dy * dy)
    return int(math.ceil(d)) if kind == 1 else int(d + 0.5)


@njit(cache=True)
def tour_length(t, kind, P, M):
    total = 0
    for k in range(t.size):
        total += dist(t[k - 1], t[k], kind, P, M)
    return total
