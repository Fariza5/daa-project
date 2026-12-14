"""Check: Brute Force and Branch and Bound must give the same answer on small inputs."""
import numpy as np
from brute_force import brute_force
from branch_and_bound import branch_and_bound

M = np.zeros((1, 1), np.int64)
bad = 0
for trial in range(150):
    rng = np.random.default_rng(trial)
    n = int(rng.integers(5, 11))
    P = rng.random((n, 2)) * 1000
    _, a, done_a = brute_force(n, 0, P, M, 60)
    _, b, done_b = branch_and_bound(n, 0, P, M, 60)
    bad += not (done_a and done_b and a == b)
print("disagreements:", bad, "of 150")
