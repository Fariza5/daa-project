"""Load the benchmark graphs.

Every graph returned here is the graph on which we solve Minimum Vertex Cover.
DIMACS clique files must be complemented first. Files named "compliment"
are already complemented. graph* files are vertex cover files, used as they are.
"""
import os
import numpy as np
import openpyxl

# name, |V|, optimal MVC, file, complement needed?
# file = None means a Hamming graph that we generate (not in the Moodle zip).
BENCHMARKS = [
    ("johnson8-2-4", 28, 24, "johnson8-2-4.clq-compliment.xlsx", False),
    ("graph50-06", 50, 38, "graph50-06.xlsx", False),
    ("graph50-10", 50, 35, "graph50-10.xlsx", False),
    ("hamming6-2", 64, 32, None, False),
    ("hamming6-4", 64, 60, None, False),
    ("johnson8-4-4", 70, 56, "johnson8-4-4.clq-compliment.xlsx", False),
    ("graph100-01", 100, 60, "graph100-01.xlsx", False),
    ("graph100-10", 100, 70, "graph100-10.xlsx", False),
    ("johnson16-2-4", 120, 112, "johnson16-2-4.clq-compliment.xlsx", False),
    ("C125.9", 125, 91, "C125.9.clq-compliment.xlsx", False),
    ("keller4", 171, 160, "keller4.xlsx", True),
    ("graph200-05", 200, 150, "graph200-05.xlsx", False),
    ("brock200_2", 200, 188, "broc 200-2.xlsx", True),
    ("brock200_4", 200, 183, "broc 200-4.xlsx", True),
    ("c-fat200-1", 200, 188, "c-fat200-1.clq-compliment.xlsx", False),
    ("c-fat200-2", 200, 176, "c-fat200-2.clq-compliment.xlsx", False),
    ("c-fat200-5", 200, 142, "c-fat200-5.clq-compliment.xlsx", False),
    ("gen200_p0.9_44", 200, 156, "gen200_p0.9_44.b.xlsx", True),
    ("sanr200_0.7", 200, 182, "sanr200_0.7.clq-compliment.xlsx", False),
    ("C250.9", 250, 206, "C250.9.clq-compliment.xlsx", False),
    ("hamming8-2", 256, 128, None, False),
    ("hamming8-4", 256, 240, "hamming8-4.xlsx", True),
    ("phat300-1", 300, 292, "phat300-1.xlsx", True),
    ("phat300-2", 300, 275, "phat300-2.xlsx", True),
    ("MANN_a27", 378, 252, "MANN_a27.clq.b.xlsx", True),
    ("sanr400_0.5", 400, 387, "sanr400_0.5.clq-compliment.xlsx", False),
    ("sanr400_0.7", 400, 379, "sanr400_0.7.clq-compliment.xlsx", False),
    ("johnson32-2-4", 496, 480, "johnson32-2-4.clq-compliment.xlsx", False),
    ("graph500-01", 500, 350, "graph500-01.xlsx", False),
    ("graph500-02", 500, 400, "graph500-02.xlsx", False),
    ("graph500-05", 500, 290, "graph500-05.xlsx", False),
    ("c-fat500-1", 500, 486, "c-fat500-1.clq-compliment.xlsx", False),
]


def read_edges(path):
    rows = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0].iter_rows(values_only=True)
    for row in rows:
        cells = [c for c in row if c not in (None, "", "e")]
        if len(cells) >= 2:
            yield int(cells[0]) - 1, int(cells[1]) - 1


def load(bench, data_dir):
    """Return the adjacency matrix (n x n, boolean)."""
    name, n, _, filename, complement = bench
    A = np.zeros((n, n), dtype=bool)
    if filename is None:
        # DIMACS hamming-b-d: clique graph joins words at Hamming distance >= d.
        # Its complement joins words at distance 1 .. d-1.
        d = int(name.split("-")[1])
        for u in range(n):
            for v in range(n):
                A[u, v] = 0 < bin(u ^ v).count("1") < d
        return A
    for u, v in read_edges(os.path.join(data_dir, filename)):
        if u != v:
            A[u, v] = A[v, u] = True
    if complement:
        A = ~A
        np.fill_diagonal(A, False)
    return A
