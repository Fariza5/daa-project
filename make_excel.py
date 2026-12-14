"""Build results/DAA_results.xlsx from the two result CSV files."""
import csv, os
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
p1 = list(csv.DictReader(open(os.path.join(R, "part1.csv"))))
p2 = list(csv.DictReader(open(os.path.join(R, "part2.csv"))))
thin = Side(style="thin", color="B7C9DD")


def style(ws, widths, head_row=1):
    for row in ws.iter_rows():
        for c in row:
            c.font = Font(name="Arial", size=10, bold=c.row == head_row)
            c.border = Border(left=thin, right=thin, top=thin, bottom=thin)
            if c.row == head_row:
                c.fill = PatternFill("solid", fgColor="D9E7F5")
                c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    for i, w in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = w
    ws.freeze_panes = "B2"


wb = Workbook()
a = wb.active
a.title = "Part 1"
a.append(["Benchmarks", "|V|", "|E|", "Lower bound (clique)", "Colors used", "DSATUR only", "Colors saved", "Colors / lower bound", "Time (s)"])
for i, x in enumerate(p1, 2):
    a.append([x["name"], int(x["n"]), int(x["edges"]), int(x["lower"]), int(x["colors"]), int(x["dsatur"]), f"=F{i}-E{i}", f"=E{i}/D{i}", float(x["seconds"])])
    a[f"H{i}"].number_format = "0.00"
    a[f"I{i}"].number_format = "0.000"
last = len(p1) + 1
a.append(["Total", None, None, None, f"=SUM(E2:E{last})", f"=SUM(F2:F{last})", f"=SUM(G2:G{last})", None, f"=SUM(I2:I{last})"])
a[f"I{last+1}"].number_format = "0.000"
a.append(["Proven optimal (colors = lower bound)", None, None, None, f"=SUMPRODUCT(--(E2:E{last}=D2:D{last}))"])
style(a, [36, 7, 9, 13, 10, 11, 11, 13, 10])

b = wb.create_sheet("Part 2")
b.append(["Name", "Optimal distance", "NN distance", "NN time (s)", "NN gap %", "GA distance", "GA time (s)", "GA gap %",
          "Brute Force distance", "BF time (s)", "BF gap %", "Branch & Bound distance", "B&B time (s)", "B&B gap %"])
for i, x in enumerate(p2, 2):
    gap = lambda col: f'=IF(ISNUMBER({col}{i}),({col}{i}-B{i})/B{i},"-")'
    b.append([x["name"], int(x["optimal"]), int(x["nn"]), float(x["nn_s"]), gap("C"), int(x["ga"]), float(x["ga_s"]), gap("F"),
              int(x["bf"]) if x["bf_done"] == "1" else "timed out", float(x["bf_s"]), gap("I"),
              int(x["bb"]) if x["bb_done"] == "1" else "timed out", float(x["bb_s"]), gap("L")])
    for c in "EHKN":
        b[f"{c}{i}"].number_format = "0.00%"
    b[f"D{i}"].number_format = "0.0000"
    for c in "GJM":
        b[f"{c}{i}"].number_format = "0.00"
last2 = len(p2) + 1
b.append(["Average", None, None, None, f"=AVERAGE(E2:E{last2})", None, None, f"=AVERAGE(H2:H{last2})"])
b[f"E{last2+1}"].number_format = b[f"H{last2+1}"].number_format = "0.00%"
style(b, [12, 13, 12, 11, 10, 12, 11, 10, 15, 11, 10, 15, 11, 10])

c = wb.create_sheet("Notes")
c.append(["Item", "Value"])
for row in [
    ["Part 1 algorithm", "DSR graph coloring; at most 100,000 repair steps for each number of colors; random seed 1"],
    ["Which graph is colored", "The benchmark graph as published (DIMACS); graph* files as given. Lower bound: DIMACS = known maximum clique (|V| - optimal MVC); graph* = clique found by random greedy"],
    ["Generated graphs", "hamming6-2, hamming6-4, hamming8-2 (not in the benchmark zip)"],
    ["Genetic Algorithm", "population 30, generations 100 (30 children each), mutation rate 0.2, 2-opt on every child, seed 1"],
    ["Time limit", "60 s for each exact algorithm"],
    ["Branch and Bound above 1,000 cities", "No branching: it only improves the root lower bound until the limit"],
    ["Machine", "Cloud Linux, 2 CPU cores, Python with Numba. Times on another computer will differ"],
]:
    c.append(row)
c.append([None, None])
c.append(["Best tour found before time-out", "Brute Force", "Branch & Bound"])
for x in p2:
    if x["bf_done"] != "1":
        c.append([x["name"], int(x["bf"]), int(x["bb"]) if x["bb_done"] != "1" else "finished"])
style(c, [36, 90, 18])
wb.save(os.path.join(R, "DAA_results.xlsx"))
