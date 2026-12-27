"""Validate and summarize paired submit/wait and graph replay CSVs."""
import csv
import math
from pathlib import Path
from statistics import median
import sys


def collect(path, key, mode, sizes):
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    expected = {(n, p, m) for n in sizes for p in range(10) for m in (0, 1)}
    for row in rows:
        expected.remove((int(row[key]), int(row["pair"]), int(row[mode])))
        for name, value in row.items():
            if name == "gpu_us" and not int(row[mode]) and not value:
                continue
            x = float(value)
            if not math.isfinite(x) or x < 0 or (name == "gpu_us" and not x):
                raise ValueError(f"invalid {name}")
    if expected:
        raise ValueError(f"missing rows: {expected}")
    for n in sizes:
        subset = [r for r in rows if int(r[key]) == n]
        yield n, [[r for r in subset if int(r[mode]) == m] for m in (0, 1)]


def mid(rows, column):
    return median(float(r[column]) for r in rows)


if __name__ == "__main__":
    costs, graphs = sys.argv[1:]
    print("interval submit_us wait_us total_us traced_us traced_gpu_us")
    for n, (plain, traced) in collect(costs, "interval", "traced", [1, 16, 64, 256]):
        for r in plain + traced:
            if abs(float(r["submit_us"]) + float(r["wait_us"]) - float(r["total_us"])) > 2e-6:
                raise ValueError("host intervals do not sum to total")
        print(n, *(round(mid(plain, k), 3) for k in ("submit_us", "wait_us", "total_us")),
              round(mid(traced, "total_us"), 3), round(mid(traced, "gpu_us"), 3))
    print("kernels ordinary_us_per_kernel uploaded_us_per_kernel")
    for n, (plain, uploaded) in collect(graphs, "kernels", "uploaded", [1, 4, 16, 64]):
        for r in plain + uploaded:
            if (int(r["launches"]) * n != 4096 or
                    float(r["submit_us_per_graph"]) > float(r["total_us_per_graph"])):
                raise ValueError("incorrect graph size or timing")
        print(n, *(round(mid(rows, "total_us_per_graph") / n, 3) for rows in (plain, uploaded)))
