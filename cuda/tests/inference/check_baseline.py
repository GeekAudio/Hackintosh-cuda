"""Compare a Qwen3 run with the fixed SDK baseline and summarize full requests."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from qwen3_baseline import CASES


def summarize(report, reference, minimum):
    for case, (_, length, _, count) in CASES.items():
        result = report["cases"][case]
        baseline = reference["cases"][case]
        if len(result["samples"]) < minimum:
            raise ValueError(f"{case}: expected at least {minimum} fresh processes")
        for key, size in (("prompt_ids", length), ("ids", count)):
            current, expected = result[key], baseline[key]
            if current != expected or len(current) != size:
                pos = next((i for i, (a, b) in enumerate(zip(current, expected)) if a != b),
                           min(len(current), len(expected)))
                raise ValueError(f"{case}: {key} differs at zero-based index {pos}")
        for phase in ("cold", "warm"):
            rows = [sample[phase] for sample in result["samples"]]
            for row in rows:
                if not (0 < row["ttft_ms"] < row["total_ms"] and row["replays"] == count - 1
                        and math.isclose(row["request_tps"] * row["total_ms"], count * 1000)
                        and math.isclose(row["after_first_tps"] * (row["total_ms"] - row["ttft_ms"]),
                                         (count - 1) * 1000)
                        and 0 <= row["capture_ms"] < row["total_ms"]
                        and (row["capture_ms"] > 0) == (phase == "cold")):
                    raise ValueError(f"{case}/{phase}: inconsistent sample")
            if phase == "cold" and any("setup_ms" in row for row in rows):
                for row in rows:
                    if not (row["setup_ms"] > 0 and
                            math.isclose(row["process_ttft_ms"], row["setup_ms"] + row["ttft_ms"]) and
                            math.isclose(row["process_total_ms"], row["setup_ms"] + row["total_ms"])):
                        raise ValueError(f"{case}: inconsistent process and request timings")
                print(case, "fresh process",
                      f"setup {median(r['setup_ms'] for r in rows):.2f} ms,",
                      f"first token {median(r['process_ttft_ms'] for r in rows):.2f} ms,",
                      f"full {median(r['process_total_ms'] for r in rows):.2f} ms,",
                      f"capture {median(r['capture_ms'] for r in rows):.2f} ms")
            trace = result["trace"][phase]
            if (trace["kernel_count"] != trace["direct"] + trace["graph_kernels"]
                    or trace["direct"] <= 0 or trace["graph_submits"] <= 0
                    or trace["graph_kernels"] < trace["graph_submits"]):
                raise ValueError(f"{case}/{phase}: incomplete trace")
            rates = [r["request_tps"] for r in rows]
            print(case, phase, f"{count} identical IDs, n={len(rows)}",
                  f"TTFT {median(r['ttft_ms'] for r in rows):.2f} ms,",
                  f"request {median(r['total_ms'] for r in rows):.2f} ms,",
                  f"{min(rates):.2f}/{median(rates):.2f}/{max(rates):.2f} token/s,",
                  f">=40 {sum(x >= 40 for x in rates)}/{len(rows)},",
                  f"after first {median(r['after_first_tps'] for r in rows):.2f} token/s,",
                  f"{trace['kernel_count']} kernels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--reference", type=Path,
                        default=Path(__file__).with_name("qwen3-3031378d.json"))
    parser.add_argument("--minimum", type=int, default=5)
    args = parser.parse_args()
    if args.minimum < 1:
        parser.error("minimum must be positive")
    summarize(json.loads(args.report.read_text()), json.loads(args.reference.read_text()), args.minimum)
