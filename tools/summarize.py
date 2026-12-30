"""Recompute the three-seed summary and paired differences using only the included CSV."""
import csv
from pathlib import Path
from statistics import mean, stdev


def main():
    path = Path(__file__).resolve().parents[1] / "results" / "global_raw.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        records = list(csv.DictReader(file))
    runs = {(r["experiment_id"], int(r["seed"])): r for r in records}
    seeds = (2026, 2027, 2028)
    methods = ("B03", "A01", "A05-1")
    if len(records) != 9 or set(runs) != {(k, s) for k in methods for s in seeds}:
        raise ValueError("Expected one row for each method and seed.")
    print("Mean ± sample SD over seeds 2026, 2027, 2028")
    for metric in ("mask_ap", "ap50", "ap75", "precision", "recall", "f1"):
        print(metric)
        for method in methods:
            values = [float(runs[method, s][metric]) for s in seeds]
            print(f"  {method:6}  {mean(values):.4f} ± {stdev(values):.4f}")
    print("Paired Mask AP differences in seed order")
    for reference in methods[:2]:
        values = [float(runs["A05-1", s]["mask_ap"]) -
                  float(runs[reference, s]["mask_ap"]) for s in seeds]
        print(f"  A05-1 minus {reference}  " + "  ".join(f"{x:+.4f}" for x in values)
              + f"  mean {mean(values):+.4f} ± {stdev(values):.4f}")


if __name__ == "__main__":
    main()
