"""Export per-seed tables, mean +/- sample SD, and complete-seed bar plots."""
import argparse
import csv
from pathlib import Path

import numpy as np

from comparison_common import HERE, SEEDS, fingerprint, read_json, registry, sha256, write_json


def summarize(results):
    rows, incomplete, provenance = [], {}, {}
    for model in registry():
        active = []
        identities = []
        for seed in SEEDS:
            run = results / model / f"seed{seed}"
            if not (run / "COMPLETE.json").is_file():
                continue
            completion = read_json(run / "COMPLETE.json")
            for relative, digest in completion["output_hashes"].items():
                if sha256(run / relative) != digest:
                    raise ValueError(f"Result hash changed: {run / relative}")
            manifest = read_json(run / "run_manifest.json")
            data_identity = run / 'dataset_identity.json'
            if data_identity.exists():
                manifest = dict(manifest, dataset_fingerprint=read_json(data_identity)['dataset_content_fingerprint'])
            if manifest["seed"] != seed or manifest["spec"]["id"] != model:
                raise ValueError(f"Seed/model record mismatch: {run}")
            identities.append(fingerprint({k: manifest[k] for k in
                ("spec", "dataset_fingerprint", "protocol", "initial_weight_sha256", "versions")}))
            metrics = read_json(run / "evaluation/test/metrics.json")
            info = read_json(run / "model_info.json")
            training = read_json(run / "training_complete.json")
            row = {"model": model, "seed": seed, "dataset_fingerprint": manifest["dataset_fingerprint"],
                   "initialization": info["initialization"], "input_size": info["input_size"],
                   "parameters_m": info["parameters_m"], "epochs_completed": training["epochs_completed"],
                   "training_seconds": training.get("training_seconds")}
            row["physical_batch"] = manifest["spec"]["batch"]
            row["gradient_accumulation"] = manifest["spec"].get("accumulate")
            row["effective_batch"] = row["physical_batch"] * row["gradient_accumulation"] if row["gradient_accumulation"] is not None else None
            row["nominal_batch_size"] = manifest["spec"].get("nbs")
            row["training_configuration_id"] = identities[-1]
            for kind in ("mask", "bbox"):
                for key in ("ap_100", "ap_300", "ap50_300", "ap75_300"):
                    row[f"{kind}_{key}"] = metrics[kind][key]
                for key in ("precision", "recall", "f1", "macro_precision", "macro_recall", "macro_f1"):
                    row[f"{kind}_{key}"] = metrics[kind]["fixed"]["micro"][key]
            rows.append(row)
            active.append(seed)
        if active != list(SEEDS) or len(set(identities)) > 1:
            incomplete[model] = {"available_seeds": active, "missing_seeds": sorted(set(SEEDS)-set(active))}
            if len(set(identities)) > 1:
                incomplete[model]["reason"] = "Training settings differ; export per-seed results without combining them into error bars"
                incomplete[model]["configuration_ids"] = dict(zip(map(str,active),identities))
                print(f"{model}: different training settings; per-seed results retained, mean/SD skipped")
    if len({row["dataset_fingerprint"] for row in rows}) > 1:
        raise ValueError("Different dataset fingerprints cannot appear in one comparison table")
    output = results / "summary"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "incomplete_models.json", incomplete)
    if not rows:
        print("No completed training runs. No metrics or charts have been fabricated.")
        return
    def write_csv(path, data):
        if not data:
            return
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    write_csv(output / "per_seed_test_metrics.csv", rows)
    aggregate = []
    metric_keys = [key for key in rows[0] if key.startswith(("mask_", "bbox_"))]
    for model in registry():
        selected = [row for row in rows if row["model"] == model]
        if model in incomplete or len(selected) != len(SEEDS):
            continue
        row = {"model": model, "n": 3, "error_bar": "sample standard deviation, ddof=1",
               "initialization": selected[0]["initialization"], "input_size": selected[0]["input_size"]}
        for key in metric_keys:
            values = [item[key] for item in selected]
            if any(value is None for value in values):
                row[f"{key}_mean"] = row[f"{key}_sd"] = None
            else:
                row[f"{key}_mean"] = float(np.mean(values))
                row[f"{key}_sd"] = float(np.std(values, ddof=1))
        aggregate.append(row)
    write_csv(output / "mean_sd_test_metrics.csv", aggregate)
    write_json(output / "summary.json", {"seeds": list(SEEDS), "rows": aggregate, "incomplete": incomplete})
    if aggregate:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for key, title in (("mask_ap_300", "Mask COCO AP50:95 (maxDets=300)"),
                           ("mask_ap50_300", "Mask COCO AP50 (maxDets=300)"),
                           ("mask_f1", "Mask micro F1 (confidence=0.25, IoU=0.50)")):
            selected = [row for row in aggregate if row[f"{key}_mean"] is not None]
            if not selected:
                continue
            fig, ax = plt.subplots(figsize=(max(8, len(selected)*.9), 4.8))
            x = np.arange(len(selected))
            ax.bar(x, [row[f"{key}_mean"]*100 for row in selected],
                   yerr=[row[f"{key}_sd"]*100 for row in selected], capsize=4, color="#377eb8")
            ax.set_xticks(x, [row["model"] for row in selected], rotation=35, ha="right")
            ax.set_ylabel("Percent (%)")
            ax.set_title(title + "\nMean ± sample SD across 3 training seeds")
            ax.set_ylim(0, 105)
            fig.tight_layout()
            for extension in ("png", "pdf", "svg"):
                fig.savefig(output / f"{key}_mean_sd.{extension}", dpi=300)
            plt.close(fig)
    print(f"Exported {len(rows)} seed records; {len(aggregate)} complete three-seed models to {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args(argv)
    return summarize(args.results)


if __name__ == "__main__":
    main()
