"""Check published comparison records without loading data or running notebooks."""
import ast
import csv
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/mmdet"
CODE = ROOT / "code/comparison"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class ComparisonTests(unittest.TestCase):
    def test_run_records(self):
        records = read(CONFIG / "runs.json")
        weights = {v["id"]: v for v in read(CODE / "weight_manifest.json")["artifacts"]}
        hashes = read(ROOT / "results/mmdet_hashes.json")
        with (ROOT / "results/comparison_seed2026.csv").open(encoding="utf-8-sig", newline="") as f:
            table = {r["model_id"]: r for r in csv.DictReader(f)}
        self.assertEqual(records["annotation_sha256"]["test"], read(ROOT / "config/test_protocol.json")["gt_sha256"])
        self.assertEqual(len(records["runs"]), 7)
        self.assertEqual(records["runs"].keys(), weights.keys())
        self.assertEqual(records["runs"].keys(), hashes.keys())
        for model, run in records["runs"].items():
            with self.subTest(model=model):
                cfg = read(CONFIG / (model + ".json"))
                spec = run["spec"]
                self.assertEqual(spec["id"], model)
                self.assertEqual(cfg["randomness"]["seed"], records["seed"])
                self.assertEqual(cfg["train_dataloader"]["batch_size"], spec["batch"])
                self.assertEqual(cfg["optim_wrapper"]["accumulative_counts"], spec["accumulate"])
                self.assertEqual(spec["batch"] * spec["accumulate"], 16)
                self.assertTrue(cfg["val_evaluator"]["ann_file"].endswith("/instances_val_fast1280.json"))
                self.assertTrue(cfg["test_evaluator"]["ann_file"].endswith("/instances_test.json"))
                self.assertEqual(cfg["load_from"].split("/")[-1], weights[model]["filename"])
                self.assertEqual(run["initial_weight_sha256"], weights[model]["sha256"])
                self.assertEqual(run["epochs_completed"], int(table[model]["epochs_completed"]))
                self.assertLessEqual(run["best_epoch"], run["epochs_completed"])

    def test_notebooks(self):
        for model, run in read(CONFIG / "runs.json")["runs"].items():
            with self.subTest(model=model):
                cells = read(CODE / "notebooks" / run["notebook"])["cells"]
                source = {c["id"]: "".join(c["source"]) for c in cells}
                self.assertEqual(len(source), len(cells))
                self.assertTrue({"bootstrap", "launcher", "impl-backend_mmdet", "impl-run_model"} <= source.keys())
                for cell in cells:
                    if cell["cell_type"] == "code":
                        self.assertEqual(cell["outputs"], [])
                        self.assertIsNone(cell["execution_count"])
                        ast.parse(source[cell["id"]])
                params = {n.targets[0].id: n.value.value for n in ast.parse(source["settings"]).body
                          if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                          and isinstance(n.value, ast.Constant)}
                self.assertEqual(params["MODEL"], model)
                self.assertEqual(params["MODE"], "inspect")
                self.assertIs(params["RESUME"], False)
                for key in ("batch", "accumulate", "epochs"):
                    self.assertEqual(params[key.upper()], run["spec"][key])

    def test_yolo11_run_records(self):
        records = read(ROOT / "config/yolo11/runs.json")
        mmdet = read(CONFIG / "runs.json")
        for key in ("seed", "split_counts", "annotation_sha256", "dataset_content_fingerprint", "protocol"):
            self.assertEqual(records[key], mmdet[key], key)
        self.assertEqual(records["seed"], 2026)
        self.assertEqual(set(records["annotation_sha256"]), {"train", "val", "test"})
        self.assertEqual(records["annotation_sha256"]["test"], read(ROOT / "config/test_protocol.json")["gt_sha256"])
        for digest in [records["dataset_content_fingerprint"], *records["annotation_sha256"].values()]:
            self.assertRegex(digest, r"^[0-9a-f]{64}\Z")

        artifacts = read(CODE / "yolo11/weight_manifest.json")["artifacts"]
        weights = {a["id"]: a for a in artifacts}
        self.assertEqual(len(artifacts), 2)
        self.assertEqual(set(weights), {"yolo11s_seg", "yolo11m_seg"})
        self.assertEqual(len({a["sha256"] for a in artifacts}), 2)
        hashes = read(ROOT / "results/yolo11_hashes.json")
        with (ROOT / "results/comparison_seed2026.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["model_id"].startswith("yolo11")]
        table = {r["model_id"]: r for r in rows}
        self.assertEqual(len(rows), 3)
        self.assertEqual(set(table), {"yolo11s_640", "yolo11m_640", "yolo11m_1024"})
        self.assertEqual(records["runs"].keys(), table.keys())
        self.assertEqual(hashes.keys(), table.keys())
        for model, run in records["runs"].items():
            with self.subTest(model=model):
                spec, row = run["spec"], table[model]
                variant, size = model.split("_")
                self.assertEqual((spec["id"], spec["framework"]), (model, "ultralytics"))
                self.assertEqual((int(row["seed"]), row["split"]), (records["seed"], "test"))
                self.assertEqual(spec["imgsz"], int(size))
                self.assertEqual(spec["imgsz"], int(row["input_size"]))
                self.assertEqual(run["epochs_completed"], int(row["epochs_completed"]))
                self.assertLessEqual(run["epochs_completed"], spec["epochs"])
                self.assertEqual(spec["weight_id"], variant + "_seg")
                weight = weights[spec["weight_id"]]
                self.assertEqual(weight["filename"], variant + "-seg.pt")
                self.assertEqual(run["initial_weight_sha256"], weight["sha256"])
                self.assertIs(run["archived_args_show_resume"], model == "yolo11m_640")
                self.assertEqual(set(hashes[model]), {"args.yaml", "metrics.json", "predictions.json"})
                for digest in [weight["sha256"], run["checkpoint_sha256"], *hashes[model].values()]:
                    self.assertRegex(digest, r"^[0-9a-f]{64}\Z")

    def test_yolo11_checkpoint_selection(self):
        records = read(ROOT / "config/yolo11/runs.json")
        with (ROOT / "results/yolo11_selection.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 513)
        self.assertEqual({r["model_id"] for r in rows}, records["runs"].keys())
        self.assertEqual({int(r["seed"]) for r in rows}, {records["seed"]})
        self.assertEqual({r["selected"] for r in rows}, {"0", "1"})
        metric = "val_fast1280_mask_ap_100"
        for model, run in records["runs"].items():
            with self.subTest(model=model):
                history = [r for r in rows if r["model_id"] == model]
                self.assertEqual([int(r["epoch"]) for r in history], list(range(1, run["epochs_completed"] + 1)))
                self.assertTrue(all(0 <= float(r[metric]) <= 1 for r in history))
                # Training updates on strict improvement, so the first maximum wins.
                best = max(history, key=lambda r: float(r[metric]))
                self.assertEqual([r for r in history if r["selected"] == "1"], [best])
                self.assertEqual(int(best["epoch"]), run["best_epoch"])
                self.assertEqual(float(best[metric]), run[metric])
