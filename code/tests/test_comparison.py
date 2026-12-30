"""Check published MMDetection settings without loading data or running notebooks."""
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
