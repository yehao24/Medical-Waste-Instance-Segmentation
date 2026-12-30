"""Shared immutable-data contract for the re-cleaned A05-1 benchmark."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DEFAULT = os.environ.get("MEDBIN_A05_DATASET")
SEEDS = (2026, 2027, 2028)
PROTOCOL = {"version": "a05_clean_fast1280_amp_v2", "ap_conf": 0.001,
            "fixed_conf": 0.25, "fixed_iou": 0.5, "max_dets": [1, 10, 100, 300],
            "checkpoint_metric": "val fast1280 mask COCO AP50:95 maxDets=100",
            "primary_metric": "test mask COCO AP50:95 maxDets=300"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def resolve_dataset(path):
    path = Path(path).expanduser()
    if path.is_dir():
        return path.resolve()
    raise FileNotFoundError(f"Re-cleaned dataset is unavailable: {path}")


def dataset_contract(prepared=None, verify=True):
    prepared = Path(prepared or HERE / "prepared_dataset")
    manifest = read_json(prepared / "dataset_manifest.json")
    if verify:
        root = Path(manifest["dataset_root"])
        for item in manifest["files"]:
            path = root / item["relative_path"]
            if not path.is_file() or sha256(path) != item["sha256"]:
                raise RuntimeError(f"Frozen A05-1 data changed: {path}. Use a new benchmark directory.")
        for split, expected in manifest["annotation_sha256"].items():
            if sha256(prepared / "annotations" / f"instances_{split}.json") != expected:
                raise RuntimeError(f"Prepared {split} annotations changed")
        if sha256(prepared / "dataset.yaml") != manifest["prepared_yaml_sha256"]:
            raise RuntimeError("Prepared YOLO YAML changed")
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        for split, directory in manifest["split_directories"].items():
            actual = sorted(p.relative_to(root).as_posix() for p in Path(directory).rglob("*")
                            if p.suffix.lower() in extensions)
            if actual != manifest["split_image_files"][split]:
                raise RuntimeError(f"Image membership changed in frozen {split} split")
    return manifest


def registry():
    data = read_json(HERE.parents[2] / "config" / "yolo11" / "runs.json")
    return {key: row["spec"] for key, row in data["runs"].items()}


def weight_path(spec, directory=None):
    directory = Path(directory or HERE / "weights")
    if spec["initialization"] == "random":
        return None
    artifacts = read_json(HERE / "weight_manifest.json")["artifacts"]
    item = next(x for x in artifacts if x["id"] == spec["weight_id"])
    path = directory / item["filename"]
    receipt = path.with_suffix(path.suffix + ".receipt.json")
    if not path.is_file() or not receipt.is_file():
        raise FileNotFoundError(f"Run ../prepare_weights.py first: {path}")
    provenance = read_json(receipt)
    if provenance["url"] != item["url"] or not (sha256(path) == provenance["sha256"] == item["sha256"]):
        raise ValueError(f"Initial weight hash/provenance mismatch: {path}")
    return path
