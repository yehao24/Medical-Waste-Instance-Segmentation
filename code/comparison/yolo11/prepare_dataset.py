"""Freeze current A05-1 and convert its current YOLO polygons to COCO.

No source data is written or resplit. A new output folder is required after
changes to the re-cleaned dataset. EXIF rotations must already be resolved.
"""
import argparse
import itertools
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from pycocotools import mask as mask_utils

from comparison_common import DATA_DEFAULT, HERE, PROTOCOL, dataset_contract, fingerprint, read_json, resolve_dataset, sha256, write_json

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def rebase_split(root, value):
    path = Path(value)
    if path.is_absolute():
        try:
            path.resolve().relative_to(root)
        except ValueError:
            parts = list(path.parts)
            if root.name not in parts:
                raise ValueError(f"Split points outside the requested A05-1 dataset: {path}")
            path = root.joinpath(*parts[parts.index(root.name) + 1:])
    else:
        path = root / path
    path = path.resolve()
    path.relative_to(root)
    if not path.is_dir():
        raise ValueError(f"Split must be an image directory under A05-1: {path}")
    return path


def label_for(root, image):
    parts = list(image.relative_to(root).parts)
    if "images" not in parts:
        raise ValueError(f"Expected YOLO images/labels layout: {image}")
    parts[parts.index("images")] = "labels"
    return root.joinpath(*parts).with_suffix(".txt")


def polygon_annotation(line, width, height, class_count):
    tokens = line.split()
    if len(tokens) < 7 or (len(tokens) - 1) % 2:
        raise ValueError("Expected class + >=3 normalized polygon points")
    cls = float(tokens[0])
    if not cls.is_integer() or not 0 <= cls < class_count:
        raise ValueError(f"Invalid class ID: {tokens[0]}")
    points = np.asarray([float(x) for x in tokens[1:]], dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(points).all() or (points < 0).any() or (points > 1).any():
        raise ValueError("Polygon coordinates must be finite in [0,1]")
    points *= np.asarray([width, height])
    polygon = points.flatten().tolist()
    rle = mask_utils.merge(mask_utils.frPyObjects([polygon], height, width))
    area = float(mask_utils.area(rle))
    if area <= 0:
        raise ValueError("Polygon rasterizes to an empty mask; do not silently drop an instance")
    return {"category_id": int(cls) + 1, "segmentation": [polygon],
            "bbox": mask_utils.toBbox(rle).astype(float).tolist(), "area": area, "iscrowd": 0}


def prepare(root, output, yaml_path=None):
    root = resolve_dataset(root)
    output = Path(output).resolve()
    if output == root or root in output.parents:
        raise ValueError("Prepared output must be outside the source dataset")
    if (output / "dataset_manifest.json").is_file():
        old = dataset_contract(output)
        if Path(old["dataset_root"]) != root:
            raise ValueError("Prepared contract is for a different data root")
        print("Verified existing frozen dataset", old["dataset_fingerprint"])
        return old
    candidates = sorted(root.glob("*.yaml")) + sorted(root.glob("*.yml"))
    if yaml_path is None:
        if len(candidates) != 1:
            raise ValueError(f"Expected one dataset YAML; provide --yaml explicitly: {candidates}")
        yaml_path = candidates[0]
    yaml_path = Path(yaml_path).resolve()
    yaml_path.relative_to(root)
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = config["names"]
    if isinstance(names, dict):
        names = {int(k): str(v).strip() for k, v in names.items()}
        if sorted(names) != list(range(len(names))):
            raise ValueError("Non-contiguous class IDs")
        names = [names[k] for k in sorted(names)]
    else:
        names = [str(x).strip() for x in names]
    if len(names) != 37 or len(set(names)) != 37 or int(config.get("nc", 37)) != 37:
        raise ValueError("Expected exactly 37 distinct current A05-1 classes")
    split_dirs = {split: rebase_split(root, config[split]) for split in ("train", "val", "test")}
    categories = [{"id": i + 1, "name": name} for i, name in enumerate(names)]
    files = [{"relative_path": yaml_path.relative_to(root).as_posix(), "sha256": sha256(yaml_path)}]
    images_by_hash, groups, coco_by_split = defaultdict(set), defaultdict(set), {}
    for split, directory in split_dirs.items():
        paths = sorted(p for p in directory.rglob("*") if p.suffix.lower() in EXTENSIONS)
        if not paths:
            raise ValueError(f"Empty {split} split")
        coco = {"info": {"description": "Current re-cleaned A05-1 YOLO polygon conversion"},
                "images": [], "annotations": [], "categories": categories}
        stems = set()
        for image_id, path in enumerate(paths, 1):
            key = path.relative_to(directory).with_suffix("").as_posix()
            if key in stems:
                raise ValueError(f"Ambiguous image stem: {path}")
            stems.add(key)
            label = label_for(root, path)
            if not label.is_file():
                raise FileNotFoundError(f"Missing label, including background images: {label}")
            with Image.open(path) as image:
                if image.getexif().get(274, 1) != 1:
                    raise ValueError(f"Unresolved EXIF orientation: {path}")
                width, height = image.size
            with Image.open(path) as image:
                image.verify()
            relative = path.relative_to(root).as_posix()
            image_hash = sha256(path)
            images_by_hash[image_hash].add(split)
            # Source-prefix audit complements exact byte overlap; augmented
            # lineage must additionally be checked in the dataset's manifest.
            group = re.sub(r"_(jpg|jpeg|png)\.rf\.[^.]+$", "", path.stem, flags=re.I)
            groups[group].add(split)
            for file_path, digest in ((path, image_hash), (label, sha256(label))):
                files.append({"relative_path": file_path.relative_to(root).as_posix(), "sha256": digest})
            coco["images"].append({"id": image_id, "file_name": relative, "width": width, "height": height,
                                   "source_group": group})
            for line_number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    annotation = polygon_annotation(line, width, height, len(names))
                except ValueError as error:
                    raise ValueError(f"{label}:{line_number}: {error}") from error
                annotation.update(id=len(coco["annotations"]) + 1, image_id=image_id)
                coco["annotations"].append(annotation)
        coco_by_split[split] = coco
        print(f"{split}: {len(coco['images'])} images, {len(coco['annotations'])} instances", flush=True)
    crossed_hashes = [digest for digest, splits in images_by_hash.items() if len(splits) > 1]
    crossed_groups = [group for group, splits in groups.items() if len(splits) > 1]
    if crossed_hashes or crossed_groups:
        raise ValueError(f"Cross-split overlap: image hashes={len(crossed_hashes)}, filename source groups={len(crossed_groups)}")
    # The lineage audit is required when a source split manifest is present.
    import csv
    lineage_audit = {"status": "filename_and_byte_hash_only", "limitation": "Offline augmented lineage needs the dataset source manifest."}
    manifest_paths = (root / "split_manifest.csv", root.parent / "yolo_seg_repair" / "split_manifest.csv")
    for manifest_path in manifest_paths:
        if not manifest_path.is_file():
            continue
        with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if rows and {"source_group", "split"} <= rows[0].keys():
            source_memberships = defaultdict(set)
            for row in rows:
                source_memberships[row["source_group"]].add(row["split"])
            if any(len(splits) > 1 for splits in source_memberships.values()):
                raise ValueError(f"Source manifest contains cross-split groups: {manifest_path}")
            lineage_audit = {"status": "source_manifest_crossing_checked", "manifest": str(manifest_path),
                             "sha256": sha256(manifest_path),
                             "limitation": "Manifest correspondence to current augmented images still requires provenance review."}
            break
    output.mkdir(parents=True, exist_ok=True)
    annotation_hashes = {}
    for split, coco in coco_by_split.items():
        target = output / "annotations" / f"instances_{split}.json"
        write_json(target, coco)
        annotation_hashes[split] = sha256(target)
    portable_yaml = {"path": str(root), "nc": len(names), "names": names,
                     **{split: str(path) for split, path in split_dirs.items()}}
    (output / "dataset.yaml").write_text(yaml.safe_dump(portable_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    unique_files = {x["relative_path"]: x for x in files}
    for name in ("build_summary.json", "paste_manifest.csv", "paste_statistics.json", "val_test_identity_audit.json"):
        path = root / name
        if path.is_file():
            unique_files[name] = {"relative_path": name, "sha256": sha256(path)}
    contract = {"dataset_root": str(root), "source_yaml": str(yaml_path), "names": names,
                "files": sorted(unique_files.values(), key=lambda x: x["relative_path"]),
                "annotation_sha256": annotation_hashes, "protocol": PROTOCOL,
                "prepared_yaml_sha256": sha256(output / "dataset.yaml"),
                "split_directories": {s: str(d) for s, d in split_dirs.items()},
                "split_image_files": {s: sorted(im["file_name"] for im in c["images"]) for s, c in coco_by_split.items()},
                "split_counts": {s: {"images": len(c["images"]), "instances": len(c["annotations"])} for s, c in coco_by_split.items()},
                "cross_split_hash_overlap": 0, "cross_split_filename_group_overlap": 0, "lineage_audit": lineage_audit}
    contract["dataset_fingerprint"] = fingerprint(contract)
    write_json(output / "dataset_manifest.json", contract)
    print("Frozen dataset fingerprint:", contract["dataset_fingerprint"])
    return contract


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DATA_DEFAULT, required=not DATA_DEFAULT)
    parser.add_argument("--output", type=Path, default=HERE / "prepared_dataset")
    parser.add_argument("--yaml", type=Path)
    args = parser.parse_args()
    prepare(args.dataset, args.output, args.yaml)
    from fast_validation import prepare_fast_annotations
    prepare_fast_annotations(args.output.resolve())
