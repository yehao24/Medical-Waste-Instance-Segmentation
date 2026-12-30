"""Rebuild the paper's test COCO ground truth from the frozen YOLO split."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
from pycocotools import mask as masks
import yaml


EXPECTED_SHA256 = "48ecf4b6307fff37f6ecab8e9f1119bc5a369e942fef03ff07a90f132a68aced"
EXPECTED_COUNTS = (214, 686, 37)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_categories(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    names = config["names"]
    if isinstance(names, dict):
        indexed = {int(key): str(value).strip() for key, value in names.items()}
        if sorted(indexed) != list(range(len(names))):
            raise ValueError("Class IDs must be contiguous and start at zero.")
        names = [indexed[i] for i in range(len(indexed))]
    elif isinstance(names, list):
        names = [str(name).strip() for name in names]
    else:
        raise ValueError("Expected a list or mapping in YAML names.")
    if len(set(names)) != 37 or len(names) != 37 or int(config.get("nc", 37)) != 37:
        raise ValueError("Expected exactly 37 distinct A05-1 classes.")
    return [{"id": i, "name": name} for i, name in enumerate(names, 1)]


def polygon_annotation(line, width, height):
    tokens = line.split()
    if len(tokens) < 7 or (len(tokens) - 1) % 2:
        raise ValueError("Expected class ID and at least three polygon points.")
    cls = float(tokens[0])
    if not cls.is_integer() or not 0 <= cls < 37:
        raise ValueError("Class ID must be an integer in [0, 36].")
    points = np.asarray(tokens[1:], dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(points).all() or (points < 0).any() or (points > 1).any():
        raise ValueError("Polygon coordinates must be finite and in [0, 1].")
    polygon = (points * np.asarray([width, height])).flatten().tolist()
    rle = masks.merge(masks.frPyObjects([polygon], height, width))
    area = float(masks.area(rle))
    if area <= 0:
        raise ValueError("The polygon rasterizes to an empty mask.")
    return {
        "category_id": int(cls) + 1,
        "segmentation": [polygon],
        "bbox": masks.toBbox(rle).astype(float).tolist(),
        "area": area,
        "iscrowd": 0,
    }


def rebuild(root, classes_yaml):
    categories = read_categories(classes_yaml)
    test_dir = root / "images" / "test"
    if not test_dir.is_dir():
        raise ValueError(f"Missing test image directory: {test_dir}")
    # Sort strings case-sensitively on Windows too, as in the Linux export.
    files = sorted(
        (p for p in test_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.relative_to(test_dir).parts,
    )
    if len(files) != EXPECTED_COUNTS[0]:
        raise ValueError(f"Expected 214 test images, found {len(files)}.")
    images, annotations, seen = [], [], set()
    for image_id, path in enumerate(files, 1):
        relative = path.relative_to(test_dir)
        label = root / "labels" / "test" / relative.with_suffix(".txt")
        if label in seen:
            raise ValueError(f"Multiple images resolve to label {label}")
        seen.add(label)
        with Image.open(path) as image:
            if image.getexif().get(274, 1) != 1:
                raise ValueError(f"Unresolved EXIF orientation in {relative}")
            width, height = image.size
        with Image.open(path) as image:
            image.verify()
        group = re.sub(r"_(jpg|jpeg|png)\.rf\.[^.]+$", "", path.stem, flags=re.I)
        images.append({
            "id": image_id,
            "file_name": path.relative_to(root).as_posix(),
            "width": width,
            "height": height,
            "source_group": group,
        })
        for line_no, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                annotation = polygon_annotation(line, width, height)
            except ValueError as error:
                raise ValueError(f"{label}, line {line_no}: {error}") from error
            annotation.update(id=len(annotations) + 1, image_id=image_id)
            annotations.append(annotation)

    counts = (len(images), len(annotations), len(categories))
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Counts {counts} do not match {EXPECTED_COUNTS}.")
    # Key order, whitespace and the final LF are part of the published digest.
    coco = {
        "info": {"description": "Current re-cleaned A05-1 YOLO polygon conversion"},
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    payload = (json.dumps(coco, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"SHA-256 mismatch. Actual {digest}, expected {EXPECTED_SHA256}.")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="YOLO root with images/test and labels/test.")
    parser.add_argument("--classes-yaml", type=Path, required=True,
                        help="A05-1 YAML. Only names and nc are used.")
    parser.add_argument("--output", type=Path,
                        help="Optional new JSON file. By default only verify in memory.")
    args = parser.parse_args()
    if args.output is not None:
        if args.output.suffix.lower() != ".json" or not args.output.parent.is_dir():
            parser.error("Supply a .json filename in an existing directory.")
        if args.output.exists() or args.output.is_symlink():
            parser.error("Output already exists. Choose a new filename.")
    try:
        payload = rebuild(args.dataset_root, args.classes_yaml)
        if args.output is not None:
            with args.output.open("xb") as handle:
                handle.write(payload)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"Verified 214 images, 686 instances, 37 classes, {len(payload)} bytes")
    print(f"SHA-256 {EXPECTED_SHA256}")
    print(f"Created {args.output}" if args.output is not None else "Check only. No output written.")


if __name__ == "__main__":
    main()
