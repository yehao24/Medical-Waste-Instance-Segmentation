"""Create a source-group-disjoint YOLO segmentation split from MedBin COCO."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import random
import shutil
import zipfile
from copy import deepcopy
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from pathlib import PurePosixPath
from typing import Iterable, Mapping

from PIL import Image, ImageOps


ROBOFLOW_SUFFIX = re.compile(r"_(?:jpg|jpeg|png)\.rf\.[^.]+$", re.IGNORECASE)


@dataclass(frozen=True)
class SourceGroup:
    name: str
    image_ids: tuple[int, ...]
    annotation_counts: dict[int, int]
    image_class_counts: dict[int, int]

    @property
    def image_count(self) -> int:
        return len(self.image_ids)


@dataclass(frozen=True)
class SplitAssignment:
    group_to_split: dict[str, str]
    image_to_split: dict[int, str]
    split_to_image_ids: dict[str, tuple[int, ...]]
    score: float
    attempt: int


def source_group_from_filename(file_name: str) -> str:
    """Return the pre-Roboflow source stem used as the leakage group key."""
    stem = Path(file_name).stem
    return ROBOFLOW_SUFFIX.sub("", stem)


def build_source_groups(
    images: Iterable[dict], annotations: Iterable[dict]
) -> dict[str, SourceGroup]:
    """Aggregate image IDs and class counts by normalized source filename."""
    image_list = list(images)
    image_ids = [int(image["id"]) for image in image_list]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("COCO image IDs must be unique")

    image_to_group = {
        int(image["id"]): source_group_from_filename(str(image["file_name"]))
        for image in image_list
    }
    group_image_ids: dict[str, list[int]] = defaultdict(list)
    image_categories: dict[int, set[int]] = defaultdict(set)
    group_annotation_counts: dict[str, Counter] = defaultdict(Counter)

    for image_id, group_name in image_to_group.items():
        group_image_ids[group_name].append(image_id)

    for annotation in annotations:
        image_id = int(annotation["image_id"])
        if image_id not in image_to_group:
            raise ValueError(f"annotation references unknown image_id={image_id}")
        category_id = int(annotation["category_id"])
        image_categories[image_id].add(category_id)
        group_annotation_counts[image_to_group[image_id]][category_id] += 1

    groups: dict[str, SourceGroup] = {}
    for group_name in sorted(group_image_ids):
        ids = tuple(sorted(group_image_ids[group_name]))
        image_class_counts = Counter()
        for image_id in ids:
            image_class_counts.update(image_categories[image_id])
        groups[group_name] = SourceGroup(
            name=group_name,
            image_ids=ids,
            annotation_counts=dict(sorted(group_annotation_counts[group_name].items())),
            image_class_counts=dict(sorted(image_class_counts.items())),
        )
    return groups


DEFAULT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _used_categories(groups: Mapping[str, SourceGroup]) -> set[int]:
    return {
        category_id
        for group in groups.values()
        for category_id in group.annotation_counts
    }


def _seed_class_coverage(
    groups: Mapping[str, SourceGroup],
    categories: set[int],
    category_group_counts: Counter,
    rng: random.Random,
) -> dict[str, str]:
    assignment: dict[str, str] = {}
    for split in ("val", "test", "train"):
        uncovered = set(categories)
        candidates = list(groups)
        rng.shuffle(candidates)
        while uncovered:
            available = [
                name
                for name in candidates
                if name not in assignment
                and uncovered.intersection(groups[name].annotation_counts)
            ]
            if not available:
                missing = ", ".join(map(str, sorted(uncovered)))
                raise ValueError(
                    f"cannot create disjoint class coverage for split={split}; "
                    f"uncovered categories: {missing}"
                )

            def coverage_key(name: str) -> tuple[float, float, int]:
                group = groups[name]
                covered = uncovered.intersection(group.annotation_counts)
                rarity = sum(1.0 / category_group_counts[c] for c in covered)
                return (float(len(covered)), rarity, -group.image_count)

            selected = max(available, key=coverage_key)
            assignment[selected] = split
            uncovered.difference_update(groups[selected].annotation_counts)
    return assignment


def _assignment_score(
    group_to_split: Mapping[str, str],
    groups: Mapping[str, SourceGroup],
    ratios: Mapping[str, float],
    categories: set[int],
) -> float:
    total_images = sum(group.image_count for group in groups.values())
    total_annotations = Counter()
    total_class_images = Counter()
    split_images = Counter()
    split_annotations = {split: Counter() for split in SPLITS}
    split_class_images = {split: Counter() for split in SPLITS}

    for group in groups.values():
        total_annotations.update(group.annotation_counts)
        total_class_images.update(group.image_class_counts)
        split = group_to_split[group.name]
        split_images[split] += group.image_count
        split_annotations[split].update(group.annotation_counts)
        split_class_images[split].update(group.image_class_counts)

    image_error = sum(
        abs(split_images[split] / total_images - ratios[split])
        for split in SPLITS
    )
    annotation_error = 0.0
    class_image_error = 0.0
    for category_id in categories:
        for split in SPLITS:
            annotation_error += abs(
                split_annotations[split][category_id]
                / total_annotations[category_id]
                - ratios[split]
            )
            class_image_error += abs(
                split_class_images[split][category_id]
                / total_class_images[category_id]
                - ratios[split]
            )
    category_scale = max(len(categories) * len(SPLITS), 1)
    return (
        4.0 * image_error
        + annotation_error / category_scale
        + class_image_error / category_scale
    )


def _integer_ratio_targets(total: int, ratios: Mapping[str, float]) -> dict[str, int]:
    raw = {split: total * ratios[split] for split in SPLITS}
    targets = {split: int(raw[split]) for split in SPLITS}
    remaining = total - sum(targets.values())
    order = sorted(SPLITS, key=lambda split: (raw[split] - targets[split], split), reverse=True)
    for split in order[:remaining]:
        targets[split] += 1
    return targets


def rebalance_rare_classes_by_swaps(
    group_to_split: Mapping[str, str],
    groups: Mapping[str, SourceGroup],
    ratios: Mapping[str, float],
    categories: set[int],
    rare_split_target_max: float = 5.0,
) -> dict[str, str]:
    """Improve rare-class ratios with equal-size swaps that preserve coverage."""
    mapping = dict(group_to_split)
    current_score = _assignment_score(mapping, groups, ratios, categories)
    total_annotations = Counter()
    for group in groups.values():
        total_annotations.update(group.annotation_counts)

    rare_categories = [
        category_id
        for category_id in sorted(categories)
        if total_annotations[category_id]
        * min(ratios["val"], ratios["test"])
        <= rare_split_target_max
    ]
    for category_id in rare_categories:
        targets = _integer_ratio_targets(total_annotations[category_id], ratios)
        while True:
            observed = {
                split: sum(
                    group.annotation_counts.get(category_id, 0)
                    for name, group in groups.items()
                    if mapping[name] == split
                )
                for split in SPLITS
            }
            destinations = [
                split for split in SPLITS if observed[split] < targets[split]
            ]
            donors = [split for split in SPLITS if observed[split] > targets[split]]
            best_swap: tuple[float, str, str] | None = None
            for destination in destinations:
                for donor in donors:
                    donor_groups = [
                        name
                        for name, group in groups.items()
                        if mapping[name] == donor
                        and group.annotation_counts.get(category_id, 0) > 0
                    ]
                    destination_groups = [
                        name
                        for name, group in groups.items()
                        if mapping[name] == destination
                        and group.annotation_counts.get(category_id, 0) == 0
                    ]
                    for donor_name in donor_groups:
                        donor_group = groups[donor_name]
                        for destination_name in destination_groups:
                            destination_group = groups[destination_name]
                            if donor_group.image_count != destination_group.image_count:
                                continue
                            donor_categories_after = {
                                cat
                                for name, group in groups.items()
                                if (
                                    (mapping[name] == donor and name != donor_name)
                                    or name == destination_name
                                )
                                for cat in group.annotation_counts
                            }
                            destination_categories_after = {
                                cat
                                for name, group in groups.items()
                                if (
                                    (mapping[name] == destination and name != destination_name)
                                    or name == donor_name
                                )
                                for cat in group.annotation_counts
                            }
                            if categories - donor_categories_after:
                                continue
                            if categories - destination_categories_after:
                                continue
                            candidate = dict(mapping)
                            candidate[donor_name] = destination
                            candidate[destination_name] = donor
                            candidate_score = _assignment_score(
                                candidate, groups, ratios, categories
                            )
                            if (
                                candidate_score + 1e-12 < current_score
                                and (
                                    best_swap is None
                                    or candidate_score < best_swap[0]
                                )
                            ):
                                best_swap = (
                                    candidate_score,
                                    donor_name,
                                    destination_name,
                                )
            if best_swap is None:
                break
            current_score, donor_name, destination_name = best_swap
            donor = mapping[donor_name]
            destination = mapping[destination_name]
            mapping[donor_name] = destination
            mapping[destination_name] = donor
    return mapping


def _one_group_assignment(
    groups: Mapping[str, SourceGroup],
    ratios: Mapping[str, float],
    categories: set[int],
    seed: int,
) -> dict[str, str]:
    rng = random.Random(seed)
    category_group_counts = Counter()
    total_annotations = Counter()
    total_class_images = Counter()
    for group in groups.values():
        category_group_counts.update(group.annotation_counts.keys())
        total_annotations.update(group.annotation_counts)
        total_class_images.update(group.image_class_counts)

    group_to_split = _seed_class_coverage(
        groups, categories, category_group_counts, rng
    )
    split_images = Counter()
    split_annotations = {split: Counter() for split in SPLITS}
    split_class_images = {split: Counter() for split in SPLITS}
    for group_name, split in group_to_split.items():
        group = groups[group_name]
        split_images[split] += group.image_count
        split_annotations[split].update(group.annotation_counts)
        split_class_images[split].update(group.image_class_counts)

    total_images = sum(group.image_count for group in groups.values())
    target_images = {
        split: max(total_images * ratios[split], 1.0) for split in SPLITS
    }
    target_annotations = {
        split: {
            category_id: max(total_annotations[category_id] * ratios[split], 1.0)
            for category_id in categories
        }
        for split in SPLITS
    }
    target_class_images = {
        split: {
            category_id: max(total_class_images[category_id] * ratios[split], 1.0)
            for category_id in categories
        }
        for split in SPLITS
    }

    remaining = [name for name in groups if name not in group_to_split]
    rng.shuffle(remaining)
    remaining.sort(
        key=lambda name: (
            min(category_group_counts[c] for c in groups[name].annotation_counts),
            -len(groups[name].annotation_counts),
            -groups[name].image_count,
        )
    )

    for group_name in remaining:
        group = groups[group_name]

        def projected_load(split: str) -> float:
            image_load = (
                (split_images[split] + group.image_count) / target_images[split]
            ) ** 2
            annotation_load = sum(
                (
                    (
                        split_annotations[split][category_id]
                        + group.annotation_counts.get(category_id, 0)
                    )
                    / target_annotations[split][category_id]
                )
                ** 2
                for category_id in categories
            ) / max(len(categories), 1)
            class_image_load = sum(
                (
                    (
                        split_class_images[split][category_id]
                        + group.image_class_counts.get(category_id, 0)
                    )
                    / target_class_images[split][category_id]
                )
                ** 2
                for category_id in categories
            ) / max(len(categories), 1)
            return 2.0 * image_load + annotation_load + class_image_load

        candidate_splits = list(SPLITS)
        rng.shuffle(candidate_splits)
        selected_split = min(candidate_splits, key=projected_load)
        group_to_split[group_name] = selected_split
        split_images[selected_split] += group.image_count
        split_annotations[selected_split].update(group.annotation_counts)
        split_class_images[selected_split].update(group.image_class_counts)
    return group_to_split


def assign_groups(
    groups: Mapping[str, SourceGroup],
    ratios: Mapping[str, float] | None = None,
    seed: int = 2026,
    attempts: int = 100,
) -> SplitAssignment:
    """Assign whole source groups while balancing image and class distributions."""
    if not groups:
        raise ValueError("at least one source group is required")
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    selected_ratios = dict(DEFAULT_RATIOS if ratios is None else ratios)
    if set(selected_ratios) != set(SPLITS):
        raise ValueError(f"ratios must define exactly {SPLITS}")
    if abs(sum(selected_ratios.values()) - 1.0) > 1e-9:
        raise ValueError("split ratios must sum to 1")

    categories = _used_categories(groups)
    category_group_counts = Counter()
    for group in groups.values():
        category_group_counts.update(group.annotation_counts.keys())
    infeasible = {
        category_id: count
        for category_id, count in category_group_counts.items()
        if count < len(SPLITS)
    }
    if infeasible:
        raise ValueError(
            "three-way class coverage is infeasible for categories: "
            + ", ".join(f"{cat}({count} groups)" for cat, count in infeasible.items())
        )

    best_mapping: dict[str, str] | None = None
    best_score = float("inf")
    best_attempt = -1
    for attempt in range(attempts):
        mapping = _one_group_assignment(
            groups,
            selected_ratios,
            categories,
            seed + attempt * 1_000_003,
        )
        score = _assignment_score(mapping, groups, selected_ratios, categories)
        if score < best_score:
            best_mapping = mapping
            best_score = score
            best_attempt = attempt

    assert best_mapping is not None
    best_mapping = rebalance_rare_classes_by_swaps(
        best_mapping,
        groups,
        selected_ratios,
        categories,
    )
    best_score = _assignment_score(
        best_mapping, groups, selected_ratios, categories
    )
    image_to_split: dict[int, str] = {}
    split_to_image_ids: dict[str, list[int]] = {split: [] for split in SPLITS}
    for group_name, split in best_mapping.items():
        for image_id in groups[group_name].image_ids:
            image_to_split[image_id] = split
            split_to_image_ids[split].append(image_id)
    return SplitAssignment(
        group_to_split=dict(sorted(best_mapping.items())),
        image_to_split=image_to_split,
        split_to_image_ids={
            split: tuple(sorted(ids)) for split, ids in split_to_image_ids.items()
        },
        score=best_score,
        attempt=best_attempt,
    )


def audit_assignment(
    assignment: SplitAssignment,
    groups: Mapping[str, SourceGroup],
    category_ids: Iterable[int] | None = None,
) -> dict:
    """Independently audit group leakage, assignment uniqueness, and coverage."""
    categories = set(_used_categories(groups) if category_ids is None else category_ids)
    expected_images = {
        image_id for group in groups.values() for image_id in group.image_ids
    }
    assigned_images = [
        image_id
        for split in SPLITS
        for image_id in assignment.split_to_image_ids.get(split, ())
    ]
    image_assignment_counts = Counter(assigned_images)

    crossing_groups: list[dict] = []
    split_categories = {split: set() for split in SPLITS}
    for group_name, group in groups.items():
        member_splits = sorted(
            {
                assignment.image_to_split[image_id]
                for image_id in group.image_ids
                if image_id in assignment.image_to_split
            }
        )
        if len(member_splits) > 1:
            crossing_groups.append(
                {"source_group": group_name, "splits": member_splits}
            )
        if len(member_splits) == 1:
            split_categories[member_splits[0]].update(group.annotation_counts)

    return {
        "source_group_count": len(groups),
        "crossing_source_group_count": len(crossing_groups),
        "crossing_source_groups": crossing_groups,
        "duplicate_image_assignment_count": sum(
            count - 1 for count in image_assignment_counts.values() if count > 1
        ),
        "unassigned_image_count": len(expected_images - set(assigned_images)),
        "unexpected_image_count": len(set(assigned_images) - expected_images),
        "split_image_counts": {
            split: len(assignment.split_to_image_ids.get(split, ()))
            for split in SPLITS
        },
        "split_group_counts": {
            split: sum(1 for value in assignment.group_to_split.values() if value == split)
            for split in SPLITS
        },
        "missing_categories": {
            split: sorted(categories - split_categories[split]) for split in SPLITS
        },
        "assignment_score": assignment.score,
        "selected_attempt": assignment.attempt,
    }


def clean_and_reindex_categories(coco: dict) -> tuple[dict, list[dict]]:
    """Drop unused COCO categories and reindex used categories to 1..N."""
    cleaned = deepcopy(coco)
    used_ids = {int(annotation["category_id"]) for annotation in coco["annotations"]}
    used_categories = sorted(
        (category for category in coco["categories"] if int(category["id"]) in used_ids),
        key=lambda category: int(category["id"]),
    )
    old_to_new = {
        int(category["id"]): index + 1
        for index, category in enumerate(used_categories)
    }
    mapping: list[dict] = []
    cleaned_categories: list[dict] = []
    for category in used_categories:
        old_id = int(category["id"])
        new_id = old_to_new[old_id]
        updated = deepcopy(category)
        updated["id"] = new_id
        cleaned_categories.append(updated)
        mapping.append(
            {
                "old_category_id": old_id,
                "new_coco_category_id": new_id,
                "new_yolo_class_id": new_id - 1,
                "name": str(category["name"]),
            }
        )
    cleaned["categories"] = cleaned_categories
    for annotation in cleaned["annotations"]:
        annotation["category_id"] = old_to_new[int(annotation["category_id"])]
    return cleaned, mapping


def _polygon_area(polygon: list[float]) -> float:
    xs = polygon[0::2]
    ys = polygon[1::2]
    return abs(
        sum(
            xs[index] * ys[(index + 1) % len(xs)]
            - xs[(index + 1) % len(xs)] * ys[index]
            for index in range(len(xs))
        )
    ) / 2.0


def annotation_to_yolo_rows(
    annotation: dict,
    image: dict,
    category_to_yolo: Mapping[int, int],
) -> list[str]:
    """Convert one COCO polygon instance into one YOLO segmentation row."""
    segmentation = annotation.get("segmentation")
    if not isinstance(segmentation, list):
        return []
    valid_polygons = [
        [float(value) for value in polygon]
        for polygon in segmentation
        if isinstance(polygon, list)
        and len(polygon) >= 6
        and len(polygon) % 2 == 0
    ]
    if not valid_polygons:
        return []
    category_id = int(annotation["category_id"])
    if category_id not in category_to_yolo:
        raise ValueError(f"unknown category_id={category_id}")
    width = float(image["width"])
    height = float(image["height"])
    if width <= 0 or height <= 0:
        raise ValueError("image width and height must be positive")

    polygon = max(valid_polygons, key=_polygon_area)
    coordinates: list[float] = []
    for index in range(0, len(polygon), 2):
        x = min(max(polygon[index] / width, 0.0), 1.0)
        y = min(max(polygon[index + 1] / height, 0.0), 1.0)
        coordinates.extend((x, y))
    values = [str(category_to_yolo[category_id])]
    values.extend(f"{coordinate:.6f}" for coordinate in coordinates)
    return [" ".join(values)]


def validate_yolo_row(row: str, nc: int) -> None:
    """Raise ValueError when a YOLO segmentation row is malformed."""
    parts = row.split()
    if len(parts) < 7:
        raise ValueError("YOLO segmentation row must contain at least three points")
    try:
        class_id = int(parts[0])
        coordinates = [float(value) for value in parts[1:]]
    except ValueError as exc:
        raise ValueError("YOLO row contains a non-numeric value") from exc
    if not 0 <= class_id < nc:
        raise ValueError(f"YOLO class ID {class_id} is outside 0..{nc - 1}")
    if len(coordinates) < 6 or len(coordinates) % 2:
        raise ValueError("YOLO polygon coordinates must contain at least three x/y pairs")
    if any(value < 0.0 or value > 1.0 for value in coordinates):
        raise ValueError("YOLO polygon coordinates must be within [0, 1]")


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_coco_from_zip(archive: zipfile.ZipFile) -> tuple[dict, str]:
    annotation_members = [
        name
        for name in archive.namelist()
        if name.endswith("train/_annotations.coco.json")
    ]
    if len(annotation_members) != 1:
        raise ValueError(
            "expected exactly one train/_annotations.coco.json member, found "
            f"{len(annotation_members)}"
        )
    member = annotation_members[0]
    coco = json.loads(archive.read(member))
    for key in ("images", "annotations", "categories"):
        if key not in coco:
            raise ValueError(f"COCO annotation is missing required key: {key}")
    return coco, member


def _image_member_lookup(
    archive: zipfile.ZipFile,
    annotation_member: str,
    images: Iterable[dict],
) -> dict[int, str]:
    members = set(archive.namelist())
    by_basename: dict[str, list[str]] = defaultdict(list)
    for member in members:
        if not member.endswith("/"):
            by_basename[PurePosixPath(member).name].append(member)
    annotation_parent = PurePosixPath(annotation_member).parent
    lookup: dict[int, str] = {}
    for image in images:
        file_name = str(image["file_name"]).replace("\\", "/")
        candidates = [
            str(annotation_parent / file_name),
            str(annotation_parent / PurePosixPath(file_name).name),
            file_name,
        ]
        selected = next((candidate for candidate in candidates if candidate in members), None)
        if selected is None:
            basename_matches = by_basename.get(PurePosixPath(file_name).name, [])
            if len(basename_matches) == 1:
                selected = basename_matches[0]
        if selected is None:
            raise FileNotFoundError(f"image is not present in source ZIP: {file_name}")
        lookup[int(image["id"])] = selected
    return lookup


def _save_image_matching_coco(
    archive: zipfile.ZipFile,
    member: str,
    destination: Path,
    expected_width: int,
    expected_height: int,
) -> str:
    payload = archive.read(member)
    expected_size = (int(expected_width), int(expected_height))
    with Image.open(io.BytesIO(payload)) as image:
        image.load()
        raw_size = image.size
        fixed = ImageOps.exif_transpose(image)
        fixed_size = fixed.size
        if raw_size == expected_size:
            destination.write_bytes(payload)
            return "copied_raw_match"
        if fixed_size != expected_size:
            raise ValueError(
                f"image dimensions do not match COCO for {member}: "
                f"raw={raw_size}, exif_transposed={fixed_size}, expected={expected_size}"
            )
        suffix = destination.suffix.lower()
        if suffix in {".jpg", ".jpeg"}:
            if fixed.mode not in {"RGB", "L"}:
                fixed = fixed.convert("RGB")
            fixed.save(destination, format="JPEG", quality=95)
        elif suffix == ".png":
            fixed.save(destination, format="PNG")
        else:
            fixed.save(destination)
        return "saved_exif_transposed"


def _write_yaml(path: Path, dataset_path: str, categories: list[dict]) -> None:
    lines = [
        f"path: {json.dumps(dataset_path, ensure_ascii=False)}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"nc: {len(categories)}",
        "names:",
    ]
    for index, category in enumerate(categories):
        lines.append(f"  {index}: {json.dumps(str(category['name']), ensure_ascii=False)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _coco_subset(coco: dict, image_ids: set[int]) -> dict:
    images = []
    for image in coco["images"]:
        if int(image["id"]) in image_ids:
            updated = deepcopy(image)
            updated["file_name"] = Path(str(image["file_name"])).name
            images.append(updated)
    return {
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
        "images": images,
        "annotations": [
            annotation
            for annotation in coco["annotations"]
            if int(annotation["image_id"]) in image_ids
        ],
        "categories": coco["categories"],
    }


def _build_manifests(
    root: Path,
    coco: dict,
    groups: Mapping[str, SourceGroup],
    assignment: SplitAssignment,
) -> None:
    images_by_id = {int(image["id"]): image for image in coco["images"]}
    image_to_group = {
        image_id: group.name
        for group in groups.values()
        for image_id in group.image_ids
    }
    split_rows: list[dict] = []
    for image_id in sorted(images_by_id):
        image = images_by_id[image_id]
        split = assignment.image_to_split[image_id]
        output_name = Path(str(image["file_name"])).name
        split_rows.append(
            {
                "image_id": image_id,
                "source_group": image_to_group[image_id],
                "split": split,
                "original_file_name": image["file_name"],
                "output_file_name": output_name,
                "image_path": f"images/{split}/{output_name}",
                "label_path": f"labels/{split}/{Path(output_name).stem}.txt",
                "width": image["width"],
                "height": image["height"],
            }
        )
    _write_csv(root / "split_manifest.csv", split_rows, list(split_rows[0]))

    group_rows: list[dict] = []
    for group_name, group in sorted(groups.items()):
        group_rows.append(
            {
                "source_group": group_name,
                "split": assignment.group_to_split[group_name],
                "image_count": group.image_count,
                "image_ids": ";".join(map(str, group.image_ids)),
                "category_ids": ";".join(map(str, sorted(group.annotation_counts))),
                "annotation_count": sum(group.annotation_counts.values()),
            }
        )
    _write_csv(root / "group_manifest.csv", group_rows, list(group_rows[0]))

    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in coco["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)
    distribution_rows: list[dict] = []
    for category in sorted(coco["categories"], key=lambda item: int(item["id"])):
        category_id = int(category["id"])
        row: dict[str, object] = {
            "coco_category_id": category_id,
            "yolo_class_id": category_id - 1,
            "category_name": category["name"],
        }
        for split in SPLITS:
            split_image_ids = set(assignment.split_to_image_ids[split])
            row[f"{split}_images"] = sum(
                any(int(annotation["category_id"]) == category_id for annotation in annotations_by_image[image_id])
                for image_id in split_image_ids
            )
            row[f"{split}_instances"] = sum(
                int(annotation["category_id"]) == category_id
                for image_id in split_image_ids
                for annotation in annotations_by_image[image_id]
            )
        distribution_rows.append(row)
    _write_csv(
        root / "class_distribution.csv",
        distribution_rows,
        list(distribution_rows[0]),
    )


def build_dataset(
    source_zip: str | Path,
    output: str | Path,
    seed: int = 2026,
    attempts: int = 100,
) -> dict:
    """Build, validate, and publish a leakage-free YOLO dataset."""
    source_path = Path(source_zip).resolve()
    output_path = Path(output).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"source ZIP does not exist: {source_path}")
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_path}")
    build_path = output_path.parent / f".{output_path.name}.building"
    if build_path.exists():
        raise FileExistsError(
            f"temporary build directory already exists; inspect or remove it first: {build_path}"
        )

    print(f"Reading COCO metadata from {source_path}", flush=True)
    build_path.mkdir(parents=True)
    try:
        with zipfile.ZipFile(source_path) as archive:
            raw_coco, annotation_member = _load_coco_from_zip(archive)
            coco, category_mapping = clean_and_reindex_categories(raw_coco)
            groups = build_source_groups(coco["images"], coco["annotations"])
            print(
                f"Assigning {len(groups)} source groups with {attempts} deterministic attempts",
                flush=True,
            )
            assignment = assign_groups(groups, seed=seed, attempts=attempts)
            category_ids = {int(category["id"]) for category in coco["categories"]}
            leakage_audit = audit_assignment(assignment, groups, category_ids)
            if leakage_audit["crossing_source_group_count"] != 0:
                raise ValueError("group assignment audit found cross-split source leakage")
            if any(leakage_audit["missing_categories"].values()):
                raise ValueError("group assignment is missing categories in one or more splits")

            image_members = _image_member_lookup(
                archive, annotation_member, coco["images"]
            )
            images_by_id = {int(image["id"]): image for image in coco["images"]}
            annotations_by_image: dict[int, list[dict]] = defaultdict(list)
            for annotation in coco["annotations"]:
                annotations_by_image[int(annotation["image_id"])].append(annotation)
            category_to_yolo = {
                int(category["id"]): index
                for index, category in enumerate(
                    sorted(coco["categories"], key=lambda item: int(item["id"]))
                )
            }

            image_modes = Counter()
            objects_written = 0
            label_names_by_split = {split: set() for split in SPLITS}
            for split in SPLITS:
                image_dir = build_path / "images" / split
                label_dir = build_path / "labels" / split
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                print(
                    f"Writing {split}: {len(assignment.split_to_image_ids[split])} images",
                    flush=True,
                )
                for image_id in assignment.split_to_image_ids[split]:
                    image = images_by_id[image_id]
                    output_name = Path(str(image["file_name"])).name
                    destination = image_dir / output_name
                    image_modes[
                        _save_image_matching_coco(
                            archive,
                            image_members[image_id],
                            destination,
                            int(image["width"]),
                            int(image["height"]),
                        )
                    ] += 1
                    label_name = f"{Path(output_name).stem}.txt"
                    if label_name in label_names_by_split[split]:
                        raise ValueError(
                            f"duplicate YOLO label stem in split={split}: {label_name}"
                        )
                    label_names_by_split[split].add(label_name)
                    rows: list[str] = []
                    for annotation in annotations_by_image[image_id]:
                        converted = annotation_to_yolo_rows(
                            annotation, image, category_to_yolo
                        )
                        if not converted:
                            raise ValueError(
                                f"annotation {annotation.get('id')} has no valid polygon"
                            )
                        rows.extend(converted)
                    objects_written += len(rows)
                    (label_dir / label_name).write_text(
                        "\n".join(rows) + ("\n" if rows else ""),
                        encoding="utf-8",
                    )

            annotations_dir = build_path / "annotations"
            annotations_dir.mkdir()
            for split in SPLITS:
                _write_json(
                    annotations_dir / f"instances_{split}.json",
                    _coco_subset(coco, set(assignment.split_to_image_ids[split])),
                )

        _build_manifests(build_path, coco, groups, assignment)
        _write_json(build_path / "category_mapping.json", category_mapping)
        _write_json(
            build_path / "leakage_audit.json",
            {
                **leakage_audit,
                "group_key_rule": "strip _{jpg|jpeg|png}.rf.<hash> from filename stem",
                "ratios": DEFAULT_RATIOS,
                "seed": seed,
                "attempts": attempts,
            },
        )
        print("Computing source ZIP SHA-256", flush=True)
        raw_used_ids = {
            int(annotation["category_id"])
            for annotation in raw_coco["annotations"]
        }
        unused_categories = [
            category
            for category in raw_coco["categories"]
            if int(category["id"]) not in raw_used_ids
        ]
        provenance = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_zip": str(source_path),
            "source_zip_size_bytes": source_path.stat().st_size,
            "source_zip_sha256": _sha256(source_path),
            "source_annotation_member": annotation_member,
            "original_image_count": len(raw_coco["images"]),
            "original_annotation_count": len(raw_coco["annotations"]),
            "declared_category_count": len(raw_coco["categories"]),
            "used_category_count": len(coco["categories"]),
            "unused_categories": unused_categories,
            "source_group_count": len(groups),
            "multi_image_source_group_count": sum(
                group.image_count > 1 for group in groups.values()
            ),
            "images_in_multi_image_source_groups": sum(
                group.image_count for group in groups.values() if group.image_count > 1
            ),
            "max_source_group_size": max(group.image_count for group in groups.values()),
            "ratios": DEFAULT_RATIOS,
            "seed": seed,
            "attempts": attempts,
            "assignment_score": assignment.score,
            "selected_attempt": assignment.attempt,
            "objects_written": objects_written,
            "image_save_modes": dict(image_modes),
        }
        _write_json(build_path / "dataset_provenance.json", provenance)
        _write_yaml(
            build_path / "medbin_repair.yaml",
            output_path.as_posix(),
            coco["categories"],
        )
        _write_yaml(
            build_path / "medbin_repair_autodl.yaml",
            "/root/autodl-tmp/data/yolo_seg_repair",
            coco["categories"],
        )
        (build_path / "README.md").write_text(
            "# MedBin leakage-free YOLO segmentation split\n\n"
            "The split is source-group disjoint. Roboflow variants sharing the same "
            "pre-export filename stem are kept in one partition.\n\n"
            "- Local YAML: `medbin_repair.yaml`\n"
            "- AutoDL YAML: `medbin_repair_autodl.yaml` (edit `path` if uploaded elsewhere)\n"
            "- Do not augment `val` or `test`. Generate A01/A05 data from `train` only.\n"
            "- Confirm `leakage_audit.json` reports `crossing_source_group_count: 0`.\n",
            encoding="utf-8",
        )

        report = validate_dataset(build_path)
        build_path.rename(output_path)
        print(f"Published validated dataset at {output_path}", flush=True)
        return report
    except Exception:
        if build_path.exists():
            shutil.rmtree(build_path)
        raise


def validate_dataset(output: str | Path) -> dict:
    """Independently validate an already-built dataset and write its report."""
    root = Path(output).resolve()
    provenance_path = root / "dataset_provenance.json"
    mapping_path = root / "category_mapping.json"
    manifest_path = root / "split_manifest.csv"
    if not provenance_path.is_file() or not mapping_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("dataset is missing provenance, category mapping, or manifest")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    category_mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    nc = len(category_mapping)
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))

    errors: list[str] = []
    split_summary: dict[str, dict] = {}
    observed_classes = {split: set() for split in SPLITS}
    group_splits: dict[str, set[str]] = defaultdict(set)
    for row in manifest_rows:
        group_splits[row["source_group"]].add(row["split"])
    crossing_groups = {
        name: sorted(splits) for name, splits in group_splits.items() if len(splits) > 1
    }

    total_objects = 0
    for split in SPLITS:
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_paths = [
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ]
        label_paths = list(label_dir.glob("*.txt"))
        image_stems = {path.stem for path in image_paths}
        label_stems = {path.stem for path in label_paths}
        missing_labels = sorted(image_stems - label_stems)
        orphan_labels = sorted(label_stems - image_stems)
        if missing_labels:
            errors.append(f"{split}: {len(missing_labels)} images have no label")
        if orphan_labels:
            errors.append(f"{split}: {len(orphan_labels)} labels have no image")

        object_count = 0
        for label_path in label_paths:
            for line_number, row in enumerate(
                label_path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if not row.strip():
                    continue
                try:
                    validate_yolo_row(row, nc)
                except ValueError as exc:
                    errors.append(f"{label_path.name}:{line_number}: {exc}")
                    continue
                observed_classes[split].add(int(row.split()[0]))
                object_count += 1
        manifest_count = sum(row["split"] == split for row in manifest_rows)
        if len(image_paths) != manifest_count:
            errors.append(
                f"{split}: manifest has {manifest_count} images but directory has {len(image_paths)}"
            )
        split_summary[split] = {
            "images": len(image_paths),
            "labels": len(label_paths),
            "objects": object_count,
            "manifest_images": manifest_count,
            "missing_labels": len(missing_labels),
            "orphan_labels": len(orphan_labels),
        }
        total_objects += object_count

    total_images = sum(summary["images"] for summary in split_summary.values())
    total_labels = sum(summary["labels"] for summary in split_summary.values())
    expected_images = int(provenance["original_image_count"])
    expected_objects = int(provenance["original_annotation_count"])
    if total_images != expected_images:
        errors.append(f"total images {total_images} != expected {expected_images}")
    if total_labels != expected_images:
        errors.append(f"total labels {total_labels} != expected {expected_images}")
    if total_objects != expected_objects:
        errors.append(f"total objects {total_objects} != expected {expected_objects}")
    missing_classes = {
        split: sorted(set(range(nc)) - observed_classes[split]) for split in SPLITS
    }
    if any(missing_classes.values()):
        errors.append(f"one or more splits are missing classes: {missing_classes}")
    if crossing_groups:
        errors.append(f"source groups cross splits: {len(crossing_groups)}")

    report = {
        "status": "passed" if not errors else "failed",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_root": str(root),
        "total_images": total_images,
        "total_labels": total_labels,
        "total_objects": total_objects,
        "class_count": nc,
        "split_summary": split_summary,
        "crossing_source_group_count": len(crossing_groups),
        "crossing_source_groups": crossing_groups,
        "missing_classes": missing_classes,
        "errors": errors,
    }
    _write_json(root / "validation_report.json", report)
    if errors:
        raise ValueError(
            "dataset validation failed; inspect validation_report.json: "
            + "; ".join(errors[:5])
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-zip", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--attempts", type=int, default=100)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        report = validate_dataset(args.output)
    else:
        if args.source_zip is None:
            parser.error("--source-zip is required unless --validate-only is used")
        report = build_dataset(
            args.source_zip,
            args.output,
            seed=args.seed,
            attempts=args.attempts,
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
