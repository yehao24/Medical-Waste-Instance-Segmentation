from __future__ import annotations

import sys
import unittest
import io
import json
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image


CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


from medbin_group_split import (
    annotation_to_yolo_rows,
    assign_groups,
    audit_assignment,
    build_dataset,
    build_source_groups,
    clean_and_reindex_categories,
    rebalance_rare_classes_by_swaps,
    source_group_from_filename,
    validate_dataset,
    validate_yolo_row,
)


class SourceGroupTests(unittest.TestCase):
    def test_source_group_removes_roboflow_export_suffix(self) -> None:
        self.assertEqual(source_group_from_filename("Band1_jpg.rf.abc123.jpg"), "Band1")
        self.assertEqual(source_group_from_filename("Band1_png.rf.DEF456.png"), "Band1")
        self.assertEqual(source_group_from_filename("nested/Band1_JPEG.rf.hash.jpeg"), "Band1")

    def test_source_group_leaves_non_roboflow_stem_unchanged(self) -> None:
        self.assertEqual(source_group_from_filename("plain_source.jpg"), "plain_source")

    def test_build_source_groups_keeps_every_image_once_and_aggregates_classes(self) -> None:
        images = [
            {"id": 1, "file_name": "A_jpg.rf.one.jpg"},
            {"id": 2, "file_name": "A_png.rf.two.png"},
            {"id": 3, "file_name": "B_jpg.rf.three.jpg"},
        ]
        annotations = [
            {"image_id": 1, "category_id": 1},
            {"image_id": 1, "category_id": 1},
            {"image_id": 2, "category_id": 2},
            {"image_id": 3, "category_id": 1},
        ]

        groups = build_source_groups(images, annotations)

        self.assertEqual(set(groups), {"A", "B"})
        self.assertEqual(groups["A"].image_ids, (1, 2))
        self.assertEqual(groups["A"].image_count, 2)
        self.assertEqual(groups["A"].annotation_counts, {1: 2, 2: 1})
        self.assertEqual(groups["A"].image_class_counts, {1: 1, 2: 1})
        self.assertEqual(
            sorted(image_id for group in groups.values() for image_id in group.image_ids),
            [1, 2, 3],
        )


def make_assignment_fixture() -> tuple[list[dict], list[dict]]:
    images: list[dict] = []
    annotations: list[dict] = []
    image_id = 1
    for group_index in range(30):
        variant_count = 2 if group_index in {0, 7, 14} else 1
        category_id = group_index % 3 + 1
        for variant in range(variant_count):
            images.append(
                {
                    "id": image_id,
                    "file_name": f"Source{group_index}_jpg.rf.hash{variant}.jpg",
                }
            )
            annotations.append(
                {"image_id": image_id, "category_id": category_id}
            )
            image_id += 1
    return images, annotations


class GroupAssignmentTests(unittest.TestCase):
    def test_assignment_is_deterministic_group_disjoint_and_balanced(self) -> None:
        images, annotations = make_assignment_fixture()
        groups = build_source_groups(images, annotations)

        first = assign_groups(groups, seed=2026, attempts=40)
        second = assign_groups(groups, seed=2026, attempts=40)
        audit = audit_assignment(first, groups, category_ids={1, 2, 3})

        self.assertEqual(first.group_to_split, second.group_to_split)
        self.assertEqual(audit["crossing_source_group_count"], 0)
        self.assertEqual(audit["duplicate_image_assignment_count"], 0)
        self.assertEqual(audit["unassigned_image_count"], 0)
        self.assertEqual(audit["missing_categories"], {"train": [], "val": [], "test": []})

        total_images = len(images)
        max_group_size = max(group.image_count for group in groups.values())
        for split, ratio in {"train": 0.8, "val": 0.1, "test": 0.1}.items():
            observed = audit["split_image_counts"][split]
            self.assertLessEqual(abs(observed - total_images * ratio), max_group_size)

    def test_every_member_of_a_source_group_receives_the_same_split(self) -> None:
        images, annotations = make_assignment_fixture()
        groups = build_source_groups(images, annotations)
        assignment = assign_groups(groups, seed=2026, attempts=20)

        for group in groups.values():
            member_splits = {
                assignment.image_to_split[image_id] for image_id in group.image_ids
            }
            self.assertEqual(len(member_splits), 1)

    def test_rare_class_rebalancing_uses_equal_size_group_swaps(self) -> None:
        images = [
            {"id": index + 1, "file_name": f"G{index}_jpg.rf.h{index}.jpg"}
            for index in range(100)
        ]
        annotations = [
            {"image_id": index + 1, "category_id": 1 if index < 20 else 2}
            for index in range(100)
        ]
        groups = build_source_groups(images, annotations)
        mapping: dict[str, str] = {}
        for index in range(100):
            if index < 18 or 20 <= index <= 81:
                split = "train"
            elif index in {18} or 82 <= index <= 90:
                split = "val"
            else:
                split = "test"
            mapping[f"G{index}"] = split

        improved = rebalance_rare_classes_by_swaps(
            mapping,
            groups,
            ratios={"train": 0.8, "val": 0.1, "test": 0.1},
            categories={1, 2},
        )

        rare_counts = {
            split: sum(
                group.annotation_counts.get(1, 0)
                for name, group in groups.items()
                if improved[name] == split
            )
            for split in ("train", "val", "test")
        }
        image_counts = Counter(improved.values())
        self.assertEqual(rare_counts, {"train": 16, "val": 2, "test": 2})
        self.assertEqual(image_counts, {"train": 80, "val": 10, "test": 10})


class YoloConversionTests(unittest.TestCase):
    def test_clean_categories_removes_unused_and_creates_contiguous_ids(self) -> None:
        coco = {
            "images": [{"id": 1, "file_name": "x.jpg", "width": 10, "height": 10}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 5,
                    "segmentation": [[0, 0, 5, 0, 5, 5]],
                }
            ],
            "categories": [
                {"id": 5, "name": "used"},
                {"id": 9, "name": "unused"},
            ],
        }

        cleaned, mapping = clean_and_reindex_categories(coco)

        self.assertEqual(cleaned["categories"], [{"id": 1, "name": "used"}])
        self.assertEqual(cleaned["annotations"][0]["category_id"], 1)
        self.assertEqual(mapping[0]["old_category_id"], 5)
        self.assertEqual(mapping[0]["new_yolo_class_id"], 0)
        self.assertEqual(coco["categories"][0]["id"], 5)

    def test_annotation_conversion_keeps_largest_polygon_and_clips_coordinates(self) -> None:
        image = {"width": 10, "height": 20}
        annotation = {
            "category_id": 1,
            "segmentation": [
                [0, 0, 1, 0, 1, 1],
                [-2, 0, 12, 0, 10, 20, 0, 20],
            ],
        }

        rows = annotation_to_yolo_rows(annotation, image, {1: 0})

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].split()[0], "0")
        self.assertEqual(
            [float(value) for value in rows[0].split()[1:]],
            [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
        )
        validate_yolo_row(rows[0], nc=1)

    def test_invalid_polygon_is_skipped_and_invalid_yolo_row_is_rejected(self) -> None:
        self.assertEqual(
            annotation_to_yolo_rows(
                {"category_id": 1, "segmentation": [[0, 0, 1, 1]]},
                {"width": 10, "height": 10},
                {1: 0},
            ),
            [],
        )
        with self.assertRaises(ValueError):
            validate_yolo_row("1 0 0 1 0 1 1", nc=1)


def create_mini_coco_zip(zip_path: Path) -> None:
    images: list[dict] = []
    annotations: list[dict] = []
    annotation_id = 1
    image_bytes = io.BytesIO()
    Image.new("RGB", (8, 8), color=(120, 40, 20)).save(image_bytes, format="JPEG")
    payload = image_bytes.getvalue()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for image_id in range(1, 13):
            file_name = f"Source{image_id}_jpg.rf.hash{image_id}.jpg"
            images.append(
                {"id": image_id, "file_name": file_name, "width": 8, "height": 8}
            )
            archive.writestr(f"train/{file_name}", payload)
            for category_id in (1, 2, 3):
                annotations.append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": category_id,
                        "segmentation": [[0, 0, 7, 0, 7, 7, 0, 7]],
                        "area": 49,
                        "bbox": [0, 0, 7, 7],
                        "iscrowd": 0,
                    }
                )
                annotation_id += 1
        coco = {
            "images": images,
            "annotations": annotations,
            "categories": [
                {"id": 1, "name": "one"},
                {"id": 2, "name": "two"},
                {"id": 3, "name": "three"},
                {"id": 4, "name": "unused"},
            ],
        }
        archive.writestr("train/_annotations.coco.json", json.dumps(coco))


class DatasetBuildTests(unittest.TestCase):
    def test_build_dataset_creates_portable_validated_tree_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_zip = root / "mini.zip"
            output = root / "yolo_seg_repair"
            create_mini_coco_zip(source_zip)

            report = build_dataset(source_zip, output, seed=2026, attempts=5)
            independent_report = validate_dataset(output)

            self.assertEqual(report["status"], "passed")
            self.assertEqual(independent_report["total_images"], 12)
            self.assertEqual(independent_report["total_labels"], 12)
            self.assertEqual(independent_report["total_objects"], 36)
            self.assertEqual(independent_report["crossing_source_group_count"], 0)
            self.assertEqual(independent_report["missing_classes"], {"train": [], "val": [], "test": []})
            self.assertTrue((output / "medbin_repair.yaml").is_file())
            self.assertTrue((output / "medbin_repair_autodl.yaml").is_file())
            self.assertTrue((output / "annotations" / "instances_test.json").is_file())
            self.assertTrue((output / "leakage_audit.json").is_file())
            self.assertTrue((output / "dataset_provenance.json").is_file())
            self.assertFalse((root / ".yolo_seg_repair.building").exists())

            with self.assertRaises(FileExistsError):
                build_dataset(source_zip, output, seed=2026, attempts=5)


if __name__ == "__main__":
    unittest.main()
