"""Recompute class and group AP for nine runs and three seed-2026 route matrices.

Use the same input arguments as verify_main.py. No files are written.
"""
import argparse
import collections
from contextlib import redirect_stdout
import csv
import io
import json
import math
from pathlib import Path
import sys

import numpy as np
from pycocotools import mask as mu
from pycocotools.coco import COCO

import verify_main as main_eval

CONFIG = main_eval.REFERENCE.parent / "config"


# Unmodified rle and compute from route_confusion_seed2026/compute_confusions.py.
def rle(ann,image):
    s=ann['segmentation']
    if isinstance(s,list):return mu.merge(mu.frPyObjects(s,image['height'],image['width']))
    s=dict(s)
    if isinstance(s['counts'],list):return mu.frPyObjects(s,image['height'],image['width'])
    if isinstance(s['counts'],str):s['counts']=s['counts'].encode('ascii')
    return s


def compute(gt,predictions,category_route):
    images={a['id']:a for a in gt['images']}
    categories=sorted(c['id'] for c in gt['categories']);fineidx={c:i for i,c in enumerate(categories)}
    gby=collections.defaultdict(list);pby=collections.defaultdict(list)
    for a in gt['annotations']:
        assert not a.get('iscrowd',0) and not a.get('ignore',False)
        gby[a['image_id']].append(a)
    for a in predictions:
        assert a['image_id'] in images and a['category_id'] in fineidx
        if float(a['score'])>=.25:pby[a['image_id']].append(a)
    coarse=np.zeros((9,9),dtype=np.int64);fine=np.zeros((38,38),dtype=np.int64)
    kept=0;matched=0
    for imid,image in images.items():
        gts=gby[imid]
        ps=sorted(pby[imid],key=lambda p:(-float(p['score']),p['category_id']))[:300]
        kept+=len(ps)
        ious=mu.iou([rle(a,image) for a in ps],[rle(a,image) for a in gts],[0]*len(gts)) if ps and gts else np.zeros((len(ps),len(gts)))
        remaining=set(range(len(gts)));used=set()
        for pi,p in enumerate(ps):
            if not remaining:break
            gi=max(remaining,key=lambda g:(float(ious[pi,g]),-g))
            if float(ious[pi,gi])<.5:continue
            used.add(pi);remaining.remove(gi);matched+=1
            pc,gc=p['category_id'],gts[gi]['category_id']
            coarse[category_route[pc],category_route[gc]]+=1
            fine[fineidx[pc],fineidx[gc]]+=1
        for gi in remaining:
            gc=gts[gi]['category_id'];coarse[8,category_route[gc]]+=1;fine[37,fineidx[gc]]+=1
        for pi,p in enumerate(ps):
            if pi not in used:
                pc=p['category_id'];coarse[category_route[pc],8]+=1;fine[fineidx[pc],37]+=1
    assert coarse[:,:8].sum()==len(gt['annotations'])
    assert coarse[:8,:].sum()==kept
    assert coarse[8,8]==fine[37,37]==0
    # Independently aggregate the fine-label matrix to confirm the 37 -> 8 mapping.
    agg=np.zeros_like(coarse)
    for i in range(38):
        for j in range(38):
            agg[8 if i==37 else category_route[categories[i]],8 if j==37 else category_route[categories[j]]]+=fine[i,j]
    assert np.array_equal(coarse,agg)
    denom=coarse.sum(axis=0)
    normalized=np.divide(coarse,denom[None,:],out=np.zeros_like(coarse,dtype=float),where=denom[None,:]!=0)
    assert np.allclose(normalized.sum(axis=0)[denom>0],1)
    return {'counts':coarse.tolist(),'normalized_by_true_column':normalized.tolist(),
            'fine_38x38_counts':fine.tolist(),'fine_category_order':categories,
            'true_route_support':coarse[:,:8].sum(axis=0).tolist(),
            'kept_predictions':int(kept),'matched_instances':int(matched),
            'false_positives':int(coarse[:8,8].sum()),'false_negatives':int(coarse[8,:8].sum()),
            'correct_group_matches':int(np.trace(coarse[:8,:8])),
            'fine_class_correct_matches':int(np.trace(fine[:37,:37])),
            'within_group_fine_class_errors':int(np.trace(coarse[:8,:8])-np.trace(fine[:37,:37]))}


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_data(path):
    return json.loads(path.read_bytes())


def run(args):
    results = main_eval.REFERENCE
    table, hashes = main_eval.reference_data(args.table, args.hashes)
    old = main_eval.checked_json(args.old_gt, main_eval.LEGACY_SHA256)
    raw = main_eval.rebuild(args.dataset_root, args.classes_yaml)
    new = json.loads(raw)
    images, classes = main_eval.remap(old, new)
    names = {item["id"]: item["name"] for item in new["categories"]}
    mapping = records(CONFIG / "categories_routes.csv")
    if len(mapping) != 37 or {int(r["category_id"]): r["name"] for r in mapping} != names:
        raise ValueError("Class names or identifiers do not match the final GT.")
    route_ids = {int(r["category_id"]): int(r["route"][1:]) for r in mapping}
    groups = read_data(CONFIG / "diagnostic_groups.json")
    if len(groups) != 6 or any(not g or len(g) != len(set(g)) for g in groups.values()):
        raise ValueError("Expected six nonempty groups with unique members in each.")
    matrices = read_data(results / "route_counts_seed2026.json")
    if (matrices["row"], matrices["column"], matrices["labels"]) != (
            "prediction", "ground_truth", [f"R{i}" for i in range(8)] + ["BG"]):
        raise ValueError("Route matrix axes or labels differ.")
    by_class = records(results / "per_class_raw.csv")
    by_group = records(results / "groups_raw.csv")
    if (len(by_class), len(by_group)) != (333, 54):
        raise ValueError("Unexpected number of class or group records.")
    errors = 0
    class_diffs, group_diffs = [], []
    matching_matrices = 0
    for exp, seed in main_eval.RUNS:
        key = f"{exp}_seed{seed}"
        method = table[key]["method"]
        class_rows = [r for r in by_class if r["method"] == method and int(r["seed"]) == seed]
        group_rows = [r for r in by_group if r["method"] == method and int(r["seed"]) == seed]
        if len(class_rows) != 37 or {int(r["class_id"]): r["class_name"] for r in class_rows} != names:
            raise ValueError(f"{key}: class references do not match the final GT.")
        if len(group_rows) != 6 or {r["group"] for r in group_rows} != set(groups):
            raise ValueError(f"{key}: group names differ.")
        preds = main_eval.checked_json(main_eval.prediction_path(args, exp, seed), hashes[key])
        for p in preds:
            p["image_id"] = images[p["image_id"]]
            p["category_id"] = classes[p["category_id"]]
        with redirect_stdout(io.StringIO()):
            gt = COCO()
            gt.dataset = json.loads(raw)
            gt.createIndex()
            main_eval.validate_predictions(gt, preds)
            scores = main_eval.coco_metrics(gt, preds, "segm")["per_class_ap_300"]
        by_name = {names[int(cid)]: value for cid, value in scores.items()}
        initial = errors
        for row in class_rows + group_rows:
            if "group" in row:
                name = row["group"]
                members = groups[name]
                if int(row["class_count"]) != len(members):
                    raise ValueError(f"{key}: size mismatch for {name}.")
                value = float(np.mean([by_name[c] for c in members]))
                diffs = group_diffs
            else:
                name = row["class_name"]
                value = by_name[name]
                diffs = class_diffs
            expected = float(row["mask_ap"])
            diffs.append(abs(value - expected))
            if not math.isclose(value, expected, rel_tol=0, abs_tol=1e-12):
                print(f"{key} {name}: {value} vs reference {expected}")
                errors += 1
        if seed == 2026:
            actual = compute(new, preds, route_ids)["counts"]
            expected = matrices["counts"][exp]
            if actual == expected:
                matching_matrices += 1
            else:
                print(f"{key} route differences (computed minus reference):")
                print(np.asarray(actual) - np.asarray(expected))
                errors += 1
        print(key, "PASS" if errors == initial else "FAIL", flush=True)
    print(f"Class AP: {len(class_diffs)} values, maximum difference {max(class_diffs):.17g}")
    print(f"Group AP: {len(group_diffs)} values, maximum difference {max(group_diffs):.17g}")
    print(f"Route matrices: {matching_matrices}/3 exact matches (seed 2026 only)")
    return int(errors != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--classes-yaml", type=Path, required=True)
    parser.add_argument("--old-gt", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--predictions", type=Path)
    inputs.add_argument("--repair-root", type=Path)
    parser.add_argument("--table", type=Path, default=main_eval.REFERENCE / "global_raw.csv")
    parser.add_argument("--hashes", type=Path, default=main_eval.REFERENCE / "main_hashes.json")
    try:
        return run(parser.parse_args())
    except (ValueError, TypeError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
