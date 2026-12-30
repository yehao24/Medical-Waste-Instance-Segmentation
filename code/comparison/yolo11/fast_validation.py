"""Fast validation canvas without allocating full-original prediction masks."""
import copy
from pathlib import Path
from comparison_common import read_json, write_json


def prepare_fast_annotations(prepared):
    from pycocotools import mask as mu
    source = read_json(Path(prepared) / "annotations/instances_val.json")
    gt = copy.deepcopy(source)
    scales = {}
    for im in gt["images"]:
        w, h = im["width"], im["height"]
        ratio = min(1., 1280 / max(w, h))
        nw, nh = max(1, round(w*ratio)), max(1, round(h*ratio))
        scales[im["id"]] = (nw/w, nh/h, nw, nh)
        im.update(width=nw, height=nh)
    for a in gt["annotations"]:
        sx, sy, w, h = scales[a["image_id"]]
        a["bbox"] = [v * (sx if i%2 == 0 else sy) for i,v in enumerate(a["bbox"])]
        if not isinstance(a["segmentation"], list):
            raise ValueError("Frozen source requires polygon annotations")
        a["segmentation"] = [[v*(sx if i%2==0 else sy) for i,v in enumerate(poly)] for poly in a["segmentation"]]
        rle=mu.merge(mu.frPyObjects(a["segmentation"], h, w))
        a["area"]=float(mu.area(rle))
    gt["info"] = dict(gt.get("info",{}), validation_canvas="max-side1280-no-upscale")
    write_json(Path(prepared)/"annotations/instances_val_fast1280.json", gt)
