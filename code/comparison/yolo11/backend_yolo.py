# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
# 2026-12-30 针对 Ultralytics v8.4.46 的项目改写与整理，涉及分割掩膜预测及游程编码导出。
# 来源和适用许可见 ../licenses/YOLO11.md 及 ../licenses/LICENSE-Ultralytics.txt。
"""Ultralytics adapter with shared validation mask COCO AP@100 selection."""
import copy
import csv
import shutil
from pathlib import Path

from comparison_common import PROTOCOL, read_json, write_json



def memory_bounded_predictor():
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    from ultralytics.engine.results import Results
    from ultralytics.utils import ops
    from evaluate_common import encode_mask
    class OriginalMaskPredictor(SegmentationPredictor):
        def construct_result(self, pred, img, orig_img, img_path, proto):
            # Same FP32 logits, scale_masks, crop_mask and >0 threshold as
            # process_mask_native; materialize one original-size mask at a time.
            import torch
            if len(pred):
                pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)
                c, mh, mw = proto.shape
                logits = (pred[:, 6:] @ proto.float().view(c, -1)).view(-1, mh, mw)
                kept, rles = [], []
                for i in range(len(pred)):
                    scaled = ops.scale_masks(logits[i:i+1][None], orig_img.shape[:2])[0]
                    cropped = ops.crop_mask(scaled, pred[i:i+1, :4])
                    binary = cropped.gt_(0.0).byte()[0]
                    if bool(binary.any()):
                        kept.append(i)
                        rles.append(encode_mask(binary.cpu().numpy()))
                    del scaled, cropped, binary
                pred = pred[torch.tensor(kept, device=pred.device, dtype=torch.long)]
            else:
                rles = []
            result = Results(orig_img, path=img_path, names=self.model.names, boxes=pred[:, :6])
            result._comparison_rles = rles
            return result
    return OriginalMaskPredictor

def predict(model, gt_path, dataset_root, device, spec):
    import numpy as np
    from evaluate_common import encode_mask
    gt = gt_path if isinstance(gt_path, dict) else read_json(gt_path)
    images = {str((Path(dataset_root) / image["file_name"]).resolve()): image for image in gt["images"]}
    predictions, covered = [], set()
    # Ultralytics treats a Python list as one in-memory batch, regardless of
    # batch=1. Use file sources individually to avoid loading the whole split
    # into one GPU inference batch during validation.
    def stream_results():
        from tqdm import tqdm
        options = {} if spec.get("fast_canvas") else {"predictor": memory_bounded_predictor()}
        for path in tqdm(images, disable=spec.get("_single_image",False), desc="Fast validation" if spec.get("fast_canvas") else "Original evaluation", mininterval=5):
            source = path
            if spec.get("fast_canvas"):
                import cv2
                source = cv2.imread(path)
                if source is None:
                    raise FileNotFoundError(path)
                im = images[path]
                source = cv2.resize(source, (im["width"], im["height"]), interpolation=cv2.INTER_AREA)
            for result in model.predict(source=source, stream=True, batch=1, imgsz=spec["imgsz"],
                                     conf=PROTOCOL["ap_conf"], iou=.7, max_det=300,
                                     retina_masks=True, device=device, half=False, verbose=False, save=False, **options):
                yield path, result
    for key, result in stream_results():
        image = images[key]
        covered.add(key)
        if result.boxes is None or len(result.boxes) == 0:
            continue
        rles = getattr(result, "_comparison_rles", None)
        if result.masks is None and rles is None:
            raise RuntimeError("YOLO model did not produce instance masks")
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        labels = result.boxes.cls.cpu().numpy().astype(int)
        masks = result.masks.data.cpu().numpy() if rles is None else rles
        for box, score, label, mask in zip(boxes, scores, labels, masks):
            if rles is None and mask.shape != (image["height"], image["width"]):
                raise ValueError("Enable retina_masks to preserve original image coordinates")
            x1, y1, x2, y2 = map(float, box)
            predictions.append({"image_id": image["id"], "category_id": int(label)+1,
                                "score": float(score), "bbox": [x1, y1, x2-x1, y2-y1],
                                "segmentation": encode_mask(mask > .5) if rles is None else mask})
    if covered != set(images):
        raise RuntimeError("Prediction stream did not cover every frozen evaluation image")
    return predictions


def train(spec, seed, contract, prepared, run, initial, resume, device):
    import torch
    from ultralytics import YOLO
    from pycocotools.coco import COCO
    from evaluate_common import coco_metrics
    model = YOLO(str(initial))
    selection_path = run / "selection_progress.json"
    state = read_json(selection_path) if selection_path.is_file() else {"best_ap": -1., "best_epoch": 0, "history": []}
    last = run / "weights/last.pt"
    best = run / "weights/best_mask_ap100.pt"
    def on_fit_epoch_end(trainer):
        epoch = trainer.epoch + 1
        if state["history"] and state["history"][-1]["epoch"] == epoch:
            return  # final_eval may fire the same callback again for this epoch
        inference_model = YOLO(str(initial))
        inference_model.model = copy.deepcopy(trainer.ema.ema if trainer.ema else trainer.model).float().eval()
        inference_model.predictor = None
        predictions = predict(inference_model, prepared / "annotations/instances_val_fast1280.json",
                              contract["dataset_root"], device, dict(spec, fast_canvas=True))
        gt = COCO(str(prepared / "annotations/instances_val_fast1280.json"))
        ap = coco_metrics(gt, predictions, "segm")["ap_100"]
        if ap is None:
            raise RuntimeError("Validation mask AP is undefined")
        state["history"] = [row for row in state["history"] if row["epoch"] < epoch]
        state["history"].append({"epoch": epoch, "val_mask_ap_100": ap})
        if ap > state["best_ap"]:
            state.update(best_ap=ap, best_epoch=epoch)
            # last.pt was saved for the current epoch before on_fit_epoch_end.
            # Saving through YOLO exports this epoch's EMA independently and
            # keeps last.pt untouched for real optimizer-state resumption.
            best.parent.mkdir(parents=True, exist_ok=True)
            # Prediction can fuse the copied network. Save an unfused EMA copy
            # so the selected checkpoint retains the trained architecture.
            inference_model.model = copy.deepcopy(trainer.ema.ema if trainer.ema else trainer.model).float().eval()
            inference_model.save(str(best))
        write_json(selection_path, state)
        print(f"Shared validation mask AP@100: {ap:.6f}; best epoch {state['best_epoch']}", flush=True)
        if epoch - state["best_epoch"] >= spec["patience"]:
            trainer.stop = True
        del inference_model
        torch.cuda.empty_cache()
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    arguments = dict(data=str(prepared / "dataset.yaml"), epochs=spec["epochs"], imgsz=spec["imgsz"],
                     batch=spec["batch"], optimizer="AdamW", lr0=spec["lr"], lrf=.01,
                     weight_decay=spec["weight_decay"], nbs=spec["nbs"], seed=seed, deterministic=True,
                     cos_lr=True, warmup_epochs=3., close_mosaic=20, patience=spec["epochs"]+1,
                     device=device, workers=8, project=str(run.parent), name=run.name,
                     exist_ok=True, save=True, save_period=20, amp=True, cache=False,
                     degrees=15., shear=10., translate=.1, scale=.5, fliplr=.5, flipud=0.,
                     hsv_h=.015, hsv_s=.7, hsv_v=.4, mosaic=1., mixup=0., copy_paste=0.,
                     overlap_mask=True, mask_ratio=4, val=True, plots=True)
    # Explicitly match A05-1 YOLO settings instead of relying on version defaults.
    arguments.update(momentum=0.937, warmup_momentum=0.8, warmup_bias_lr=0.1,
                     box=7.5, cls=0.5, dfl=1.5, perspective=0.0,
                     cutmix=0.0, iou=0.7, verbose=True)
    if resume and last.is_file():
        arguments["resume"] = str(last)
    model.train(**arguments)
    if not best.is_file():
        raise FileNotFoundError("No shared mask-AP-selected YOLO checkpoint saved")
    write_json(run / "training_complete.json", {"checkpoint": str(best),
               "epochs_completed": model.trainer.epoch + 1, "best_epoch": state["best_epoch"],
               "best_mask_ap100": state["best_ap"], "checkpoint_metric": PROTOCOL["checkpoint_metric"]})
    return best


def load_predictor(run, checkpoint, device):
    from ultralytics import YOLO
    return YOLO(str(checkpoint))
