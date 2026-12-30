# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
# 2026-12-30 针对 Ultralytics v8.4.46 的项目改写与整理，涉及原生验证结果的逐实例 JSON 导出。
# 来源和适用许可见 ../licenses/YOLO11.md 及 ../licenses/LICENSE-Ultralytics.txt。
"""Train one independent seed and export comparable COCO metrics.

See README.md for dataset preparation and checkpoint selection.
"""
import os
os.environ["PYTHONUNBUFFERED"] = "1"
# Jupyter exports an inline backend that is unavailable in the training env.
os.environ["MPLBACKEND"] = "Agg"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "4"

import argparse
import copy
import importlib
import platform
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from comparison_common import HERE, PROTOCOL, SEEDS, dataset_contract, fingerprint, read_json, registry, sha256, weight_path, write_json


def versions():
    result = {"python": platform.python_version()}
    for package in ("torch", "torchvision", "ultralytics", "mmdet", "mmcv", "mmengine", "pycocotools"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result



def formal_evaluation(backend, predictor, run, split, gt_path, contract, spec, device, checkpoint):
    import json, os, time
    from tqdm import tqdm
    from evaluate_common import evaluate
    destination = run / "evaluation" / split
    destination.mkdir(parents=True, exist_ok=True)
    parameters = {
        "implementation": "original_eval_bounded_v3",
        "model": spec["id"], "split": split, "inference_batch": 1,
        "coordinate_system": "original image", "precision": "FP32",
        "confidence_for_AP": PROTOCOL["ap_conf"], "max_detections": 300,
        "mask_binary_threshold": 0.5, "AP_IoU_thresholds": "0.50:0.05:0.95",
        "AP_maxDets": PROTOCOL["max_dets"],
        "fixed_confidence": PROTOCOL["fixed_conf"], "fixed_IoU": PROTOCOL["fixed_iou"],
        "input_size": spec["imgsz"], "framework": spec["framework"],
        "dataset_fingerprint": contract["dataset_fingerprint"],
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "annotation_sha256": sha256(gt_path),
        "nms_IoU": 0.7 if spec["framework"] == "ultralytics" else "resolved_config.json",
        "test_used_for_checkpoint_selection": False,
    }
    if spec["framework"] != "ultralytics":
        parameters["resolved_config_sha256"] = sha256(run / "resolved_config.json")
    identity = fingerprint(parameters)
    context = destination / "parameters.json"
    receipt = destination / "evaluation_complete.json"
    history = destination / "image_predictions.jsonl"
    if context.is_file() and fingerprint(read_json(context)) != identity:
        raise RuntimeError(f"Evaluation settings changed; preserve and rename {destination} before a new evaluation")
    write_json(context, parameters)
    if receipt.is_file():
        record = read_json(receipt)
        if record["identity"] == identity and all(sha256(destination/name) == digest for name,digest in record["outputs"].items()):
            print(f"Verified formal {split} complete; reuse saved predictions and metrics", flush=True)
            return destination
        raise RuntimeError(f"Evaluation receipt failed verification: {receipt}")
    gt = read_json(gt_path)
    allowed = {im["id"] for im in gt["images"]}
    cached = {}
    if history.exists():
        # A killed process can leave a partial final line; only discard that tail.
        with history.open('rb+') as stream:
            valid_end = 0
            while True:
                line = stream.readline()
                if not line: break
                try: row = json.loads(line)
                except json.JSONDecodeError:
                    if stream.read(): raise RuntimeError('Corrupt evaluation cache before final line')
                    stream.truncate(valid_end)
                    break
                if row['image_id'] not in allowed or row['image_id'] in cached:
                    raise RuntimeError('Unexpected/duplicate image in evaluation cache')
                cached[row['image_id']] = row['predictions']
                valid_end = stream.tell()
    print('Formal evaluation parameters:', json.dumps(parameters,ensure_ascii=False), flush=True)
    progress = destination / 'progress.json'
    started = time.perf_counter()
    write_json(progress, {'status':'running','split':split,'completed_images':len(cached),'total_images':len(allowed)})
    with history.open('a',encoding='utf-8') as stream:
        bar = tqdm(gt['images'], desc=f'Formal {split} original', mininterval=3)
        for image in bar:
            if image['id'] in cached: continue
            single = {'images':[image]}
            try:
                predictions = backend.predict(predictor, single, contract['dataset_root'], device,
                                              dict(spec, _single_image=True))
                row = {'image_id':image['id'],'predictions':predictions}
                stream.write(json.dumps(row,separators=(',',':'))+'\n')
                stream.flush()
                os.fsync(stream.fileno())
                cached[image['id']] = predictions
                write_json(progress, {'status':'running','split':split,'completed_images':len(cached),
                    'total_images':len(allowed),'last_image':image['file_name'],'elapsed_seconds':time.perf_counter()-started})
            except Exception as error:
                write_json(progress, {'status':'failed','split':split,'completed_images':len(cached),
                    'total_images':len(allowed),'failed_image':image['file_name'],'error':repr(error)})
                raise
    if set(cached) != allowed: raise RuntimeError('Formal evaluation did not cover the frozen split')
    predictions = [p for im in gt['images'] for p in cached[im['id']]]
    write_json(destination/'predictions.json',predictions)
    write_json(progress, {'status':'computing_metrics','split':split,'completed_images':len(cached),'total_images':len(allowed)})
    evaluate(gt_path, predictions, destination/'metrics.json')
    outputs = {name:sha256(destination/name) for name in ('predictions.json','metrics.json','parameters.json')}
    write_json(receipt, {'identity':identity,'images':len(cached),'outputs':outputs})
    write_json(progress, {'status':'complete','split':split,'completed_images':len(cached),
                         'total_images':len(allowed),'elapsed_seconds':time.perf_counter()-started})
    print(f'Formal {split} complete: {len(cached)} images',flush=True)
    return destination


def native_yolo_evaluation(predictor, run, split, gt_path, contract, spec, device, checkpoint):
    import json,time
    import numpy as np
    from ultralytics.models.yolo.segment.val import SegmentationValidator
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils import ops
    from evaluate_common import encode_mask,evaluate
    destination=run/'evaluation'/split
    destination.mkdir(parents=True,exist_ok=True)
    gt=read_json(gt_path)
    by_file={Path(im['file_name']).name:im for im in gt['images']}
    if len(by_file)!=len(gt['images']):raise RuntimeError('Ambiguous evaluation filenames')
    parameters={'implementation':'yolo26_native_val_compatible_v4','model':spec['id'],'split':split,
        'imgsz':spec['imgsz'],'batch':1,'device':device,'conf':0.001,'iou':0.7,'max_det':300,
        'half':True,'plots':True,'save_json':True,'verbose':True,'rect':True,
        'dataset_fingerprint':contract['dataset_fingerprint'],'checkpoint':str(checkpoint),
        'checkpoint_sha256':sha256(checkpoint),'annotation_sha256':sha256(gt_path),
        'test_used_for_checkpoint_selection':False,
        'native_metrics':'Ultralytics model.val; same metric extraction as A05-1 YOLO26',
        'JSON_export':'native scale_masks then byte, one mask at a time; pycocotools lossless RLE',
        'shared_COCO_metrics':'additional original-coordinate AP@100/AP@300 and fixed-conf P/R/F1'}
    identity=fingerprint(parameters)
    context=destination/'parameters.json';receipt=destination/'evaluation_complete.json'
    if context.exists() and fingerprint(read_json(context))!=identity:
        raise RuntimeError(f'Preserve/rename previous evaluation before changing its protocol: {destination}')
    write_json(context,parameters)
    if receipt.exists():
        record=read_json(receipt)
        if record['identity']==identity and all(sha256(destination/n)==h for n,h in record['outputs'].items()):
            print(f'Verified native {split} complete; reuse',flush=True)
            return destination
        raise RuntimeError('Native evaluation receipt verification failed')
    started=time.perf_counter();progress=destination/'progress.json'
    class BoundedJSONValidator(SegmentationValidator):
        # Metrics and postprocessing stay exactly native. Only original-size
        # JSON export is performed one mask at a time to bound memory.
        def scale_preds(self,predn,pbatch):
            return DetectionValidator.scale_preds(self,predn,pbatch)
        def pred_to_json(self,predn,pbatch):
            DetectionValidator.pred_to_json(self,predn,pbatch)
            count=len(predn['masks'])
            for i in range(count):
                scaled=ops.scale_masks(predn['masks'][i:i+1][None],pbatch['ori_shape'],ratio_pad=pbatch['ratio_pad'])[0].byte()[0]
                record=self.jdict[-count+i]
                record['segmentation']=encode_mask(scaled.cpu().numpy())
                record['image_id']=by_file[Path(pbatch['im_file']).name]['id']
                record['category_id']=int(predn['cls'][i])+1
                del scaled
    def update_progress(validator):
        write_json(progress,{'status':'running','split':split,'completed_images':min(validator.batch_i+1,len(gt['images'])),
                             'total_images':len(gt['images']),'elapsed_seconds':time.perf_counter()-started})
    predictor.add_callback('on_val_batch_end',update_progress)
    write_json(progress,{'status':'running','split':split,'completed_images':0,'total_images':len(gt['images'])})
    print('Native YOLO26-compatible parameters:',json.dumps(parameters),flush=True)
    try:
        metrics=predictor.val(data=str(gt_path.parent.parent/'dataset.yaml'),split=split,
            project=str(run/'standard_eval'),name=f'best_{split}_conf0001',exist_ok=True,
            imgsz=spec['imgsz'],batch=1,device=device,conf=0.001,iou=0.7,max_det=300,
            half=True,plots=True,save_json=True,verbose=True,validator=BoundedJSONValidator)
    except Exception as error:
        write_json(progress,{'status':'failed','split':split,'error':repr(error),'total_images':len(gt['images'])})
        raise
    finally:
        predictor.callbacks['on_val_batch_end'].remove(update_progress)
    def finite(value):
        try:value=float(value)
        except (TypeError,ValueError):return None
        return value if np.isfinite(value) else None
    row={'experiment':spec['id'],'seed':int(run.name.removeprefix('seed')),'split':split}
    for metric,prefix in ((metrics.box,'box'),(metrics.seg,'mask')):
        p,r=finite(metric.mp),finite(metric.mr)
        ap=np.asarray(metric.all_ap)
        row.update({f'{prefix}_precision':p,f'{prefix}_recall':r,
            f'{prefix}_f1':2*p*r/(p+r) if p is not None and r is not None and p+r else None,
            f'{prefix}_map50':finite(metric.map50),f'{prefix}_map75':finite(ap[:,5].mean()) if ap.size else None,
            f'{prefix}_map50_95':finite(metric.map)})
    row['speed_ms_per_image']=dict(metrics.speed)
    write_json(destination/'native_global_metrics.json',row)
    write_json(run/'standard_eval'/f'{split}_global_metrics.json',row)
    import csv
    with (run/'standard_eval'/f'{split}_global_metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        public={k:v for k,v in row.items() if k!='speed_ms_per_image'}
        writer=csv.DictWriter(stream,fieldnames=list(public));writer.writeheader();writer.writerow(public)
    predictions=read_json(run/'standard_eval'/f'best_{split}_conf0001/predictions.json')
    write_json(destination/'predictions.json',predictions)
    write_json(progress,{'status':'computing_metrics','split':split,'completed_images':len(gt['images']),'total_images':len(gt['images'])})
    evaluate(gt_path,predictions,destination/'metrics.json')
    outputs={n:sha256(destination/n) for n in ('predictions.json','metrics.json','parameters.json','native_global_metrics.json')}
    write_json(receipt,{'identity':identity,'images':len(gt['images']),'outputs':outputs})
    write_json(progress,{'status':'complete','split':split,'completed_images':len(gt['images']),
                         'total_images':len(gt['images']),'elapsed_seconds':time.perf_counter()-started})
    print('Native YOLO26-compatible result:',json.dumps(row),flush=True)
    return destination

def show_formal_results(run, MODEL, SEED):
    import json
    # 显示本模型、本 seed 的完整正式评估；训练 cell 已自动执行 val/test。
    import hashlib,csv
    completion=run/'COMPLETE.json'
    if not completion.exists():
        raise RuntimeError('正式评估尚未完成，请先完成训练或启用 EVALUATE_ONLY 补做评估。')
    record=json.loads(completion.read_text())
    def file_digest(path):
        h=hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(4*1024*1024),b''):h.update(chunk)
        return h.hexdigest()
    training=json.loads((run/'training_complete.json').read_text())
    assert file_digest(Path(training['checkpoint']))==record['checkpoint_sha256'],'Checkpoint changed'
    for relative,digest in record['output_hashes'].items():
        assert file_digest(run/relative)==digest,f'Evaluation file changed: {relative}'
    info=json.loads((run/'model_info.json').read_text())
    rows=[]
    for split in ('val','test'):
        folder=run/'evaluation'/split
        shared=json.loads((folder/'metrics.json').read_text())
        native=folder/'native_global_metrics.json'
        if native.exists():
            result=json.loads(native.read_text())
            rows.append(dict(model=MODEL,seed=SEED,split=split,metric='YOLO26-compatible native',
                mask_mAP50_95=result['mask_map50_95'],mask_mAP50=result['mask_map50'],mask_mAP75=result['mask_map75'],
                precision=result['mask_precision'],recall=result['mask_recall'],f1=result['mask_f1']))
        for kind in ('mask','bbox'):
            values=shared[kind];fixed=values['fixed']['micro']
            rows.append(dict(model=MODEL,seed=SEED,split=split,metric=f'Shared COCO {kind} AP@300; fixed P/R/F1',
                mask_mAP50_95=values['ap_300'],mask_mAP50=values['ap50_300'],mask_mAP75=values['ap75_300'],
                precision=fixed['precision'],recall=fixed['recall'],f1=fixed['f1']))
    print('正式评估完成:',MODEL,'seed',SEED)
    print('实际训练轮次:',training['epochs_completed'],'最佳权重:',training['checkpoint'])
    print('参数量 (M):',info['parameters_m'])
    print('测试集不参与权重选择；native P/R 与固定阈值 P/R 分别展示。')
    for row in rows:
        print(row['split'],row['metric'],
              ' | '.join(f'{key}={row[key]*100:.3f}%' if row[key] is not None else f'{key}=NA'
                        for key in ('mask_mAP50_95','mask_mAP50','mask_mAP75','precision','recall','f1')))
    with (run/'formal_evaluation_summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('完整指标和参数:',run/'evaluation')
    print('汇总表:',run/'formal_evaluation_summary.csv')

def canonical_data_identity(contract):
    data_files=[row for row in contract['files'] if row['relative_path'].split('/')[0].lower() in ('images','labels')]
    return fingerprint({'version':'dataset_content_v1','files':data_files,'names':contract['names'],
                        'split_image_files':contract['split_image_files'],'annotation_sha256':contract['annotation_sha256']})

def acquire_gpu():
    """Preserve the original Linux notebook's single training process check."""
    import fcntl
    import subprocess

    control = HERE.parent / "monitor"
    control.mkdir(exist_ok=True)
    lock = (control / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    others = [int(s.strip()) for s in status.stdout.splitlines()
              if s.strip().isdigit() and int(s.strip()) != os.getpid() and Path("/proc", s.strip()).exists()]
    if others:
        raise RuntimeError("GPU already occupied. Refusing duplicate launch.")
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=list(registry()))
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--prepared", type=Path, default=HERE / "prepared_dataset")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--weights", type=Path, default=HERE / "weights")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--accumulate", type=int)
    parser.add_argument("--device", default="0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if "," in args.device:
        parser.error("This benchmark launcher supports one GPU per process")
    spec = copy.deepcopy(registry()[args.model])
    for key in ("epochs", "batch", "accumulate"):
        value = getattr(args, key)
        if value is not None:
            if value < 1:
                parser.error(f"--{key} must be positive")
            if key != "accumulate" or spec["framework"] == "mmdetection":
                spec[key] = value
    run = args.results.resolve() / args.model / f"seed{args.seed}"
    if args.evaluate_only and not (run / "training_complete.json").is_file():
        parser.error("--evaluate-only requires an existing completed training run")
    if args.resume and not (run / "weights/last.pt").is_file():
        parser.error("--resume requires an existing weights/last.pt")
    if run.exists() and not (args.resume or args.evaluate_only):
        parser.error("Use a new results directory or explicitly resume the same run")
    _gpu_lease = acquire_gpu()
    contract = dataset_contract(args.prepared)
    initial = weight_path(spec, args.weights)
    run = args.results.resolve() / args.model / f"seed{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    identity_path = run / 'dataset_identity.json'
    content_record = {'dataset_content_fingerprint': canonical_data_identity(contract), 'dataset_fingerprint': contract['dataset_fingerprint'], 'definition': 'frozen images, labels, names, splits and COCO annotation hashes; excludes audit metadata'}
    if identity_path.exists() and read_json(identity_path) != content_record: raise RuntimeError('Existing content identity differs')
    write_json(identity_path, content_record)
    setup = {"spec": spec, "seed": args.seed, "dataset_fingerprint": contract["dataset_fingerprint"],
             "initial_weight_sha256": sha256(initial) if initial else None, "protocol": PROTOCOL,
             "versions": versions()}
    setup["run_fingerprint"] = fingerprint(setup)
    setup_path = run / "run_manifest.json"
    if setup_path.is_file():
        old = read_json(setup_path)
        if old["run_fingerprint"] != setup["run_fingerprint"]:
            raise RuntimeError("Existing run uses different data/settings/software. Use a new --results directory.")
    else:
        write_json(setup_path, setup)
    completion = run / "COMPLETE.json"
    if completion.is_file():
        record = read_json(completion)
        checkpoint = Path(read_json(run / "training_complete.json")["checkpoint"])
        if sha256(checkpoint) != record["checkpoint_sha256"]:
            raise RuntimeError("Completed checkpoint hash changed")
        for relative, expected in record["output_hashes"].items():
            if sha256(run / relative) != expected:
                raise RuntimeError(f"Completed output changed: {relative}")
        print(f"Verified complete; skipping {args.model} seed{args.seed}")
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is available.")
    torch.cuda.set_device(int(args.device))
    backend = importlib.import_module("backend_yolo")
    started = time.perf_counter()
    training_marker = run / "training_complete.json"
    if training_marker.is_file():
        checkpoint = Path(read_json(training_marker)["checkpoint"])
    elif args.evaluate_only:
        raise FileNotFoundError("Training completion marker is required for --evaluate-only")
    else:
        if not args.resume and ((run / "weights/last.pt").exists() or (run / "last_checkpoint").exists()):
            raise RuntimeError("An incomplete run exists; use --resume or a new results directory")
        parameters = (spec, args.seed, contract, args.prepared.resolve(), run, initial, args.resume)
        checkpoint = backend.train(*parameters, args.device) if spec["framework"] == "ultralytics" else backend.train(*parameters)
        record = read_json(training_marker)
        record["training_seconds"] = time.perf_counter() - started
        write_json(training_marker, record)
    predictor = backend.load_predictor(run, checkpoint, args.device)
    network = predictor.model if spec["framework"] == "ultralytics" else predictor
    parameter_count = sum(p.numel() for p in network.parameters())
    from evaluate_common import evaluate
    output_hashes = {}
    for split in ("val", "test"):
        gt = args.prepared / "annotations" / f"instances_{split}.json"
        if spec["framework"] == "ultralytics":
            destination = native_yolo_evaluation(predictor, run, split, gt, contract, spec, args.device, checkpoint)
        else:
            destination = formal_evaluation(backend, predictor, run, split, gt, contract,
                                            spec, args.device, checkpoint)
        names = ["predictions.json", "metrics.json", "parameters.json", "evaluation_complete.json"]
        if spec["framework"] == "ultralytics": names.append("native_global_metrics.json")
        for name in names:
            path = destination / name
            output_hashes[path.relative_to(run).as_posix()] = sha256(path)
    # Parameters are comparable. FLOPs and latency require a separate profiling
    # protocol; absent values remain absent and are never copied from the paper.
    write_json(run / "model_info.json", {"parameters": parameter_count,
               "parameters_m": parameter_count / 1e6, "initialization": spec["initialization"],
               "input_size": spec["imgsz"], "latency_ms": None, "flops": None})
    output_hashes["model_info.json"] = sha256(run / "model_info.json")
    output_hashes["training_complete.json"] = sha256(training_marker)
    write_json(completion, {"run_fingerprint": setup["run_fingerprint"],
               "checkpoint_sha256": sha256(checkpoint), "output_hashes": output_hashes})
    show_formal_results(run, args.model, args.seed)
    print(f"Complete: {args.model}, seed {args.seed}; {run}")


if __name__ == "__main__":
    main()
