# 测试标注与指标复算

在仓库根目录使用 Python 3.11。将示例中的 `data1/yolo_seg_repair` 换成[分组和方向校正后的数据目录](../datasets/MedBin/)，其中 `images/test/` 和 `labels/test/` 按文件名配对。

## 重建测试标注

```sh
python -m pip install -r tools/requirements.txt
python tools/rebuild_test_gt.py --dataset-root data1/yolo_seg_repair --classes-yaml config/classes.yaml
```

脚本按[类别顺序](../config/classes.yaml)将 YOLO 多边形转为 COCO 标注，校验 214 张图、686 个实例、37 类及 [SHA-256](../config/test_protocol.json)。默认在内存中运行。追加 `--output instances_test.json` 可在已有目录下创建新文件。

## 主实验

按[命名规则](verify_main.md)准备 9 份预测文件。`--old-gt` 指向用于对齐预测 ID 的旧标注。脚本自动重建测试标注并评分。

```sh
python tools/verify_main.py --dataset-root data1/yolo_seg_repair --classes-yaml config/classes.yaml --old-gt /path/to/old/instances_test.json --predictions /path/to/predictions
```

以下脚本使用相同参数。

- [verify_diagnostics.py](verify_diagnostics.py) 复算逐类和诊断组指标。
- [verify_routes.py](verify_routes.py) 复算掩膜 IoU 为 0.50 和 0.75 时的路径指标。

## 跨模型比较

按[结果表](../results/comparison_seed2026.csv)中的 `model_id` 组织文件。每个 `<model_id>/seed2026/` 目录需包含保留原路径的运行配置，以及 `evaluation/test/` 下的 `metrics.json` 和 `predictions.json`。

| 结果目录 | 原始配置 | 文件摘要 |
| --- | --- | --- |
| `--results-root` | `resolved_config.json` | [MMDetection](../results/mmdet_hashes.json) |
| `--yolo11-root` | `args.yaml` | [YOLO11](../results/yolo11_hashes.json) |

```sh
python tools/verify_comparison.py --dataset-root data1/yolo_seg_repair --results-root /path/to/mmdet/results --yolo11-root /path/to/yolo11/results
```

省略 `--yolo11-root` 时只核对 7 组 MMDetection。

## 评分参数

按[统一 COCO 协议](../config/test_protocol.json)计算 Mask AP，每图最多 300 个预测，置信度下限 0.001。精确率、召回率和 F1 使用置信度 0.25、掩膜 IoU 0.50。
