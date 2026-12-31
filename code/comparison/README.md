# MMDetection 对照实验

[训练配置](../../config/mmdet/) · [运行参数](../../config/mmdet/runs.json) · [测试结果](../../results/comparison_seed2026.csv) · [复算指南](../../tools/README_zh.md) · [YOLO11 对照](yolo11/) · [来源与许可](licenses/)

7 个模型均使用 A05-1 和随机种子 2026。按 fast1280 验证集的 Mask AP@100 选择权重，在原图坐标下计算测试集 Mask AP@300。

| 训练笔记本 | 输入尺寸 | 批量 × 累积步数 | 优化器与初始学习率 | 最佳轮次 / 完成轮次 |
| --- | ---: | ---: | --- | ---: |
| [01 Mask R-CNN R50](notebooks/01_mask_rcnn_r50_seed2026.ipynb) | 800 | 2 × 8 | SGD 0.02 | 106 / 156 |
| [02 Cascade Mask R-CNN R50](notebooks/02_cascade_mask_rcnn_r50_seed2026.ipynb) | 800 | 2 × 8 | SGD 0.02 | 89 / 139 |
| [03 SOLOv2 R50](notebooks/03_solov2_r50_seed2026.ipynb) | 800 | 4 × 4 | SGD 0.01 | 23 / 73 |
| [04 SOLOv2-light R18](notebooks/04_solov2_light_r18_seed2026.ipynb) | 800 | 8 × 2 | SGD 0.01 | 26 / 76 |
| [05 QueryInst R50](notebooks/05_queryinst_r50_seed2026.ipynb) | 800 | 2 × 8 | AdamW 0.0001 | 76 / 126 |
| [06 YOLACT R50](notebooks/06_yolact_r50_seed2026.ipynb) | 550 | 8 × 2 | SGD 0.008 | 198 / 200 |
| [07 RTMDet-Ins-tiny](notebooks/07_rtmdet_ins_tiny_seed2026.ipynb) | 640 | 8 × 2 | AdamW 0.001 | 147 / 197 |

YOLACT 第 1 轮使用 AMP，随后切换到 FP32，梯度裁剪最大范数为 35。从头训练时全程使用 FP32。其余 6 个模型使用 AMP。

## 训练环境

- Linux、CUDA GPU、`nvidia-smi`、Python 3.10.22、PyTorch 2.1.0+cu118、torchvision 0.16.0+cu118。
- MMDetection 3.3.0、MMCV 2.1.0、MMEngine 0.10.7、pycocotools 2.0.11、NumPy、Pillow、PyYAML 和 tqdm。

## 运行

按[主实验步骤](../../README.md)生成 A05-1。数据目录需有一个 YAML，`images/` 和 `labels/` 下各有 `train`、`val`、`test` 三个子目录。

下载[对应的 COCO 权重](weight_manifest.json)，在仓库根目录导入权重并设置路径。以下以 Mask R-CNN 为例。

```sh
python code/comparison/prepare_weights.py mask_rcnn_r50 /path/to/pretrained.pth
export MEDBIN_COMPARISON_ROOT="$PWD/code/comparison"
export MEDBIN_A05_DATASET="/path/to/yolo_seg_repair_aug_a05_1_small_danger_cp_lite_v1"
export MEDBIN_MMDET_PYTHON="/path/to/training/environment/bin/python"
```

从同一终端启动 Jupyter，打开表中的笔记本。依次将 `MODE` 设为 `check`（检查环境）、`prepare`（转换标注）、`train`（训练和评估）。每次修改后保存并从头运行，保留文件名和单元 ID。

默认 `inspect` 只显示参数。`RESUME = True` 从同一实验的完整断点续训。`evaluate` 读取训练完成记录和最佳权重。数据与结果分别写入 `prepared_dataset/` 和 `results/`。
