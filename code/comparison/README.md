# 七个 MMDetection 对照实验

[三个 YOLO11 对照实验](yolo11/)使用另一套训练环境。加入这三组的核验命令见[仓库说明](../../README.md)。

[论文结果表](../../results/comparison_seed2026.csv)中前七行共用 A05-1 和种子 2026。下表来自实际运行清单、展开后的配置和训练完成记录。输入列采用论文记录的输入参数，缩放和填充规则见各模型的配置。

| 训练笔记 | 输入 | 物理批量 × 累积步数 | 优化器与初始学习率 | 最佳轮次 / 完成轮次 |
| --- | ---: | ---: | --- | ---: |
| [01 Mask R-CNN R50](notebooks/01_mask_rcnn_r50_seed2026.ipynb) | 800 | 2 × 8 | SGD 0.02 | 106 / 156 |
| [02 Cascade Mask R-CNN R50](notebooks/02_cascade_mask_rcnn_r50_seed2026.ipynb) | 800 | 2 × 8 | SGD 0.02 | 89 / 139 |
| [03 SOLOv2 R50](notebooks/03_solov2_r50_seed2026.ipynb) | 800 | 4 × 4 | SGD 0.01 | 23 / 73 |
| [04 SOLOv2-light R18](notebooks/04_solov2_light_r18_seed2026.ipynb) | 800 | 8 × 2 | SGD 0.01 | 26 / 76 |
| [05 QueryInst R50](notebooks/05_queryinst_r50_seed2026.ipynb) | 800 | 2 × 8 | AdamW 0.0001 | 76 / 126 |
| [06 YOLACT R50](notebooks/06_yolact_r50_seed2026.ipynb) | 550 | 8 × 2 | SGD 0.008 | 198 / 200 |
| [07 RTMDet-Ins-tiny](notebooks/07_rtmdet_ins_tiny_seed2026.ipynb) | 640 | 8 × 2 | AdamW 0.001 | 147 / 197 |

[运行记录](../../config/mmdet/runs.json)包含版本、实际参数、标注摘要、初始与最佳权重的 SHA-256。[其余七份 JSON](../../config/mmdet/) 是实际配置的查阅副本，原绝对路径已替换为环境变量占位符。笔记本按内嵌配置构建训练任务。原文件的字节摘要见[核验清单](../../results/mmdet_hashes.json)，路径替换后的配置不能代替原文件做字节校验。

## 用已有预测复算论文结果

只需要测试集、三类原始运行文件和 [核验环境](../../tools/requirements.txt)。无需 GPU、训练权重或 MMDetection。数据根目录须包含 `images/test` 与 `labels/test`。每个模型保留如下相对路径，模型标识取自结果表的 `model_id` 列。

```text
<results-root>/<model_id>/seed2026/
  resolved_config.json
  evaluation/test/metrics.json
  evaluation/test/predictions.json
```

在仓库根目录执行以下命令。请将数据和原始结果放在仓库外。

```sh
python -B tools/verify_comparison.py --dataset-root /path/to/yolo_seg_repair --results-root /path/to/original/results
```

脚本重建并校验测试标注，再核查 21 份文件的 SHA-256。它按 [统一协议](../../config/test_protocol.json) 计算 Mask AP、AP50、AP75、精确率、召回率和 F1，并比较 TP、FP、FN 及 9 × 9 路径矩阵。浮点绝对容差为 1e-12。计数逐项精确比较。该脚本用于核验历史预测，重新训练得到的文件通常有不同的摘要。

本次以保存的测试预测复算，七组结果与论文表中对应数值的最大绝对差为 0，计数和矩阵逐项一致。只下载仓库可以查阅表格与配置。[MedBin 原始标注](../../datasets/MedBin/)已提供。运行本节的检查还需具备处理后的测试图像、标签和原始实验文件。逐图预测及权重未公开。

## 准备训练

1. 在单独的 Linux 工作目录中保留本目录和子目录结构。原训练环境为 Python 3.10.22、PyTorch 2.1.0+cu118、torchvision 0.16.0+cu118、MMDetection 3.3.0、MMCV 2.1.0、MMEngine 0.10.7、pycocotools 2.0.11。数据准备还用到 NumPy、Pillow、PyYAML 和 tqdm。训练需要 CUDA GPU 和 `nvidia-smi`。笔记本可以由另一个 Python 内核运行。
2. 按[主实验说明](../../README.md)准备获准使用的 A05-1 数据。目录下应有唯一的 YAML、`images/{train,val,test}` 及对应的 `labels/`。训练、验证和测试分别为 3,254、214、214 张图，对应 12,401、660、686 个实例，共 37 类。核对 `runs.json` 的三份标注摘要。对应运行目录下的 `dataset_identity.json` 中，`dataset_content_fingerprint` 可与 `runs.json` 的同名值比较。该值覆盖图像与标签文件、类别、划分和标注摘要。另一个字段 `dataset_fingerprint` 包含绝对路径，移动目录会改变该值。
3. 从[初始权重清单](weight_manifest.json)中找到对应的官方 COCO 权重，在本地取得文件。示例用 Mask R-CNN，命令从仓库根目录运行。导入工具校验摘要，在 `weights/` 中创建副本和回执，拒绝覆盖已有文件。这里使用的 3x COCO 权重与训练的 1x 配置入口有不同用途。

```sh
python code/comparison/prepare_weights.py mask_rcnn_r50 /path/to/pretrained.pth
export MEDBIN_COMPARISON_ROOT="$PWD/code/comparison"
export MEDBIN_A05_DATASET="/path/to/yolo_seg_repair_aug_a05_1_small_danger_cp_lite_v1"
export MEDBIN_MMDET_PYTHON="/path/to/training/environment/bin/python"
```

从同一个终端启动 Jupyter，在对应笔记本的参数单元修改 `MODE`，保存后从头运行。子进程会从已保存的笔记本读取 `bootstrap` 和 `impl-*` 单元。保留文件名和单元 ID。输出位于 `prepared_dataset/` 与 `results/`。

| MODE | 行为 |
| --- | --- |
| `inspect` | 默认只检查入口并显示参数 |
| `check` | 检查训练环境与 CUDA 确定性设置 |
| `prepare` | 转换 A05-1 多边形标注，检查数据划分，生成 fast1280 验证标注 |
| `train` | 在准备好的数据上训练一个模型并完成验证和测试。默认关闭续训 |
| `evaluate` | 使用已有训练完成记录及对应权重复核或补做正式评估 |

按 `check`、`prepare`、`train` 顺序分次运行。只在同一实验的有效完整断点上使用 `RESUME = True`。不要在历史存档上试跑。恢复旧 YOLACT 实验可能归档并改写运行清单。

## 历史记录与发布副本的差异

- 每轮在最长边不超过 1,280 像素的验证画布上，用 Mask AP@100 选权重。数据准备阶段的旧清单写作 `a05_clean_comparison_v1`。七份实际运行清单和验证配置均指向 `a05_clean_fast1280_amp_v2` 的 fast1280 验证。正式评估使用原图坐标，测试主指标为 Mask AP@300。固定工作点的置信度为 0.25，掩膜 IoU 为 0.50。
- 01 和 02 的归档笔记本后来将新任务的默认批量改成 4 × 4。发布副本按实际运行恢复为 2 × 8。01 还按记录恢复为 4 个训练数据加载进程，每 20 轮保存一次常规断点。最佳权重单独保存。
- 06 的历史任务保留了用 AMP 完成的第 1 轮，随后改用 FP32，梯度裁剪最大范数为 35。发布副本从头训练会从第 1 批起采用最终设置，无法精确重演那次切换。其他六组记录为 AMP。
- 发布副本清除了历史输出，调整了路径和启动方式，仅保留七个参照模型的注册信息、每本对应的配置和 MMDetection 执行分支。已核对内嵌代码语法、默认查看模式和启动参数。没有重新训练或运行 GPU 推理，未验证重新训练能得到相同的权重。第三方实现及改动见[来源与许可](licenses/README.md)。
