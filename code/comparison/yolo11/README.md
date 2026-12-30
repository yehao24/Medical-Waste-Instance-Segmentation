# YOLO11 对照实验

三个实验都使用 A05-1、种子 2026 和 COCO 初始化。三个训练笔记的七个内嵌模块逐字相同，这里保留一套可读的 Python 源文件。各模型由命令行选择。运行前请阅读[上游来源、适配与许可](../licenses/YOLO11.md)。

| 模型标识 | 初始化权重标识 | 验证最优轮次 | 完成轮次 | 统一测试 Mask AP |
| --- | --- | ---: | ---: | ---: |
| `yolo11s_640` | `yolo11s_seg` | 67 | 117 | 0.7111 |
| `yolo11m_640` | `yolo11m_seg` | 146 | 196 | 0.7589 |
| `yolo11m_1024` | `yolo11m_seg` | 169 | 200 | 0.7986 |

- [训练记录](../../../config/yolo11/runs.json)保存训练参数、版本、数据内容指纹和权重摘要。[逐轮验证记录](../../../results/yolo11_selection.csv)保留 513 轮 fast1280 验证数据。选取第一次达到最高 Mask AP@100 的轮次，连续 50 轮未提高时停止。Ultralytics 自带的 patience 设为 201，选择逻辑见 [backend_yolo.py](backend_yolo.py)。
- 训练物理批量为 4，传入 Ultralytics 的 `nbs` 为 64。原笔记的 `ACCUMULATE = 1` 没有传给 YOLO 训练器。三组的输入参数分别为 640、640 和 1024，优化器为 AdamW，初始学习率 0.001。
- [归档参数](../../../config/yolo11/)中的 YAML 是训练目录的记录，已将机器路径替换为占位符。YOLO11-M/640 的 `model` 和 `resume` 均指向 `last.pt`，反映中途续训状态。新训练使用 COCO 初始化。只凭这份 YAML 无法恢复原断点的优化器状态。
- 训练数据与七个 [MMDetection 参照模型](../)的 7,364 个图像及标签条目、类别、划分、三份 COCO 标注摘要相同。两边的数据清单包含不同的审计元文件和协议信息，跨环境比较使用 `dataset_content_fingerprint`。

## 核验论文表格

原生评估将验证集和测试集的预测导出到原图坐标。论文跨模型表使用共享 COCO 评估的 Mask AP@300 和固定工作点 P/R/F1。`native_global_metrics.json` 另存 Ultralytics 原生值。核对论文数值时读取 `metrics.json` 及原始测试预测。

以下命令从仓库根目录运行，依赖见 [tools/requirements.txt](../../../tools/requirements.txt)。每个 YOLO11 模型需提供原始 `<model_id>/seed2026/args.yaml` 和同目录下的 `evaluation/test/metrics.json`、`evaluation/test/predictions.json`。MMDetection 的目录结构见[说明](../README.md)。两类结果如已合并，可为两个参数指定同一目录。

```sh
python -B tools/verify_comparison.py --dataset-root /path/to/yolo_seg_repair --results-root /path/to/mmdet/results --yolo11-root /path/to/yolo11/results
```

[原始输入摘要](../../../results/yolo11_hashes.json)用于核对文件身份。三个 `args.yaml` 摘要在归档时生成，历史论文清单只为测试指标与预测提供了对照摘要。公开 YAML 替换了路径，不能直接拿来做字节校验。复算使用已有预测，无需加载模型。

## 准备数据与训练

原环境为 Linux、Python 3.12.3、PyTorch 2.7.0+cu128、torchvision 0.22.0+cu128、Ultralytics 8.4.46、pycocotools 2.0.11。另需要 NumPy、PyYAML、Pillow 和 tqdm。使用单独的训练环境和空白结果目录，准备可用的 CUDA GPU 与 `nvidia-smi`。

1. 按[主实验步骤](../../../README.md)构建 A05-1。输入目录需含一个 YAML、三个划分的图像及标签。保留原目录名，以便从旧 YAML 解析位置。`prepare_dataset.py` 检查划分并生成原图 COCO 标注和 fast1280 验证标注。
2. 通过[权重清单](weight_manifest.json)中的官方链接取得相应的 COCO 初始权重。资产版本为 v8.3.0，训练软件版本见上。导入工具核对 SHA-256 并拒绝覆盖。S 和 M 各需导入一次，两个 M 实验复用同一初始权重。
3. 从仓库根目录运行下例。最后一行会启动一次训练。替换 `--model` 可运行表中的其他配置。

```sh
python -B code/comparison/yolo11/prepare_dataset.py --dataset /path/to/yolo_seg_repair_aug_a05_1_small_danger_cp_lite_v1
python -B code/comparison/prepare_weights.py yolo11s_seg /path/to/yolo11s-seg.pt
python -B code/comparison/prepare_weights.py yolo11m_seg /path/to/yolo11m-seg.pt
python -B code/comparison/yolo11/run_model.py --model yolo11s_640 --seed 2026
```

默认在本目录的 `prepared_dataset/`、`weights/` 和 `results/` 工作。仅在同一实验有完整 `last.pt` 时追加 `--resume`。`--evaluate-only` 需要训练完成记录和相应的最佳权重。训练时会写入模型、图像和逐图结果，请与公开代码分开保管。

本次做了源码比对、小样本数据准备、权重导入保护检查和历史结果复算。未重新训练或执行 GPU 推理。保留的 `summarize_results.py` 可导出单次结果，并检查三种种子是否齐全。论文的 YOLO11 对照只报告 2026，缺另外两个种子时无需计算跨种子平均值。
