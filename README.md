# 医疗废物实例分割

本仓库提供医疗废物实例分割的训练代码、评价工具、结果数据和人工复核原型。研究基于 MedBin 的 37 个有效类别，按源图组划分数据，比较 YOLO26-M/1024 的三种训练数据策略。已用保存的测试预测复算 9 次主实验与 10 个外部对照配置，后者包括 7 个 MMDetection 和 3 个 YOLO11 配置。仓库提供 [MedBin 原始 COCO 标注](datasets/MedBin/)，不含原始图像、逐图预测或模型权重。

[原始标注下载](https://raw.githubusercontent.com/yehao24/Medical-Waste-Instance-Segmentation/main/datasets/MedBin/train/_annotations.coco.json) · [训练与分组](code/) · [MMDetection](code/comparison/) · [YOLO11](code/comparison/yolo11/) · [实验配置](config/) · [结果数据](results/) · [核验工具](tools/) · [人工复核原型](GUI/)

## 直接复算表中统计量

在仓库根目录使用 Python 3 运行以下命令。这里只读取随附的结果表，使用样本标准差，按相同种子配对。

```sh
python -B tools/summarize.py
```

| 实验 | 训练策略 | 训练条目数 | 测试集 Mask AP，均值 ± 样本标准差 |
| --- | --- | ---: | ---: |
| B03 | Baseline | 1,691 | 0.7994 ± 0.0034 |
| A01 | HCO | 2,830 | 0.7965 ± 0.0038 |
| A05-1 | HCO + RTCP-Lite | 3,254 | 0.8024 ± 0.0052 |

种子为 2026、2027 和 2028。A01 的训练条目含重复采样。A05-1 另增 424 张合成图和 485 个粘贴实例。验证集和测试集各 214 张。跨模型表只使用 seed 2026，包含 10 个参照配置与主实验中已有的 A05-1 一行。

## 文件与论文的对应关系

| 范围 | 入口 |
| --- | --- |
| 数据组成与分组 | `config/data_summary.json`、`split_ids.csv`、`category_mapping.json`、`class_distribution.csv`、`classes.yaml` |
| 训练与增强 | `code/medbin_group_split.py`、`code/training/`、`config/training.json` |
| 表 S7、S8 与验证曲线 | `results/global_raw.csv`、`validation_curves.csv`、`tools/summarize.py` |
| 表 S5、S9 的对比结果 | [11 行结果](results/comparison_seed2026.csv)、[7 个 MMDetection 配置](config/mmdet/runs.json)、[3 个 YOLO11 配置](config/yolo11/runs.json) |
| 表 S10–S12 与路径混淆矩阵 | `results/groups_raw.csv`、`per_class_raw.csv`、`routes_raw.csv`、`route_counts_seed2026.json` |
| 图 5 的 Grad-CAM++ 案例 | `code/gradcam/`、`results/gradcam_cases.csv`。沿用开发时的 Figure4 文件名 |
| 图 6 与表 S13 的 GUI | `GUI/`、`results/gui_validation.csv`、`gui_threshold_sweep.csv` |
| 表 S6、S14 的历史记录 | `results/historical_S6.csv` 和 `historical_S14.csv`，各自保留原评价口径 |

## 数据与训练

[MedBin 原始标注](datasets/MedBin/train/_annotations.coco.json)包含 2,119 张图像的记录和 7,038 个实例。源包中的 `train/` 覆盖了全部图像，论文采用的划分见[标注说明](datasets/MedBin/README.md)。标注的许可字段为 `Unknown`。

训练还需通过获准渠道取得与 `config/data_summary.json` 中 SHA-256 相符、含图像的 MedBin 源包。仓库代码的许可信息见 [LICENSE](LICENSE)、[MMDetection 与 Detectron2 来源说明](code/comparison/licenses/README.md)和 [YOLO11 来源说明](code/comparison/licenses/YOLO11.md)。MedBin 数据、第三方依赖及模型权重分别遵循其适用的许可条件。

```sh
python -B -m unittest discover -s code/tests
python -B code/medbin_group_split.py --source-zip /path/to/MedBin_dataset.coco-segmentation.zip --output /path/to/new/yolo_seg_repair --seed 2026 --attempts 100
```

划分脚本使用 Pillow。请为数据构建指定新的独立目录。原始清单记录了 1,786 个源图组、2,119 张图和 7,038 个实例。`config/split_ids.csv` 仅保留图像 ID、组编号和数据子集。组编号按原清单首次出现的顺序分配。类别映射文件保留原名称，统一评价按整理后的类别名对齐。

主实验记录为 Python 3.12.3、PyTorch 2.7.0+cu128、CUDA 12.8、Ultralytics 8.4.46、NumPy 2.2.6。训练本保留原 Linux 目录结构与源代码，清除了历史输出和执行元数据。运行前在新的工作目录设置数据、预训练模型与结果路径，并对应调整数据 YAML。不要指向正在使用的训练目录。

先准备 B03，再用 A01 的固定过采样数据生成 A05-1。三个文件名中不带种子的训练本使用 seed 2026，另六个文件按方法与种子命名。`A05_repair_multiseed` 对应 A05-1。seed 2026 的预测导出使用 `M1_export_B03_A01_A05_formal_evaluation.ipynb`，另两个种子的导出代码位于各自 notebook 末尾。训练本中的早期评估值需与统一复算的结果区分。

## 从已有预测核对主实验

参见[重建测试标注](tools/README_zh.md)和[核对九次预测](tools/verify_main.md)。三个核验脚本使用相同的四个输入。建议在独立的 Python 3.11 环境中运行，依赖可通过 `python -m pip install -r tools/requirements.txt` 安装。这里的 `config/classes.yaml` 已提取原训练配置中的类别顺序。

```sh
python -B tools/verify_main.py --dataset-root /path/to/yolo_seg_repair --classes-yaml config/classes.yaml --old-gt /path/to/old/instances_test.json --predictions /path/to/predictions
python -B tools/verify_diagnostics.py --dataset-root /path/to/yolo_seg_repair --classes-yaml config/classes.yaml --old-gt /path/to/old/instances_test.json --predictions /path/to/predictions
python -B tools/verify_routes.py --dataset-root /path/to/yolo_seg_repair --classes-yaml config/classes.yaml --old-gt /path/to/old/instances_test.json --predictions /path/to/predictions
```

脚本用旧标注恢复预测 ID，再按图像文件名、大小和类别名对齐，使用重建并校验的统一标注评分。两个标注 SHA-256 见 `config/test_protocol.json`。Mask AP 使用置信度下限 0.001、每图最多 300 个预测。固定工作点为置信度 0.25、掩膜 IoU 0.50。路径评价先做类别无关的匹配，再映射到 R0–R7。矩阵行表示预测，列表示真实路径。

已用保存的预测核对 9 次主实验的全局、逐类和诊断组结果，以及 seed 2026 的 3 份主实验路径计数矩阵。表 S12 的 9 次主实验分别在掩膜 IoU 为 0.50 和 0.75 时复算，18 行均通过。

## 复核跨模型比较

[七个 MMDetection 实验](code/comparison/)和[三个 YOLO11 实验](code/comparison/yolo11/)各自提供训练入口、实际参数和预训练权重来源。对照模型在 fast1280 验证集上按 Mask AP@100 选择最佳权重，正式测试使用原图坐标下的 Mask AP@300。YOLO11 的原生指标单独保留。论文结果表取统一 COCO 评分。

使用原始配置、测试预测和指标文件，在核验环境中运行下列命令。省略 `--yolo11-root` 时只检查七个 MMDetection 模型。

```sh
python -B tools/verify_comparison.py --dataset-root /path/to/yolo_seg_repair --results-root /path/to/mmdet/results --yolo11-root /path/to/yolo11/results
```

10 个对照模型的 60 个浮点指标与论文结果表的最大绝对差为 0。30 个 TP/FP/FN 计数和 10 张路径矩阵逐项一致。没有重新训练或执行 GPU 推理。YOLACT 训练在第 1 轮后切换过精度，YOLO11-M/640 的归档参数记录了续训状态，详见各自运行说明。

## 复绘补图 S1

安装 Matplotlib 后运行 `python -B tools/plot_validation_curves.py --output FigureS1.png`。该脚本读取 seed 2026 的五组验证日志和[两组标记点所需的框 AP](results/figure_s1_box_ap.csv)，无需原图或训练权重。曲线显示每轮原值与最近至多 5 轮的均值。图中星号沿用原绘图脚本的选点规则，取框 AP 与掩膜 AP 之和最大的一轮，并列时取较晚一轮。B03 对应第 160 轮，A05-1 对应第 140 轮。A05-1 的掩膜 AP 单项峰值在第 141 轮。

## 可视化和 GUI

运行 `python -B tools/verify_gui_selection.py` 可从仓库内的 3 组验证集结果和 23 档置信度记录重新选出表 S13 的模型与阈值。该检查不加载图像或模型，也不重新生成验证集预测。

- 图 5 使用三个 seed 2028 权重。保留选例与计算函数，将机器路径替换为 `MEDBIN_ROOT`，其下按原布局存放 `data1/yolo_seg_repair` 与 `result/repair`，包括旧编号标注、对应模型的 `weights/best.pt` 和 `fixed_threshold_matches.csv`。安装与训练匹配的 Ultralytics、PyTorch，以及 OpenCV、pandas 和 Matplotlib，指定新的 `MEDBIN_CAM_OUTPUT` 目录后运行 `python code/gradcam/generate_figure4_selected_gradcam.py`。案例 ID 已核对，热图未重新生成。输出包含源图副本，须单独保存。
- 图 6 采用验证集选定的 A05-1 seed 2028。将匹配 `GUI/model_registry.yaml` 中摘要的权重放在 `GUI/weights/A05_1_seed2028_best.pt`。GUI 依赖见 `GUI/requirements_gui.txt`，建议使用独立环境。运行 `python -B -m unittest discover -s GUI/tests` 可检查 14 项软件测试，`python GUI/main.py` 启动原型。GUI 候选阈值 0.06、复核与自动建议阈值 0.60，仅用于原型。
