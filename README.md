# 医疗废物实例分割

本项目比较 YOLO26-M（输入尺寸 1024）在 MedBin 上的三种训练策略。数据集包含 2,119 张图像、7,038 个实例，覆盖 37 类医疗废物。

[下载 COCO 标注](https://raw.githubusercontent.com/yehao24/Medical-Waste-Instance-Segmentation/main/datasets/MedBin/train/_annotations.coco.json) · [数据划分](datasets/MedBin/) · [训练笔记本](code/training/) · [实验结果](results/) · [复算指南](tools/README_zh.md)

## 主实验结果

| 实验 | 训练策略 | 训练条目 | 测试集 Mask AP |
| --- | --- | ---: | ---: |
| B03 | 基线 | 1,691 | 0.7994 ± 0.0034 |
| A01 | HCO 过采样 | 2,830 | 0.7965 ± 0.0038 |
| A05-1 | HCO + RTCP-Lite | 3,254 | 0.8024 ± 0.0052 |

表中数值为[三个随机种子](results/global_raw.csv)（2026、2027、2028）的均值 ± 样本标准差。A01 含重复采样，A05-1 在此基础上增加了 424 张合成图。

[表 S5、S9](results/comparison_seed2026.csv)比较种子 2026 下的 A05-1、[7 个 MMDetection 模型](code/comparison/)和 [3 个 YOLO11 配置](code/comparison/yolo11/)。

## 复算与绘图

在仓库根目录用 Python 3 运行以下命令。前两项只需仓库内的结果表，绘图另需 Matplotlib。

```sh
# 表 S7、S8，主实验统计与配对差值
python tools/summarize.py

# 表 S13，复核模型与阈值选择
python tools/verify_gui_selection.py

# 补图 S1，五组验证曲线
python tools/plot_validation_curves.py --output FigureS1.png
```

补图 S1 用星号标出检测框 AP 与掩膜 AP 之和最高的轮次，并列时取较晚一轮。

## 训练

1. 按[数据划分说明](datasets/MedBin/)处理含图像的 MedBin 源包。仓库提供原始标注，图像、逐图预测和权重需另备。
2. 按[训练配置](config/training.json)准备 Linux 环境，使用 Python 3.12.3、PyTorch 2.7.0+cu128 和 Ultralytics 8.4.46。
3. 在[笔记本](code/training/)中设置数据、YAML、预训练权重和输出路径，依次运行 B03、A01、A05-1。默认启动完整训练。A01 和 A05-1 自动生成缺失的派生数据，`REBUILD_DERIVED_DATASET=True` 会先删除旧目录。

文件名未标种子时默认为 2026，由 [M1 笔记本](code/training/M1_export_B03_A01_A05_formal_evaluation.ipynb)导出。2027、2028 的导出步骤在各自笔记本末尾，`A05_repair_multiseed` 对应 A05-1。

## 论文材料

| 内容 | 文件与入口 |
| --- | --- |
| 表 S10–S12 | [诊断组](results/groups_raw.csv) · [逐类指标](results/per_class_raw.csv) · [路径指标](results/routes_raw.csv) · [混淆矩阵](results/route_counts_seed2026.json) |
| 表 S6、S14（原评价口径） | [分辨率对照](results/historical_S6.csv) · [RF-DETR](results/historical_S14.csv) |
| 图 5 | [Grad-CAM++ 代码](code/gradcam/) · [案例](results/gradcam_cases.csv) |
| 图 6、表 S13 | [人工复核界面](GUI/) · [验证集结果](results/gui_validation.csv) · [阈值扫描](results/gui_threshold_sweep.csv) |

**图 5** 在训练环境安装 OpenCV、pandas 和 Matplotlib。按[目录结构](code/gradcam/gradcam_core.py)准备测试图像、旧编号标注、三组种子 2028 权重和 `fixed_threshold_matches.csv`。设置 `MEDBIN_ROOT` 为项目根目录，`MEDBIN_CAM_OUTPUT` 为新输出目录，运行 `python code/gradcam/generate_figure4_selected_gradcam.py`。

**图 6** 安装 PyTorch、torchvision 和 [GUI 依赖](GUI/requirements_gui.txt)。按[模型清单](GUI/model_registry.yaml)将 A05-1 种子 2028 权重放到 `GUI/weights/A05_1_seed2028_best.pt`，运行 `python GUI/main.py`。

[代码许可](LICENSE) · [MMDetection 与 Detectron2 来源](code/comparison/licenses/) · [YOLO11 来源](code/comparison/licenses/YOLO11.md)
