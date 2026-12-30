# 核对九次主实验的实例分割指标

`verify_main.py` 使用已保存的 COCO 掩膜预测，复算 B03、A01 和 A05-1 各三个种子的测试指标。脚本只读输入，向终端报告差异，不训练模型，也不重新推理。核对范围为九次主实验的全局指标，其他模型、逐类指标和管理路径另行检查。

## 准备输入

沿用 [重建测试标注的依赖和输入要求](README_zh.md)。运行时还需要以下材料。

- `--old-gt` 指向早期 COCO 测试标注，用于恢复旧预测中的编号。该文件的 SHA-256 为 `1ce7653e9a1cbb05ae97bec389e89733ef883c12a518e8b5568d55c6d367fdea`。最终评分使用脚本在内存中重建并校验的新版标注。
- `--predictions` 指向单独保存的九份原始测试预测。将每份 `coco_predictions_segm.json` 按下表命名，保持文件字节不变。脚本会将每份文件与 `results/main_hashes.json` 的摘要比对。仅有哈希和汇总表无法复算指标。

| 方法 | 2026 | 2027 | 2028 |
| --- | --- | --- | --- |
| Baseline | `B03_seed2026.json` | `B03_seed2027.json` | `B03_seed2028.json` |
| HCO | `A01_seed2026.json` | `A01_seed2027.json` | `A01_seed2028.json` |
| HCO + RTCP-Lite | `A05-1_seed2026.json` | `A05-1_seed2027.json` | `A05-1_seed2028.json` |

## 运行

在含 `tools/` 和 `results/` 的目录运行下列命令，并按实际输入位置调整参数。

```sh
python -B tools/verify_main.py --dataset-root data1/yolo_seg_repair --classes-yaml data1/yolo_seg_repair_aug_a05_1_small_danger_cp_lite_v1/medbin_repair_aug_a05_1_small_danger_cp_lite_v1.yaml --old-gt data1/yolo_seg_repair/annotations/instances_test.json --predictions private_inputs/predictions
```

如果保留了原始目录结构，可将 `--predictions private_inputs/predictions` 替换为 `--repair-root result/repair`，直接读取九份原始文件。默认比较表为 `results/global_raw.csv`。可用 `--table` 和 `--hashes` 指定其他位置的同版参考表和摘要文件，后者也支持原始 `unified_evaluation.json` 的 `runs` 列表。

## 评分与验收

按文件名、宽高及规范化类别名建立旧编号到新编号的一一映射，核对每幅图各类别实例数和预测掩膜尺寸。直接使用项目原有的 `coco_metrics` 和 `fixed_metrics`，函数保存在 `main_metrics.py`。

- Mask AP、AP50、AP75 使用 COCO 分割评价的 `maxDets=300` 结果。Mask AP 在 IoU 0.50 至 0.95 间按 0.05 步长取平均。
- Precision、Recall、F1 使用置信度至少 0.25、掩膜 IoU 至少 0.50 的同类一对一匹配。每幅图按置信度保留最多 300 个预测，汇总 TP、FP、FN 后计算微平均。
- 六项浮点指标逐项比较，绝对差容限为 `1e-12`。TP、FP、FN 必须精确一致。所有输入校验和九行比较均通过时返回 0，其余情况返回非零状态。

本次使用原始结果目录实测九行全部通过，54 个浮点值的最大绝对差为 0，27 个计数全部一致。该结果只说明保存的预测可以复算参考表，不验证重新训练所得的权重或预测。
