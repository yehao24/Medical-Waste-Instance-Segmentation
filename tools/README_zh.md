# 重建论文统一评测所用的测试集标注

`rebuild_test_gt.py` 将已划分的 YOLO 测试集多边形转换为 COCO 实例标注，并核对论文统一评测记录中的 SHA-256。默认只在内存中校验。脚本不下载数据、不修改源文件，也不运行模型或计算论文指标。

## 输入

- `--dataset-root` 指向已完成源图分组划分和方向校正的数据目录。其下应有 `images/test/` 和 `labels/test/`，图像和同名的 YOLO 分割标签逐一对应。
- `--classes-yaml` 指向 A05-1 训练数据的 YAML。脚本仅读取 `names` 和 `nc`，按原始 0 至 36 的类别顺序转换成 COCO 的 1 至 37。

仓库附有[完整数据集的原始 COCO 标注](../datasets/MedBin/README.md)。本工具使用划分和方向校正后的测试图像与 YOLO 标签。图像需另行取得。

## 运行

已验证环境为 Python 3.11.0、NumPy 1.26.4、Pillow 11.3.0、PyYAML 6.0.3 和 pycocotools 2.0.11。在已有这些依赖的环境中，从包含 `tools/` 的目录运行下列示例。将两个输入路径换成实际位置。

```sh
python -B tools/rebuild_test_gt.py --dataset-root data1/yolo_seg_repair --classes-yaml data1/yolo_seg_repair_aug_a05_1_small_danger_cp_lite_v1/medbin_repair_aug_a05_1_small_danger_cp_lite_v1.yaml
```

如需保存，在命令末尾追加 `--output instances_test.json`。只有数量和 SHA-256 全部通过校验才会创建文件。父目录必须存在，目标文件必须尚不存在。将输出保存在本地数据目录，避免把标注提交至代码仓库。

## 核对结果

| 项目 | 预期值 |
| --- | --- |
| 测试图像 | 214 |
| 实例 | 686 |
| 类别 | 37 |
| JSON 字节数 | 3,888,282 |
| SHA-256 | `48ecf4b6307fff37f6ecab8e9f1119bc5a369e942fef03ff07a90f132a68aced` |

该摘要对应 `unified_evaluation.json` 中的 `gt_sha256`。早期导出的 `annotations/instances_test.json` 对应 `old_gt_sha256`，即使样本数一致也不能互换。脚本保留大小写敏感的文件顺序、原始轮廓点、掩膜面积与边界框计算方式，并固定 UTF-8 编码和 LF 换行。校验失败时请检查数据版本、文件名、图像尺寸、标签精度和类别顺序。

SHA-256 一致只验证生成的标注文件。原图像素、模型预测、训练权重和评价结果需要另行核对。
