# MedBin 原始实例分割标注

[下载 COCO JSON](https://raw.githubusercontent.com/yehao24/Medical-Waste-Instance-Segmentation/main/datasets/MedBin/train/_annotations.coco.json) · [文件记录](train/_annotations.coco.json) · [论文划分](../../config/split_ids.csv) · [类别映射](../../config/category_mapping.json)

这里保留了 `MedBin_dataset.coco-segmentation.zip` 中 `train/_annotations.coco.json` 的原始字节。文件含图像记录、类别、边界框和分割多边形。图像文件需另行取得。源包许可字段为 `Unknown`，未指定数据许可。仓库的代码许可不为这些标注另行指定许可。

| 核对项 | 值 |
| --- | --- |
| 文件字节数 | 12,330,776 |
| SHA-256 | `b53464ce10d825ccf53e0489890290d8598594fa5868d5f87c215d9d64595cce` |
| 记录的图像数 | 2,119 |
| 标注实例数 | 7,038 |
| 声明类别数 | 38，其中 ID 0 没有实例，实际使用 37 类 |

## 如何对应论文数据

源包将所有图像统一放在 `train/` 下。这个目录名来自原始导出，包含论文使用的训练、验证和测试三部分。请将 COCO 的 `images[].id` 或 `annotations[].image_id` 与 `config/split_ids.csv` 的 `image_id` 对齐，按 `split` 选取样本。

| 论文划分 | 图像 | 实例 |
| --- | ---: | ---: |
| 训练 | 1,691 | 5,692 |
| 验证 | 214 | 660 |
| 测试 | 214 | 686 |

原始类别名称及编号保持不变。训练使用的 YOLO 类别编号为 0–36，详见[类别分布](../../config/class_distribution.csv)。统一评测使用按处理后图像和标签重建的测试标注，操作见[重建说明](../../tools/README_zh.md)。请勿将整份原始标注作为测试集真值。

从仓库根目录可用 Python 检查下载内容。

```sh
python -c "from pathlib import Path; import hashlib; print(hashlib.sha256(Path('datasets/MedBin/train/_annotations.coco.json').read_bytes()).hexdigest())"
```
