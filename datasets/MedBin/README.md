# MedBin 原始标注

[下载 COCO JSON](https://raw.githubusercontent.com/yehao24/Medical-Waste-Instance-Segmentation/main/datasets/MedBin/train/_annotations.coco.json) · [划分清单](../../config/split_ids.csv) · [类别映射](../../config/category_mapping.json) · [类别分布](../../config/class_distribution.csv)

[原始文件](train/_annotations.coco.json)包含 2,119 张图的边界框和分割多边形。COCO 类别 1–37 对应 YOLO 类别 0–36，原始类别 0 没有实例。

## 论文划分

源包的 `train/` 包含全部图像。将 COCO 的 `images[].id` 或 `annotations[].image_id` 与 `split_ids.csv` 的 `image_id` 对齐，按 `split` 读取论文划分。

| 划分 | 图像 | 实例 |
| --- | ---: | ---: |
| 训练 | 1,691 | 5,692 |
| 验证 | 214 | 660 |
| 测试 | 214 | 686 |
| 合计 | 2,119 | 7,038 |

## 生成训练数据

准备含图像的 MedBin 源包，核对[源包摘要](../../config/data_summary.json)。安装 Pillow 后在仓库根目录运行，输出路径须为新目录。

```sh
python code/medbin_group_split.py --source-zip /path/to/MedBin_dataset.coco-segmentation.zip --output /path/to/yolo_seg_repair --seed 2026 --attempts 100
```

脚本按 1,786 个源图组划分数据。测试集标注的生成步骤见[复算指南](../../tools/README_zh.md)。

原始 JSON 的 SHA-256 为 `b53464ce10d825ccf53e0489890290d8598594fa5868d5f87c215d9d64595cce`。源包许可字段为 `Unknown`。
