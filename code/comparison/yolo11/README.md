# YOLO11 对照实验

[训练参数](../../../config/yolo11/runs.json) · [逐轮验证](../../../results/yolo11_selection.csv) · [测试结果](../../../results/comparison_seed2026.csv) · [复算指南](../../../tools/README_zh.md) · [来源与许可](../licenses/YOLO11.md)

三组实验与 [MMDetection](../) 共用 A05-1 和随机种子 2026。训练采用 AdamW，初始学习率 0.001，批量为 4，`nbs=64`。

| 模型标识 | 初始权重 | 验证最优轮次 | 完成轮次 | 测试集 Mask AP@300 |
| --- | --- | ---: | ---: | ---: |
| `yolo11s_640` | `yolo11s_seg` | 67 | 117 | 0.7111 |
| `yolo11m_640` | `yolo11m_seg` | 146 | 196 | 0.7589 |
| `yolo11m_1024` | `yolo11m_seg` | 169 | 200 | 0.7986 |

选择 fast1280 验证集 Mask AP@100 首次达到最高值的轮次，连续 50 轮无提升时停止。表中结果按统一 COCO 协议计算。

## 训练环境

Linux、CUDA GPU、`nvidia-smi`、Python 3.12.3、PyTorch 2.7.0+cu128、torchvision 0.22.0+cu128、Ultralytics 8.4.46、pycocotools 2.0.11、NumPy、PyYAML、Pillow 和 tqdm。

## 运行

按[主实验步骤](../../../README.md)生成 A05-1，保留原目录名。下载 [S 和 M 的 COCO 初始权重](weight_manifest.json)，在仓库根目录运行以下命令。最后一行启动训练，`--model` 可换成表中其他模型标识。

```sh
python -B code/comparison/yolo11/prepare_dataset.py --dataset /path/to/yolo_seg_repair_aug_a05_1_small_danger_cp_lite_v1
python -B code/comparison/prepare_weights.py yolo11s_seg /path/to/yolo11s-seg.pt
python -B code/comparison/prepare_weights.py yolo11m_seg /path/to/yolo11m-seg.pt
python -B code/comparison/yolo11/run_model.py --model yolo11s_640 --seed 2026
```

结果写入 `results/`。追加 `--resume` 从同一实验的 `weights/last.pt` 续训，`--evaluate-only` 读取 `training_complete.json` 和最佳权重。YOLO11-M/640 的[归档参数](../../../config/yolo11/)记录了从 `last.pt` 续训的状态。
