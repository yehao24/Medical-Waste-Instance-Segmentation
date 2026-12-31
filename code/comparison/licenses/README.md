# MMDetection 对照实验的来源与许可

[7 份训练笔记本](../notebooks/)中引用的上游配置与代码适用 Apache License 2.0。YOLO11 见[单独说明](YOLO11.md)。

| 上游项目 | 上游版权声明 | 许可全文 |
| --- | --- | --- |
| [MMDetection v3.3.0](https://github.com/open-mmlab/mmdetection/tree/v3.3.0) | Copyright 2018-2023 OpenMMLab. All rights reserved.<br>Copyright (c) OpenMMLab. All rights reserved. | [本地原文](LICENSE-MMDetection.txt) · [官方原文](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/LICENSE) |
| [Detectron2](https://github.com/facebookresearch/detectron2) | Copyright (c) Facebook, Inc. and its affiliates. | [本地原文](LICENSE-Detectron2.txt) · [官方原文](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/LICENSE) |

## 上游配置

笔记本在 `OFFICIAL_CONFIGS` 中保存 [MMDetection v3.3.0](https://github.com/open-mmlab/mmdetection/commit/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a) 的配置，在 `impl-backend_mmdet` 中设置类别、数据处理、初始权重、优化器、轮次和验证方式。

- [01 Mask R-CNN R50](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/mask_rcnn/mask-rcnn_r50-caffe_fpn_ms-poly-1x_coco.py)
- [02 Cascade Mask R-CNN R50](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/cascade_rcnn/cascade-mask-rcnn_r50_fpn_20e_coco.py)
- [03 SOLOv2 R50](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/solov2/solov2_r50_fpn_ms-3x_coco.py)
- [04 SOLOv2 Light R18](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/solov2/solov2-light_r18_fpn_ms-3x_coco.py)
- [05 QueryInst R50](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/queryinst/queryinst_r50_fpn_1x_coco.py)
- [06 YOLACT R50](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/yolact/yolact_r50_1xb8-55e_coco.py)
- [07 RTMDet-Ins Tiny](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/rtmdet/rtmdet-ins_tiny_8xb32-300e_coco.py)

01 使用 1x 训练配置，预训练权重来自 [3x 配置](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/mask_rcnn/mask-rcnn_r50-caffe_fpn_ms-poly-3x_coco.py)。

## 实现改动

- **03–07** 在 `impl-mask_memory` 中分块或逐实例还原掩膜，按游程编码（RLE）保存。相关实现见 [SOLOv2Head](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/dense_heads/solov2_head.py)、[Matrix NMS](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/layers/matrix_nms.py)、[FCNMaskHead](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/roi_heads/mask_heads/fcn_mask_head.py)、[YOLACTProtonet](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/dense_heads/yolact_head.py)、[RTMDetInsHead](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/dense_heads/rtmdet_ins_head.py)。
- **05 QueryInst** 的 `_paste_mask_bounded` 改写自 MMDetection 的 `_do_paste_mask`，增加有限值检查、边界裁剪、空区域处理和退化框回退。原函数源自 Detectron2 的 `mask_ops.py`，版本未注明。[参考实现](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/layers/mask_ops.py)。
- **05 QueryInst** 的 `predict_bbox_compatible` 改写自 [SparseRoIHead.predict_bbox](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/roi_heads/sparse_roi_head.py)，将候选框、索引和注意力特征存入实例元信息，支持查询数与检测结果数不同的情况。
- **06 YOLACT** 在 `impl-yolact_amp` 中调整 `YOLACTProtonet.forward` 和 `loss_by_feat`，使混合精度训练的掩膜分支和二元交叉熵使用 FP32。`impl-yolact_numeric_policy` 设置全程 FP32 和最大范数 35 的梯度裁剪。
