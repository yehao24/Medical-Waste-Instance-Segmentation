# 01–07 对比实验的第三方来源与改动

本说明覆盖 7 本 MMDetection 对比实验笔记本中内嵌的配置和改写的实现。各笔记本保留一份对应模型的配置，模型注册表列出这 7 个模型。下列上游内容沿用各自的 Apache License 2.0 许可。仓库根目录的 MIT 许可不替代这些上游条款。

## 版权与许可

| 上游项目 | 上游版权声明 | 许可全文 |
| --- | --- | --- |
| [MMDetection v3.3.0](https://github.com/open-mmlab/mmdetection/tree/v3.3.0) | Copyright 2018-2023 OpenMMLab. All rights reserved. 相关源码文件头同时标有 Copyright (c) OpenMMLab. All rights reserved. | [本地原文](LICENSE-MMDetection.txt) · [官方原文](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/LICENSE) |
| [Detectron2](https://github.com/facebookresearch/detectron2) | Copyright (c) Facebook, Inc. and its affiliates. | [本地原文](LICENSE-Detectron2.txt) · [官方原文](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/LICENSE) |

7 份训练记录均标明 `mmdet 3.3.0`，原始权重清单记录的框架版本也为 3.3.0。本说明用 [MMDetection 的该标签对应提交](https://github.com/open-mmlab/mmdetection/commit/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a) 核对上游文件。05 的掩码粘贴函数保留了对 Detectron2 项目的引用，原注释未注明版本。下文固定的 Detectron2 提交只用于核对版权、许可和函数出处，原始改写所依据的具体提交未核实。

## 配置来源

下表链接指向 MMDetection 的上游配置入口。笔记本以 `OFFICIAL_CONFIGS` 保存展开后的配置，在 `impl-backend_mmdet` 中按本实验设置类别、数据管线、初始权重、优化器、训练轮次和验证方式。上游配置名中的训练周期不能用来推断本实验实际完成的轮次。

| 编号 | 模型 | 上游配置入口 |
| --- | --- | --- |
| 01 | Mask R-CNN R50 | [mask-rcnn_r50-caffe_fpn_ms-poly-1x_coco.py](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/mask_rcnn/mask-rcnn_r50-caffe_fpn_ms-poly-1x_coco.py) |
| 02 | Cascade Mask R-CNN R50 | [cascade-mask-rcnn_r50_fpn_20e_coco.py](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/cascade_rcnn/cascade-mask-rcnn_r50_fpn_20e_coco.py) |
| 03 | SOLOv2 R50 | [solov2_r50_fpn_ms-3x_coco.py](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/solov2/solov2_r50_fpn_ms-3x_coco.py) |
| 04 | SOLOv2 Light R18 | [solov2-light_r18_fpn_ms-3x_coco.py](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/solov2/solov2-light_r18_fpn_ms-3x_coco.py) |
| 05 | QueryInst R50 | [queryinst_r50_fpn_1x_coco.py](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/queryinst/queryinst_r50_fpn_1x_coco.py) |
| 06 | YOLACT R50 | [yolact_r50_1xb8-55e_coco.py](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/yolact/yolact_r50_1xb8-55e_coco.py) |
| 07 | RTMDet-Ins Tiny | [rtmdet-ins_tiny_8xb32-300e_coco.py](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/rtmdet/rtmdet-ins_tiny_8xb32-300e_coco.py) |

01 的训练配置入口为表中的 `1x`。权重清单中的预训练权重对应 [上游的 3x 配置](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/mask_rcnn/mask-rcnn_r50-caffe_fpn_ms-poly-3x_coco.py)，该配置继承上述 `1x` 配置。两个名称分别记录实验配置与预训练权重的来源。

## 实现来源与本项目改动

- **03–07 的掩码预测。** `impl-mask_memory` 在运行时调整预测逻辑，分块计算或逐实例还原掩码，并以游程编码（RLE）保存结果，减少一次性分配的掩码内存。涉及的上游实现包括 [SOLOv2Head](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/dense_heads/solov2_head.py)、[Matrix NMS](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/layers/matrix_nms.py)、[FCNMaskHead](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/roi_heads/mask_heads/fcn_mask_head.py)、[YOLACTProtonet](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/dense_heads/yolact_head.py) 和 [RTMDetInsHead](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/dense_heads/rtmdet_ins_head.py)。共用模块内包含多种模型的处理函数，实际执行路径取决于模型。
- **05 的掩码粘贴。** `_paste_mask_bounded` 改写了 MMDetection 的 [`_do_paste_mask`](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/roi_heads/mask_heads/fcn_mask_head.py)，上游注明源自 [Detectron2 的 `mask_ops.py`](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/layers/mask_ops.py)。本项目增加有限数值检查、画布边界裁剪、空区域处理和退化框的整幅画布回退逻辑。
- **05 的 QueryInst 兼容处理。** `impl-queryinst_compat` 中的 `predict_bbox_compatible` 改写了 [`SparseRoIHead.predict_bbox`](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/roi_heads/sparse_roi_head.py)。它将候选框、索引和注意力特征放入实例元信息，避免查询数量与检测结果数量不同造成的长度冲突。
- **06 的 YOLACT 数值处理。** `impl-yolact_amp` 包装 [`YOLACTProtonet.forward` 和 `loss_by_feat`](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/dense_heads/yolact_head.py)，在混合精度训练时让掩码分支和二元交叉熵使用 FP32。`impl-yolact_numeric_policy` 另行定义全程 FP32 和最大范数 35 的梯度裁剪策略。旧断点可能来自较早的精度策略。

以上改动说明依据内嵌源码和本项目保存的修复记录。它们不代表所有路径都经过了数值等价验证。PyTorch、MMEngine、MMCV 和 pycocotools 等运行依赖各自保留原许可。这里的许可说明不授予数据集、标注或预训练权重的再分发权。
