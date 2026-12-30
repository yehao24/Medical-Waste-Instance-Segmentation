# YOLO11 对比实验的上游来源、许可与适配说明

2026-12-30 将 09、10、11 三份 seed2026 笔记本的共用实现整理到 [yolo11 目录](../yolo11/)。对应模型依次为 YOLO11s-seg 640、YOLO11m-seg 640 和 YOLO11m-seg 1024。整理时拆出内嵌模块，移除与这三组无关的 MMDetection 配置及原机器路径。上述日期指本次整理日期，历史适配函数的首次编写日期未核实。

## 上游版本与许可

三组运行清单都记录了 `ultralytics==8.4.46`。下文按 [Ultralytics v8.4.46](https://github.com/ultralytics/ultralytics/tree/v8.4.46) 核对接口和实现。该标签对应[提交 0ca0b6d](https://github.com/ultralytics/ultralytics/commit/0ca0b6dd4b5dd08efd303de447933d32e2f3859d)。运行清单能证明记录的软件版本，无法单独证明当时安装目录的每个文件都与上游一致。

上游 Python 源文件标注 `Ultralytics 🚀 AGPL-3.0 License`。本目录保留 [GNU Affero General Public License 第 3 版完整原文](LICENSE-Ultralytics.txt)，来源为 [Ultralytics 对应提交的 LICENSE](https://github.com/ultralytics/ultralytics/blob/0ca0b6dd4b5dd08efd303de447933d32e2f3859d/LICENSE)。许可文本中的 Free Software Foundation 版权声明针对许可文本本身。

上游代码及受该许可约束的改写内容适用 AGPL-3.0。仓库根目录的 MIT 许可不替代上游许可。以 AGPL-3.0 分发受其覆盖的修改版时，应随附许可、保留相应声明、标明改动及日期，并按第 4–6 条满足许可及相应源码要求。通过网络向用户提供修改版交互功能时，还应核对第 13 条的源码提供要求。本文记录上游及改动范围，不代表取得额外授权。

## 本项目调用与改写的位置

| 本项目位置 | 上游实现 | 本项目处理 |
| --- | --- | --- |
| [backend_yolo.py](../yolo11/backend_yolo.py) 中的 `train` 和 `predict` | [模型训练、预测与回调接口](https://github.com/ultralytics/ultralytics/blob/v8.4.46/ultralytics/engine/model.py) | 调用安装包的模型接口。在每轮回调中使用最长边不超过 1280 像素的验证图像和共享 COCO 掩码 AP@100 选择权重。项目代码负责计算选权重指标、记录历史和触发早停。 |
| [backend_yolo.py](../yolo11/backend_yolo.py) 中的 `memory_bounded_predictor` | [SegmentationPredictor.construct_result](https://github.com/ultralytics/ultralytics/blob/v8.4.46/ultralytics/models/yolo/segment/predict.py#L86-L111) 和 [process_mask_native 等掩码操作](https://github.com/ultralytics/ultralytics/blob/v8.4.46/ultralytics/utils/ops.py#L460-L566) | `OriginalMaskPredictor` 继承分割预测器并重写结果构造。它按实例缩放和裁剪原尺寸掩码，将非空掩码转为游程编码（RLE），以降低同时保留多张原尺寸掩码的内存占用。此逻辑供备用预测路径使用。 |
| [run_model.py](../yolo11/run_model.py) 中的 `native_yolo_evaluation` | [SegmentationValidator](https://github.com/ultralytics/ultralytics/blob/v8.4.46/ultralytics/models/yolo/segment/val.py#L212-L302)、[DetectionValidator](https://github.com/ultralytics/ultralytics/blob/v8.4.46/ultralytics/models/yolo/detect/val.py#L403-L446) 和 [scale_masks](https://github.com/ultralytics/ultralytics/blob/v8.4.46/ultralytics/utils/ops.py#L533-L566) | `BoundedJSONValidator` 继承分割验证器，重写 `scale_preds` 和 `pred_to_json`。边框还原与导出调用检测验证器，掩码逐实例缩放并经 pycocotools 编码，图像与类别编号按本项目 COCO 标注映射。 |

三组正式验证和测试的参数记录均标为 `yolo26_native_val_compatible_v4`。这是项目对评估流程的命名，模型仍为 YOLO11。该路径通过 `model.val` 和 `BoundedJSONValidator` 生成原生指标，并用导出的预测另算共享 COCO 指标。快速验证传入 `fast_canvas=True`，跳过 `memory_bounded_predictor`。备用的 `formal_evaluation` 分支没有用于这三组正式评估。此处只说明代码路径，未对逐实例处理和上游批量处理做数值等价验证。

## 初始权重的来源

权重回执指向 [Ultralytics Assets v8.3.0](https://github.com/ultralytics/assets/releases/tag/v8.3.0)。09 使用 `yolo11s-seg.pt`，10 和 11 共用 `yolo11m-seg.pt` 作为初始化权重。资产发布标签与训练软件包版本分别记录。两份回执中的 SHA-256 与三组运行清单中的初始权重摘要一致，文件大小与该发布页的资产记录吻合。两份初始化权重的原始文件也已在训练环境计算 SHA-256，均与回执一致。仓库不含权重文件。本说明不授予模型权重、训练数据或标注的额外分发权。
