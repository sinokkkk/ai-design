# 交通标志检测与识别

YOLOv8 找出道路图像中的标志，CNN 识别每个框里的类别。图片、视频和 TT100K 评估共用 `pipeline/recognizer.py`。

## 运行

在项目根目录执行命令。本机使用 `E:/Anaconda/envs/torch-xpu/python.exe`，AutoDL 使用 `traffic` 环境。依赖有 PyTorch、torchvision、ultralytics、OpenCV、NumPy、Pillow、scikit-learn 和 tqdm。

```bash
E:/Anaconda/envs/torch-xpu/python.exe gui/app.py
E:/Anaconda/envs/torch-xpu/python.exe pipeline/infer_detect_classify.py --dataset china --image F:/ai-design/dataset/tt100k/data/test/32773.jpg
```

界面可以选择图片或视频。视频会自动写入 `output/pred_原文件名.mp4`，右侧列表对应预览帧。单图结果默认保存在 `output/`。绘图在 Windows 使用微软雅黑，在 Linux 使用 Noto Sans CJK。

单图命令用 `--dataset china` 或 `--dataset german` 选择模型，默认 german。权重和类别表都在 `config.py` 的 `DATASETS` 中指定，类别数由表中行数决定。

| 数据集 | 检测权重 | 分类权重 | 类别表 |
| --- | --- | --- | --- |
| TT100K | `runs/detect/tt100k_run1/weights/best.pt` | `output/tt100k.pth` | `classifier/signnames_tt100k.csv` |
| GTSDB + GTSRB | `runs/detect/train2/weights/best.pt` | `output/trafficsignnet_v2.pth` | `classifier/signnames.csv` |

## 评估 TT100K

评估直接读取 `tt100k/data/annotations.json` 和官方 `test/` 原图，无需先生成训练集。

```bash
E:/Anaconda/envs/torch-xpu/python.exe pipeline/evaluate_tt100k.py --dataset-root F:/ai-design/dataset
```

- 检测统计全部标志。按置信度从高到低匹配，每个真实框最多匹配一次。Precision 和 Recall 使用 0.25 的检测阈值，要求预测框和真实框的交并比（IoU）至少为 0.5。
- mAP 使用置信度不低于 0.001 的候选框，按 101 个召回率点计算插值 AP。mAP50-95 对 0.50 到 0.95 的十个 IoU 阈值取平均。
- 分类准确率只看成功匹配且在类别表内的标志，统计第一候选是否正确。
- 端到端召回率只计入位置和类别都正确、且已确认的结果，分别以表内标志数和全部标志数为分母。最高分类概率低于 0.5 时显示“待确认”。这是暂定阈值，不能据此判断标志一定属于表外类别。
- FPS 统计检测和分类耗时，排除读图、绘图和指标计算。

## 重新训练 TT100K

原始数据放在 `tt100k/data/`，目录下应有 `annotations.json`、`train/`、`test/` 和 `other/`。下面的 AutoDL 示例使用新目录和新权重名，保留中期结果。

```bash
conda activate traffic
python detector/prepare_tt100k.py --dataset-root /root/autodl-tmp/dataset --out /root/autodl-tmp/dataset/tt100k_yolo_v2 --cls-out /root/autodl-tmp/dataset/tt100k_cls_v2
python detector/train_detector.py --data detector/data_tt100k.yaml --name tt100k_run2 --device 0
python classifier/train_classifier_torch.py --data-root /root/autodl-tmp/dataset/tt100k_cls_v2 --out output/tt100k_v2.pth --device cuda:0
```

准备脚本从官方训练图中随机抽取 10% 做验证，固定随机种子为 42。同一张原图及其裁剪图属于同一组。`other/` 中有标注的图加入训练，空图按训练正样本数的 20% 抽取。官方测试图只用于评估。输出目录需为空。

检测保留所有标注框。分类默认沿用 86 类表。显式传入 `--min-count` 会按训练集样本数重新选类，结果不保证仍有 86 类。分类目录下的 `signnames_tt100k.csv` 记录这次训练的类别顺序。使用新模型前，在 `config.py` 中一起更新两份权重和对应的类别表路径。

## 中期记录

旧版 TT100K 检测验证集包含官方测试图，分类裁剪图也曾混合划分。下表仅保留当时的实验记录。独立测试需要按新划分重新训练两个模型。

| 项目 | 中期结果 |
| --- | --- |
| 检测验证集 P / R / mAP50 / mAP50-95 | 0.930 / 0.904 / 0.944 / 0.684 |
| 分类验证准确率 | 98.3% |
| 抽取 200 张图、519 个标志 | 检测召回 93.8%，匹配框分类准确率 97.5% |

GTSDB 检测验证结果为 0.953 / 0.987 / 0.991 / 0.883。GTSRB 使用 26,640 张竞赛子集，现有分类权重来自上游转换，与本地验证数据有重合。
