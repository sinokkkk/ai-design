# 交通标志检测与识别

界面默认使用中国 TT100K 模型。YOLO26s-P2 定位标志，CNN 从原图裁剪区域识别 96 个类别。也可切换到德国 43 类模型。权重、类别表和输入尺寸见 [config.py](config.py)。

## 运行

在项目根目录执行。依赖 PyTorch、torchvision、Ultralytics、OpenCV、NumPy、Pillow、scikit-learn 和 tqdm。中文标注使用微软雅黑（Windows）或 Noto Sans CJK（Linux）。

```bash
E:/Anaconda/envs/torch-xpu/python.exe gui/app.py
```

选择图片或视频，点击“开始识别”。图片可手动保存，视频自动写入 `output/pred_原文件名.mp4`。

单图和评估使用 2048 输入。视频使用 1024 输入，每 3 帧检测一次，中间帧用光流跟踪，跟踪失败时提前重检。同一标志的分类概率按历史 60%、当前 40% 融合。

## TT100K 常用命令

数据放在 `F:/ai-design/dataset/tt100k/data/`。下面依次为单图识别、生成模拟视频和评估官方测试集。

```bash
E:/Anaconda/envs/torch-xpu/python.exe pipeline/infer_detect_classify.py --dataset china --image F:/ai-design/dataset/tt100k/data/test/32773.jpg
E:/Anaconda/envs/torch-xpu/python.exe pipeline/simulate_video.py --dataset-root F:/ai-design/dataset
E:/Anaconda/envs/torch-xpu/python.exe pipeline/evaluate_tt100k.py --dataset-root F:/ai-design/dataset
```

`output/simulated_drive.mp4` 是用 6 张道路照片和 24 块标志合成的 30 秒演示视频。真实行车视频尚未实测。

## TT100K 实验记录

[数据准备脚本](detector/prepare_tt100k.py) 按原图划分训练和验证集，保留全部检测框。期末分类按训练样本数至少 10 个选出 96 类。更换分类权重时需同步更换类别表。

| 模型 | 数据范围 | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | ---: | ---: | ---: | ---: |
| YOLO26s-P2 | 官方测试集，3,067 张 | 91.06% | 97.68% | 0.9711 | 0.7635 |
| 中期 YOLOv8n | 旧验证集 | 93.0% | 90.4% | 0.944 | 0.684 |

期末测试集共 8,181 个标志。匹配成功且属于 96 类的标志中，分类准确率为 98.11%。端到端召回率按表内标志计算为 95.81%，按全部标志计算为 94.71%。中期验证集包含官方测试图，两次结果不能直接比较。
