# 项目说明

这是 YOLOv8 + CNN 交通标志识别课程设计。操作要求见 `../AGENTS.md`，运行命令、权重路径和指标口径见 `readme.md`。

所有命令在项目根目录执行。不要自行建环境、下载数据、改动数据集或运行测试、推理和评估。只有用户明确要求时才训练。

## 改代码时看这里

- 模型和类别表在 `config.py` 里配对，类别编号与权重对应。
- `detector/prepare_tt100k.py` 按原图划分训练和验证。官方测试图只交给 `pipeline/evaluate_tt100k.py`。
- `classifier/preprocess.py` 统一处理原始 BGR 裁剪图。训练增强放在预处理之前，不做水平翻转。
- `pipeline/recognizer.py` 负责检测、分类和绘图。单图入口是 `pipeline/infer_detect_classify.py`，图片和视频界面在 `gui/app.py`。

中期权重沿用旧划分。修改划分代码不会改变已经训练好的模型。
