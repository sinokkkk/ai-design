"""模型、类别表、数据目录和运行设备。"""
import csv
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATASETS = {
    "german": {
        "name": "德国 GTSDB+GTSRB",
        "imgsz": 640,
        "det": PROJECT_ROOT / "runs/detect/train2/weights/best.pt",
        "cls": PROJECT_ROOT / "output/trafficsignnet_v2.pth",
        "signnames": PROJECT_ROOT / "classifier/signnames.csv",
    },
    "china": {
        "name": "中国 TT100K",
        "imgsz": 2048,
        "video_imgsz": 1024,
        "det": PROJECT_ROOT / "runs/detect/tt100k_p2_2048-3/weights/best.pt",
        "cls": PROJECT_ROOT / "output/tt100k_96.pth",
        "signnames": PROJECT_ROOT / "classifier/signnames_tt100k_96.csv",
    },
}


def load_labels(path):
    """按模型输出编号排序，每行包含类别名和对应的数据集编码。"""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return sorted(csv.DictReader(f), key=lambda row: int(row["ClassId"]))


def dataset_root(cli_value=None):
    return Path(cli_value or os.getenv("DATASET_ROOT") or PROJECT_ROOT.parent / "dataset")


def pick_device(prefer="auto"):
    import torch

    if prefer != "auto":
        return prefer
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu:0"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def yolo_device(device):
    """YOLO 使用 CUDA 序号，CPU 和 XPU 直接传设备名。"""
    return device.removeprefix("cuda:")
