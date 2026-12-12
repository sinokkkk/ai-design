"""使用 YOLOv8 训练单类交通标志检测器。"""
import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import pick_device, yolo_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="detector/data.yaml", help="数据集 yaml 路径")
    p.add_argument("--weights", default="yolov8n.pt", help="预训练权重")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="auto", help="auto / xpu:0 / 0 / cpu")
    p.add_argument("--name", default=None, help="本次训练的输出目录名")
    args = p.parse_args()

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=yolo_device(pick_device(args.device)),
        name=args.name,
        fliplr=0.0,  # 水平翻转会改变方向标志的含义
    )


if __name__ == "__main__":
    main()
