"""识别一张道路图片，保存标注图并打印每个标志的前三个候选类别。"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATASETS
from pipeline.recognizer import DETECTION_CONF, Recognizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, default=Path("test_images/test_image_1.png"))
    p.add_argument("--save", type=Path)
    p.add_argument("--dataset", choices=DATASETS, default="german")
    p.add_argument("--conf", type=float, default=DETECTION_CONF)
    p.add_argument("--device", default="auto")
    p.add_argument("--det-device", help="检测设备，默认与分类设备一致")
    args = p.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(args.image)

    recognizer = Recognizer(args.dataset, args.device, args.det_device)
    result, items = recognizer.run(image, args.conf)
    print(f"检测到 {len(items)} 个标志")
    for item in items:
        print(f'{item["bbox"]} {item["label"]}，检测置信度 {item["det"]:.2f}')
        for name, score in item["top3"]:
            print(f"  {name} {score:.3f}")

    path = args.save or Path("output") / f"pred_{args.image.stem}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), result):
        raise OSError(f"无法保存图片 {path}")
    print(f"结果已保存到 {path}")


if __name__ == "__main__":
    main()
