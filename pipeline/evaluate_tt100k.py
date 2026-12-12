"""在 TT100K 官方测试集上评估单类检测和两阶段识别。"""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import dataset_root
from pipeline.recognizer import DETECTION_CONF, Recognizer

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def match_boxes(boxes, objects):
    """从高分框开始，每个预测框匹配一个尚未占用的真实框。-1 表示误检。"""
    truth = [
        [obj["bbox"][key] for key in ("xmin", "ymin", "xmax", "ymax")]
        for obj in objects
    ]
    targets = torch.tensor(truth, dtype=torch.float32).reshape(-1, 4)
    overlaps = box_iou(torch.from_numpy(boxes[:, :4]), targets).numpy()
    matches = np.full((len(boxes), len(IOU_THRESHOLDS)), -1, dtype=int)
    if not objects:
        return matches

    # 每个 IoU 阈值独立匹配。第一列同时用于统计分类和端到端结果。
    for column, threshold in enumerate(IOU_THRESHOLDS):
        available = overlaps.copy()
        for i, row in enumerate(available):
            j = row.argmax()
            if row[j] >= threshold:
                matches[i, column] = j
                available[:, j] = -1
    return matches


def average_precision(scores, hits, total):
    """单类检测按全测试集置信度排序，在 101 个召回率点计算插值 AP。"""
    order = np.argsort(-scores, kind="stable")
    tp = hits[order].cumsum(axis=0)
    recall = tp / total
    precision = tp / np.arange(1, len(scores) + 1)[:, None]
    precision = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    precision = np.vstack([precision, np.zeros(len(IOU_THRESHOLDS))])
    points = np.linspace(0, 1, 101)
    return np.array([
        precision[np.searchsorted(recalls, points), i].mean()
        for i, recalls in enumerate(recall.T)
    ])


def ratio(count, total):
    return f"{count / total:.2%} ({count}/{total})" if total else "无可统计样本"


def evaluate(root, recognizer):
    images = json.loads((root / "annotations.json").read_text(encoding="utf-8"))["imgs"]
    test = [info for info in images.values() if info["path"].startswith("test/")]
    codes = {row["Code"] for row in recognizer.labels}
    scores, hits = [], []
    total = known = matched = correct = confirmed_correct = 0
    elapsed = 0.0

    for info in tqdm(test, desc="评估 TT100K"):
        path = root / info["path"]
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(f"无法读取图片 {path}")

        # AP 需要低分候选框。实际识别、精确率和召回率使用与界面相同的默认阈值。
        start = perf_counter()
        boxes = recognizer.detect(image, conf=0.001)
        selected = boxes[:, 4] >= DETECTION_CONF
        items = recognizer.classify(image, boxes[selected])
        elapsed += perf_counter() - start

        objects = info["objects"]
        matches = match_boxes(boxes, objects)
        scores.append(boxes[:, 4])
        hits.append(matches >= 0)
        total += len(objects)
        known += sum(obj["category"] in codes for obj in objects)
        for item, index in zip(items, matches[selected, 0]):
            if index == -1:
                continue
            category = objects[index]["category"]
            if category in codes:
                matched += 1
                if item["code"] == category:
                    correct += 1
                    confirmed_correct += int(item["confirmed"])

    scores = np.concatenate(scores)
    hits = np.concatenate(hits)
    ap = average_precision(scores, hits, total)
    selected = scores >= DETECTION_CONF
    tp = hits[selected, 0].sum()
    print(f"测试图 {len(test)} 张，标志 {total} 个，类别表外 {total - known} 个")
    print(f"检测阈值 {DETECTION_CONF}，匹配 IoU ≥ 0.50")
    print("检测 Precision", ratio(tp, selected.sum()))
    print("检测 Recall", ratio(tp, total))
    print(f"mAP50 {ap[0]:.4f}，mAP50-95 {ap.mean():.4f}")
    print("分类 Top-1 准确率（已匹配、表内）", ratio(correct, matched))
    print("端到端召回率（表内）", ratio(confirmed_correct, known))
    print("端到端召回率（全部）", ratio(confirmed_correct, total))
    print(f"平均 FPS（检测和分类）{len(test) / elapsed:.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, help="包含 tt100k/data 的数据集根目录")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    root = dataset_root(args.dataset_root) / "tt100k/data"
    evaluate(root, Recognizer("china", args.device))


if __name__ == "__main__":
    main()
