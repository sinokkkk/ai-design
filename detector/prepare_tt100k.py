"""按原图划分 TT100K，生成单类检测集和分类裁剪图。"""
import argparse
import csv
import json
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATASETS, PROJECT_ROOT, dataset_root, load_labels


def split_images(images, val_ratio, neg_ratio):
    """官方 test 留给独立评估。带标注的 other 参与训练，空图只作训练负样本。"""
    train, extra, negatives = [], [], []
    for info in sorted(images.values(), key=lambda item: item["id"]):
        if info["path"].startswith("train/"):
            train.append(info)
        elif info["path"].startswith("other/"):
            if info["objects"]:
                extra.append(info)
            else:
                negatives.append(info)

    rng = random.Random(42)
    rng.shuffle(train)
    n_val = int(len(train) * val_ratio)
    val = train[:n_val]
    train = train[n_val:] + extra
    n_neg = int(sum(bool(info["objects"]) for info in train) * neg_ratio)
    rng.shuffle(negatives)
    return {"train": train + negatives[:n_neg], "val": val}


def class_labels(train, min_count):
    """默认沿用已发布的类别编号。按数量筛选时只统计训练图。"""
    labels = load_labels(DATASETS["china"]["signnames"])
    if min_count is None:
        return labels

    counts = Counter(obj["category"] for info in train for obj in info["objects"])
    names = {row["Code"]: row["SignName"] for row in labels}
    codes = sorted(code for code, count in counts.items() if count >= min_count)
    return [
        {"ClassId": i, "Code": code, "SignName": names.get(code, code)}
        for i, code in enumerate(codes)
    ]


def prepare_image(root, info, out, split, crop_dir, codes):
    src = root / info["path"]
    image = cv2.imread(str(src))
    if image is None:
        raise OSError(f"无法读取图片 {src}")
    h, w = image.shape[:2]
    dst = out / "images" / split / src.name
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)

    lines = []
    for i, obj in enumerate(info["objects"]):
        box = obj["bbox"]
        x1, y1 = max(0, box["xmin"]), max(0, box["ymin"])
        x2, y2 = min(w, box["xmax"]), min(h, box["ymax"])
        if x2 <= x1 or y2 <= y1:
            continue

        # 检测保留所有标志，分类只裁剪类别表内的标志。
        lines.append(
            f"0 {(x1 + x2) / (2 * w):.6f} {(y1 + y2) / (2 * h):.6f} "
            f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
        )
        code = obj["category"]
        if crop_dir is not None and code in codes:
            crop = image[int(y1):int(y2), int(x1):int(x2)]
            path = crop_dir / code / f"{src.stem}_{i}.jpg"
            if crop.size and not cv2.imwrite(str(path), crop):
                raise OSError(f"无法保存裁剪图 {path}")

    label = out / "labels" / split / f"{src.stem}.txt"
    label.write_text("\n".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path)
    p.add_argument("--tt100k-root", type=Path, help="包含 annotations.json 的目录")
    p.add_argument("--out", type=Path, help="检测集输出目录")
    p.add_argument("--cls-out", type=Path, help="分类集输出目录")
    p.add_argument("--min-count", type=int, help="按训练样本数重新筛选类别，默认使用固定类别表")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--neg-ratio", type=float, default=0.2)
    p.add_argument("--yaml-out", type=Path, default=PROJECT_ROOT / "detector/data_tt100k.yaml")
    p.add_argument("--skip-cls", action="store_true", help="只生成检测集")
    args = p.parse_args()

    ds = dataset_root(args.dataset_root)
    root = args.tt100k_root or ds / "tt100k/data"
    out = args.out or ds / "tt100k_yolo"
    cls_out = args.cls_out or ds / "tt100k_cls"
    for folder in ([out] if args.skip_cls else [out, cls_out]):
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"{folder} 已有数据，请指定新的输出目录")

    images = json.loads((root / "annotations.json").read_text(encoding="utf-8"))["imgs"]
    splits = split_images(images, args.val_ratio, args.neg_ratio)
    labels = [] if args.skip_cls else class_labels(splits["train"], args.min_count)
    codes = {row["Code"] for row in labels}

    for split, records in splits.items():
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        crop_dir = None if args.skip_cls else cls_out / split
        if crop_dir is not None:
            for code in codes:
                (crop_dir / code).mkdir(parents=True)
        for info in tqdm(records, desc=split):
            prepare_image(root, info, out, split, crop_dir, codes)

    if not args.skip_cls:
        with (cls_out / "signnames_tt100k.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["ClassId", "Code", "SignName"])
            writer.writeheader()
            writer.writerows(labels)
        print(f"分类集 {cls_out}，共 {len(labels)} 类")

    args.yaml_out.parent.mkdir(parents=True, exist_ok=True)
    args.yaml_out.write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: traffic_sign\n",
        encoding="utf-8",
    )
    print(f"检测集 {out}，配置 {args.yaml_out}")


if __name__ == "__main__":
    main()
