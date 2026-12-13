"""训练 TrafficSignNet。TT100K 使用准备数据时按原图划分的训练集和验证集。"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classifier.model_torch import TrafficSignNet
from classifier.preprocess import preprocess
from config import dataset_root, load_labels, pick_device

IMG_EXTS = (".ppm", ".png", ".jpg", ".jpeg", ".bmp")


def random_augment(img):
    """轻度增强：小角度旋转 + 平移缩放 + 亮度对比度 + 模糊。不做水平翻转。"""
    h, w = img.shape[:2]
    angle = np.random.uniform(-10, 10)
    scale = np.random.uniform(0.92, 1.08)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[0, 2] += np.random.uniform(-0.08, 0.08) * w
    m[1, 2] += np.random.uniform(-0.08, 0.08) * h
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = out * np.random.uniform(0.8, 1.2) + np.random.uniform(-18, 18)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if np.random.rand() < 0.3:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


def split_samples(root, val_ratio, seed):
    """两个子集使用同一张类别表，验证集缺少某个类别也不会改变编号。"""
    if (root / "train").is_dir():
        labels = load_labels(root / "signnames_tt100k.csv")

        def samples(split):
            return [
                (path, int(row["ClassId"]))
                for row in labels
                for path in sorted((root / split / row["Code"]).glob("*.jpg"))
            ]

        return samples("train"), samples("val"), len(labels)

    # GTSRB 的目录名是数字。旧版混合裁剪的 TT100K 不能再随机拆分。
    dirs = sorted(d for d in root.iterdir() if d.is_dir() and d.name.isdigit())
    if not dirs:
        raise ValueError("TT100K 请先按原图划分数据，--data-root 指向包含 train 和 val 的分类目录")
    files = [
        (path, int(d.name))
        for d in dirs
        for path in sorted(d.iterdir())
        if path.suffix.lower() in IMG_EXTS
    ]
    train, val = train_test_split(
        files, test_size=val_ratio, random_state=seed, stratify=[label for _, label in files]
    )
    return train, val, len(dirs)


class SignDataset(Dataset):
    """原图只预处理一次。开启增强时，每轮再为每张原图生成一份随机样本。"""

    def __init__(self, samples, augment=False):
        self.originals = []
        self.sources = []
        for path, label in tqdm(samples, desc="读取分类图"):
            image = cv2.imread(str(path))
            if image is None:
                raise OSError(f"无法读取图片 {path}")
            self.originals.append((preprocess(image), label))
            if augment:
                self.sources.append((image, label))

    def __len__(self):
        return len(self.originals) + len(self.sources)

    def __getitem__(self, index):
        if index < len(self.originals):
            image, label = self.originals[index]
        else:
            # 每次从原始 BGR 图增强，避免重复做 CLAHE 和颜色转换。
            source, label = self.sources[index - len(self.originals)]
            image = preprocess(random_augment(source))
        return torch.from_numpy(image).permute(2, 0, 1), label


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, help="分类集目录，TT100K 下含 train 和 val")
    p.add_argument("--dataset-root", default=None, help="数据集根目录，也可用环境变量 DATASET_ROOT")
    p.add_argument("--out", default="output/trafficsignnet_torch.pth")
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-ratio", type=float, default=0.2, help="仅用于 GTSRB")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto / cuda:0 / xpu:0 / cpu")
    p.add_argument("--augment", type=int, default=1, help="1 开启增强，0 关闭")
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(pick_device(args.device))
    print(f"设备: {device}")

    data_root = args.data_root or dataset_root(args.dataset_root) / "gtsrb_train/GTSRB/Training"
    print(f"数据: {data_root}")

    train, val, num_classes = split_samples(data_root, args.val_ratio, args.seed)
    print(f"类别数 {num_classes}，训练 {len(train)} 张，验证 {len(val)} 张")
    train_set = SignDataset(train, augment=args.augment)
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(SignDataset(val), batch_size=args.batch, shuffle=False)

    model = TrafficSignNet(num_classes=num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    # 只统计训练集原图。取样本数平方根的倒数，适度提高稀有类别的权重。
    counts = torch.bincount(torch.tensor([label for _, label in train]), minlength=num_classes)
    weights = counts.clamp_min(1).float().rsqrt().to(device)
    crit = nn.CrossEntropyLoss(weight=weights)

    best_acc = -1.0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_weight = 0.0
        bar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for xb, yb in bar:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            # 加权交叉熵按批内样本权重之和取平均，整轮统计沿用同一口径。
            batch_weight = weights[yb].sum().item()
            total_loss += loss.item() * batch_weight
            total_weight += batch_weight
            bar.set_postfix(loss=f"{total_loss / total_weight:.4f}")

        model.eval()
        correct = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                correct += (model(xb).argmax(1) == yb).sum().item()

        acc = correct / len(val)
        sched.step(acc)
        print(f"epoch {epoch}/{args.epochs} | loss {total_loss / total_weight:.4f} | val_acc {acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), args.out)
            print(f"  -> 保存 {args.out} (val_acc {acc:.4f})")

    print(f"完成，最佳验证准确率 {best_acc:.4f}")


if __name__ == "__main__":
    main()
