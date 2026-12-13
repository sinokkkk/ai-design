"""图片、视频和评估共用的交通标志识别流程。"""
import sys
from functools import lru_cache

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from classifier.model_torch import TrafficSignNet
from classifier.preprocess import preprocess
from config import DATASETS, load_labels, pick_device, yolo_device

DETECTION_CONF = 0.25


class Recognizer:
    def __init__(self, preset, device="auto", det_device=None):
        cfg = DATASETS[preset]
        self.imgsz = cfg["imgsz"]
        self.video_imgsz = cfg.get("video_imgsz")
        self.labels = load_labels(cfg["signnames"])
        self.device = pick_device(device)
        self.det_device = yolo_device(det_device or self.device)
        self.detector = YOLO(str(cfg["det"]))
        model = TrafficSignNet(num_classes=len(self.labels))
        model.load_state_dict(torch.load(cfg["cls"], map_location="cpu"))
        self.classifier = model.eval().to(self.device)

    def detect(self, image, conf=DETECTION_CONF, *, imgsz=None):
        """返回按置信度降序排列的检测框，每行是 x1、y1、x2、y2、得分。"""
        result = self.detector.predict(
            image, imgsz=imgsz or self.imgsz, device=self.det_device, conf=conf, iou=0.5, verbose=False
        )[0]
        boxes = result.boxes.data[:, :5].cpu().numpy().copy()
        # 先去掉越界后退化的框，保证评估时检测框和分类结果一一对应。
        h, w = image.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        boxes = boxes[(boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])]
        return boxes[np.argsort(-boxes[:, 4])]

    @torch.inference_mode()
    def class_probabilities(self, image, boxes):
        """从原图裁剪，同一帧的标志一起分类，保留完整概率供视频融合。"""
        if not len(boxes):
            return np.empty((0, len(self.labels)), dtype=np.float32)
        crops = []
        for box in boxes:
            left, top, right, bottom = pixel_bounds(box)
            crops.append(preprocess(image[top:bottom, left:right]))
        batch = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2)
        logits = self.classifier(batch.to(self.device))
        return logits.softmax(dim=1).cpu().numpy()

    def results(self, boxes, probabilities):
        """单帧概率和多帧融合概率共用相同的编号、确认阈值和标签。"""
        items = []
        for box, probs in zip(boxes, probabilities):
            cid = int(probs.argmax())
            label = self.labels[cid]
            confirmed = probs[cid] >= 0.5
            items.append({
                "bbox": pixel_bounds(box),
                "class_id": cid,
                "code": label.get("Code"),
                "label": label["SignName"] if confirmed else "待确认",
                "confirmed": confirmed,
                "det": float(box[4]),
                "cls": float(probs[cid]),
                "top3": [
                    (self.labels[i]["SignName"], float(probs[i]))
                    for i in np.argsort(-probs)[:3]
                ],
            })
        return items

    def classify(self, image, boxes):
        return self.results(boxes, self.class_probabilities(image, boxes))

    def run(self, image, conf=DETECTION_CONF):
        boxes = self.detect(image, conf)
        items = self.classify(image, boxes)
        return draw_results(image, items), items


def pixel_bounds(box):
    """框坐标已限制在原图内，向外取整得到切片边界。"""
    return int(box[0]), int(box[1]), int(np.ceil(box[2])), int(np.ceil(box[3]))


@lru_cache
def chinese_font():
    font = "msyh.ttc" if sys.platform == "win32" else "NotoSansCJK-Regular.ttc"
    return ImageFont.truetype(font, 18)


@lru_cache(maxsize=256)
def label_patch(text):
    """只渲染标签小图。相邻帧文字相同时直接复用。"""
    font = chinese_font()
    left, top, right, bottom = font.getbbox(text)
    patch = Image.new("RGB", (right - left + 8, bottom - top + 6), "black")
    ImageDraw.Draw(patch).text((4 - left, 3 - top), text, font=font, fill="lime")
    return cv2.cvtColor(np.asarray(patch), cv2.COLOR_RGB2BGR)


def draw_results(image, items):
    if not items:
        return image
    canvas = image.copy()
    h, w = canvas.shape[:2]
    for item in items:
        x1, y1, x2, y2 = item["bbox"]
        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 0), 2)
        patch = label_patch(f'{item["label"]} {item["cls"]:.2f}')[:h, :w]
        ph, pw = patch.shape[:2]
        x = min(x1, w - pw)
        y = y1 - ph if y1 >= ph else min(y2, h - ph)
        canvas[y:y + ph, x:x + pw] = patch
    return canvas
