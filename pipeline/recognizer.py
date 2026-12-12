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
        self.labels = load_labels(cfg["signnames"])
        self.device = pick_device(device)
        self.det_device = yolo_device(det_device or self.device)
        self.detector = YOLO(str(cfg["det"]))
        model = TrafficSignNet(num_classes=len(self.labels))
        model.load_state_dict(torch.load(cfg["cls"], map_location="cpu"))
        self.classifier = model.eval().to(self.device)

    def detect(self, image, conf=DETECTION_CONF):
        """返回按置信度降序排列的检测框，每行是 x1、y1、x2、y2、得分。"""
        result = self.detector.predict(
            image, device=self.det_device, conf=conf, iou=0.5, verbose=False
        )[0]
        boxes = result.boxes.data[:, :5].cpu().numpy().copy()
        # 先去掉越界后退化的框，保证评估时检测框和分类结果一一对应。
        h, w = image.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        boxes = boxes[(boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])]
        return boxes[np.argsort(-boxes[:, 4])]

    @torch.inference_mode()
    def classify(self, image, boxes):
        """从未绘制标记的原图裁剪，结果顺序与检测框一致。"""
        items = []
        for x1, y1, x2, y2, score in boxes:
            left, top = int(x1), int(y1)
            right, bottom = int(np.ceil(x2)), int(np.ceil(y2))
            crop = preprocess(image[top:bottom, left:right])
            tensor = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0)
            logits = self.classifier(tensor.to(self.device))
            probs = logits.softmax(dim=1)[0].cpu().numpy()
            cid = int(probs.argmax())
            label = self.labels[cid]
            # 最高概率不足一半时保留候选结果，界面不直接给出确定类别。
            confirmed = probs[cid] >= 0.5
            items.append({
                "bbox": (left, top, right, bottom),
                "class_id": cid,
                "code": label.get("Code"),
                "label": label["SignName"] if confirmed else "待确认",
                "confirmed": confirmed,
                "det": float(score),
                "cls": float(probs[cid]),
                "top3": [
                    (self.labels[i]["SignName"], float(probs[i]))
                    for i in np.argsort(-probs)[:3]
                ],
            })
        return items

    def run(self, image, conf=DETECTION_CONF):
        boxes = self.detect(image, conf)
        items = self.classify(image, boxes)
        return draw_results(image, items), items


@lru_cache
def chinese_font():
    font = "msyh.ttc" if sys.platform == "win32" else "NotoSansCJK-Regular.ttc"
    return ImageFont.truetype(font, 18)


def draw_results(image, items):
    if not items:
        return image
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    font = chinese_font()
    for item in items:
        x1, y1, x2, y2 = item["bbox"]
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline="lime", width=2)
        text = f'{item["label"]} {item["cls"]:.2f}'
        x = max(0, min(x1, canvas.width - draw.textlength(text, font=font)))
        draw.text((x, max(0, y1 - 24)), text, font=font, fill="lime", stroke_width=1, stroke_fill="black")
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
