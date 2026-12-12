"""训练、评估和推理共用的分类预处理。"""
import cv2
import numpy as np


def preprocess(image):
    """输入原始 BGR 裁剪图，返回 64×64 的 RGB 浮点图。"""
    light, a, b = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.merge((clahe.apply(light), a, b))
    image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    image = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
