"""视频间隔检测、光流跟踪和多帧分类融合。"""
import cv2
import numpy as np

from pipeline.recognizer import draw_results

DETECT_INTERVAL = 3
TRACK_GRID = np.array([(x, y) for y in (0.2, 0.5, 0.8) for x in (0.2, 0.5, 0.8)], np.float32)


def track_boxes(previous, current, boxes):
    """用框内九个采样点的位移中值更新原框，返回成功跟踪的下标。"""
    sizes = boxes[:, 2:4] - boxes[:, :2]
    points = boxes[:, None, :2] + sizes[:, None, :] * TRACK_GRID
    moved, status, error = cv2.calcOpticalFlowPyrLK(
        previous, current, points.reshape(-1, 1, 2), None, winSize=(15, 15), maxLevel=3
    )
    valid = ((status == 1) & (error < 25)).reshape(len(boxes), -1)
    shifts = moved.reshape(points.shape) - points
    h, w = current.shape
    kept = []
    for i, mask in enumerate(valid):
        if mask.sum() < 5:
            continue
        dx, dy = np.median(shifts[i, mask], axis=0)
        x1, y1, x2, y2 = boxes[i, :4]
        left, right = np.clip([x1 + dx, x2 + dx], 0, w)
        top, bottom = np.clip([y1 + dy, y2 + dy], 0, h)
        if left < right and top < bottom:
            boxes[i, :4] = left, top, right, bottom
            kept.append(i)
    return kept


def fuse_probabilities(boxes, probs, tracked, history):
    """按检测置信度从高到低匹配，每个历史框最多分给一个新框。"""
    sizes = tracked[:, 2:4] - tracked[:, :2]
    areas = sizes[:, 0] * sizes[:, 1]
    available = np.ones(len(tracked), dtype=bool)
    for i, box in enumerate(boxes):
        start = np.maximum(tracked[:, :2], box[:2])
        end = np.minimum(tracked[:, 2:4], box[2:4])
        overlap = np.maximum(end - start, 0).prod(axis=1)
        area = (box[2] - box[0]) * (box[3] - box[1])
        iou = overlap / (areas + area - overlap)
        iou[~available] = 0
        j = iou.argmax()
        if iou[j] >= 0.3:
            probs[i] = 0.6 * history[j] + 0.4 * probs[i]
            available[j] = False


class VideoRecognizer:
    """每段视频单独保存跟踪状态，模型由界面复用。"""

    def __init__(self, recognizer, conf):
        self.model = recognizer
        self.conf = conf
        self.previous = None
        self.boxes = np.empty((0, 5), dtype=np.float32)
        self.probs = None
        self.remaining = 0

    def run(self, frame):
        # 空画面没有目标可跟踪，直接保留原帧，等到下一次检测。
        if self.remaining and not len(self.boxes):
            self.remaining -= 1
            return frame, []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kept = track_boxes(self.previous, gray, self.boxes) if len(self.boxes) else []
        self.previous = gray

        # 只在获得新检测结果时融合分类概率。跟踪失败时提前重检。
        if self.remaining == 0 or len(kept) < len(self.boxes):
            boxes = self.model.detect(frame, self.conf, imgsz=self.model.video_imgsz)
            probs = self.model.class_probabilities(frame, boxes)
            if kept:
                fuse_probabilities(boxes, probs, self.boxes[kept], self.probs[kept])
            self.boxes, self.probs = boxes, probs
            self.remaining = DETECT_INTERVAL

        self.remaining -= 1
        items = self.model.results(self.boxes, self.probs)
        return draw_results(frame, items), items


def process_video(path, out_path, recognizer, conf, on_progress):
    """返回预览帧、该帧的识别结果和处理的总帧数。"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频 {path}")

    writer = cv2.VideoWriter()
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not writer.open(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size):
            raise OSError(f"无法写入视频 {out_path}")

        # 没有单独视频尺寸的预设沿用逐帧识别。
        video = VideoRecognizer(recognizer, conf) if recognizer.video_imgsz else None
        frames = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1
            out, items = video.run(frame) if video else recognizer.run(frame, conf)
            writer.write(out)
            # 取最后一次检测到标志的帧。全程没有标志时保留第一帧。
            if frames == 1 or items:
                preview, results = out, items
            if frames % 25 == 0:
                on_progress(frames, total)

        if not frames:
            raise ValueError("视频中没有可读取的帧")
        return preview, results, frames
    finally:
        cap.release()
        writer.release()
