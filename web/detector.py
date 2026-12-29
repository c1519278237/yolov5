"""Only explicit local YOLOv5 ONNX exports (raw xywh, objectness, class scores)."""
from pathlib import Path
import cv2
import numpy as np

from .tracking import Invalid, MAX_BOXES


def configured(path):
    return bool(path and Path(path).suffix.lower() == ".onnx" and Path(path).is_file())


def decode(rows, width, height, ratio, left, top):
    if rows.ndim != 3 or rows.shape[0] != 1 or not 6 <= rows.shape[2] <= 1024:
        raise Invalid("模型应输出 YOLOv5 原始张量 [1, N, 5 + 类别数]。")
    candidates = {}
    for row in rows[0][rows[0, :, 4] >= .25]:
        category = int(np.argmax(row[5:]))
        score = float(row[4] * row[5 + category])
        if not .25 <= score <= 1 or not np.isfinite(row[:4]).all():
            continue
        x, y, w, h = map(float, row[:4])
        x1 = max(0., (x - w / 2 - left) / ratio)
        y1 = max(0., (y - h / 2 - top) / ratio)
        x2 = min(width, (x + w / 2 - left) / ratio)
        y2 = min(height, (y + h / 2 - top) / ratio)
        if x2 > x1 and y2 > y1:
            candidates.setdefault(category, []).append(([x1, y1, x2 - x1, y2 - y1], score))
    boxes = []
    for category, group in candidates.items():
        rects, scores = zip(*group)
        indices = cv2.dnn.NMSBoxes(list(rects), list(scores), 0., .45)
        for i in np.asarray(indices).flatten():
            x, y, w, h = rects[i]
            boxes.append((category, (x + w / 2) / width, (y + h / 2) / height,
                          w / width, h / height, scores[i]))
    return sorted(boxes, key=lambda b: -b[-1])[:MAX_BOXES]


class Detector:
    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(str(path))

    def __call__(self, frame):
        height, width = frame.shape[:2]
        ratio = 640 / max(width, height)
        w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
        left, top = (640 - w) // 2, (640 - h) // 2
        padded = np.full((640, 640, 3), 114, np.uint8)
        padded[top:top + h, left:left + w] = cv2.resize(frame, (w, h))
        self.net.setInput(cv2.dnn.blobFromImage(padded, 1 / 255., swapRB=True))
        return decode(self.net.forward(), width, height, ratio, left, top)
