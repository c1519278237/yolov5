"""YOLO labels and short, one-to-one, class-aware center tracks."""
from collections import deque
from dataclasses import dataclass
import math
from pathlib import PurePosixPath
import re
import stat
import zipfile
import zlib

import cv2


MAX_FRAMES = 3600
MAX_BOXES = 160
MAX_TEXT = 65536
MAX_TOTAL = 8 * 1024 * 1024


class Invalid(ValueError):
    """Only messages safe to return to the local UI."""


def parse_rows(raw):
    try:
        lines = raw.decode("utf-8-sig").splitlines()
    except UnicodeError:
        raise Invalid("标签必须为 UTF-8 文本。") from None
    boxes = []
    for line in lines:
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) not in (5, 6) or not re.fullmatch(r"[0-9]{1,6}", fields[0]):
            raise Invalid("每行应为类别、中心 x、中心 y、宽、高及可选置信度。")
        try:
            values = tuple(map(float, fields[1:]))
        except ValueError:
            raise Invalid("标签含非数字字段。") from None
        if not all(0 <= n <= 1 for n in values) or min(values[2:4]) <= 0:
            raise Invalid("坐标、尺寸和置信度须归一化，宽高须大于零。")
        boxes.append((int(fields[0]), *values))
        if len(boxes) > MAX_BOXES:
            raise Invalid("单帧检测框超过 160 个。")
    return boxes


def load_labels(files, image=False):
    frames = {}
    total = 0
    prefix = None

    def add(name, stream):
        nonlocal total, prefix
        path = PurePosixPath(name.replace(chr(92), "/"))
        if path.is_absolute() or ".." in path.parts or ":" in name or not name.lower().endswith(".txt"):
            raise Invalid("仅接受安全的 TXT 标签路径。")
        match = re.fullmatch(r"(?:(.+)_)?([0-9]{1,8})", path.stem)
        if image:
            number = 1
        elif match:
            number = int(match[2])
            stem = match[1] or ""
            if prefix is not None and stem != prefix:
                raise Invalid("请仅提交同一个视频的标签。")
            prefix = stem
        else:
            raise Invalid("视频标签请命名为 视频名_1.txt 或 1.txt，从 1 开始。")
        if not 1 <= number <= MAX_FRAMES or number in frames:
            raise Invalid("帧号重复或不在 1 到 3600 之间。")
        raw = stream.read(MAX_TEXT + 1)
        total += len(raw)
        if len(raw) > MAX_TEXT or total > MAX_TOTAL:
            raise Invalid("单帧标签限 64 KiB，全部标签限 8 MiB。")
        frames[number] = parse_rows(raw)

    if len(files) == 1 and files[0].filename.lower().endswith(".zip"):
        try:
            with zipfile.ZipFile(files[0].stream) as archive:
                if len(archive.infolist()) > MAX_FRAMES + 8:
                    raise Invalid("压缩包条目过多。")
                for entry in archive.infolist():
                    if entry.is_dir():
                        continue
                    if (entry.file_size > MAX_TEXT or stat.S_ISLNK(entry.external_attr >> 16)
                            or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                            or entry.flag_bits & 1):
                        raise Invalid("标签包只允许普通、未加密的 TXT 文件。")
                    with archive.open(entry) as f:
                        add(entry.filename, f)
        except (zipfile.BadZipFile, RuntimeError, EOFError, UnicodeError, OSError, zlib.error):
            raise Invalid("标签 ZIP 损坏或压缩方式不支持。") from None
    else:
        for file in files:
            add(file.filename, file.stream)
    if not frames:
        raise Invalid("请选择一个标签 ZIP 或逐帧 TXT 文件。")
    return frames


@dataclass
class Track:
    category: int
    last: int
    points: deque


class Tracker:
    """Greedy assignment by distance; no interpolation through missing frames."""

    def __init__(self, max_gap=2, trail=15):
        self.active = {}
        self.count = 0
        self.max_gap = max_gap
        self.trail = trail

    def draw(self, frame, number, boxes):
        height, width = frame.shape[:2]
        centers = [(round(b[1] * (width - 1)), round(b[2] * (height - 1))) for b in boxes]
        self.active = {i: t for i, t in self.active.items() if number - t.last <= self.max_gap + 1}
        limit = max(20, 0.045 * math.hypot(width, height))
        pairs = []
        for tid, track in self.active.items():
            for j, center in enumerate(centers):
                if boxes[j][0] != track.category:
                    continue
                distance = math.dist(center, track.points[-1])
                if distance <= limit * (number - track.last):
                    pairs.append((distance, tid, j))

        used, ids = set(), {}
        for _, tid, j in sorted(pairs):
            if tid not in used and j not in ids:
                ids[j] = tid
                used.add(tid)
        for j, center in enumerate(centers):
            if j not in ids:
                self.count += 1
                ids[j] = self.count
                self.active[self.count] = Track(boxes[j][0], number, deque(maxlen=self.trail + 1))
            tid = ids[j]
            track = self.active[tid]
            if number - track.last > 1:
                track.points.clear()
            track.last = number
            track.points.append(center)
            color = ((94, 235, 137), (109, 201, 255), (255, 166, 164), (243, 230, 90))[(tid - 1) % 4]
            for a, b in zip(track.points, list(track.points)[1:]):
                cv2.line(frame, a, b, color, 3, cv2.LINE_AA)
            cx, cy = center
            dx, dy = round(boxes[j][3] * width / 2), round(boxes[j][4] * height / 2)
            cv2.rectangle(frame, (cx - dx, cy - dy), (cx + dx, cy + dy), color, 2)
            cv2.circle(frame, center, 4, color, -1)
            cv2.putText(frame, f"#{tid}  C{track.category}", (max(0, cx - dx), max(16, cy - dy - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, .52, color, 2, cv2.LINE_AA)
        return [ids[i] for i in range(len(boxes))]
