"""Offline detector checks. Report frame-level box matches, not identity accuracy."""

import argparse
import json
import zipfile
from contextlib import closing

import cv2
import imageio_ffmpeg
import numpy as np

from .detector import Detector
from .train_pig import sequence

SPLITS = {"temporal": (1, 81, 149), "other_pen": (6, 1, 292)}


def matches(boxes, truth, width, height):
    """Confidence ordered one-to-one assignment with IoU >= 0.50, centre xywh."""
    available = np.ones(len(truth), dtype=bool)
    tp = 0
    for box in sorted(boxes, key=lambda b: -b[5]):
        if not available.any():
            break
        pred = np.array(box[1:5]) * [width, height, width, height]
        lo = np.maximum(truth[:, :2] - truth[:, 2:] / 2, pred[:2] - pred[2:] / 2)
        hi = np.minimum(truth[:, :2] + truth[:, 2:] / 2, pred[:2] + pred[2:] / 2)
        area = np.maximum(hi - lo, 0).prod(axis=1)
        iou = area / (truth[:, 2:].prod(axis=1) + pred[2:].prod() - area)
        iou[~available] = 0.0
        best = iou.argmax()
        if iou[best] >= 0.50:
            available[best] = False
            tp += 1
    return tp


def evaluate(model, split, labels=None):
    seq, start, end = SPLITS[split]
    detected = expected = tp = 0
    if labels and len(labels.namelist()) != end - start + 1:
        raise ValueError("Label count does not match the chosen sequence")
    for index, (frame, truth) in enumerate(sequence(seq, start, end), 1):
        if labels:
            from .tracking import parse_rows

            boxes = parse_rows(labels.read(f"frame_{index}.txt"))
        else:
            boxes = model(frame)
        detected += len(boxes)
        expected += len(truth)
        tp += matches(boxes, truth, frame.shape[1], frame.shape[0])
    return {
        "split": split,
        "frames": end - start + 1,
        "gt": expected,
        "predicted": detected,
        "tp": tp,
        "fp": detected - tp,
        "fn": expected - tp,
        "precision": tp / max(1, detected),
        "recall": tp / max(1, expected),
    }


def clip():
    # Encode held-out frames only. No GT or predictions are drawn on the input.
    with closing(
        imageio_ffmpeg.write_frames(
            "PigTrack-0001-081-149.mp4",
            (1280, 800),
            fps=10,
            pix_fmt_in="bgr24",
            codec="libx264",
            quality=None,
            output_params=["-crf", "16"],
        )
    ) as writer:
        writer.send(None)
        for frame, _ in sequence(*SPLITS["temporal"]):
            writer.send(frame.tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="pig.onnx")
    parser.add_argument("--split", choices=SPLITS, default="temporal")
    parser.add_argument("--labels", help="Measure the locally exported ZIP instead of inferring")
    parser.add_argument("--clip", action="store_true", help="Also encode the temporal split")
    args = parser.parse_args()
    cv2.setNumThreads(4)
    if args.clip:
        clip()
    if args.labels:
        with zipfile.ZipFile(args.labels) as labels:
            metrics = evaluate(None, args.split, labels)
    else:
        metrics = evaluate(Detector(args.model), args.split)
    print(json.dumps(metrics))
