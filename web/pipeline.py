"""One bounded job. Never use client filenames as filesystem paths."""
from contextlib import closing
import subprocess
import zipfile

import cv2
import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, UnidentifiedImageError

from .detector import Detector
from .tracking import Invalid, MAX_FRAMES, Tracker, load_labels


def check_size(w, h):
    if min(w, h) < 2 or max(w, h) > 4096 or w * h > 4_194_304:
        raise Invalid("画面尺寸须在 2 至 4096 像素内，且不超过 419 万像素。")


def frames(source, image, stats):
    if image:
        try:
            with Image.open(source, formats=["PNG", "JPEG"]) as pic:
                check_size(*pic.size)
                if pic.format != ("PNG" if source.suffix == ".png" else "JPEG"):
                    raise Invalid("图片内容与扩展名不符。")
                yield cv2.cvtColor(np.asarray(pic.convert("RGB")), cv2.COLOR_RGB2BGR)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise Invalid("无法解码图片。") from None
        return
    with source.open("rb") as f:
        if f.read(8)[4:] != b"ftyp":
            raise Invalid("请选择带 ftyp 文件头的 MP4。")
    inputs = ["-protocol_whitelist", "file,pipe", "-f", "mov", "-enable_drefs", "0"]
    try:
        with closing(ffmpeg.read_frames(str(source), pix_fmt="bgr24", input_params=inputs,
                                       output_params=["-fps_mode", "passthrough"])) as video:
            meta = next(video, None)
            if not meta or not 1 <= meta.get("fps", 0) <= 120:
                raise Invalid("视频帧率应在 1 至 120 fps 之间。")
            w, h = meta["size"]
            check_size(w, h)
            stats["fps"] = meta["fps"]
            for number, raw in enumerate(video, 1):
                if number > MAX_FRAMES or number * w * h > 2_000_000_000:
                    raise Invalid("视频超过 3600 帧或累计像素上限，请分段上传。")
                yield np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).copy()
    except (OSError, RuntimeError, ValueError) as exc:
        if isinstance(exc, Invalid):
            raise
        raise Invalid("视频解码失败，请检查 MP4 文件。") from None


def process(folder, source, mode, files, model):
    image = source.suffix != ".mp4"
    stats = dict(mode=mode, kind="image" if image else "video", frames=0,
                 boxes=0, empty_frames=0, tracks=0, fps=None)
    labels = load_labels(files, image) if mode == "labels" else {}
    detect = Detector(model) if mode == "detect" else None
    output = folder / ("result.jpg" if image else "result.mp4")
    tracker, writer = Tracker(), None
    try:
        with zipfile.ZipFile(folder / "labels.zip", "w", zipfile.ZIP_DEFLATED) as bundle, \
                closing(frames(source, image, stats)) as stream:
            for number, frame in enumerate(stream, 1):
                boxes = detect(frame) if detect else labels.pop(number, [])
                stats["frames"] = number
                stats["boxes"] += len(boxes)
                stats["empty_frames"] += int(not boxes)
                text = "".join(" ".join(str(x) for x in row) + "\n" for row in boxes)
                bundle.writestr(f"frame_{number}.txt", text)
                tracker.draw(frame, number, boxes)
                if image:
                    success, encoded = cv2.imencode(".jpg", frame)
                    if not success:
                        raise Invalid("图片编码失败。")
                    output.write_bytes(encoded.tobytes())
                else:
                    h, w = frame.shape[:2]
                    if writer is None:
                        writer = ffmpeg.write_frames(
                            str(output), (w, h), pix_fmt_in="bgr24", fps=stats["fps"],
                            codec="libx264", quality=None, macro_block_size=1, ffmpeg_timeout=20,
                            output_params=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                                           "-crf", "19", "-preset", "veryfast", "-movflags", "+faststart"])
                        writer.send(None)
                    writer.send(frame.tobytes())
                    if number % 30 == 0 and output.exists() and output.stat().st_size > 256 * 1024**2:
                        raise Invalid("合成结果超过 256 MiB，请缩短视频。")
    finally:
        if writer is not None:
            writer.close()
    if not stats["frames"] or labels:
        raise Invalid("没有可用画面，或标签帧号超出视频长度。")
    if not image:
        # Verify muxing succeeded; imageio-ffmpeg may not raise on encoder shutdown.
        check = subprocess.run([ffmpeg.get_ffmpeg_exe(), "-v", "error", "-xerror", "-i", str(output),
                                "-map", "0:v:0", "-c", "copy", "-f", "null", "-", "-progress", "pipe:1"],
                               capture_output=True, timeout=30, check=True)
        counts = [int(line[6:]) for line in check.stdout.splitlines() if line.startswith(b"frame=")]
        if not counts or counts[-1] != stats["frames"]:
            raise RuntimeError("incomplete output")
    stats["tracks"] = tracker.count
    return stats
