"""Create a six-second synthetic clip with matching labels, never a real observation."""
from pathlib import Path
import math
import zipfile

import cv2
import imageio_ffmpeg
import numpy as np


def main():
    root = Path("synthetic-example")
    root.mkdir(exist_ok=False)
    writer = imageio_ffmpeg.write_frames(str(root / "sim.mp4"), (960, 540), pix_fmt_in="bgr24",
                                        codec="libx264", fps=20, macro_block_size=1)
    writer.send(None)
    try:
        with zipfile.ZipFile(root / "labels.zip", "x", zipfile.ZIP_DEFLATED) as bundle:
            for i in range(120):
                frame = np.full((540, 960, 3), (50, 32, 15), dtype=np.uint8)
                rows = []
                cv2.putText(frame, "SYNTHETIC BOXES / NOT CAMERA FOOTAGE", (40, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, .85, (211, 216, 226), 2, cv2.LINE_AA)
                for k in range(3):
                    x = 110 + 6 * i if k != 1 else 850 - 6 * i
                    y = 145 + 134 * k + round(21 * math.sin(i / 21 + k))
                    cv2.rectangle(frame, (x - 38, y - 21), (x + 38, y + 21), (115, 88, 60), -1)
                    rows.append(f"0 {x/960:.8f} {y/540:.8f} {76/960:.8f} {42/540:.8f}")
                bundle.writestr(f"sim_{i + 1}.txt", "\n".join(rows) + "\n")
                writer.send(frame.tobytes())
    finally:
        writer.close()
    print(root.resolve())


if __name__ == "__main__":
    main()
