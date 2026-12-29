"""Regression checks with synthetic pixels only. No trained weights or network."""
from io import BytesIO
import os
from pathlib import Path
import unittest
import zipfile

import cv2
import imageio_ffmpeg
import numpy as np

from web.app import create_app
from web.detector import decode
from web.tracking import Invalid, Tracker, parse_rows


def archive(entries):
    stream = BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as zipped:
        for name, payload in entries:
            zipped.writestr(name, payload)
    stream.seek(0)
    return stream, "frames.zip"


def image():
    return BytesIO(cv2.imencode(".png", np.zeros((64, 96, 3), np.uint8))[1].tobytes()), "../../photo.png"


def clip(folder):
    path = folder / "clip.mp4"
    writer = imageio_ffmpeg.write_frames(str(path), (96, 64), fps=12, codec="libx264")
    writer.send(None)
    try:
        for _ in range(6):
            writer.send(bytes(96 * 64 * 3))
    finally:
        writer.close()
    data = path.read_bytes()
    path.unlink()
    return BytesIO(data), "sample.mp4"


ROW = b"0 0.5 0.5 0.1 0.2 0.88"


class TrackingTest(unittest.TestCase):
    def test_bad_rows(self):
        for raw in [b"0 nan 0 1 1", b"-1 0 0 1 1", b"0 0 0 0 1", b"0 0 0 1 1 1.01",
                    b"1 a b c d", b"0 .5 .5 .1 .2 1 2", b"\xff"]:
            with self.subTest(raw=raw), self.assertRaises(Invalid):
                parse_rows(raw)

    def test_one_to_one_and_class(self):
        t = Tracker()
        frame = np.zeros((80, 100, 3), np.uint8)
        boxes = parse_rows(ROW)
        self.assertEqual([1], t.draw(frame, 1, boxes))
        self.assertEqual([1, 2], t.draw(frame, 2, boxes * 2))
        self.assertEqual([3], t.draw(frame, 3, [(1, .5, .5, .1, .2)]))
        self.assertEqual([4], t.draw(frame, 4, [(1, 1, 1, .1, .2)]))

    def test_gap_expiry_and_finite_trails(self):
        t = Tracker()
        frame = np.zeros((80, 100, 3), np.uint8)
        for n in range(1, 25):
            t.draw(frame, n, parse_rows(ROW))
        self.assertEqual(16, len(t.active[1].points))
        t.draw(frame, 25, [])
        self.assertEqual([1], t.draw(frame, 26, parse_rows(ROW)))
        self.assertEqual(1, len(t.active[1].points))
        for n in range(27, 30):
            t.draw(frame, n, [])
        self.assertEqual([2], t.draw(frame, 30, parse_rows(ROW)))

    def test_onnx_postprocessing(self):
        rows = np.array([[[320, 320, 320, 160, .90, .9, .1], [320, 320, 320, 160, .6, .9, .1],
                          [320, 320, 320, 160, .8, .1, .9], [320, 320, 320, 160, .1, .2, .3]]])
        result = decode(rows, 640, 320, 1, 0, 160)
        self.assertEqual([0, 1], [b[0] for b in result])
        self.assertEqual((.5, .5, .5, .5), result[0][1:5])
        with self.assertRaises(Invalid):
            decode(rows[0], 640, 320, 1, 0, 160)


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.client = self.app.test_client()
        store = self.app.extensions["jobs"]
        self.root = Path(store.name)
        self.addCleanup(store.cleanup)

    def upload(self, media, labels, endpoint="/api/jobs"):
        return self.client.post(endpoint, data=dict(file=media, mode="labels", labels=labels))

    def test_replay_and_download(self):
        source = clip(self.root)
        labels = archive([(f"output/sample_{i}.txt", ROW) for i in (2, 3, 5)])
        response = self.upload(source, labels)
        self.assertEqual(201, response.status_code, response.json)
        info = response.json
        self.assertEqual((6, 12, 3, 3, 1), tuple(info[k] for k in ("frames", "fps", "boxes", "empty_frames", "tracks")))
        with self.client.get(info["preview_url"], headers={"Range": "bytes=0-15"}) as preview:
            self.assertEqual(206, preview.status_code)
            self.assertEqual(16, len(preview.data))
            self.assertEqual(b"ftyp", preview.data[4:8])
        with self.client.get(info["labels_url"]) as labels:
            with zipfile.ZipFile(BytesIO(labels.data)) as z:
                self.assertEqual(6, len(z.namelist()))
                self.assertEqual(b"", z.read("frame_1.txt"))
                self.assertEqual(parse_rows(ROW), parse_rows(z.read("frame_2.txt")))
        with self.client.get(info["download_url"]) as download:
            self.assertIn("attachment", download.headers["Content-Disposition"])
        self.assertEqual(204, self.client.delete("/api/jobs/" + info["id"]).status_code)
        self.assertEqual(404, self.client.get(info["preview_url"]).status_code)

    def test_legacy_image_and_expiry(self):
        result = self.upload(image(), (BytesIO(ROW), "photo.txt"), "/upload")
        self.assertEqual(200, result.status_code)
        ident = result.get_data(as_text=True)
        self.assertRegex(ident, "^[0-9a-f]{32}$")
        with self.client.get("/video?path=" + ident) as preview:
            self.assertEqual("image/jpeg", preview.mimetype)
            self.assertNotEqual(0, len(preview.data))
        self.assertFalse((self.root / ident / "input.png").exists())
        os.utime(self.root / ident, (0, 0))
        self.assertEqual(404, self.client.get("/image?path=" + ident).status_code)

    def test_local_policy_and_missing_model(self):
        for headers in ({"Origin": "https://example.invalid"}, {"Host": "external.invalid"}):
            self.assertEqual(403, self.client.get("/api/status", headers=headers).status_code)
        self.assertEqual(403, self.client.get("/", environ_overrides={"REMOTE_ADDR":"192.0.2.5"}).status_code)
        self.assertEqual(404, self.client.get("/video?path=../../README.md").status_code)
        self.assertEqual(503, self.client.post("/api/jobs", data={"file": image()}).status_code)
        self.assertEqual(400, self.client.post("/api/jobs").status_code)
        self.assertFalse(list(self.root.iterdir()))

    def test_invalid_input_never_leaves_files(self):
        for labels in [archive([("../escape.txt", ROW)]), archive([("a.txt", ROW), ("b.txt", ROW)]),
                       archive([("bad.txt", b"X" * 65537)]), (BytesIO(b"no zip"), "bad.zip")]:
            self.assertEqual(400, self.upload(image(), labels).status_code)
        for name in ("bad.png", "bad.mp4", "bad.html"):
            response = self.upload((BytesIO(b"not a video"), name), (BytesIO(ROW), "1.txt"))
            self.assertEqual(400, response.status_code)
        for names in [("a_01.txt", "a_1.txt"), ("a_01.txt", "b_02.txt"), ("a_0.txt", "a_1.txt"),
                      ("a_1.txt", "a_7.txt")]:
            response = self.upload(clip(self.root), [(BytesIO(ROW), n) for n in names])
            self.assertEqual(400, response.status_code)
        self.assertFalse(list(self.root.iterdir()))

    def test_synthetic_onnx_network(self):
        # A locally constructed, input-independent box exercises the DNN contract,
        # not YOLOv5 accuracy. No serialized third-party model is opened.
        try:
            from onnx import TensorProto as T, helper as oh, numpy_helper as nh
        except ImportError:
            self.skipTest("install onnx to exercise the optional network fixture")
        weights = np.zeros((6, 3, 1, 1), np.float32)
        bias = np.array([320, 320, 128, 128, 1, 1], np.float32)
        tensors = [nh.from_array(weights, "W"), nh.from_array(bias, "B"),
                   nh.from_array(np.array([1, 1, 6], np.int64), "shape")]
        nodes = [oh.make_node("GlobalAveragePool", ["input"], ["pool"]),
                 oh.make_node("Conv", ["pool", "W", "B"], ["box"], kernel_shape=[1, 1]),
                 oh.make_node("Reshape", ["box", "shape"], ["output"])]
        graph = oh.make_graph(nodes, "fixture",
                              [oh.make_tensor_value_info("input", T.FLOAT, [1, 3, 640, 640])],
                              [oh.make_tensor_value_info("output", T.FLOAT, [1, 1, 6])], tensors)
        model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 12)], ir_version=7)
        path = self.root / "fixture.onnx"
        path.write_bytes(model.SerializeToString())
        app = create_app(path)
        self.addCleanup(app.extensions["jobs"].cleanup)
        c = app.test_client()
        res = c.post("/api/jobs", data=dict(file=clip(self.root), mode="detect"))
        self.assertEqual(201, res.status_code, res.json)
        self.assertEqual((6, 6, 1), tuple(res.json[k] for k in ("frames", "boxes", "tracks")))
        with c.get(res.json["labels_url"]) as labels:
            replay = self.upload(clip(self.root), (BytesIO(labels.data), "generated.zip"))
        self.assertEqual(201, replay.status_code)
        self.assertEqual(6, replay.json["boxes"])

    def test_empty_detections_are_valid(self):
        result = self.upload(image(), (BytesIO(b""), "photo.txt"))
        self.assertEqual(201, result.status_code)
        self.assertEqual(0, result.json["boxes"])
        self.assertEqual(1, result.json["empty_frames"])


if __name__ == "__main__":
    unittest.main()
