"""Offline checks for the bundled one-class detector and the scoring protocol."""

import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np

from .app import create_app
from .evaluate_pig import matches


class PigDetectorTests(unittest.TestCase):
    def test_model_loads_through_http(self):
        model = Path(__file__).with_name("pig") / "pig.onnx"
        digest = "62855805bb2fff864b5ca92dfe0346cf2e33f40c7391f4ba489acd2a0186a051"
        self.assertEqual(sha256(model.read_bytes()).hexdigest(), digest)
        app = create_app(model)
        self.addCleanup(app.extensions["jobs"].cleanup)
        client = app.test_client()
        self.assertTrue(client.get("/api/status").json["detection"])
        image = cv2.imencode(".png", np.zeros((160, 256, 3), np.uint8))[1].tobytes()
        response = client.post(
            "/api/jobs", data={"mode": "detect", "file": (BytesIO(image), "blank.png")}
        )
        self.assertEqual(response.status_code, 201, response.data)
        self.assertEqual(response.json["frames"], 1)
        self.assertEqual(response.json["mode"], "detect")
        with client.get(response.json["labels_url"]) as labels:
            self.assertEqual(labels.status_code, 200)

    def test_score_duplicates_empty_and_threshold(self):
        truth = np.array([[50.0, 50.0, 40.0, 20.0]])
        full = (0, 0.5, 0.5, 0.4, 0.2, 0.95)
        half = (0, 0.5, 0.5, 0.2, 0.2, 0.8)
        small = (0, 0.5, 0.5, 0.1, 0.1, 0.7)
        self.assertEqual(matches([full, half], truth, 100, 100), 1)
        self.assertEqual(matches([half], truth, 100, 100), 1)
        self.assertEqual(matches([small], truth, 100, 100), 0)
        self.assertEqual(matches([], truth, 100, 100), 0)
        self.assertEqual(matches([full], truth[:0], 100, 100), 0)
