"""
Standalone unit tests for Hybrid YOLO detection (best.pt + yolo11n.pt)
and canonical merging logic.
"""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
from ultralytics import ASSETS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import live_demo


class TestHybridYOLO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = live_demo.get_device()
        cls.custom_model, cls.coco_model, cls.use_hybrid = live_demo.load_yolo_models(PROJECT_ROOT)

    def test_models_loaded(self):
        self.assertIsNotNone(self.custom_model)
        self.assertTrue(self.use_hybrid)
        self.assertIsNotNone(self.coco_model)

    def test_both_models_run_on_test_frame(self):
        sample_path = Path(ASSETS) / "bus.jpg"
        if sample_path.exists():
            frame = cv2.imread(str(sample_path))
        else:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.rectangle(frame, (220, 120), (420, 420), (200, 180, 160), -1)

        self.assertIsNotNone(frame)

        coco_res = self.coco_model.predict(source=frame, conf=0.25, device=self.device, verbose=False)
        custom_res = self.custom_model.predict(source=frame, conf=0.25, device=self.device, verbose=False)
        self.assertGreaterEqual(len(coco_res), 1)
        self.assertGreaterEqual(len(custom_res), 1)

        if sample_path.exists():
            # bus.jpg contains multiple persons detected by COCO yolo11n.pt
            coco_count = sum(len(r.boxes) for r in coco_res)
            self.assertGreater(coco_count, 0)

        merged = live_demo.detect_hybrid_yolo(
            frame,
            self.custom_model,
            self.coco_model,
            self.use_hybrid,
            self.device,
        )
        h, w = frame.shape[:2]
        for det in merged:
            self.assertIn("class_name", det)
            self.assertIn("class_id", det)
            self.assertIn("confidence", det)
            self.assertIn("bounding_box", det)
            self.assertIn("bbox", det)
            self.assertIsInstance(det["class_id"], int)
            x1, y1, x2, y2 = det["bounding_box"]
            self.assertGreater(x2, x1)
            self.assertGreater(y2, y1)
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, w)
            self.assertLessEqual(y2, h)

    def test_merge_deduplication_and_canonical_mapping(self):
        coco_raw = [
            {"raw_name": "person", "confidence": 0.91, "bounding_box": [100, 100, 220, 380]},
            {"raw_name": "chair", "confidence": 0.80, "bounding_box": [320, 220, 440, 390]},
        ]
        custom_raw = [
            # Overlapping Stair over Person must NOT overwrite Person
            {"raw_name": "Stair", "confidence": 0.75, "bounding_box": [105, 105, 215, 375]},
            # Overlapping Door over Chair with conf >= 0.45 upgrades label to Door
            {"raw_name": "Door", "confidence": 0.72, "bounding_box": [322, 222, 438, 388]},
            # False Stair near ceiling (y1 < 0.35 * 480 = 168) is filtered
            {"raw_name": "Stair", "confidence": 0.65, "bounding_box": [480, 40, 580, 140]},
            # Valid distinct custom Vehicle detection is preserved
            {"raw_name": "Vehicle", "confidence": 0.88, "bounding_box": [480, 250, 610, 410]},
        ]
        merged = live_demo.merge_hybrid_detections(coco_raw, custom_raw, frame_height=480)
        names = [d["class_name"] for d in merged]
        self.assertEqual(names, ["Person", "Door", "Vehicle"])
        self.assertEqual(
            [d["class_id"] for d in merged],
            [
                live_demo.CANONICAL_CLASS_IDS["Person"],
                live_demo.CANONICAL_CLASS_IDS["Door"],
                live_demo.CANONICAL_CLASS_IDS["Vehicle"],
            ],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
