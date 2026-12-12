"""
Standalone unit tests for Depth Anything V2 Metric Indoor Small loading,
inference, dimension checks, invalid depth handling, and distance estimation.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import live_demo


class TestDepthEstimation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = live_demo.get_device()
        cls.processor, cls.model = live_demo.load_depth_model(cls.device)

    def test_depth_model_loads_and_infers_valid_map(self):
        # Synthetic 480x640 BGR frame with vertical gradient
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        gradient = np.linspace(40, 220, 480, dtype=np.uint8)[:, None]
        frame[:, :, :] = gradient[:, :, None]

        worker = live_demo.AsyncDepthEstimator(self.model, self.processor, self.device)
        try:
            worker.submit_frame(frame, frame_id=1)
            depth_map = None
            for _ in range(100):
                depth_map = worker.get_depth_map(expected_shape=frame.shape[:2])
                if depth_map is not None:
                    break
                import time
                time.sleep(0.05)

            self.assertIsNotNone(depth_map, "AsyncDepthEstimator did not produce a depth map in time.")
            self.assertEqual(depth_map.shape, (480, 640))
            self.assertTrue(np.any(np.isfinite(depth_map) & (depth_map > 0.0)))

            # Mismatched expected dimensions must be rejected safely
            self.assertIsNone(worker.get_depth_map(expected_shape=(720, 1280)))
        finally:
            worker.stop()
            self.assertFalse(worker.thread.is_alive())

    def test_central_region_median_ignores_background_edges(self):
        depth_map = np.full((480, 640), 10.0, dtype=np.float32)  # 10m background
        # Foreground object in central region of box [220, 140, 420, 340] at 3.0 m
        depth_map[200:280, 290:350] = 3.0

        raw_cm = live_demo.get_raw_box_depth_cm(depth_map, [220, 140, 420, 340])
        self.assertIsNotNone(raw_cm)
        self.assertAlmostEqual(raw_cm, 300.0, delta=5.0)

        dist_cm = live_demo.calibrate_distance_cm(raw_cm)
        expected = max(5.0, live_demo.DEPTH_SLOPE * raw_cm + live_demo.DEPTH_OFFSET_CM)
        self.assertAlmostEqual(dist_cm, expected, places=3)

    def test_invalid_depth_and_edge_boxes_handled_safely(self):
        # None / wrong shape / NaN / negative depth maps
        self.assertIsNone(live_demo.get_raw_box_depth_cm(None, [10, 10, 100, 100]))
        self.assertIsNone(live_demo.get_raw_box_depth_cm(np.zeros((10,), dtype=np.float32), [0, 0, 5, 5]))

        nan_map = np.full((480, 640), np.nan, dtype=np.float32)
        self.assertIsNone(live_demo.get_raw_box_depth_cm(nan_map, [100, 100, 200, 200]))

        neg_map = np.full((480, 640), -1.0, dtype=np.float32)
        self.assertIsNone(live_demo.get_raw_box_depth_cm(neg_map, [100, 100, 200, 200]))

        # Empty/degenerate box and cropped edge box
        valid_map = np.full((480, 640), 2.5, dtype=np.float32)
        self.assertIsNone(live_demo.get_raw_box_depth_cm(valid_map, [100, 100, 100, 200]))
        edge_raw = live_demo.get_raw_box_depth_cm(valid_map, [-10, 50, 60, 300])
        self.assertIsNotNone(edge_raw)
        self.assertGreater(edge_raw, 250.0)  # Radial correction applies off-axis

    def test_attach_distances_empty_detections(self):
        valid_map = np.full((480, 640), 2.0, dtype=np.float32)
        result = live_demo.attach_distances([], valid_map)
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
