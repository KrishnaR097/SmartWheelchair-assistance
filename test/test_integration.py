"""
End-to-end integration tests for:
Hybrid YOLO -> ByteTrack -> Depth Anything V2 -> Distance -> 3-Zone Navigation.
"""

import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np
from ultralytics import ASSETS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import live_demo
from src.tracking import WheelchairByteTracker


class TestEndToEndIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = live_demo.get_device()
        cls.custom_model, cls.coco_model, cls.use_hybrid = live_demo.load_yolo_models(PROJECT_ROOT)
        cls.depth_processor, cls.depth_model = live_demo.load_depth_model(cls.device)

    def test_yolo_bytetrack_depth_navigation_sequence(self):
        sample_path = Path(ASSETS) / "zidane.jpg"
        if sample_path.exists():
            base_frame = cv2.resize(cv2.imread(str(sample_path)), (640, 480))
        else:
            base_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        tracker = WheelchairByteTracker(
            frame_rate=30,
            lost_track_buffer=30,
            track_activation_threshold=0.25,
            minimum_consecutive_frames=1,
            minimum_iou_threshold=0.1,
            high_conf_det_threshold=0.35,
        )
        depth_worker = live_demo.AsyncDepthEstimator(self.depth_model, self.depth_processor, self.device)

        try:
            # Submit frame to depth worker and wait for one real depth map
            depth_worker.submit_frame(base_frame, frame_id=1)
            depth_map = None
            for _ in range(100):
                depth_map = depth_worker.get_depth_map(expected_shape=base_frame.shape[:2])
                if depth_map is not None:
                    break
                time.sleep(0.05)
            self.assertIsNotNone(depth_map)

            # Simulate 3 consecutive frames with slight horizontal shift
            dets_by_frame = []
            for idx in range(3):
                shifted = np.roll(base_frame, shift=idx * 3, axis=1)
                dets, potholes, nav_state = live_demo.process_frame(
                    frame=shifted,
                    custom_model=self.custom_model,
                    coco_model=self.coco_model,
                    use_hybrid=self.use_hybrid,
                    device=self.device,
                    tracker=tracker,
                    depth_map=depth_map,
                )
                # Render overlay on a copy to verify visualization never crashes
                vis = shifted.copy()
                live_demo.draw_frame_overlay(vis, dets, potholes, nav_state, fps=15.0)
                self.assertEqual(vis.shape, (480, 640, 3))
                self.assertIn("decision_text", nav_state)
                dets_by_frame.append(dets)

            # Verify required fields on all detections
            for det in dets_by_frame[-1]:
                for key in (
                    "class_name",
                    "class_id",
                    "confidence",
                    "bounding_box",
                    "bbox",
                    "track_id",
                    "raw_depth",
                    "estimated_distance_cm",
                ):
                    self.assertIn(key, det)
                self.assertIsNotNone(det["raw_depth"])
                self.assertIsNotNone(det["estimated_distance_cm"])
                self.assertGreaterEqual(det["track_id"], 1)
        finally:
            depth_worker.stop()
            self.assertFalse(depth_worker.thread.is_alive())

    def test_track_ids_and_distances_stay_aligned_with_detection_order(self):
        tracker = WheelchairByteTracker(
            frame_rate=30,
            lost_track_buffer=15,
            track_activation_threshold=0.25,
            minimum_consecutive_frames=1,
            high_conf_det_threshold=0.35,
        )

        depth_map = np.full((480, 640), 5.0, dtype=np.float32)
        # Left Person close (1.5 m), Right Chair farther (4.0 m)
        depth_map[100:380, 40:160] = 1.5
        depth_map[180:400, 460:590] = 4.0

        frame1 = [
            live_demo.make_detection("Person", 0.90, [40, 100, 160, 380]),
            live_demo.make_detection("Chair", 0.85, [460, 180, 590, 400]),
        ]
        live_demo.track_detections(tracker, frame1)
        self.assertEqual([d["track_id"] for d in frame1], [-1, -1])

        # Frame 2 in same order
        frame2 = [
            live_demo.make_detection("Person", 0.91, [42, 101, 162, 381]),
            live_demo.make_detection("Chair", 0.86, [462, 181, 592, 401]),
        ]
        live_demo.track_detections(tracker, frame2)
        live_demo.attach_distances(frame2, depth_map)
        person_id = frame2[0]["track_id"]
        chair_id = frame2[1]["track_id"]
        self.assertGreaterEqual(person_id, 1)
        self.assertGreaterEqual(chair_id, 1)
        self.assertNotEqual(person_id, chair_id)
        self.assertLess(frame2[0]["estimated_distance_cm"], frame2[1]["estimated_distance_cm"])

        # Frame 3 with reversed detection order: IDs and distances must follow each object
        frame3 = [
            live_demo.make_detection("Chair", 0.87, [464, 182, 594, 402]),
            live_demo.make_detection("Person", 0.92, [44, 102, 164, 382]),
        ]
        live_demo.track_detections(tracker, frame3)
        live_demo.attach_distances(frame3, depth_map)
        self.assertEqual(frame3[0]["track_id"], chair_id)
        self.assertEqual(frame3[1]["track_id"], person_id)
        self.assertGreater(frame3[0]["estimated_distance_cm"], frame3[1]["estimated_distance_cm"])

    def test_missing_depth_is_never_treated_as_safe_distance(self):
        # Obstacle in Center zone with missing depth (None)
        center_det = live_demo.make_detection("Person", 0.90, [250, 120, 390, 400])
        live_demo.attach_distances([center_det], None)
        self.assertIsNone(center_det["raw_depth"])
        self.assertIsNone(center_det["estimated_distance_cm"])

        nav = live_demo.evaluate_navigation(
            detections=[center_det],
            potholes=[],
            frame_width=640,
            locked_random_side=None,
        )
        self.assertTrue(nav["center_unknown"])
        self.assertIn("STOP", nav["decision_text"])
        self.assertIn("DISTANCE UNAVAILABLE", nav["decision_text"])
        self.assertNotIn("PROCEED STRAIGHT", nav["decision_text"])

        # Obstacle on Left with unknown depth + close obstacle in Center -> must NOT steer Left
        left_unknown_det = live_demo.make_detection("Chair", 0.80, [10, 200, 130, 420])
        center_close_det = live_demo.make_detection("Person", 0.92, [250, 120, 390, 400])
        center_close_det["estimated_distance_cm"] = 90.0
        nav2 = live_demo.evaluate_navigation(
            detections=[left_unknown_det, center_close_det],
            potholes=[],
            frame_width=640,
            locked_random_side=None,
        )
        self.assertTrue(nav2["left_unknown"])
        self.assertIn("STEER RIGHT", nav2["decision_text"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
