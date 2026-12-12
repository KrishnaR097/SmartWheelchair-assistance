"""
Standalone unit tests for class-aware WheelchairByteTracker.
Tests persistence, multi-object/multi-class separation, empty frames,
temporary disappearance, confidence thresholds, and reset.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import supervision as sv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tracking import WheelchairByteTracker


def make_detections(boxes, class_ids, confidences=None):
    """Create synthetic supervision.Detections."""
    n = len(boxes)
    if n == 0:
        return sv.Detections(
            xyxy=np.empty((0, 4), dtype=np.float32),
            confidence=np.empty((0,), dtype=np.float32),
            class_id=np.empty((0,), dtype=int),
        )
    confs = (
        np.full(n, 0.95, dtype=np.float32)
        if confidences is None
        else np.array(confidences, dtype=np.float32)
    )
    return sv.Detections(
        xyxy=np.array(boxes, dtype=np.float32).reshape(-1, 4),
        confidence=confs,
        class_id=np.array(class_ids, dtype=int),
    )


class TestWheelchairByteTracker(unittest.TestCase):
    def setUp(self):
        self.tracker = WheelchairByteTracker(
            frame_rate=30,
            lost_track_buffer=15,
            track_activation_threshold=0.25,
            minimum_consecutive_frames=1,
            minimum_iou_threshold=0.1,
            high_conf_det_threshold=0.35,
        )

    def test_same_object_retains_id_across_frames(self):
        # Frame 1 spawns the tracklet (tracker_id is -1 / Pending in trackers==2.7.1)
        r1 = self.tracker.update(make_detections([[100, 100, 180, 250]], [0]))
        self.assertEqual(len(r1.tracker_id), 1)
        self.assertEqual(int(r1.tracker_id[0]), -1)

        # Frame 2 confirms the tracklet and assigns a persistent ID >= 1
        r2 = self.tracker.update(make_detections([[105, 102, 185, 252]], [0]))
        tid = int(r2.tracker_id[0])
        self.assertGreaterEqual(tid, 1)

        # Frames 3-5 retain the same ID as the object moves smoothly
        for step in range(2, 5):
            dx = step * 5
            rk = self.tracker.update(
                make_detections([[100 + dx, 100 + step * 2, 180 + dx, 250 + step * 2]], [0])
            )
            self.assertEqual(int(rk.tracker_id[0]), tid)

    def test_two_different_objects_different_ids(self):
        boxes = [[50, 50, 140, 200], [350, 120, 460, 300]]
        self.tracker.update(make_detections(boxes, [0, 1]))
        r2 = self.tracker.update(
            make_detections([[54, 52, 144, 202], [354, 122, 464, 302]], [0, 1])
        )
        self.assertEqual(len(r2.tracker_id), 2)
        self.assertGreaterEqual(r2.tracker_id[0], 1)
        self.assertGreaterEqual(r2.tracker_id[1], 1)
        self.assertNotEqual(r2.tracker_id[0], r2.tracker_id[1])

    def test_multiple_objects_same_class_tracked_independently(self):
        f1 = make_detections(
            [[40, 80, 120, 240], [380, 90, 470, 260]],
            [0, 0],
            [0.45, 0.50],  # Also verifies medium YOLO confidences (0.35-0.59) are tracked
        )
        self.tracker.update(f1)

        f2 = make_detections(
            [[44, 82, 124, 242], [384, 92, 474, 262]],
            [0, 0],
            [0.46, 0.52],
        )
        r2 = self.tracker.update(f2)
        self.assertEqual(len(r2.tracker_id), 2)
        self.assertGreaterEqual(r2.tracker_id[0], 1)
        self.assertGreaterEqual(r2.tracker_id[1], 1)
        self.assertNotEqual(r2.tracker_id[0], r2.tracker_id[1])

        # Swap input order on frame 3; IDs must map back to the correct objects
        f3 = make_detections(
            [[388, 94, 478, 264], [48, 84, 128, 244]],
            [0, 0],
            [0.48, 0.49],
        )
        r3 = self.tracker.update(f3)
        self.assertEqual(int(r3.tracker_id[0]), int(r2.tracker_id[1]))
        self.assertEqual(int(r3.tracker_id[1]), int(r2.tracker_id[0]))

    def test_different_classes_never_associate(self):
        # Confirm a Person (class 0) at a specific box
        self.tracker.update(make_detections([[150, 100, 260, 320]], [0]))
        r2 = self.tracker.update(make_detections([[152, 101, 262, 321]], [0]))
        person_id = int(r2.tracker_id[0])
        self.assertGreaterEqual(person_id, 1)

        # Next frame: a Chair (class 1) appears at the exact same coordinates
        r3 = self.tracker.update(make_detections([[152, 101, 262, 321]], [1]))
        # Must NOT reuse person_id
        self.assertNotEqual(int(r3.tracker_id[0]), person_id)

        r4 = self.tracker.update(make_detections([[154, 102, 264, 322]], [1]))
        chair_id = int(r4.tracker_id[0])
        self.assertGreaterEqual(chair_id, 1)
        self.assertNotEqual(chair_id, person_id)

    def test_empty_detection_frames_do_not_crash(self):
        empty = make_detections([], [])
        r_empty_init = self.tracker.update(empty)
        self.assertEqual(len(r_empty_init), 0)
        self.assertEqual(len(r_empty_init.tracker_id), 0)

        # Also verify sv.Detections.empty() works safely
        r_sv_empty = self.tracker.update(sv.Detections.empty())
        self.assertEqual(len(r_sv_empty), 0)

    def test_temporary_disappearance_preserves_id(self):
        self.tracker.update(make_detections([[100, 100, 200, 260]], [2]))
        r2 = self.tracker.update(make_detections([[102, 101, 202, 261]], [2]))
        confirmed_id = int(r2.tracker_id[0])
        self.assertGreaterEqual(confirmed_id, 1)

        # Object disappears for 2 frames
        self.tracker.update(make_detections([], []))
        self.tracker.update(make_detections([], []))

        # Object reappears near expected position
        r5 = self.tracker.update(make_detections([[106, 103, 206, 263]], [2]))
        self.assertEqual(int(r5.tracker_id[0]), confirmed_id)

    def test_reset_clears_state_and_id_counter(self):
        self.tracker.update(make_detections([[100, 100, 180, 240]], [0]))
        r2 = self.tracker.update(make_detections([[102, 102, 182, 242]], [0]))
        self.assertEqual(int(r2.tracker_id[0]), 1)

        self.tracker.reset()
        self.assertEqual(len(self.tracker.trackers), 0)
        self.assertEqual(len(self.tracker.global_id_map), 0)
        self.assertEqual(self.tracker.next_global_id, 1)

        # After reset, a new sequence starts from ID 1 again
        r_after1 = self.tracker.update(make_detections([[200, 120, 280, 260]], [1]))
        self.assertEqual(int(r_after1.tracker_id[0]), -1)
        r_after2 = self.tracker.update(make_detections([[202, 122, 282, 262]], [1]))
        self.assertEqual(int(r_after2.tracker_id[0]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
