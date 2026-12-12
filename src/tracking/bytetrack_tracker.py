
"""
Class-aware ByteTrack module
Smart Wheelchair Navigation Assistance Project

Works on Windows, macOS and Linux.

Input:
    supervision.Detections

Output:
    supervision.Detections with globally unique tracker IDs.
"""

import numpy as np
import supervision as sv

from trackers import ByteTrackTracker


class WheelchairByteTracker:

    def __init__(
        self,
        frame_rate=30,
        lost_track_buffer=30,
        track_activation_threshold=0.25,
        minimum_consecutive_frames=1,
        minimum_iou_threshold=0.1,
        high_conf_det_threshold=None,
    ):
        self.frame_rate = frame_rate
        self.lost_track_buffer = lost_track_buffer
        self.track_activation_threshold = track_activation_threshold
        self.minimum_consecutive_frames = minimum_consecutive_frames
        self.minimum_iou_threshold = minimum_iou_threshold
        # Align two-stage ByteTrack split with activation threshold unless overridden,
        # so valid YOLO detections (e.g., 0.35-0.59) can spawn tracks.
        self.high_conf_det_threshold = (
            float(track_activation_threshold)
            if high_conf_det_threshold is None
            else float(high_conf_det_threshold)
        )

        # One tracker per object class
        self.trackers = {}

        # Convert local tracker IDs into globally unique IDs
        self.global_id_map = {}
        self.next_global_id = 1

    def _create_tracker(self):
        return ByteTrackTracker(
            frame_rate=self.frame_rate,
            lost_track_buffer=self.lost_track_buffer,
            track_activation_threshold=self.track_activation_threshold,
            minimum_consecutive_frames=self.minimum_consecutive_frames,
            minimum_iou_threshold=self.minimum_iou_threshold,
            high_conf_det_threshold=self.high_conf_det_threshold,
        )

    def _get_global_id(self, class_id, local_id):
        key = (class_id, local_id)

        if key not in self.global_id_map:
            self.global_id_map[key] = self.next_global_id
            self.next_global_id += 1

        return self.global_id_map[key]

    def update(self, detections):
        """
        Process detections from one video frame.

        Args:
            detections: supervision.Detections

        Returns:
            supervision.Detections with tracker_id values.
            Untracked detections receive ID -1.
        """

        if not isinstance(detections, sv.Detections):
            raise TypeError(
                "Expected a supervision.Detections object."
            )

        count = len(detections)

        if detections.class_id is None:
            if count > 0:
                raise ValueError(
                    "Detections must contain class_id values."
                )
            class_ids = np.empty((0,), dtype=int)
        else:
            class_ids = detections.class_id.astype(int)

        # -1 means no confirmed track assigned
        output_ids = np.full(count, -1, dtype=int)

        # Update every existing class tracker, including classes
        # that have no detections in the current frame.
        classes_to_update = set(self.trackers.keys())
        classes_to_update.update(class_ids.tolist())

        for class_id in sorted(classes_to_update):

            if class_id not in self.trackers:
                self.trackers[class_id] = self._create_tracker()

            tracker = self.trackers[class_id]

            # Original detection indices for this class
            indices = np.flatnonzero(class_ids == class_id)

            if len(indices) > 0:
                class_detections = detections[indices]

            else:
                # Empty frame for this class
                class_detections = sv.Detections(
                    xyxy=np.empty((0, 4), dtype=np.float32),
                    confidence=np.empty((0,), dtype=np.float32),
                    class_id=np.empty((0,), dtype=int),
                )

            # Store original indices so tracker output can be
            # mapped back even if its output order changes.
            class_detections.data["input_index"] = indices.copy()

            tracked = tracker.update(class_detections)

            if len(tracked) == 0:
                continue

            if tracked.tracker_id is None:
                continue

            original_indices = tracked.data["input_index"]

            for original_index, local_id in zip(
                original_indices,
                tracked.tracker_id,
            ):
                local_id = int(local_id)

                if local_id < 0:
                    continue

                global_id = self._get_global_id(
                    class_id,
                    local_id,
                )

                output_ids[int(original_index)] = global_id

        # Return the original detections with assigned track IDs.
        return sv.Detections(
            xyxy=detections.xyxy.copy(),
            confidence=(
                None if detections.confidence is None
                else detections.confidence.copy()
            ),
            class_id=class_ids.copy(),
            tracker_id=output_ids,
            mask=detections.mask,
            data={
                key: value.copy() if hasattr(value, "copy") else value
                for key, value in detections.data.items()
            },
            metadata=detections.metadata,
        )

    def reset(self):
        """Reset trackers when starting a new video or session."""

        self.trackers.clear()
        self.global_id_map.clear()
        self.next_global_id = 1
