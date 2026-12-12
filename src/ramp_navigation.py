from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


class RampNavigator:
    """
    Terrain & Ramp Navigator for ramp_yolo11n_results/weights/best.pt:
    Classes: boundary, crack, drivable_area, drivable_road, elevator, road, slope, stair
    """

    TRAVERSABLE_RAMP_CLASSES = {"slope", "drivable_area", "drivable_road", "road"}
    HAZARD_TERRAIN_CLASSES = {"crack", "boundary", "stair"}
    TARGET_CLASSES = {"elevator"}

    def __init__(
        self,
        project_dir: str | Path,
        conf_thresh: float = 0.40,
        approach_slow_cm: float = 180.0,
        traverse_cm: float = 60.0,
        align_tolerance_ratio: float = 0.14,
    ):
        base = Path(project_dir)
        candidates = [
            base / "ramp_yolo11n_results" / "weights" / "best.pt",
            base / "ramp_best.pt",
        ]
        self.weights_path = next((p for p in candidates if p.exists()), None)
        self.available = self.weights_path is not None
        self.model = YOLO(str(self.weights_path)) if self.available else None

        self.conf_thresh = conf_thresh
        self.approach_slow_cm = approach_slow_cm
        self.traverse_cm = traverse_cm
        self.align_tolerance_ratio = align_tolerance_ratio

    def detect_terrain(self, frame: np.ndarray, device: str = "cpu") -> list[dict]:
        """Run YOLO terrain/ramp inference on a BGR frame."""
        if not self.available or self.model is None:
            return []

        results = self.model.predict(
            source=frame,
            conf=self.conf_thresh,
            device=device,
            verbose=False,
        )
        detections = []
        for r in results:
            for box in r.boxes:
                cls_name = self.model.names[int(box.cls[0])]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append({
                    "cls": cls_name,
                    "conf": conf,
                    "box": [x1, y1, x2, y2],
                })
        return detections

    def _estimate_box_dist_cm(
        self,
        box: list[int],
        frame_shape: tuple[int, int],
        depth_map_m: np.ndarray | None,
        depth_slope: float,
        depth_offset_cm: float,
    ) -> float:
        h, w = frame_shape
        x1, y1, x2, y2 = box
        if depth_map_m is not None and depth_map_m.shape[:2] == (h, w):
            py1 = int(y1 + 0.55 * (y2 - y1))
            py2 = min(h, y2)
            px1 = int(x1 + 0.30 * (x2 - x1))
            px2 = int(x2 - 0.30 * (x2 - x1))
            patch = depth_map_m[max(py1, y1):max(py2, y1 + 1), max(px1, x1):max(px2, x1 + 1)]
            valid = patch[np.isfinite(patch) & (patch > 0.0)]
            if valid.size > 0:
                raw_cm = float(np.median(valid)) * 100.0
                return max(10.0, depth_slope * raw_cm + depth_offset_cm)

        box_h = max(y2 - y1, 1)
        return (90.0 * 600.0) / box_h

    def evaluate_terrain_decision(
        self,
        frame: np.ndarray,
        terrain_dets: list[dict],
        depth_map_m: np.ndarray | None = None,
        depth_slope: float = 0.32,
        depth_offset_cm: float = 5.0,
    ) -> dict:
        """Evaluates ramp traversal, elevator approach, and terrain hazards."""
        h, w, _ = frame.shape
        frame_cx = w / 2.0
        tol_px = w * self.align_tolerance_ratio

        enriched = []
        for det in terrain_dets:
            dist_cm = self._estimate_box_dist_cm(
                det["box"], (h, w), depth_map_m, depth_slope, depth_offset_cm
            )
            enriched.append({**det, "dist_cm": dist_cm})

        if not enriched:
            return {
                "active": False,
                "is_hazard": False,
                "state": None,
                "banner_color": (255, 200, 0),
                "detections": [],
            }

        corridor_left = int(w * 0.30)
        corridor_right = int(w * 0.70)
        hazards = [
            d for d in enriched
            if d["cls"] in self.HAZARD_TERRAIN_CLASSES
            and d["box"][2] > corridor_left
            and d["box"][0] < corridor_right
            and d["dist_cm"] <= 120.0
        ]
        if hazards:
            closest_haz = min(hazards, key=lambda d: d["dist_cm"])
            h_name = closest_haz["cls"].upper()
            h_dist = closest_haz["dist_cm"]
            if h_dist <= 60.0:
                return {
                    "active": True,
                    "is_hazard": True,
                    "state": f"STOP: {h_name} AHEAD ({h_dist:.0f} cm)",
                    "banner_color": (0, 0, 255),
                    "detections": enriched,
                }
            return {
                "active": True,
                "is_hazard": True,
                "state": f"CAUTION: {h_name} DETECTED ({h_dist:.0f} cm)",
                "banner_color": (0, 165, 255),
                "detections": enriched,
            }

        elevators = [d for d in enriched if d["cls"] in self.TARGET_CLASSES]
        if elevators:
            best_el = max(elevators, key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))
            el_dist = best_el["dist_cm"]
            if el_dist <= 180.0:
                return {
                    "active": True,
                    "is_hazard": False,
                    "state": f"ELEVATOR AHEAD: SLOW & ALIGN ({el_dist:.0f} cm)",
                    "banner_color": (255, 200, 0),
                    "detections": enriched,
                }

        ramps = [d for d in enriched if d["cls"] in self.TRAVERSABLE_RAMP_CLASSES]
        if ramps:
            best_ramp = max(ramps, key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))
            x1, y1, x2, y2 = best_ramp["box"]
            ramp_cx = (x1 + x2) / 2.0
            offset_px = ramp_cx - frame_cx
            dist_cm = best_ramp["dist_cm"]
            label_upper = best_ramp["cls"].upper()

            if dist_cm > self.approach_slow_cm:
                state = f"{label_upper} SPOTTED ({dist_cm:.0f} cm) - MONITOR"
                color = (255, 220, 0)
            elif abs(offset_px) > tol_px:
                direction = "RIGHT" if offset_px > 0 else "LEFT"
                state = f"{label_upper} MISALIGNED: ALIGN {direction} & SLOW ({dist_cm:.0f} cm)"
                color = (0, 215, 255)
            elif dist_cm <= self.traverse_cm or y2 >= int(h * 0.90):
                state = f"ON {label_upper}: CONTROLLED SPEED"
                color = (255, 200, 0)
            else:
                state = f"{label_upper} AHEAD: SLOW DOWN ({dist_cm:.0f} cm)"
                color = (0, 200, 255)

            return {
                "active": True,
                "is_hazard": False,
                "state": state,
                "banner_color": color,
                "detections": enriched,
            }

        return {
            "active": False,
            "is_hazard": False,
            "state": None,
            "banner_color": (255, 200, 0),
            "detections": enriched,
        }

    @classmethod
    def draw_overlay(cls, frame: np.ndarray, terrain_decision: dict) -> None:
        """Draws all detected terrain/ramp boxes with class-specific color coding."""
        if not terrain_decision:
            return

        for det in terrain_decision.get("detections", []):
            x1, y1, x2, y2 = det["box"]
            c_name = det["cls"]
            conf = det["conf"]
            dist_cm = det["dist_cm"]

            if c_name in cls.HAZARD_TERRAIN_CLASSES:
                color = (0, 100, 255)
            else:
                color = (255, 200, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), 4, color, -1)
            cv2.putText(
                frame,
                f"{c_name} | Conf {conf:.2f} | {dist_cm:.0f} cm",
                (x1, max(y1 - 8, 58)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                color,
                2,
            )
