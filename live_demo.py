"""
Smart Wheelchair Navigation Assistance Pipeline
Hybrid YOLO (best.pt + yolo11n.pt) + ByteTrack + Depth Anything V2 + 3-Zone Navigation

Cross-platform support: Windows, macOS, Linux.
"""
'''
import argparse
import logging
import math
import platform
import random
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLO

from src.tracking import WheelchairByteTracker

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)
logger = logging.getLogger("smart_wheelchair")

# ---------------------------------------------------------------------------
# Configuration & Preserved Calibration Constants
# ---------------------------------------------------------------------------

COCO_TO_WHEELCHAIR = {
    "person": "Person",
    "chair": "Chair",
    "couch": "Chair",
    "dining table": "Table",
    "potted plant": "Tree/Plant",
    "backpack": "object",
    "suitcase": "object",
    "handbag": "object",
    "bottle": "object",
    "tv": "object",
    "laptop": "object",
}

CANONICAL_CLASS_IDS = {
    "Person": 0,
    "Chair": 1,
    "Table": 2,
    "Door": 3,
    "Stair": 4,
    "Vehicle": 5,
    "Tree/Plant": 6,
    "object": 7,
}

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

# Calibrated linear mapping: true_cm = DEPTH_SLOPE * raw_cm + DEPTH_OFFSET_CM
# NOTE: Physical accuracy depends on camera mounting & needs physical validation.
DEPTH_SLOPE = 0.32
DEPTH_OFFSET_CM = 5.0

# Horizontal focal length at 640x480 for mild radial correction on side objects
FX_640 = 600.0

# Safety & Steering Thresholds (in cm)
DIST_SLOW_CM = 120.0
DIST_STOP_CM = 60.0
SIDE_CLEAR_CM = 110.0
POTHOLE_DEPTH_DROP_M = 0.14

# Maximum age (seconds) before an asynchronous depth map is treated as stale
DEPTH_MAX_AGE_SEC = 1.5


def get_device() -> str:
    """Select the best available compute device across macOS, Windows, and Linux."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_depth_dtype(device: str) -> torch.dtype:
    """Preserve FP16 on Apple Silicon MPS and FP32 on CPU/other backends."""
    return torch.float16 if device == "mps" else torch.float32


def load_yolo_models(script_dir: Path | None = None):
    """Load custom best.pt and COCO yolo11n.pt models once."""
    base_dir = Path(script_dir) if script_dir is not None else Path(__file__).resolve().parent
    custom_weights = base_dir / "best.pt"
    if not custom_weights.exists():
        raise FileNotFoundError(f"Could not find best.pt in {base_dir}")

    custom_model = YOLO(str(custom_weights))

    coco_weights = base_dir / "yolo11n.pt"
    try:
        coco_model = YOLO(str(coco_weights) if coco_weights.exists() else "yolo11n.pt")
        use_hybrid = True
        logger.info("Hybrid Classifier Active: best.pt + yolo11n.pt")
    except Exception as exc:
        coco_model = None
        use_hybrid = False
        logger.warning("Running best.pt only (%s)", exc)

    return custom_model, coco_model, use_hybrid


def load_depth_model(device: str, model_id: str = DEPTH_MODEL_ID):
    """Load Depth Anything V2 Metric Indoor Small processor and model once."""
    logger.info("Loading %s on device=%s...", model_id, device)
    dtype = get_depth_dtype(device)
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(
        model_id,
        dtype=dtype,
    ).to(device)
    model.eval()
    return processor, model


# ---------------------------------------------------------------------------
# Asynchronous Depth Worker
# ---------------------------------------------------------------------------


class AsyncDepthEstimator:
    """Runs Depth Anything V2 on a background thread so the camera loop never freezes."""

    def __init__(self, model, processor, dev: str, max_age_sec: float = DEPTH_MAX_AGE_SEC):
        self.model = model
        self.processor = processor
        self.device = dev
        self.dtype = get_depth_dtype(dev)
        self.max_age_sec = max_age_sec

        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_frame_id = 0
        self.latest_depth_map = None
        self.latest_depth_frame_id = -1
        self.latest_depth_timestamp = 0.0
        self.last_error = None

        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def submit_frame(self, bgr_frame: np.ndarray, frame_id: int | None = None) -> None:
        if bgr_frame is None or bgr_frame.size == 0:
            return
        with self.lock:
            self.latest_frame = bgr_frame.copy()
            if frame_id is None:
                self.latest_frame_id += 1
            else:
                self.latest_frame_id = int(frame_id)

    def get_depth_info(self, expected_shape: tuple[int, int] | None = None):
        """
        Return (depth_map, depth_frame_id, age_sec, is_fresh).
        Returns (None, -1, inf, False) if no valid non-stale depth map is available.
        """
        with self.lock:
            depth_map = self.latest_depth_map
            depth_frame_id = self.latest_depth_frame_id
            ts = self.latest_depth_timestamp

        if depth_map is None:
            return None, -1, float("inf"), False

        age_sec = max(0.0, time.monotonic() - ts)
        if age_sec > self.max_age_sec:
            return None, depth_frame_id, age_sec, False

        if expected_shape is not None and depth_map.shape[:2] != expected_shape:
            return None, depth_frame_id, age_sec, False

        if not np.any(np.isfinite(depth_map) & (depth_map > 0.0)):
            return None, depth_frame_id, age_sec, False

        return depth_map, depth_frame_id, age_sec, True

    def get_depth_map(self, expected_shape: tuple[int, int] | None = None):
        depth_map, _, _, is_fresh = self.get_depth_info(expected_shape=expected_shape)
        return depth_map if is_fresh else None

    def _infer_depth(self, frame: np.ndarray) -> np.ndarray:
        small_rgb = cv2.cvtColor(cv2.resize(frame, (384, 288)), cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(small_rgb)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {
            k: v.to(self.device, dtype=self.dtype)
            for k, v in inputs.items()
        }

        with torch.no_grad():
            pred = self.model(**inputs).predicted_depth

        depth_np = torch.nn.functional.interpolate(
            pred.float().unsqueeze(1),
            size=frame.shape[:2],
            mode="bilinear",
            align_corners=False,
        ).squeeze().cpu().numpy()
        return np.asarray(depth_np, dtype=np.float32)

    def _worker(self) -> None:
        while self.running:
            with self.lock:
                frame = self.latest_frame
                frame_id = self.latest_frame_id
                self.latest_frame = None

            if frame is None:
                time.sleep(0.005)
                continue

            try:
                depth_np = self._infer_depth(frame)
                if depth_np.ndim == 2 and np.any(np.isfinite(depth_np) & (depth_np > 0.0)):
                    with self.lock:
                        self.latest_depth_map = depth_np
                        self.latest_depth_frame_id = frame_id
                        self.latest_depth_timestamp = time.monotonic()
                        self.last_error = None
                else:
                    logger.warning("Depth worker produced invalid depth map for frame %d.", frame_id)
            except Exception as exc:
                with self.lock:
                    self.last_error = str(exc)
                logger.error("Depth inference error on frame %d: %s", frame_id, exc)
                time.sleep(0.05)

    def stop(self) -> None:
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Geometry, Hybrid YOLO Merging & Canonical Class Mapping
# ---------------------------------------------------------------------------


def compute_iou(box_a, box_b) -> float:
    xA = max(box_a[0], box_b[0])
    yA = max(box_a[1], box_b[1])
    xB = min(box_a[2], box_b[2])
    yB = min(box_a[3], box_b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / float(area_a + area_b - inter)


def is_box_inside(inner_box, outer_box, thresh: float = 0.65) -> bool:
    xA = max(inner_box[0], outer_box[0])
    yA = max(inner_box[1], outer_box[1])
    xB = min(inner_box[2], outer_box[2])
    yB = min(inner_box[3], outer_box[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    inner_area = max(1, (inner_box[2] - inner_box[0]) * (inner_box[3] - inner_box[1]))
    return (inter / float(inner_area)) >= thresh


def get_canonical_class_id(class_name: str) -> int:
    return CANONICAL_CLASS_IDS.get(class_name, CANONICAL_CLASS_IDS["object"])


def make_detection(class_name: str, confidence: float, xyxy: list[int]) -> dict:
    box = [int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])]
    return {
        "class_name": class_name,
        "class_id": get_canonical_class_id(class_name),
        "confidence": float(confidence),
        "bounding_box": box,
        "bbox": list(box),
        "track_id": -1,
        "raw_depth": None,
        "estimated_distance_cm": None,
    }


def merge_hybrid_detections(
    coco_raw: list[dict],
    custom_raw: list[dict],
    frame_height: int,
) -> list[dict]:
    """
    Merge COCO and custom best.pt detections using preserved deduplication rules.
    Each input dict has: raw_name, confidence, bounding_box [x1, y1, x2, y2].
    """
    detections: list[dict] = []

    # Step A: Base COCO YOLO (reliable Person, Chair, Table, Plant detection)
    for item in coco_raw:
        raw_name = item["raw_name"]
        if raw_name in COCO_TO_WHEELCHAIR:
            x1, y1, x2, y2 = item["bounding_box"]
            if x2 > x1 and y2 > y1:
                detections.append(
                    make_detection(
                        COCO_TO_WHEELCHAIR[raw_name],
                        item["confidence"],
                        [x1, y1, x2, y2],
                    )
                )

    # Step B: Custom best.pt (Door, Stair, Chair, Table, Vehicle, unknown 'object')
    for item in custom_raw:
        raw_name = item["raw_name"]
        conf = float(item["confidence"])
        xyxy = [int(v) for v in item["bounding_box"]]
        if xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]:
            continue

        mapped_name = "object" if (raw_name in ("objects", "object") or conf < 0.40) else raw_name

        # Reject false 'Stair' predictions floating near the ceiling/upper screen
        if mapped_name == "Stair" and xyxy[1] < int(frame_height * 0.35):
            continue

        skip = False
        for existing in detections:
            ex_box = existing["bounding_box"]
            if (
                compute_iou(xyxy, ex_box) > 0.35
                or is_box_inside(xyxy, ex_box)
                or is_box_inside(ex_box, xyxy)
            ):
                # NEVER overwrite a Person detection with Stair/Door/object
                if existing["class_name"] != "Person" and mapped_name in ("Door", "Stair") and conf >= 0.45:
                    existing["class_name"] = mapped_name
                    existing["class_id"] = get_canonical_class_id(mapped_name)
                    existing["confidence"] = conf
                skip = True
                break

        if not skip:
            detections.append(make_detection(mapped_name, conf, xyxy))

    return detections


def detect_hybrid_yolo(
    frame: np.ndarray,
    custom_model,
    coco_model,
    use_hybrid: bool,
    device: str,
) -> list[dict]:
    """Run hybrid YOLO inference (yolo11n.pt + best.pt) and return merged canonical detections."""
    h, _, _ = frame.shape
    coco_raw: list[dict] = []
    custom_raw: list[dict] = []

    if use_hybrid and coco_model is not None:
        coco_results = coco_model.predict(source=frame, conf=0.35, device=device, verbose=False)
        for r in coco_results:
            for box in r.boxes:
                raw_name = coco_model.names[int(box.cls[0])]
                coco_raw.append({
                    "raw_name": raw_name,
                    "confidence": float(box.conf[0]),
                    "bounding_box": list(map(int, box.xyxy[0])),
                })

    custom_results = custom_model.predict(source=frame, conf=0.35, device=device, verbose=False)
    for r in custom_results:
        for box in r.boxes:
            raw_name = custom_model.names[int(box.cls[0])]
            custom_raw.append({
                "raw_name": raw_name,
                "confidence": float(box.conf[0]),
                "bounding_box": list(map(int, box.xyxy[0])),
            })

    return merge_hybrid_detections(coco_raw, custom_raw, frame_height=h)


# ---------------------------------------------------------------------------
# ByteTrack Integration Helpers
# ---------------------------------------------------------------------------


def detections_to_supervision(detections: list[dict]) -> sv.Detections:
    """Convert canonical detection dictionaries to supervision.Detections preserving order."""
    if not detections:
        return sv.Detections(
            xyxy=np.empty((0, 4), dtype=np.float32),
            confidence=np.empty((0,), dtype=np.float32),
            class_id=np.empty((0,), dtype=int),
        )

    xyxy = np.array([d["bounding_box"] for d in detections], dtype=np.float32)
    confidence = np.array([d["confidence"] for d in detections], dtype=np.float32)
    class_id = np.array([d["class_id"] for d in detections], dtype=int)
    return sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)


def track_detections(tracker: WheelchairByteTracker, detections: list[dict]) -> list[dict]:
    """
    Run class-aware ByteTrack once for the frame and attach track_id to each detection
    without altering detection ordering.
    """
    sv_dets = detections_to_supervision(detections)
    tracked = tracker.update(sv_dets)

    if tracked.tracker_id is not None and len(tracked.tracker_id) == len(detections):
        for det, tid in zip(detections, tracked.tracker_id):
            det["track_id"] = int(tid)
    else:
        for det in detections:
            det["track_id"] = -1

    return detections


# ---------------------------------------------------------------------------
# Depth Sampling, Calibration & Pothole Detection
# ---------------------------------------------------------------------------


def get_raw_box_depth_cm(depth_map_m: np.ndarray | None, box) -> float | None:
    """
    Compute radial raw distance in cm using a robust central-region median
    (with edge-cropping shift and preserved off-axis cosine correction).
    Returns None if depth_map_m or sampled depth values are invalid.
    """
    if depth_map_m is None or not isinstance(depth_map_m, np.ndarray) or depth_map_m.ndim != 2:
        return None
    if depth_map_m.size == 0:
        return None

    h_img, w_img = depth_map_m.shape
    x1 = max(0, int(box[0]))
    y1 = max(0, int(box[1]))
    x2 = min(w_img, int(box[2]))
    y2 = min(h_img, int(box[3]))
    if x2 <= x1 or y2 <= y1:
        return None

    bw, bh = max(x2 - x1, 1), max(y2 - y1, 1)

    # Shift horizontal sampling window toward the visible body if cropped at screen edge
    if x1 <= 10:
        px1, px2 = int(x1 + 0.20 * bw), int(x1 + 0.55 * bw)
    elif x2 >= w_img - 10:
        px1, px2 = int(x2 - 0.55 * bw), int(x2 - 0.20 * bw)
    else:
        px1, px2 = int(x1 + 0.42 * bw), int(x2 - 0.42 * bw)

    py1 = int(y1 + 0.42 * bh)
    py2 = int(y1 + 0.62 * bh)

    ry1 = max(py1, y1)
    ry2 = max(py2, ry1 + 1)
    rx1 = max(px1, x1)
    rx2 = max(px2, rx1 + 1)
    ry2 = min(ry2, y2)
    rx2 = min(rx2, x2)

    patch = depth_map_m[ry1:ry2, rx1:rx2]
    valid_vals = patch[np.isfinite(patch) & (patch > 0.0)]

    if valid_vals.size == 0:
        full_patch = depth_map_m[y1:y2, x1:x2]
        valid_vals = full_patch[np.isfinite(full_patch) & (full_patch > 0.0)]
        if valid_vals.size == 0:
            return None

    # Robust central-region median prevents background pixels from skewing the estimate
    z_cm = float(np.median(valid_vals)) * 100.0
    if not math.isfinite(z_cm) or z_cm <= 0.0:
        return None

    # Gentle off-axis radial distance correction capped at ~15%
    box_cx = (x1 + x2) / 2.0
    dx = box_cx - (w_img / 2.0)
    cos_theta = FX_640 / math.sqrt(FX_640 * FX_640 + dx * dx)
    radial_raw_cm = z_cm / max(cos_theta, 0.85)
    return radial_raw_cm


def calibrate_distance_cm(raw_cm: float | None, slope: float = DEPTH_SLOPE, offset_cm: float = DEPTH_OFFSET_CM) -> float | None:
    if raw_cm is None or not math.isfinite(raw_cm) or raw_cm <= 0.0:
        return None
    return float(max(5.0, slope * raw_cm + offset_cm))


def attach_distances(
    detections: list[dict],
    depth_map: np.ndarray | None,
    slope: float = DEPTH_SLOPE,
    offset_cm: float = DEPTH_OFFSET_CM,
) -> list[dict]:
    """Attach raw_depth (cm) and calibrated estimated_distance_cm to each detection."""
    for det in detections:
        raw_cm = get_raw_box_depth_cm(depth_map, det["bounding_box"])
        dist_cm = calibrate_distance_cm(raw_cm, slope=slope, offset_cm=offset_cm)
        det["raw_depth"] = raw_cm
        det["estimated_distance_cm"] = dist_cm
    return detections


def detect_potholes_from_depth(
    bgr_frame: np.ndarray,
    depth_map_m: np.ndarray | None,
    slope: float,
    offset_cm: float,
    obstacle_boxes: list[list[int]],
) -> list[dict]:
    """Detects sudden downward ground depressions strictly in the bottom floor region."""
    if depth_map_m is None or depth_map_m.ndim != 2:
        return []

    h, w = depth_map_m.shape
    if bgr_frame.shape[:2] != (h, w):
        return []

    ground_y1 = int(h * 0.72)  # True floor strip only (avoids windows/walls)
    ground_y2 = int(h * 0.96)
    if ground_y2 <= ground_y1:
        return []

    raw_roi = depth_map_m[ground_y1:ground_y2, :]
    if not np.all(np.isfinite(raw_roi)):
        raw_roi = np.nan_to_num(raw_roi, nan=0.0, posinf=0.0, neginf=0.0)

    ground_roi = raw_roi * slope
    smooth_surface = cv2.GaussianBlur(ground_roi.astype(np.float32), (41, 41), 0)
    depth_drop = ground_roi - smooth_surface

    # Mask out bright window reflections/glare
    gray_roi = cv2.cvtColor(bgr_frame[ground_y1:ground_y2, :], cv2.COLOR_BGR2GRAY)
    not_glare = gray_roi < 215

    void_mask = ((depth_drop > POTHOLE_DEPTH_DROP_M) & not_glare).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    void_mask = cv2.morphologyEx(void_mask, cv2.MORPH_OPEN, kernel)
    void_mask = cv2.morphologyEx(void_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(void_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    potholes = []

    for cnt in contours:
        if cv2.contourArea(cnt) < 400:
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        fx1, fy1 = x, ground_y1 + y
        fx2, fy2 = fx1 + cw, fy1 + ch

        if any(not (fx2 < ob[0] or fx1 > ob[2] or fy2 < ob[1] or fy1 > ob[3]) for ob in obstacle_boxes):
            continue

        patch = depth_map_m[fy1:fy2, fx1:fx2]
        valid = patch[np.isfinite(patch) & (patch > 0.0)]
        if valid.size == 0:
            continue

        raw_cm = float(np.median(valid)) * 100.0
        dist_cm = max(5.0, slope * raw_cm + offset_cm)
        drop_cm = float(np.max(depth_drop[y:y + ch, x:x + cw])) * 100.0
        potholes.append({"box": [fx1, fy1, fx2, fy2], "dist_cm": dist_cm, "drop_cm": drop_cm})

    return potholes


# ---------------------------------------------------------------------------
# Three-Zone Navigation & Risk Evaluation Logic
# ---------------------------------------------------------------------------


def decide_steering_action(
    left_dist: float,
    center_dist: float,
    right_dist: float,
    center_obj: str,
    locked_random_side: str | None,
    left_count: int = 0,
    right_count: int = 0,
    left_unknown: bool = False,
    center_unknown: bool = False,
    right_unknown: bool = False,
    center_unknown_obj: str | None = None,
):
    left_clear = (not left_unknown) and (left_dist > SIDE_CLEAR_CM)
    right_clear = (not right_unknown) and (right_dist > SIDE_CLEAR_CM)

    if center_dist > DIST_SLOW_CM:
        if center_unknown:
            obj_name = center_unknown_obj or "Obstacle"
            return f"STOP: {obj_name} (DISTANCE UNAVAILABLE)", (0, 0, 255), None
        return "PROCEED STRAIGHT", (0, 255, 0), None

    if left_clear and not right_clear:
        return f"STEER LEFT (Center {center_obj} @ {center_dist:.0f}cm, Right Blocked)", (0, 215, 255), "LEFT"
    elif right_clear and not left_clear:
        return f"STEER RIGHT (Center {center_obj} @ {center_dist:.0f}cm, Left Blocked)", (0, 215, 255), "RIGHT"
    elif left_clear and right_clear:
        chosen = locked_random_side if locked_random_side is not None else random.choice(["LEFT", "RIGHT"])
        return f"STEER {chosen} [FREE CHOICE] ({center_obj} @ {center_dist:.0f}cm)", (255, 200, 0), chosen
    else:
        # Risk Evaluation when both Left & Right are below SIDE_CLEAR_CM
        if left_unknown or right_unknown or (left_dist <= DIST_STOP_CM and right_dist <= DIST_STOP_CM):
            return f"STOP: ALL PATHS BLOCKED ({center_obj} @ {center_dist:.0f}cm)", (0, 0, 255), None

        if left_count < right_count:
            return f"STEER LEFT [LOW RISK: {left_count} vs {right_count} obj]", (0, 140, 255), "LEFT"
        elif right_count < left_count:
            return f"STEER RIGHT [LOW RISK: {right_count} vs {left_count} obj]", (0, 140, 255), "RIGHT"
        elif left_dist > right_dist + 10.0:
            return f"STEER LEFT [EQUAL OBJ ({left_count}), MORE SPACE: {left_dist:.0f}cm]", (0, 140, 255), "LEFT"
        elif right_dist > left_dist + 10.0:
            return f"STEER RIGHT [EQUAL OBJ ({right_count}), MORE SPACE: {right_dist:.0f}cm]", (0, 140, 255), "RIGHT"
        else:
            return f"STOP: EQUAL HIGH RISK BOTH SIDES ({left_count} obj each)", (0, 0, 255), None


def evaluate_navigation(
    detections: list[dict],
    potholes: list[dict],
    frame_width: int,
    locked_random_side: str | None,
) -> dict:
    """
    Evaluate Left, Center, and Right navigation zones from tracked detections and potholes.
    Missing depth estimates on detected obstacles are never treated as safe distances.
    """
    corridor_left = int(frame_width * 0.30)
    corridor_right = int(frame_width * 0.70)

    min_left_dist = 999.0
    min_center_dist = 999.0
    min_right_dist = 999.0
    left_obj_count = 0
    right_obj_count = 0
    center_blocking_obj = "None"

    left_unknown = False
    center_unknown = False
    right_unknown = False
    center_unknown_obj = None
    calibration_raw_cm = None

    def assign_zone_distance(box_coords, dist_val, raw_val, obj_label):
        nonlocal min_left_dist, min_center_dist, min_right_dist, center_blocking_obj
        nonlocal left_obj_count, right_obj_count
        nonlocal left_unknown, center_unknown, right_unknown, center_unknown_obj, calibration_raw_cm

        bx1, _, bx2, _ = box_coords
        # Central 60% horizontally so slightly wide shoulders don't false-block side zones
        margin = int((bx2 - bx1) * 0.20)
        eff_x1 = bx1 + margin
        eff_x2 = bx2 - margin

        in_left = eff_x1 < corridor_left
        in_center = eff_x2 > corridor_left and eff_x1 < corridor_right
        in_right = eff_x2 > corridor_right

        if dist_val is None:
            if in_left:
                left_unknown = True
            if in_center:
                center_unknown = True
                if center_unknown_obj is None:
                    center_unknown_obj = obj_label
            if in_right:
                right_unknown = True
            return

        if in_left:
            if dist_val <= SIDE_CLEAR_CM:
                left_obj_count += 1
            if dist_val < min_left_dist:
                min_left_dist = dist_val
        if in_center and dist_val < min_center_dist:
            min_center_dist = dist_val
            center_blocking_obj = obj_label
            if raw_val is not None:
                calibration_raw_cm = raw_val
        if in_right:
            if dist_val <= SIDE_CLEAR_CM:
                right_obj_count += 1
            if dist_val < min_right_dist:
                min_right_dist = dist_val

    for det in detections:
        assign_zone_distance(
            det["bounding_box"],
            det.get("estimated_distance_cm"),
            det.get("raw_depth"),
            det["class_name"],
        )

    for ph in potholes:
        assign_zone_distance(ph["box"], ph["dist_cm"], None, "Pothole")

    decision_text, banner_color, next_locked_side = decide_steering_action(
        min_left_dist,
        min_center_dist,
        min_right_dist,
        center_blocking_obj,
        locked_random_side,
        left_count=left_obj_count,
        right_count=right_obj_count,
        left_unknown=left_unknown,
        center_unknown=center_unknown,
        right_unknown=right_unknown,
        center_unknown_obj=center_unknown_obj,
    )

    return {
        "corridor_left": corridor_left,
        "corridor_right": corridor_right,
        "min_left_dist": min_left_dist,
        "min_center_dist": min_center_dist,
        "min_right_dist": min_right_dist,
        "left_obj_count": left_obj_count,
        "right_obj_count": right_obj_count,
        "left_unknown": left_unknown,
        "center_unknown": center_unknown,
        "right_unknown": right_unknown,
        "center_blocking_obj": center_blocking_obj,
        "calibration_raw_cm": calibration_raw_cm,
        "decision_text": decision_text,
        "banner_color": banner_color,
        "locked_random_side": next_locked_side,
    }


# ---------------------------------------------------------------------------
# Cross-Platform Camera Initialization
# ---------------------------------------------------------------------------


def get_camera_backends() -> list[tuple[str, int]]:
    """Return ordered OpenCV VideoCapture backends for the current OS."""
    system = platform.system()
    if system == "Windows":
        return [
            ("CAP_DSHOW", cv2.CAP_DSHOW),
            ("CAP_MSMF", cv2.CAP_MSMF),
            ("CAP_ANY", cv2.CAP_ANY),
        ]
    if system == "Darwin":
        return [
            ("CAP_AVFOUNDATION", cv2.CAP_AVFOUNDATION),
            ("CAP_ANY", cv2.CAP_ANY),
        ]
    return [
        ("CAP_V4L2", cv2.CAP_V4L2),
        ("CAP_ANY", cv2.CAP_ANY),
    ]


def open_webcam(camera_index: int = 0, width: int = 640, height: int = 480) -> cv2.VideoCapture:
    """Open webcam using OS-appropriate backends and verify frames can actually be read."""
    system = platform.system()
    for name, backend in get_camera_backends():
        cap = cv2.VideoCapture(camera_index, backend)
        if not cap.isOpened():
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        ok, test_frame = cap.read()
        if ok and test_frame is not None and test_frame.size > 0:
            actual_h, actual_w = test_frame.shape[:2]
            logger.info(
                "Webcam opened on %s using %s (%dx%d)",
                system,
                name,
                actual_w,
                actual_h,
            )
            return cap

        cap.release()

    if system == "Darwin":
        hint = "Check System Settings -> Privacy & Security -> Camera."
    elif system == "Windows":
        hint = "Check Windows Camera privacy settings and ensure a webcam is connected."
    else:
        hint = "Check /dev/video* permissions and camera connection."
    raise RuntimeError(f"Cannot open webcam (index={camera_index}) on {system}. {hint}")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def format_detection_label(det: dict) -> str:
    """Format readable detection label with class, track ID, confidence, and distance."""
    tid = det.get("track_id", -1)
    id_str = f"ID {tid}" if tid is not None and tid >= 0 else "ID Pending"
    dist_cm = det.get("estimated_distance_cm")
    dist_str = f"{dist_cm:.0f} cm" if dist_cm is not None else "DISTANCE UNAVAILABLE"
    return f"{det['class_name']} | {id_str} | Conf {det['confidence']:.2f} | {dist_str}"


def _draw_corner_accents(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: tuple[int, int, int]) -> None:
    """Draw corner markers to visually distinguish confirmed tracks from pending tracks."""
    corner_len = max(6, min(14, (x2 - x1) // 4, (y2 - y1) // 4))
    t = 3
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, t)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, t)
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, t)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, t)
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, t)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, t)
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, t)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, t)


def draw_frame_overlay(
    frame: np.ndarray,
    detections: list[dict],
    potholes: list[dict],
    nav_state: dict,
    fps: float,
) -> np.ndarray:
    """Render bounding boxes, ByteTrack IDs, distances, 3-zone guides, and HUD."""
    h, w, _ = frame.shape
    corridor_left = nav_state["corridor_left"]
    corridor_right = nav_state["corridor_right"]

    for det in detections:
        x1, y1, x2, y2 = det["bounding_box"]
        dist_cm = det.get("estimated_distance_cm")
        tid = det.get("track_id", -1)
        is_confirmed = tid is not None and tid >= 0

        if dist_cm is None:
            color = (0, 255, 255)  # Yellow warning for unavailable distance
            thickness = 2
        elif dist_cm <= DIST_STOP_CM:
            color = (0, 0, 255)    # Red stop warning
            thickness = 3
        elif dist_cm <= DIST_SLOW_CM:
            color = (0, 165, 255)  # Orange caution
            thickness = 2
        else:
            color = (0, 255, 0) if is_confirmed else (255, 220, 0)  # Green confirmed vs cyan-blue pending
            thickness = 2

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        if is_confirmed:
            _draw_corner_accents(frame, x1, y1, x2, y2, color)

        label = format_detection_label(det)
        text_y = max(y1 - 8, 58)
        cv2.putText(
            frame,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            color,
            2,
        )

    for ph in potholes:
        px1, py1, px2, py2 = ph["box"]
        dist_cm = ph["dist_cm"]
        drop_cm = ph["drop_cm"]
        cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 0, 255), 2)
        cv2.putText(
            frame,
            f"Pothole (-{drop_cm:.0f}cm) | {dist_cm:.1f} cm",
            (px1, max(py1 - 8, 58)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 0, 255),
            2,
        )

    # 3-zone lines & HUD
    cv2.line(frame, (corridor_left, 45), (corridor_left, h), (200, 200, 200), 1)
    cv2.line(frame, (corridor_right, 45), (corridor_right, h), (200, 200, 200), 1)

    cv2.rectangle(frame, (0, 0), (w, 45), (25, 25, 25), -1)
    cv2.putText(
        frame,
        f"{nav_state['decision_text']} | FPS:{fps:.1f}",
        (10, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        nav_state["banner_color"],
        2,
    )

    cv2.rectangle(frame, (0, h - 30), (w, h), (25, 25, 25), -1)

    def _zone_tag(prefix: str, dist: float, unknown: bool, threshold: float, count: int | None = None):
        count_suffix = f" ({count} obj)" if count is not None else ""
        if dist < 900.0:
            tag = f"{prefix}: {dist:.0f}cm{count_suffix}"
            col = (0, 0, 255) if dist <= threshold else (0, 255, 0)
        elif unknown:
            tag = f"{prefix}: DIST UNAVAIL"
            col = (0, 255, 255)
        else:
            tag = f"{prefix}: CLEAR{count_suffix}"
            col = (0, 255, 0)
        return tag, col

    left_tag, left_col = _zone_tag("L", nav_state["min_left_dist"], nav_state["left_unknown"], SIDE_CLEAR_CM, nav_state["left_obj_count"])
    cent_tag, cent_col = _zone_tag("C", nav_state["min_center_dist"], nav_state["center_unknown"], DIST_SLOW_CM)
    right_tag, right_col = _zone_tag("R", nav_state["min_right_dist"], nav_state["right_unknown"], SIDE_CLEAR_CM, nav_state["right_obj_count"])

    cv2.putText(frame, left_tag, (12, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, left_col, 2)
    cv2.putText(frame, cent_tag, (corridor_left + 35, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, cent_col, 2)
    cv2.putText(frame, right_tag, (corridor_right + 12, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, right_col, 2)
    return frame


# ---------------------------------------------------------------------------
# Integrated Frame Processing & Main Loop
# ---------------------------------------------------------------------------


def process_frame(
    frame: np.ndarray,
    custom_model,
    coco_model,
    use_hybrid: bool,
    device: str,
    tracker: WheelchairByteTracker,
    depth_map: np.ndarray | None,
    slope: float = DEPTH_SLOPE,
    offset_cm: float = DEPTH_OFFSET_CM,
    locked_random_side: str | None = None,
):
    """Run one complete pipeline step: Hybrid YOLO -> ByteTrack -> Depth -> Navigation."""
    detections = detect_hybrid_yolo(frame, custom_model, coco_model, use_hybrid, device)
    track_detections(tracker, detections)
    attach_distances(detections, depth_map, slope=slope, offset_cm=offset_cm)

    obstacle_boxes = [d["bounding_box"] for d in detections]
    potholes = (
        detect_potholes_from_depth(frame, depth_map, slope, offset_cm, obstacle_boxes)
        if depth_map is not None
        else []
    )

    nav_state = evaluate_navigation(
        detections,
        potholes,
        frame_width=frame.shape[1],
        locked_random_side=locked_random_side,
    )
    return detections, potholes, nav_state


def main():
    parser = argparse.ArgumentParser(description="Smart Wheelchair Hybrid YOLO + ByteTrack + Depth V2 Demo")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--source", type=str, default=None, help="Optional video file path instead of webcam")
    parser.add_argument("--windowed", action="store_true", help="Start in windowed mode instead of fullscreen")
    args = parser.parse_args()

    device = get_device()
    logger.info("Running on device: %s", device)

    custom_model, coco_model, use_hybrid = load_yolo_models()
    depth_processor, depth_model = load_depth_model(device)

    tracker = WheelchairByteTracker(
        frame_rate=30,
        lost_track_buffer=30,
        track_activation_threshold=0.25,
        minimum_consecutive_frames=1,
        minimum_iou_threshold=0.1,
        high_conf_det_threshold=0.35,
    )

    if args.source is not None:
        cap = cv2.VideoCapture(args.source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {args.source}")
    else:
        cap = open_webcam(camera_index=args.camera, width=640, height=480)

    WINDOW_NAME = "Smart Wheelchair - YOLO + ByteTrack + Depth Anything V2"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    is_fullscreen = not args.windowed
    cv2.setWindowProperty(
        WINDOW_NAME,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
    )

    depth_worker = AsyncDepthEstimator(depth_model, depth_processor, device)

    slope = DEPTH_SLOPE
    offset_cm = DEPTH_OFFSET_CM
    cal_point_60 = None
    cal_point_150 = None

    logger.info("Pipeline Active: Hybrid YOLO + ByteTrack + Depth Anything V2 + 3-Zone Navigation")
    logger.info("Controls: 'f' toggle fullscreen | '1' at 60cm & '2' at 150cm | 'c' at 100cm | 'q' or Ctrl+C quit.")

    prev_time = time.perf_counter()
    fps = 0.0
    frame_id = 0
    locked_random_choice = None
    last_printed_decision = ""

    try:
        while True:
            success, frame = cap.read()
            if not success or frame is None:
                logger.info("End of video stream or failed camera read; exiting.")
                break

            frame_id += 1
            curr_time = time.perf_counter()
            inst_fps = 1.0 / max(curr_time - prev_time, 1e-6)
            fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)
            prev_time = curr_time

            depth_worker.submit_frame(frame, frame_id=frame_id)
            depth_map = depth_worker.get_depth_map(expected_shape=frame.shape[:2])

            detections, potholes, nav_state = process_frame(
                frame=frame,
                custom_model=custom_model,
                coco_model=coco_model,
                use_hybrid=use_hybrid,
                device=device,
                tracker=tracker,
                depth_map=depth_map,
                slope=slope,
                offset_cm=offset_cm,
                locked_random_side=locked_random_choice,
            )
            locked_random_choice = nav_state["locked_random_side"]
            calibration_raw_cm = nav_state["calibration_raw_cm"]

            simple_cmd = nav_state["decision_text"].split(" (")[0]
            if simple_cmd != last_printed_decision:
                l_str = f"{nav_state['min_left_dist']:.0f}cm/{nav_state['left_obj_count']}obj" if nav_state["min_left_dist"] < 900 else ("UNAVAIL" if nav_state["left_unknown"] else "CLEAR")
                c_str = f"{nav_state['min_center_dist']:.0f}cm" if nav_state["min_center_dist"] < 900 else ("UNAVAIL" if nav_state["center_unknown"] else "CLEAR")
                r_str = f"{nav_state['min_right_dist']:.0f}cm/{nav_state['right_obj_count']}obj" if nav_state["min_right_dist"] < 900 else ("UNAVAIL" if nav_state["right_unknown"] else "CLEAR")
                logger.info("[STEER DECISION] %s | Zones -> L:%s | C:%s | R:%s", nav_state["decision_text"], l_str, c_str, r_str)
                last_printed_decision = simple_cmd

            draw_frame_overlay(frame, detections, potholes, nav_state, fps)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("f"), ord("F")):
                is_fullscreen = not is_fullscreen
                cv2.setWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
                )
            elif key == ord("1") and calibration_raw_cm is not None:
                cal_point_60 = (calibration_raw_cm, 60.0)
                logger.info("[CAL 1/2] Recorded 60 cm (raw=%.1f cm). Move to 150 cm and press '2'.", calibration_raw_cm)
                if cal_point_150 is not None and abs(cal_point_150[0] - cal_point_60[0]) > 5.0:
                    slope = (150.0 - 60.0) / (cal_point_150[0] - cal_point_60[0])
                    offset_cm = 60.0 - slope * cal_point_60[0]
                    logger.info("[CALIBRATED 2-PT] DEPTH_SLOPE = %.3f, DEPTH_OFFSET_CM = %.1f", slope, offset_cm)
            elif key == ord("2") and calibration_raw_cm is not None:
                cal_point_150 = (calibration_raw_cm, 150.0)
                logger.info("[CAL 2/2] Recorded 150 cm (raw=%.1f cm).", calibration_raw_cm)
                if cal_point_60 is not None and abs(cal_point_150[0] - cal_point_60[0]) > 5.0:
                    slope = (150.0 - 60.0) / (cal_point_150[0] - cal_point_60[0])
                    offset_cm = 60.0 - slope * cal_point_60[0]
                    logger.info("[CALIBRATED 2-PT] DEPTH_SLOPE = %.3f, DEPTH_OFFSET_CM = %.1f", slope, offset_cm)
            elif key in (ord("c"), ord("C")) and calibration_raw_cm is not None and calibration_raw_cm > 0:
                slope = 100.0 / calibration_raw_cm
                offset_cm = 0.0
                logger.info("[CALIBRATED 1-PT] DEPTH_SLOPE = %.3f", slope)
    except KeyboardInterrupt:
        logger.info("Interrupted by user (Ctrl+C). Shutting down cleanly...")
    finally:
        depth_worker.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()'''




"""
Smart Wheelchair Navigation Assistance Pipeline
Hybrid YOLO (best.pt + yolo11n.pt) + ByteTrack + Depth Anything V2 + Ramp/Terrain + 3-Zone Navigation

Cross-platform support: Windows, macOS, Linux.
"""

import argparse
import logging
import math
import platform
import random
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLO

from src.ramp_navigation import RampNavigator
from src.tracking import WheelchairByteTracker

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)
logger = logging.getLogger("smart_wheelchair")

# ---------------------------------------------------------------------------
# Configuration & Preserved Calibration Constants
# ---------------------------------------------------------------------------

COCO_TO_WHEELCHAIR = {
    "person": "Person",
    "chair": "Chair",
    "couch": "Chair",
    "dining table": "Table",
    "potted plant": "Tree/Plant",
    "backpack": "object",
    "suitcase": "object",
    "handbag": "object",
    "bottle": "object",
    "tv": "object",
    "laptop": "object",
}

CANONICAL_CLASS_IDS = {
    "Person": 0,
    "Chair": 1,
    "Table": 2,
    "Door": 3,
    "Stair": 4,
    "Vehicle": 5,
    "Tree/Plant": 6,
    "object": 7,
}

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

# Calibrated linear mapping: true_cm = DEPTH_SLOPE * raw_cm + DEPTH_OFFSET_CM
# NOTE: Physical accuracy depends on camera mounting & needs physical validation.
DEPTH_SLOPE = 0.32
DEPTH_OFFSET_CM = 5.0

# Horizontal focal length at 640x480 for mild radial correction on side objects
FX_640 = 600.0

# Safety & Steering Thresholds (in cm)
DIST_SLOW_CM = 120.0
DIST_STOP_CM = 60.0
SIDE_CLEAR_CM = 110.0
POTHOLE_DEPTH_DROP_M = 0.14

# Maximum age (seconds) before an asynchronous depth map is treated as stale
DEPTH_MAX_AGE_SEC = 1.5


def get_device() -> str:
    """Select the best available compute device across macOS, Windows, and Linux."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_depth_dtype(device: str) -> torch.dtype:
    """Preserve FP16 on Apple Silicon MPS and FP32 on CPU/other backends."""
    return torch.float16 if device == "mps" else torch.float32


def load_yolo_models(script_dir: Path | None = None):
    """Load custom best.pt and COCO yolo11n.pt models once."""
    base_dir = Path(script_dir) if script_dir is not None else Path(__file__).resolve().parent
    custom_weights = base_dir / "best.pt"
    if not custom_weights.exists():
        raise FileNotFoundError(f"Could not find best.pt in {base_dir}")

    custom_model = YOLO(str(custom_weights))

    coco_weights = base_dir / "yolo11n.pt"
    try:
        coco_model = YOLO(str(coco_weights) if coco_weights.exists() else "yolo11n.pt")
        use_hybrid = True
        logger.info("Hybrid Classifier Active: best.pt + yolo11n.pt")
    except Exception as exc:
        coco_model = None
        use_hybrid = False
        logger.warning("Running best.pt only (%s)", exc)

    return custom_model, coco_model, use_hybrid


def load_depth_model(device: str, model_id: str = DEPTH_MODEL_ID):
    """Load Depth Anything V2 Metric Indoor Small processor and model once."""
    logger.info("Loading %s on device=%s...", model_id, device)
    dtype = get_depth_dtype(device)
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(
        model_id,
        dtype=dtype,
    ).to(device)
    model.eval()
    return processor, model


# ---------------------------------------------------------------------------
# Asynchronous Depth Worker
# ---------------------------------------------------------------------------


class AsyncDepthEstimator:
    """Runs Depth Anything V2 on a background thread so the camera loop never freezes."""

    def __init__(self, model, processor, dev: str, max_age_sec: float = DEPTH_MAX_AGE_SEC):
        self.model = model
        self.processor = processor
        self.device = dev
        self.dtype = get_depth_dtype(dev)
        self.max_age_sec = max_age_sec

        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_frame_id = 0
        self.latest_depth_map = None
        self.latest_depth_frame_id = -1
        self.latest_depth_timestamp = 0.0
        self.last_error = None

        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def submit_frame(self, bgr_frame: np.ndarray, frame_id: int | None = None) -> None:
        if bgr_frame is None or bgr_frame.size == 0:
            return
        with self.lock:
            self.latest_frame = bgr_frame.copy()
            if frame_id is None:
                self.latest_frame_id += 1
            else:
                self.latest_frame_id = int(frame_id)

    def get_depth_info(self, expected_shape: tuple[int, int] | None = None):
        """
        Return (depth_map, depth_frame_id, age_sec, is_fresh).
        Returns (None, -1, inf, False) if no valid non-stale depth map is available.
        """
        with self.lock:
            depth_map = self.latest_depth_map
            depth_frame_id = self.latest_depth_frame_id
            ts = self.latest_depth_timestamp

        if depth_map is None:
            return None, -1, float("inf"), False

        age_sec = max(0.0, time.monotonic() - ts)
        if age_sec > self.max_age_sec:
            return None, depth_frame_id, age_sec, False

        if expected_shape is not None and depth_map.shape[:2] != expected_shape:
            return None, depth_frame_id, age_sec, False

        if not np.any(np.isfinite(depth_map) & (depth_map > 0.0)):
            return None, depth_frame_id, age_sec, False

        return depth_map, depth_frame_id, age_sec, True

    def get_depth_map(self, expected_shape: tuple[int, int] | None = None):
        depth_map, _, _, is_fresh = self.get_depth_info(expected_shape=expected_shape)
        return depth_map if is_fresh else None

    def _infer_depth(self, frame: np.ndarray) -> np.ndarray:
        small_rgb = cv2.cvtColor(cv2.resize(frame, (384, 288)), cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(small_rgb)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {
            k: v.to(self.device, dtype=self.dtype)
            for k, v in inputs.items()
        }

        with torch.no_grad():
            pred = self.model(**inputs).predicted_depth

        depth_np = torch.nn.functional.interpolate(
            pred.float().unsqueeze(1),
            size=frame.shape[:2],
            mode="bilinear",
            align_corners=False,
        ).squeeze().cpu().numpy()
        return np.asarray(depth_np, dtype=np.float32)

    def _worker(self) -> None:
        while self.running:
            with self.lock:
                frame = self.latest_frame
                frame_id = self.latest_frame_id
                self.latest_frame = None

            if frame is None:
                time.sleep(0.005)
                continue

            try:
                depth_np = self._infer_depth(frame)
                if depth_np.ndim == 2 and np.any(np.isfinite(depth_np) & (depth_np > 0.0)):
                    with self.lock:
                        self.latest_depth_map = depth_np
                        self.latest_depth_frame_id = frame_id
                        self.latest_depth_timestamp = time.monotonic()
                        self.last_error = None
                else:
                    logger.warning("Depth worker produced invalid depth map for frame %d.", frame_id)
            except Exception as exc:
                with self.lock:
                    self.last_error = str(exc)
                logger.error("Depth inference error on frame %d: %s", frame_id, exc)
                time.sleep(0.05)

    def stop(self) -> None:
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Geometry, Hybrid YOLO Merging & Canonical Class Mapping
# ---------------------------------------------------------------------------


def compute_iou(box_a, box_b) -> float:
    xA = max(box_a[0], box_b[0])
    yA = max(box_a[1], box_b[1])
    xB = min(box_a[2], box_b[2])
    yB = min(box_a[3], box_b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / float(area_a + area_b - inter)


def is_box_inside(inner_box, outer_box, thresh: float = 0.65) -> bool:
    xA = max(inner_box[0], outer_box[0])
    yA = max(inner_box[1], outer_box[1])
    xB = min(inner_box[2], outer_box[2])
    yB = min(inner_box[3], outer_box[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    inner_area = max(1, (inner_box[2] - inner_box[0]) * (inner_box[3] - inner_box[1]))
    return (inter / float(inner_area)) >= thresh


def get_canonical_class_id(class_name: str) -> int:
    return CANONICAL_CLASS_IDS.get(class_name, CANONICAL_CLASS_IDS["object"])


def make_detection(class_name: str, confidence: float, xyxy: list[int]) -> dict:
    box = [int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])]
    return {
        "class_name": class_name,
        "class_id": get_canonical_class_id(class_name),
        "confidence": float(confidence),
        "bounding_box": box,
        "bbox": list(box),
        "track_id": -1,
        "raw_depth": None,
        "estimated_distance_cm": None,
    }


def merge_hybrid_detections(
    coco_raw: list[dict],
    custom_raw: list[dict],
    frame_height: int,
) -> list[dict]:
    """
    Merge COCO and custom best.pt detections using preserved deduplication rules.
    Each input dict has: raw_name, confidence, bounding_box [x1, y1, x2, y2].
    """
    detections: list[dict] = []

    # Step A: Base COCO YOLO (reliable Person, Chair, Table, Plant detection)
    for item in coco_raw:
        raw_name = item["raw_name"]
        if raw_name in COCO_TO_WHEELCHAIR:
            x1, y1, x2, y2 = item["bounding_box"]
            if x2 > x1 and y2 > y1:
                detections.append(
                    make_detection(
                        COCO_TO_WHEELCHAIR[raw_name],
                        item["confidence"],
                        [x1, y1, x2, y2],
                    )
                )

    # Step B: Custom best.pt (Door, Stair, Chair, Table, Vehicle, unknown 'object')
    for item in custom_raw:
        raw_name = item["raw_name"]
        conf = float(item["confidence"])
        xyxy = [int(v) for v in item["bounding_box"]]
        if xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]:
            continue

        mapped_name = "object" if (raw_name in ("objects", "object") or conf < 0.40) else raw_name

        # Reject false 'Stair' predictions floating near the ceiling/upper screen
        if mapped_name == "Stair" and xyxy[1] < int(frame_height * 0.35):
            continue

        skip = False
        for existing in detections:
            ex_box = existing["bounding_box"]
            if (
                compute_iou(xyxy, ex_box) > 0.35
                or is_box_inside(xyxy, ex_box)
                or is_box_inside(ex_box, xyxy)
            ):
                # NEVER overwrite a Person detection with Stair/Door/object
                if existing["class_name"] != "Person" and mapped_name in ("Door", "Stair") and conf >= 0.45:
                    existing["class_name"] = mapped_name
                    existing["class_id"] = get_canonical_class_id(mapped_name)
                    existing["confidence"] = conf
                skip = True
                break

        if not skip:
            detections.append(make_detection(mapped_name, conf, xyxy))

    return detections


def detect_hybrid_yolo(
    frame: np.ndarray,
    custom_model,
    coco_model,
    use_hybrid: bool,
    device: str,
) -> list[dict]:
    """Run hybrid YOLO inference (yolo11n.pt + best.pt) and return merged canonical detections."""
    h, _, _ = frame.shape
    coco_raw: list[dict] = []
    custom_raw: list[dict] = []

    if use_hybrid and coco_model is not None:
        coco_results = coco_model.predict(source=frame, conf=0.35, device=device, verbose=False)
        for r in coco_results:
            for box in r.boxes:
                raw_name = coco_model.names[int(box.cls[0])]
                coco_raw.append({
                    "raw_name": raw_name,
                    "confidence": float(box.conf[0]),
                    "bounding_box": list(map(int, box.xyxy[0])),
                })

    custom_results = custom_model.predict(source=frame, conf=0.35, device=device, verbose=False)
    for r in custom_results:
        for box in r.boxes:
            raw_name = custom_model.names[int(box.cls[0])]
            custom_raw.append({
                "raw_name": raw_name,
                "confidence": float(box.conf[0]),
                "bounding_box": list(map(int, box.xyxy[0])),
            })

    return merge_hybrid_detections(coco_raw, custom_raw, frame_height=h)


# ---------------------------------------------------------------------------
# ByteTrack Integration Helpers
# ---------------------------------------------------------------------------


def detections_to_supervision(detections: list[dict]) -> sv.Detections:
    """Convert canonical detection dictionaries to supervision.Detections preserving order."""
    if not detections:
        return sv.Detections(
            xyxy=np.empty((0, 4), dtype=np.float32),
            confidence=np.empty((0,), dtype=np.float32),
            class_id=np.empty((0,), dtype=int),
        )

    xyxy = np.array([d["bounding_box"] for d in detections], dtype=np.float32)
    confidence = np.array([d["confidence"] for d in detections], dtype=np.float32)
    class_id = np.array([d["class_id"] for d in detections], dtype=int)
    return sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)


def track_detections(tracker: WheelchairByteTracker, detections: list[dict]) -> list[dict]:
    """
    Run class-aware ByteTrack once for the frame and attach track_id to each detection
    without altering detection ordering.
    """
    sv_dets = detections_to_supervision(detections)
    tracked = tracker.update(sv_dets)

    if tracked.tracker_id is not None and len(tracked.tracker_id) == len(detections):
        for det, tid in zip(detections, tracked.tracker_id):
            det["track_id"] = int(tid)
    else:
        for det in detections:
            det["track_id"] = -1

    return detections


# ---------------------------------------------------------------------------
# Depth Sampling, Calibration & Pothole Detection
# ---------------------------------------------------------------------------


def get_raw_box_depth_cm(depth_map_m: np.ndarray | None, box) -> float | None:
    """
    Compute radial raw distance in cm using a robust central-region median
    (with edge-cropping shift and preserved off-axis cosine correction).
    Returns None if depth_map_m or sampled depth values are invalid.
    """
    if depth_map_m is None or not isinstance(depth_map_m, np.ndarray) or depth_map_m.ndim != 2:
        return None
    if depth_map_m.size == 0:
        return None

    h_img, w_img = depth_map_m.shape
    x1 = max(0, int(box[0]))
    y1 = max(0, int(box[1]))
    x2 = min(w_img, int(box[2]))
    y2 = min(h_img, int(box[3]))
    if x2 <= x1 or y2 <= y1:
        return None

    bw, bh = max(x2 - x1, 1), max(y2 - y1, 1)

    # Shift horizontal sampling window toward the visible body if cropped at screen edge
    if x1 <= 10:
        px1, px2 = int(x1 + 0.20 * bw), int(x1 + 0.55 * bw)
    elif x2 >= w_img - 10:
        px1, px2 = int(x2 - 0.55 * bw), int(x2 - 0.20 * bw)
    else:
        px1, px2 = int(x1 + 0.42 * bw), int(x2 - 0.42 * bw)

    py1 = int(y1 + 0.42 * bh)
    py2 = int(y1 + 0.62 * bh)

    ry1 = max(py1, y1)
    ry2 = max(py2, ry1 + 1)
    rx1 = max(px1, x1)
    rx2 = max(px2, rx1 + 1)
    ry2 = min(ry2, y2)
    rx2 = min(rx2, x2)

    patch = depth_map_m[ry1:ry2, rx1:rx2]
    valid_vals = patch[np.isfinite(patch) & (patch > 0.0)]

    if valid_vals.size == 0:
        full_patch = depth_map_m[y1:y2, x1:x2]
        valid_vals = full_patch[np.isfinite(full_patch) & (full_patch > 0.0)]
        if valid_vals.size == 0:
            return None

    # Robust central-region median prevents background pixels from skewing the estimate
    z_cm = float(np.median(valid_vals)) * 100.0
    if not math.isfinite(z_cm) or z_cm <= 0.0:
        return None

    # Gentle off-axis radial distance correction capped at ~15%
    box_cx = (x1 + x2) / 2.0
    dx = box_cx - (w_img / 2.0)
    cos_theta = FX_640 / math.sqrt(FX_640 * FX_640 + dx * dx)
    radial_raw_cm = z_cm / max(cos_theta, 0.85)
    return radial_raw_cm


def calibrate_distance_cm(raw_cm: float | None, slope: float = DEPTH_SLOPE, offset_cm: float = DEPTH_OFFSET_CM) -> float | None:
    if raw_cm is None or not math.isfinite(raw_cm) or raw_cm <= 0.0:
        return None
    return float(max(5.0, slope * raw_cm + offset_cm))


def attach_distances(
    detections: list[dict],
    depth_map: np.ndarray | None,
    slope: float = DEPTH_SLOPE,
    offset_cm: float = DEPTH_OFFSET_CM,
) -> list[dict]:
    """Attach raw_depth (cm) and calibrated estimated_distance_cm to each detection."""
    for det in detections:
        raw_cm = get_raw_box_depth_cm(depth_map, det["bounding_box"])
        dist_cm = calibrate_distance_cm(raw_cm, slope=slope, offset_cm=offset_cm)
        det["raw_depth"] = raw_cm
        det["estimated_distance_cm"] = dist_cm
    return detections


def detect_potholes_from_depth(
    bgr_frame: np.ndarray,
    depth_map_m: np.ndarray | None,
    slope: float,
    offset_cm: float,
    obstacle_boxes: list[list[int]],
) -> list[dict]:
    """Detects sudden downward ground depressions strictly in the bottom floor region."""
    if depth_map_m is None or depth_map_m.ndim != 2:
        return []

    h, w = depth_map_m.shape
    if bgr_frame.shape[:2] != (h, w):
        return []

    ground_y1 = int(h * 0.72)  # True floor strip only (avoids windows/walls)
    ground_y2 = int(h * 0.96)
    if ground_y2 <= ground_y1:
        return []

    raw_roi = depth_map_m[ground_y1:ground_y2, :]
    if not np.all(np.isfinite(raw_roi)):
        raw_roi = np.nan_to_num(raw_roi, nan=0.0, posinf=0.0, neginf=0.0)

    ground_roi = raw_roi * slope
    smooth_surface = cv2.GaussianBlur(ground_roi.astype(np.float32), (41, 41), 0)
    depth_drop = ground_roi - smooth_surface

    # Mask out bright window reflections/glare
    gray_roi = cv2.cvtColor(bgr_frame[ground_y1:ground_y2, :], cv2.COLOR_BGR2GRAY)
    not_glare = gray_roi < 215

    void_mask = ((depth_drop > POTHOLE_DEPTH_DROP_M) & not_glare).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    void_mask = cv2.morphologyEx(void_mask, cv2.MORPH_OPEN, kernel)
    void_mask = cv2.morphologyEx(void_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(void_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    potholes = []

    for cnt in contours:
        if cv2.contourArea(cnt) < 400:
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        fx1, fy1 = x, ground_y1 + y
        fx2, fy2 = fx1 + cw, fy1 + ch

        if any(not (fx2 < ob[0] or fx1 > ob[2] or fy2 < ob[1] or fy1 > ob[3]) for ob in obstacle_boxes):
            continue

        patch = depth_map_m[fy1:fy2, fx1:fx2]
        valid = patch[np.isfinite(patch) & (patch > 0.0)]
        if valid.size == 0:
            continue

        raw_cm = float(np.median(valid)) * 100.0
        dist_cm = max(5.0, slope * raw_cm + offset_cm)
        drop_cm = float(np.max(depth_drop[y:y + ch, x:x + cw])) * 100.0
        potholes.append({"box": [fx1, fy1, fx2, fy2], "dist_cm": dist_cm, "drop_cm": drop_cm})

    return potholes


# ---------------------------------------------------------------------------
# Three-Zone Navigation & Risk Evaluation Logic
# ---------------------------------------------------------------------------


def decide_steering_action(
    left_dist: float,
    center_dist: float,
    right_dist: float,
    center_obj: str,
    locked_random_side: str | None,
    left_count: int = 0,
    right_count: int = 0,
    left_unknown: bool = False,
    center_unknown: bool = False,
    right_unknown: bool = False,
    center_unknown_obj: str | None = None,
):
    left_clear = (not left_unknown) and (left_dist > SIDE_CLEAR_CM)
    right_clear = (not right_unknown) and (right_dist > SIDE_CLEAR_CM)

    if center_dist > DIST_SLOW_CM:
        if center_unknown:
            obj_name = center_unknown_obj or "Obstacle"
            return f"STOP: {obj_name} (DISTANCE UNAVAILABLE)", (0, 0, 255), None
        return "PROCEED STRAIGHT", (0, 255, 0), None

    if left_clear and not right_clear:
        return f"STEER LEFT (Center {center_obj} @ {center_dist:.0f}cm, Right Blocked)", (0, 215, 255), "LEFT"
    elif right_clear and not left_clear:
        return f"STEER RIGHT (Center {center_obj} @ {center_dist:.0f}cm, Left Blocked)", (0, 215, 255), "RIGHT"
    elif left_clear and right_clear:
        chosen = locked_random_side if locked_random_side is not None else random.choice(["LEFT", "RIGHT"])
        return f"STEER {chosen} [FREE CHOICE] ({center_obj} @ {center_dist:.0f}cm)", (255, 200, 0), chosen
    else:
        # Risk Evaluation when both Left & Right are below SIDE_CLEAR_CM
        if left_unknown or right_unknown or (left_dist <= DIST_STOP_CM and right_dist <= DIST_STOP_CM):
            return f"STOP: ALL PATHS BLOCKED ({center_obj} @ {center_dist:.0f}cm)", (0, 0, 255), None

        if left_count < right_count:
            return f"STEER LEFT [LOW RISK: {left_count} vs {right_count} obj]", (0, 140, 255), "LEFT"
        elif right_count < left_count:
            return f"STEER RIGHT [LOW RISK: {right_count} vs {left_count} obj]", (0, 140, 255), "RIGHT"
        elif left_dist > right_dist + 10.0:
            return f"STEER LEFT [EQUAL OBJ ({left_count}), MORE SPACE: {left_dist:.0f}cm]", (0, 140, 255), "LEFT"
        elif right_dist > left_dist + 10.0:
            return f"STEER RIGHT [EQUAL OBJ ({right_count}), MORE SPACE: {right_dist:.0f}cm]", (0, 140, 255), "RIGHT"
        else:
            return f"STOP: EQUAL HIGH RISK BOTH SIDES ({left_count} obj each)", (0, 0, 255), None


def evaluate_navigation(
    detections: list[dict],
    potholes: list[dict],
    frame_width: int,
    locked_random_side: str | None,
) -> dict:
    """
    Evaluate Left, Center, and Right navigation zones from tracked detections and potholes.
    Missing depth estimates on detected obstacles are never treated as safe distances.
    """
    corridor_left = int(frame_width * 0.30)
    corridor_right = int(frame_width * 0.70)

    min_left_dist = 999.0
    min_center_dist = 999.0
    min_right_dist = 999.0
    left_obj_count = 0
    right_obj_count = 0
    center_blocking_obj = "None"

    left_unknown = False
    center_unknown = False
    right_unknown = False
    center_unknown_obj = None
    calibration_raw_cm = None

    def assign_zone_distance(box_coords, dist_val, raw_val, obj_label):
        nonlocal min_left_dist, min_center_dist, min_right_dist, center_blocking_obj
        nonlocal left_obj_count, right_obj_count
        nonlocal left_unknown, center_unknown, right_unknown, center_unknown_obj, calibration_raw_cm

        bx1, _, bx2, _ = box_coords
        # Central 60% horizontally so slightly wide shoulders don't false-block side zones
        margin = int((bx2 - bx1) * 0.20)
        eff_x1 = bx1 + margin
        eff_x2 = bx2 - margin

        in_left = eff_x1 < corridor_left
        in_center = eff_x2 > corridor_left and eff_x1 < corridor_right
        in_right = eff_x2 > corridor_right

        if dist_val is None:
            if in_left:
                left_unknown = True
            if in_center:
                center_unknown = True
                if center_unknown_obj is None:
                    center_unknown_obj = obj_label
            if in_right:
                right_unknown = True
            return

        if in_left:
            if dist_val <= SIDE_CLEAR_CM:
                left_obj_count += 1
            if dist_val < min_left_dist:
                min_left_dist = dist_val
        if in_center and dist_val < min_center_dist:
            min_center_dist = dist_val
            center_blocking_obj = obj_label
            if raw_val is not None:
                calibration_raw_cm = raw_val
        if in_right:
            if dist_val <= SIDE_CLEAR_CM:
                right_obj_count += 1
            if dist_val < min_right_dist:
                min_right_dist = dist_val

    for det in detections:
        assign_zone_distance(
            det["bounding_box"],
            det.get("estimated_distance_cm"),
            det.get("raw_depth"),
            det["class_name"],
        )

    for ph in potholes:
        assign_zone_distance(ph["box"], ph["dist_cm"], None, "Pothole")

    decision_text, banner_color, next_locked_side = decide_steering_action(
        min_left_dist,
        min_center_dist,
        min_right_dist,
        center_blocking_obj,
        locked_random_side,
        left_count=left_obj_count,
        right_count=right_obj_count,
        left_unknown=left_unknown,
        center_unknown=center_unknown,
        right_unknown=right_unknown,
        center_unknown_obj=center_unknown_obj,
    )

    return {
        "corridor_left": corridor_left,
        "corridor_right": corridor_right,
        "min_left_dist": min_left_dist,
        "min_center_dist": min_center_dist,
        "min_right_dist": min_right_dist,
        "left_obj_count": left_obj_count,
        "right_obj_count": right_obj_count,
        "left_unknown": left_unknown,
        "center_unknown": center_unknown,
        "right_unknown": right_unknown,
        "center_blocking_obj": center_blocking_obj,
        "calibration_raw_cm": calibration_raw_cm,
        "decision_text": decision_text,
        "banner_color": banner_color,
        "locked_random_side": next_locked_side,
    }


# ---------------------------------------------------------------------------
# Cross-Platform Camera Initialization
# ---------------------------------------------------------------------------


def get_camera_backends() -> list[tuple[str, int]]:
    """Return ordered OpenCV VideoCapture backends for the current OS."""
    system = platform.system()
    if system == "Windows":
        return [
            ("CAP_DSHOW", cv2.CAP_DSHOW),
            ("CAP_MSMF", cv2.CAP_MSMF),
            ("CAP_ANY", cv2.CAP_ANY),
        ]
    if system == "Darwin":
        return [
            ("CAP_AVFOUNDATION", cv2.CAP_AVFOUNDATION),
            ("CAP_ANY", cv2.CAP_ANY),
        ]
    return [
        ("CAP_V4L2", cv2.CAP_V4L2),
        ("CAP_ANY", cv2.CAP_ANY),
    ]


def open_webcam(camera_index: int = 0, width: int = 640, height: int = 480) -> cv2.VideoCapture:
    """Open webcam using OS-appropriate backends and verify frames can actually be read."""
    system = platform.system()
    for name, backend in get_camera_backends():
        cap = cv2.VideoCapture(camera_index, backend)
        if not cap.isOpened():
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        ok, test_frame = cap.read()
        if ok and test_frame is not None and test_frame.size > 0:
            actual_h, actual_w = test_frame.shape[:2]
            logger.info(
                "Webcam opened on %s using %s (%dx%d)",
                system,
                name,
                actual_w,
                actual_h,
            )
            return cap

        cap.release()

    if system == "Darwin":
        hint = "Check System Settings -> Privacy & Security -> Camera."
    elif system == "Windows":
        hint = "Check Windows Camera privacy settings and ensure a webcam is connected."
    else:
        hint = "Check /dev/video* permissions and camera connection."
    raise RuntimeError(f"Cannot open webcam (index={camera_index}) on {system}. {hint}")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def format_detection_label(det: dict) -> str:
    """Format readable detection label with class, track ID, confidence, and distance."""
    tid = det.get("track_id", -1)
    id_str = f"ID {tid}" if tid is not None and tid >= 0 else "ID Pending"
    dist_cm = det.get("estimated_distance_cm")
    dist_str = f"{dist_cm:.0f} cm" if dist_cm is not None else "DISTANCE UNAVAILABLE"
    return f"{det['class_name']} | {id_str} | Conf {det['confidence']:.2f} | {dist_str}"


def _draw_corner_accents(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: tuple[int, int, int]) -> None:
    """Draw corner markers to visually distinguish confirmed tracks from pending tracks."""
    corner_len = max(6, min(14, (x2 - x1) // 4, (y2 - y1) // 4))
    t = 3
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, t)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, t)
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, t)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, t)
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, t)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, t)
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, t)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, t)


def draw_frame_overlay(
    frame: np.ndarray,
    detections: list[dict],
    potholes: list[dict],
    nav_state: dict,
    fps: float,
    terrain_decision: dict | None = None,
) -> np.ndarray:
    """Render bounding boxes, ByteTrack IDs, distances, ramp overlays, 3-zone guides, and HUD."""
    h, w, _ = frame.shape
    corridor_left = nav_state["corridor_left"]
    corridor_right = nav_state["corridor_right"]

    # Draw Ramp / Terrain boxes first so obstacle boxes render cleanly on top
    if terrain_decision is not None:
        RampNavigator.draw_overlay(frame, terrain_decision)

    for det in detections:
        x1, y1, x2, y2 = det["bounding_box"]
        dist_cm = det.get("estimated_distance_cm")
        tid = det.get("track_id", -1)
        is_confirmed = tid is not None and tid >= 0

        if dist_cm is None:
            color = (0, 255, 255)  # Yellow warning for unavailable distance
            thickness = 2
        elif dist_cm <= DIST_STOP_CM:
            color = (0, 0, 255)    # Red stop warning
            thickness = 3
        elif dist_cm <= DIST_SLOW_CM:
            color = (0, 165, 255)  # Orange caution
            thickness = 2
        else:
            color = (0, 255, 0) if is_confirmed else (255, 220, 0)  # Green confirmed vs cyan-blue pending
            thickness = 2

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        if is_confirmed:
            _draw_corner_accents(frame, x1, y1, x2, y2, color)

        label = format_detection_label(det)
        text_y = max(y1 - 8, 58)
        cv2.putText(
            frame,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            color,
            2,
        )

    for ph in potholes:
        px1, py1, px2, py2 = ph["box"]
        dist_cm = ph["dist_cm"]
        drop_cm = ph["drop_cm"]
        cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 0, 255), 2)
        cv2.putText(
            frame,
            f"Pothole (-{drop_cm:.0f}cm) | {dist_cm:.1f} cm",
            (px1, max(py1 - 8, 58)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 0, 255),
            2,
        )

    # 3-zone lines & HUD
    cv2.line(frame, (corridor_left, 45), (corridor_left, h), (200, 200, 200), 1)
    cv2.line(frame, (corridor_right, 45), (corridor_right, h), (200, 200, 200), 1)

    cv2.rectangle(frame, (0, 0), (w, 45), (25, 25, 25), -1)
    cv2.putText(
        frame,
        f"{nav_state['decision_text']} | FPS:{fps:.1f}",
        (10, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        nav_state["banner_color"],
        2,
    )

    cv2.rectangle(frame, (0, h - 30), (w, h), (25, 25, 25), -1)

    def _zone_tag(prefix: str, dist: float, unknown: bool, threshold: float, count: int | None = None):
        count_suffix = f" ({count} obj)" if count is not None else ""
        if dist < 900.0:
            tag = f"{prefix}: {dist:.0f}cm{count_suffix}"
            col = (0, 0, 255) if dist <= threshold else (0, 255, 0)
        elif unknown:
            tag = f"{prefix}: DIST UNAVAIL"
            col = (0, 255, 255)
        else:
            tag = f"{prefix}: CLEAR{count_suffix}"
            col = (0, 255, 0)
        return tag, col

    left_tag, left_col = _zone_tag("L", nav_state["min_left_dist"], nav_state["left_unknown"], SIDE_CLEAR_CM, nav_state["left_obj_count"])
    cent_tag, cent_col = _zone_tag("C", nav_state["min_center_dist"], nav_state["center_unknown"], DIST_SLOW_CM)
    right_tag, right_col = _zone_tag("R", nav_state["min_right_dist"], nav_state["right_unknown"], SIDE_CLEAR_CM, nav_state["right_obj_count"])

    cv2.putText(frame, left_tag, (12, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, left_col, 2)
    cv2.putText(frame, cent_tag, (corridor_left + 35, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, cent_col, 2)
    cv2.putText(frame, right_tag, (corridor_right + 12, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, right_col, 2)
    return frame


# ---------------------------------------------------------------------------
# Integrated Frame Processing & Main Loop
# ---------------------------------------------------------------------------


def process_frame(
    frame: np.ndarray,
    custom_model,
    coco_model,
    use_hybrid: bool,
    device: str,
    tracker: WheelchairByteTracker,
    depth_map: np.ndarray | None,
    slope: float = DEPTH_SLOPE,
    offset_cm: float = DEPTH_OFFSET_CM,
    locked_random_side: str | None = None,
    ramp_nav: RampNavigator | None = None,
):
    """Run one complete pipeline step: Hybrid YOLO -> ByteTrack -> Depth -> Ramp/Terrain -> Navigation."""
    detections = detect_hybrid_yolo(frame, custom_model, coco_model, use_hybrid, device)
    track_detections(tracker, detections)
    attach_distances(detections, depth_map, slope=slope, offset_cm=offset_cm)

    obstacle_boxes = [d["bounding_box"] for d in detections]
    potholes = (
        detect_potholes_from_depth(frame, depth_map, slope, offset_cm, obstacle_boxes)
        if depth_map is not None
        else []
    )

    nav_state = evaluate_navigation(
        detections,
        potholes,
        frame_width=frame.shape[1],
        locked_random_side=locked_random_side,
    )

    terrain_decision = {"active": False, "detections": []}
    if ramp_nav is not None and ramp_nav.available:
        terrain_dets = ramp_nav.detect_terrain(frame, device=device)
        terrain_decision = ramp_nav.evaluate_terrain_decision(
            frame,
            terrain_dets,
            depth_map_m=depth_map,
            depth_slope=slope,
            depth_offset_cm=offset_cm,
        )
        # Priority Arbitration:
        # 1. Hard collision obstacles always override traversable ramp guidance.
        # 2. Terrain hazards (crack/boundary/stair) & ramp alignment engage when path has no blocking obstacle.
        if terrain_decision["active"] and nav_state["decision_text"] == "PROCEED STRAIGHT":
            nav_state["decision_text"] = terrain_decision["state"]
            nav_state["banner_color"] = terrain_decision["banner_color"]

    return detections, potholes, nav_state, terrain_decision


def main():
    parser = argparse.ArgumentParser(description="Smart Wheelchair Hybrid YOLO + ByteTrack + Depth V2 + Ramp Demo")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--source", type=str, default=None, help="Optional video file path instead of webcam")
    parser.add_argument("--windowed", action="store_true", help="Start in windowed mode instead of fullscreen")
    args = parser.parse_args()

    device = get_device()
    logger.info("Running on device: %s", device)

    script_dir = Path(__file__).resolve().parent
    custom_model, coco_model, use_hybrid = load_yolo_models(script_dir)
    depth_processor, depth_model = load_depth_model(device)

    ramp_nav = RampNavigator(project_dir=script_dir, conf_thresh=0.40)
    if ramp_nav.available:
        logger.info("Ramp/Terrain Model Active: %s", ramp_nav.weights_path)
    else:
        logger.warning("Ramp model weights not found — running without ramp/terrain detection.")

    tracker = WheelchairByteTracker(
        frame_rate=30,
        lost_track_buffer=30,
        track_activation_threshold=0.25,
        minimum_consecutive_frames=1,
        minimum_iou_threshold=0.1,
        high_conf_det_threshold=0.35,
    )

    if args.source is not None:
        cap = cv2.VideoCapture(args.source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {args.source}")
    else:
        cap = open_webcam(camera_index=args.camera, width=640, height=480)

    WINDOW_NAME = "Smart Wheelchair - YOLO + ByteTrack + Depth V2 + Ramp/Terrain"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    is_fullscreen = not args.windowed
    cv2.setWindowProperty(
        WINDOW_NAME,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
    )

    depth_worker = AsyncDepthEstimator(depth_model, depth_processor, device)

    slope = DEPTH_SLOPE
    offset_cm = DEPTH_OFFSET_CM
    cal_point_60 = None
    cal_point_150 = None

    logger.info("Pipeline Active: Hybrid YOLO + ByteTrack + Depth Anything V2 + Ramp/Terrain + 3-Zone Navigation")
    logger.info("Controls: 'f' toggle fullscreen | '1' at 60cm & '2' at 150cm | 'c' at 100cm | 'q' or Ctrl+C quit.")

    prev_time = time.perf_counter()
    fps = 0.0
    frame_id = 0
    locked_random_choice = None
    last_printed_decision = ""

    try:
        while True:
            success, frame = cap.read()
            if not success or frame is None:
                logger.info("End of video stream or failed camera read; exiting.")
                break

            frame_id += 1
            curr_time = time.perf_counter()
            inst_fps = 1.0 / max(curr_time - prev_time, 1e-6)
            fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)
            prev_time = curr_time

            depth_worker.submit_frame(frame, frame_id=frame_id)
            depth_map = depth_worker.get_depth_map(expected_shape=frame.shape[:2])

            detections, potholes, nav_state, terrain_decision = process_frame(
                frame=frame,
                custom_model=custom_model,
                coco_model=coco_model,
                use_hybrid=use_hybrid,
                device=device,
                tracker=tracker,
                depth_map=depth_map,
                slope=slope,
                offset_cm=offset_cm,
                locked_random_side=locked_random_choice,
                ramp_nav=ramp_nav,
            )
            locked_random_choice = nav_state["locked_random_side"]
            calibration_raw_cm = nav_state["calibration_raw_cm"]

            simple_cmd = nav_state["decision_text"].split(" (")[0]
            if simple_cmd != last_printed_decision:
                l_str = f"{nav_state['min_left_dist']:.0f}cm/{nav_state['left_obj_count']}obj" if nav_state["min_left_dist"] < 900 else ("UNAVAIL" if nav_state["left_unknown"] else "CLEAR")
                c_str = f"{nav_state['min_center_dist']:.0f}cm" if nav_state["min_center_dist"] < 900 else ("UNAVAIL" if nav_state["center_unknown"] else "CLEAR")
                r_str = f"{nav_state['min_right_dist']:.0f}cm/{nav_state['right_obj_count']}obj" if nav_state["min_right_dist"] < 900 else ("UNAVAIL" if nav_state["right_unknown"] else "CLEAR")
                logger.info("[STEER DECISION] %s | Zones -> L:%s | C:%s | R:%s", nav_state["decision_text"], l_str, c_str, r_str)
                last_printed_decision = simple_cmd

            draw_frame_overlay(frame, detections, potholes, nav_state, fps, terrain_decision=terrain_decision)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("f"), ord("F")):
                is_fullscreen = not is_fullscreen
                cv2.setWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
                )
            elif key == ord("1") and calibration_raw_cm is not None:
                cal_point_60 = (calibration_raw_cm, 60.0)
                logger.info("[CAL 1/2] Recorded 60 cm (raw=%.1f cm). Move to 150 cm and press '2'.", calibration_raw_cm)
                if cal_point_150 is not None and abs(cal_point_150[0] - cal_point_60[0]) > 5.0:
                    slope = (150.0 - 60.0) / (cal_point_150[0] - cal_point_60[0])
                    offset_cm = 60.0 - slope * cal_point_60[0]
                    logger.info("[CALIBRATED 2-PT] DEPTH_SLOPE = %.3f, DEPTH_OFFSET_CM = %.1f", slope, offset_cm)
            elif key == ord("2") and calibration_raw_cm is not None:
                cal_point_150 = (calibration_raw_cm, 150.0)
                logger.info("[CAL 2/2] Recorded 150 cm (raw=%.1f cm).", calibration_raw_cm)
                if cal_point_60 is not None and abs(cal_point_150[0] - cal_point_60[0]) > 5.0:
                    slope = (150.0 - 60.0) / (cal_point_150[0] - cal_point_60[0])
                    offset_cm = 60.0 - slope * cal_point_60[0]
                    logger.info("[CALIBRATED 2-PT] DEPTH_SLOPE = %.3f, DEPTH_OFFSET_CM = %.1f", slope, offset_cm)
            elif key in (ord("c"), ord("C")) and calibration_raw_cm is not None and calibration_raw_cm > 0:
                slope = 100.0 / calibration_raw_cm
                offset_cm = 0.0
                logger.info("[CALIBRATED 1-PT] DEPTH_SLOPE = %.3f", slope)
    except KeyboardInterrupt:
        logger.info("Interrupted by user (Ctrl+C). Shutting down cleanly...")
    finally:
        depth_worker.stop()
        cap.release()
        cv2.destroyAllWindows()



if __name__ == "__main__":
    main()











