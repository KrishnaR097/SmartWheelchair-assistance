# Smart Wheelchair — Hybrid YOLO + ByteTrack + Depth Anything V2 Integration

## 1. Architecture

The real-time assistance pipeline in `live_demo.py` integrates four modular stages:

1. **Cross-Platform Frame Capture (`open_webcam`)**
   - Automatically selects OS-appropriate OpenCV capture backends:
     - **Windows**: `CAP_DSHOW` -> `CAP_MSMF` -> `CAP_ANY`
     - **macOS**: `CAP_AVFOUNDATION` -> `CAP_ANY`
     - **Linux**: `CAP_V4L2` -> `CAP_ANY`
   - Verifies that `cap.isOpened()` is true and a non-empty frame can be read at `640x480`.

2. **Hybrid YOLO Object Detection (`load_yolo_models`, `detect_hybrid_yolo`, `merge_hybrid_detections`)**
   - Runs `yolo11n.pt` (COCO pretrained, mapped via `COCO_TO_WHEELCHAIR`) and `best.pt` (custom classes: `Chair`, `Door`, `Person`, `Stair`, `Table`, `Vehicle`, `objects`).
   - Merges detections using IoU (`> 0.35`) and containment (`>= 0.65`) rules without overwriting `Person` detections with `Door`/`Stair`, filtering ceiling-level false `Stair` boxes (`y1 < 0.35 * H`), and mapping every detection to a canonical `class_id` in `CANONICAL_CLASS_IDS`.

3. **Class-Aware Multi-Object Tracking (`src/tracking/bytetrack_tracker.py` -> `WheelchairByteTracker`)**
   - Wraps `trackers==2.7.1` `ByteTrackTracker` with one independent tracker instance per `class_id` so different classes never associate with one another.
   - Maps `(class_id, local_id)` to a globally unique `track_id` (`>= 1`), preserving input detection order via `input_index`.
   - Unconfirmed detections on their spawning frame carry `track_id = -1` (displayed as `ID Pending`).

4. **Asynchronous Depth Estimation & Calibration (`AsyncDepthEstimator`, `get_raw_box_depth_cm`, `attach_distances`)**
   - Runs `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` on a background daemon thread (`384x288` input interpolated back to frame size).
   - Uses FP16 on Apple Silicon (`mps`) and FP32 on CPU/other backends.
   - Tracks depth freshness (`DEPTH_MAX_AGE_SEC = 1.5s`) and rejects stale, wrong-dimension, or all-NaN/non-positive depth maps.
   - Samples a robust central-region median inside each detection's bounding box (with edge-crop shifting), applies preserved radial correction (`FX_640 = 600.0`, capped at `cos_theta >= 0.85`), and calibrates via `max(5.0, DEPTH_SLOPE * raw_cm + DEPTH_OFFSET_CM)` (`DEPTH_SLOPE = 0.32`, `DEPTH_OFFSET_CM = 5.0`).

5. **Three-Zone Navigation & Visualization (`evaluate_navigation`, `decide_steering_action`, `draw_frame_overlay`)**
   - Evaluates Left (`< 30%`), Center (`30%–70%`), and Right (`> 70%`) zones plus floor pothole detection (`detect_potholes_from_depth`).
   - Any detected obstacle whose distance is unavailable (`None`) is treated conservatively as unsafe (`STOP: <obj> (DISTANCE UNAVAILABLE)` in Center; blocked in Left/Right), never as clear.

---

## 2. Data Flow

```text
Webcam / Video Frame (640x480 BGR)
   │
   ├──► AsyncDepthEstimator (background thread, Depth Anything V2 Metric Indoor Small)
   │         └─► Latest fresh depth_map (H x W float32 meters) or None
   │
   └──► Hybrid YOLO (yolo11n.pt + best.pt) -> merge_hybrid_detections()
             └─► List[dict]: {class_name, class_id, confidence, bounding_box, bbox}
                   │
                   ▼
             WheelchairByteTracker.update() (1 call/frame, class-aware)
                   └─► Attaches track_id (>= 1 or -1 for Pending)
                         │
                         ▼
                   attach_distances(detections, depth_map)
                         └─► Attaches raw_depth (cm) & estimated_distance_cm (or None)
                               │
                               ▼
                         evaluate_navigation() + detect_potholes_from_depth()
                               └─► Left / Center / Right clearances & steering decision
                                     │
                                     ▼
                               draw_frame_overlay() -> OpenCV Window
```

Each detection dictionary carries:
- `class_name`: Canonical label (`Person`, `Chair`, `Table`, `Door`, `Stair`, `Vehicle`, `Tree/Plant`, `object`)
- `class_id`: Integer ID from `CANONICAL_CLASS_IDS`
- `confidence`: Detection confidence (`float`)
- `bounding_box` / `bbox`: `[x1, y1, x2, y2]` integer pixel coordinates
- `track_id`: Persistent integer ID (`>= 1`) or `-1` when pending
- `raw_depth`: Radial-corrected raw depth in cm (`float | None`)
- `estimated_distance_cm`: Calibrated distance in cm (`float | None`)

---

## 3. Dependencies

Install inside a Python 3.10–3.13 virtual environment:

```bash
pip install -r requirements.txt
```

Core packages:
- `ultralytics` (`best.pt` + `yolo11n.pt`)
- `transformers`, `torch`, `torchvision`, `pillow` (`Depth-Anything-V2-Metric-Indoor-Small-hf`)
- `trackers==2.7.1`, `supervision`, `scipy`, `numpy` (`WheelchairByteTracker`)
- `opencv-python` (camera capture, visualization, image ops)

---

## 4. How to Run

From inside the `SmartWheelchair` directory:

**Windows:**
```powershell
.venv\Scripts\python.exe live_demo.py
```

**macOS / Linux:**
```bash
python live_demo.py
```

Optional flags:
- `--camera 1` to select a non-default webcam index
- `--source path/to/video.mp4` to run against a saved video file
- `--windowed` to start in a normal window instead of fullscreen

Runtime keyboard controls:
- `q` / `Q` / `Esc` (or `Ctrl+C` in terminal): Cleanly stop depth thread, release camera, and exit
- `f` / `F`: Toggle fullscreen
- `1` (at 60 cm) and `2` (at 150 cm): Interactive 2-point depth calibration
- `c` / `C` (at 100 cm): Quick 1-point depth calibration

---

## 5. Expected Outputs

- **OpenCV Live Window**:
  - Bounding boxes colored by risk/status:
    - Green + corner accents: Confirmed track at safe distance (`> 120 cm`)
    - Cyan-yellow (no corner accents): Pending track (`track_id == -1`)
    - Orange: Caution (`60–120 cm`)
    - Red (thick border): Stop warning (`<= 60 cm`)
    - Yellow: `DISTANCE UNAVAILABLE`
    - Magenta: Floor pothole / void warning
  - Per-object label format: `Person | ID 1 | Conf 0.91 | 125 cm` (or `ID Pending` / `DISTANCE UNAVAILABLE`).
  - Top HUD: Steering decision (`PROCEED STRAIGHT`, `STEER LEFT`, `STEER RIGHT`, `STOP: ...`) and live measured `FPS`.
  - Bottom HUD: `L`, `C`, `R` zone clearances (`CLEAR`, `<dist>cm`, or `DIST UNAVAIL`).

- **Automated Test Suite**:
  ```bash
  python test/test_bytetrack.py
  python test/test_yolo.py
  python test/test_depth.py
  python test/test_integration.py
  ```

---

## 6. macOS Teammate Integration Guide

1. Pull the updated `SmartWheelchair` folder (`live_demo.py`, `src/tracking/bytetrack_tracker.py`, `requirements.txt`, `test/`, `docs/`).
2. Keep `best.pt` and `yolo11n.pt` in `SmartWheelchair/` alongside `live_demo.py`.
3. Create/activate a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. Verify offline tests pass before opening the webcam:
   ```bash
   python -m unittest discover -s test -v
   ```
5. Run `python live_demo.py`:
   - `get_device()` automatically selects `"mps"` on Apple Silicon (with FP16 depth inference).
   - `open_webcam()` automatically uses `cv2.CAP_AVFOUNDATION` (with `CAP_ANY` fallback).
   - Grant Camera access to Terminal / VS Code in **System Settings -> Privacy & Security -> Camera** if prompted.

---

## 7. Known Limitations

- **Physical Distance Calibration**: `DEPTH_SLOPE = 0.32`, `DEPTH_OFFSET_CM = 5.0`, and `FX_640 = 600.0` are preserved from the existing MacBook webcam setup. Accuracy has **not** been validated against physical measurements on other cameras and must be verified with a tape measure (and re-calibrated using keys `1`/`2` or `c`).
- **CPU Inference Latency**: On CPU-only machines (without CUDA or MPS), Depth Anything V2 runs asynchronously at ~4–10 FPS while the camera/YOLO loop runs independently; if depth updates exceed `1.5 s`, stale depth maps are rejected and detections show `DISTANCE UNAVAILABLE`.
- **Track Confirmation Latency**: Under `trackers==2.7.1`, newly appearing objects return `track_id = -1` (`ID Pending`) on their first frame and receive a confirmed persistent ID (`>= 1`) starting on the second matched frame.
- **No Hardware Motor Control**: Steering outputs are advisory HUD/console signals only.
