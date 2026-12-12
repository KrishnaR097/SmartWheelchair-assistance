# Smart Wheelchair Assistance

**A Hybrid Monocular Vision, Class-Aware Tracking, and Deterministic Embedded Safety Architecture for Assistive Smart Wheelchair Navigation**

Smart Wheelchair Assistance is a cross-platform assistive navigation prototype built around a single passive RGB camera and a deterministic ESP32 safety layer[cite: 3]. It combines hybrid dual-model **YOLO11n** obstacle detection, an **8-class terrain and ramp traversal module**, class-aware multi-object tracking via **WheelchairByteTracker**, asynchronous monocular metric depth estimation (**Depth Anything V2 Metric Indoor Small**), glare-masked negative obstacle (pothole/drop-off) detection, and a three-zone risk-aware steering arbiter[cite: 3].

---

## Key Features

- **Hybrid Dual-Model YOLO11n Detection with Semantic Protection:** Merges COCO-pretrained `yolo11n.pt` (11 mapped everyday categories) with custom indoor weights (`best.pt`, 7 domain classes including `Door` and `Stair`) into 8 canonical classes (`Person`, `Chair`, `Table`, `Door`, `Stair`, `Vehicle`, `Tree/Plant`, `object`) while preventing `Person` detections from being overwritten by structural boxes and filtering false ceiling-level `Stair` detections[cite: 3, 6].
- **8-Class Terrain & Ramp Traversal (`RampNavigator`):** Dedicated YOLO11n terrain model classifying `boundary`, `crack`, `drivable_area`, `drivable_road`, `elevator`, `road`, `slope`, and `stair` so traversable ramps trigger alignment and speed moderation rather than false dead-end stops[cite: 3, 6].
- **Class-Aware Global Multi-Object Tracking (`WheelchairByteTracker`):** Per-class `ByteTrackTracker` instances maintaining persistent global IDs (`>= 1`, or `-1` on frame-1 pending) while preserving exact input row ordering across swapped detection orders and brief occlusions[cite: 3, 6, 9].
- **Asynchronous Monocular Metric Depth & Floor Void Detection:** Background daemon thread running `Depth-Anything-V2-Metric-Indoor-Small-hf` (`384x288`, FP16 on Apple Silicon MPS / FP32 on CPU/CUDA) with a `1.5 s` staleness timeout, edge-crop-aware median sampling, radial cosine correction, online linear calibration, and glare-masked (`Y < 215`) floor depression extraction (`> 0.14 m` drop)[cite: 3, 6, 7].
- **Fail-Safe Three-Zone Risk Arbitration:** Partitions the forward view into Left (`< 30%`), Center (`30–70%`), and Right (`> 70%`) corridors using `120 cm` slow, `60 cm` stop, and `110 cm` side-clearance thresholds, treating unavailable/stale depth conservatively as unsafe[cite: 3, 7].
- **Deterministic ESP32 Safety Bridge:** Interfaces with an ESP32 WROOM-32 controller over a 6-byte binary UART frame (`115,200` baud) protected by a `250 ms` serial watchdog timeout, hardware E-stop, dual HC-SR04 ultrasonic limits (`<= 20 cm`), and a `25°` MPU6050 tilt cutoff[cite: 3, 7].

---

## System Architecture

```text
RGB Camera (640x480 BGR)
 ├──► Hybrid YOLO11n (yolo11n.pt + best.pt) ──► WheelchairByteTracker (Per-Class Global IDs) ──┐
 ├──► Terrain / Ramp Model (8-Class RampNavigator) ───────────────────────────────────────────┼──► 3-Zone Risk Arbiter ──► ESP32 Safety Layer (6-Byte UART @ 115200)
 └──► Async Depth Worker (Depth Anything V2 Small) ──► Floor Void Segmenter (Pothole/Drop) ───┘