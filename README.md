# Smart Wheelchair Assistance

**A Hybrid Monocular Vision, Class-Aware Tracking, and Deterministic Embedded Safety Architecture for Assistive Smart Wheelchair Navigation**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![YOLOv11](https://img.shields.io/badge/Detection-YOLO11n-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![Depth Anything V2](https://img.shields.io/badge/Depth-Depth--Anything--V2-orange.svg)](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20MPS%20%7C%20Linux-lightgrey.svg)](#)
[![Embedded](https://img.shields.io/badge/Safety%20MCU-ESP32%20WROOM--32-red.svg)](#)

**Smart Wheelchair Assistance** is a cost-effective, cross-platform assistive navigation prototype built around a single passive RGB camera and a deterministic ESP32 safety supervisor. Designed for powered wheelchair users navigating unstructured indoor corridors and transitional outdoor walkways, the system eliminates expensive multi-sensor LiDAR/RGB-D arrays by uniting hybrid dual-model **YOLO11n** obstacle detection, an **8-class terrain and ramp traversal module**, per-class **ByteTrack** identity management, asynchronous monocular metric depth estimation (**Depth Anything V2 Metric Indoor Small**), glare-masked negative obstacle (pothole/drop-off) detection, and a fail-safe three-zone risk arbiter.

---

## Table of Contents

- [Core Technical Contributions](#core-technical-contributions)
- [System Architecture](#system-architecture)
- [Canonical Class Taxonomy](#canonical-class-taxonomy)
- [Mathematical Formulation & Safety Thresholds](#mathematical-formulation--safety-thresholds)
- [Experimental Results & Benchmarks](#experimental-results--benchmarks)
- [Repository Structure](#repository-structure)
- [Installation & Quickstart](#installation--quickstart)
- [Embedded Hardware & Binary UART Protocol](#embedded-hardware--binary-uart-protocol)
- [Automated Verification Suite](#automated-verification-suite)
- [Known Limitations & Roadmap](#known-limitations--roadmap)

---

## Core Technical Contributions

1. **Hybrid Dual-Model Detection with Semantic Protection (`merge_hybrid_detections`):**
   - Fuses COCO-pretrained `yolo11n.pt` (11 mapped everyday classes) with custom indoor weights `best.pt` (7 domain classes including `Door` and `Stair`) at confidence $\ge 0.35$.
   - Protects detected `Person` bounding boxes from being overwritten by overlapping structural classes (`Door`, `Stair`) and suppresses false ceiling-level `Stair` activations above $0.35H$.
2. **Dedicated 8-Class Terrain & Ramp Traversal (`RampNavigator`):**
   - Runs a specialized YOLO11n terrain model across `boundary`, `crack`, `drivable_area`, `drivable_road`, `elevator`, `road`, `slope`, and `stair` so traversable ramps trigger alignment and speed moderation instead of false dead-end stops.
3. **Class-Aware Global Multi-Object Tracking (`WheelchairByteTracker`):**
   - Instantiates an independent `ByteTrackTracker` (`trackers==2.7.1`, `30 FPS`, `30`-frame lost buffer) per canonical class ID so human tracks never swap identities with adjacent furniture.
   - Maps `(class_id, local_id)` pairs to monotonically increasing global IDs ($\ge 1$, or `-1` on frame-1 pending) while preserving exact input row order.
4. **Asynchronous Monocular Metric Depth & Negative Obstacle Detection:**
   - Executes `Depth-Anything-V2-Metric-Indoor-Small-hf` (`384x288`, FP16 on Apple Silicon MPS / FP32 on CPU/CUDA) on a background daemon thread with a strict $1.5\text{ s}$ staleness timeout.
   - Applies border-aware median patch sampling, radial cosine off-axis correction, online linear calibration, and glare-masked ($Y < 215$) floor void segmentation ($\Delta G > 0.14\text{ m}$ across $0.72H\text{--}0.96H$) to catch descending steps and open drains missed by horizontal ultrasonic beams.
5. **Fail-Safe Three-Zone Risk Arbitration & Deterministic ESP32 Bridge:**
   - Evaluates Left ($< 30\%$), Center ($30\text{--}70\%$), and Right ($> 70\%$) corridor zones using the inner $60\%$ horizontal span of each box, treating missing or stale depth conservatively as unsafe.
   - Streams advisory velocity commands over a 6-byte binary UART link (`115,200` baud) to an ESP32 WROOM-32 enforcing a $250\text{ ms}$ watchdog timeout, ultrasonic hard-stop floor ($\le 20\text{ cm}$), and a $25^\circ$ MPU6050 tilt cutoff.

---

## System Architecture

```text
┌───────────────────────────────────────────────────────────────────────────────────────┐
│                         PERCEPTION HOST (Windows / macOS MPS / Linux)                 │
│                                                                                       │
│  ┌──────────────────────┐    ┌────────────────────────┐    ┌───────────────────────┐  │
│  │  RGB Camera Stream   │───►│     Hybrid YOLO11n     │───►│ WheelchairByteTracker │──┼──┐
│  │   640 x 480 BGR      │    │ yolo11n.pt + best.pt   │    │  Per-Class Global IDs │  │  │
│  │  OS-Native Backend   │    └────────────────────────┘    └───────────────────────┘  │  │
│  └──────────┬───────────┘                                                             │  │
│             │                ┌────────────────────────┐                               │  ▼
│             ├───────────────►│  Terrain / Ramp Model  │───────────────────────────────┼─►┌──────────────────────┐
│             │                │ 8-Class RampNavigator  │                               │  │ 3-Zone Risk Arbiter  │
│             │                └────────────────────────┘                               │  │ L(<30%) C(30-70%)    │
│             │                                                                         │  │ R(>70%) + Ramp Gate  │
│             │                ┌────────────────────────┐    ┌───────────────────────┐  │  └──────────┬───────────┘
│             └───────────────►│  Async Depth Worker    │───►│ Floor Void Segmenter  │──┘             │
│                              │ Depth Anything V2 Small│    │ Rows 0.72H - 0.96H    │                │
│                              │ 384x288, tau_max=1.5s  │    │ Glare Mask (Y < 215)  │                │
│                              └────────────────────────┘    └───────────────────────┘                │
└─────────────────────────────────────────────────────────────────────────────────────────────────────┼─┘
                                                                                                      │ 6-Byte UART
                                                                                                      │ @ 115,200 baud
                                                                                                      ▼
┌───────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                  ESP32 WROOM-32 DETERMINISTIC SAFETY LAYER                            │
│  Priority: (1) Hardware E-Stop > (2) 25° MPU6050 Tilt Cutoff > (3) 250 ms Watchdog > (4) Ultrasonic   │
└───────────────────────────────────────────────────────────────────────────────────────────────────────┘