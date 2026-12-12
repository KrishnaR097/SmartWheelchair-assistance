from pathlib import Path
import cv2
from ultralytics import YOLO

# 1. Ask for the exact height of the object you will hold at 100 cm
real_height_cm = float(input("Enter the exact height of your object in cm (e.g., 30 for A4 book, 80 for chair): "))
KNOWN_DISTANCE_CM = 100.0

# 2. Load your models
script_dir = Path(__file__).resolve().parent
custom_model = YOLO(str(script_dir / "best.pt"))
coco_model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("\n[INSTRUCTIONS]")
print("1. Step your body slightly to the LEFT or RIGHT outside the two white lines.")
print("2. Hold your object straight (flat) at EXACTLY 100 cm inside the center lines.")
print("3. Confirm the YELLOW box tightly wraps your object, then press 'c' to calibrate.")
print("4. Press 'q' to quit.\n")

calibrated_f = None

while True:
    success, frame = cap.read()
    if not success or frame is None:
        break

    h, w, _ = frame.shape
    corridor_left = int(w * 0.25)
    corridor_right = int(w * 0.75)

    # Detect objects inside the center corridor
    candidates = []
    for model in (coco_model, custom_model):
        results = model.predict(source=frame, conf=0.25, verbose=False)
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                box_h = y2 - y1
                # Ignore boxes touching the very bottom edge (cropped torso)
                if corridor_left <= cx <= corridor_right and y2 < (h - 15) and box_h > 30:
                    cls_name = model.names[int(box.cls[0])]
                    candidates.append((box_h, cls_name, (x1, y1, x2, y2)))

    # Draw corridor guide lines
    cv2.line(frame, (corridor_left, 50), (corridor_left, h), (255, 255, 255), 1)
    cv2.line(frame, (corridor_right, 50), (corridor_right, h), (255, 255, 255), 1)

    target = None
    if candidates:
        # Pick the primary object inside the center corridor
        candidates.sort(key=lambda item: item[0], reverse=True)
        target = candidates[0]
        box_h, cls_name, (x1, y1, x2, y2) = target

        live_f = (KNOWN_DISTANCE_CM * box_h) / real_height_cm
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)
        cv2.putText(
            frame, f"TARGET ({cls_name}) | Pixel Height: {box_h} px | Est f: {live_f:.1f}",
            (x1, max(y1 - 12, 30)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2
        )

    status = (
        f"CALIBRATED FOCAL_LENGTH = {calibrated_f:.1f} px (Press 'q' to finish)"
        if calibrated_f else
        "Hold object straight at 100 cm inside lines, then press 'c'"
    )
    cv2.rectangle(frame, (0, 0), (w, 45), (20, 20, 20), -1)
    cv2.putText(frame, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("100 cm Camera Calibration", frame)
    key = cv2.waitKey(1) & 0xFF

    if key in (ord("c"), ord("C")) and target is not None:
        calibrated_f = (KNOWN_DISTANCE_CM * target[0]) / real_height_cm
        print("=" * 60)
        print(f"[CALIBRATED] Object Pixel Height (h) : {target[0]} px")
        print(f"[CALIBRATED] Object Real Height (H)  : {real_height_cm} cm")
        print(f"[CALIBRATED] Exact FOCAL_LENGTH (f)  : {calibrated_f:.1f}")
        print("=" * 60)
    elif key in (ord("q"), ord("Q"), 27):
        break

cap.release()
cv2.destroyAllWindows()