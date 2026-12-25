import cv2
import time
import json
import numpy as np
from pathlib import Path

from fusion.behavior_adapter import BehaviorAdapter
from fusion.person_yolo import PersonDetectorONNX

ROOT = Path(__file__).resolve().parent

# Load the same configuration used by Wanees
with open(ROOT / "fusion" / "fusion_config.json") as f:
    cfg = json.load(f)

behavior_cfg = cfg["behavior"]

# Initialize the YOLO11n person detector
yolo_path = ROOT / "models" / "behavior" / "yolo11n.onnx"

if not yolo_path.exists():
    raise FileNotFoundError(f"YOLO model not found: {yolo_path}")

person_detector = PersonDetectorONNX(yolo_path)
print("YOLO11n person detector loaded successfully.")

# Pass YOLO into the behavior adapter
adapter = BehaviorAdapter(
    ROOT,
    cfg=behavior_cfg,
    person_fn=person_detector
)

print("\n========== WAN EES BEHAVIOR WEBCAM TEST ==========")

if not adapter.available():
    raise RuntimeError(
        "Behavior model unavailable: " + str(adapter.error)
    )

print("Behavior adapter available.")

print("\nLoading MoViNet model...")
adapter._load()
print("MoViNet loaded successfully.")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

print("\nCamera opened successfully.")

print("\nInstructions:")
print("- Stand far enough away for your upper body and arms to be visible.")
print("- Keep the camera stationary.")
print("- Perform harmless movements only.")
print("- Press Q to quit.")
print("- Inference runs approximately every 2.4 seconds.")

last_result_time = 0
last_result = None

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Camera frame unavailable.")
            break

        now = time.time()

        # Feed frames into the existing adapter
        adapter.push_frame(frame, t=now)

        # Run inference through the actual adapter
        result = adapter.maybe_infer(now)

        if result is not None:
            boost, alert, label, probs = result

            last_result = (boost, alert, label, probs)
            last_result_time = now

            print("\n========== NEW PREDICTION ==========")
            print("Predicted behavior:", label)
            print("Distress boost:", round(boost, 4))
            print("Safety alert:", round(alert, 4))

            print("\nClass probabilities:")

            for name, probability in probs.items():
                print(f"{name:20s}: {probability:.4f}")

            print("===================================")

        # Display camera preview
        display = frame.copy()

        cv2.putText(
            display,
            "Wanees MoViNet Webcam Test",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        if last_result is not None:
            boost, alert, label, probs = last_result

            cv2.putText(
                display,
                f"Behavior: {label}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            cv2.putText(
                display,
                f"Distress: {boost:.2f}  Alert: {alert:.2f}",
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

        cv2.imshow("Wanees - Behavior Model Test", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("\nWebcam test finished.")
