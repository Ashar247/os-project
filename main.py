from pathlib import Path
import time
import cv2
from ultralytics import YOLO


def main() -> None:

    # 🔧 Spray control variables
    spraying = False
    spray_start = 0
    spray_time = 5      # seconds
    cooldown = 3        # seconds
    last_spray_end = 0

    # 📦 Load model
    model_path = Path(r"C:\Users\Mohd Ashar Ahmad\runs\detect\train20\weights\best.pt")
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = YOLO(str(model_path))
    print("Model loaded")
    print("Classes:", model.names)

    # 📷 Open webcam
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    cv2.namedWindow("Precision spraying", cv2.WINDOW_NORMAL)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame")
                break

            # 🔍 Run detection
            results = model(frame, verbose=False)

            # ✅ STEP 1: Check if weed exists in frame
            weed_detected = False

            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    name = model.names[cls]
    
                    if name.lower() == "weed" and float(box.conf[0]) > 0.8:
                        weed_detected = True

            # ⏱️ STEP 2: Spray logic (RUN ONCE PER FRAME)
            current_time = time.time()

            if weed_detected and not spraying and (current_time - last_spray_end > cooldown):
                spraying = True
                spray_start = current_time
                print("🚿 SPRAY START")

            if spraying and (current_time - spray_start > spray_time):
                spraying = False
                last_spray_end = current_time
                print("⛔ SPRAY STOP")

            # 🎯 STEP 3: Draw boxes
            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    name = model.names[cls]
                    print(f"Detected: {name} with confidence {conf:.2f}")
                    if name.lower() == "weed" and float(box.conf[0]) > 0.6:
                        label = f"weed {conf:.2f}"
                        color = (0, 0, 255)
                    else:
                        label = f"{name} {conf:.2f}"
                        color = (0, 255, 0)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # 🟢 Show spray status on screen
            if spraying:
                cv2.putText(frame, "SPRAYING", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            # 🖥️ Show frame
            cv2.imshow("Precision spraying", frame)

            # ❌ Exit on ESC
            if (cv2.waitKey(30) & 0xFF) == 27:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()