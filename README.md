# 🌱 Weed Detection & Precision Spraying System

This project uses YOLO (Ultralytics) and OpenCV to detect weeds in real-time using a webcam and trigger a spray mechanism.

## 🚀 Features

* Real-time weed detection
* Confidence-based filtering (>0.8)
* Controlled spraying (timer + cooldown)
* Webcam integration

## 🛠 Tech Stack

* Python
* OpenCV
* YOLOv8 (Ultralytics)

## ▶️ How to Run

```bash
pip install -r requirements.txt
python main.py
```

## 📂 Project Structure

* `main.py` → main code
* `model/` → trained YOLO model
* `output/` → saved results (optional)

## ⚡ Future Improvements

* Arduino-based spray control
* Multi-nozzle precision spraying
* GPS-based field mapping
