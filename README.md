# 🌱 Weed Detection & Precision Spraying System

This project uses YOLO (Ultralytics) and OpenCV to detect weeds in real-time and trigger a precision spray mechanism.

## 🚀 Features

* **Real-time Detection**: Identify weeds using YOLOv8.
* **Multi-Input Support**: Perform inference on Images, Videos, and Webcam feeds.
* **Precision Spray Logic**: Confidence-based filtering with controlled timing and cooldowns.
* **Interactive Dashboard**: Modern Streamlit frontend for easy visualization.

## 🛠 Tech Stack

* **Python**
* **OpenCV** (Computer Vision)
* **YOLOv8** (Object Detection)
* **Streamlit** (Web Interface)

## ▶️ How to Run

### 1. Install Dependencies
```bash
pip install -r requirement.txt
```

### 2. Run the Application

#### Option A: Interactive Web Dashboard (Recommended)
This provides a GUI for uploading images, videos, or viewing a live webcam feed.
```bash
python -m streamlit run app.py
```

#### Option B: CLI/Core Logic
This runs the core detection logic directly using your primary webcam.
```bash
python main.py
```

## 📂 Project Structure

* `app.py` → **Frontend Dashboard**: The main entry point for the web-based interactive interface.
* `main.py` → **Core Logic**: The CLI-based implementation focused on direct webcam integration and spray control logic.
* `model/` → Contains the trained YOLO model weights (`best.pt`).
* `requirement.txt` → List of necessary Python packages.

## ⚡ Future Improvements

* Arduino-based spray control
* Multi-nozzle precision spraying
* GPS-based field mapping

