

# 🚗 Real-time Vehicle Counting & Automatic Number Plate Recognition (ANPR)

> A modular, production-ready computer vision and deep learning system powered by **YOLOv11**, **Multi-Object Tracking**, **Virtual Line-Crossing Engine**, and **EasyOCR ANPR**, presented in an interactive **Streamlit** dashboard.

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv11](https://img.shields.io/badge/YOLOv11-Ultralytics-green.svg?style=for-the-badge&logo=ultralytics)](https://github.com/ultralytics/ultralytics)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![EasyOCR](https://img.shields.io/badge/EasyOCR-JaidedAI-orange.svg?style=for-the-badge)](https://github.com/JaidedAI/EasyOCR)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

---

## 📌 Overview & Modular System Architecture

This repository contains the complete source code for an end-to-end **Real-time Vehicle Counting and Automatic Number Plate Recognition (ANPR)** pipeline. Every module in the system is fully customizable and can be toggled or configured individually via the web dashboard.

### 🧩 System Modules Grid

| Module 1: Detection & Tracking | Module 2: Line Crossing Counter | Module 3: License Plate ANPR | Module 4: Analytics Dashboard |
| :---: | :---: | :---: | :---: |
| <img src="assets/module1_detection_tracking.gif" width="220" alt="Detection & Tracking Demo"/> | <img src="assets/module2_line_crossing.gif" width="220" alt="Line Crossing Counter Demo"/> | <img src="assets/module3_license_plate.gif" width="220" alt="License Plate ANPR Demo"/> | <img src="assets/module4_analytics_dashboard.gif" width="220" alt="Analytics Dashboard Demo"/> |
| **YOLOv11 Vehicle Tracking**<br>[(code)](app.py) \| [(video)](#1%EF%B8%8F%E2%83%A3-module-1---vehicle-detection--multi-object-tracking) | **Line Crossing Engine**<br>[(code)](app.py) \| [(video)](#2%EF%B8%8F%E2%83%A3-module-2---virtual-line-crossing-counting-engine-important) | **EasyOCR Plate Reader**<br>[(code)](app.py) \| [(video)](#3%EF%B8%8F%E2%83%A3-module-3---automatic-number-plate-recognition-anpr) | **Streamlit Web Dashboard**<br>[(code)](app.py) \| [(video)](#4%EF%B8%8F%E2%83%A3-module-4---real-time-analytics-dashboard--csv-exporter) |

---

## 🎬 Individual Module Video Demonstrations

### 1️⃣ Module 1 - Vehicle Detection & Multi-Object Tracking
- **Features**: YOLOv11 deep learning model detecting `cars`, `buses`, `trucks`, and `motorcycles` with persistent tracking IDs, confidence threshold sliders, and visual motion trajectory trails.
- **Demonstration**:

![Module 1 Detection and Tracking Demo](assets/module1_detection_tracking.gif)

> 📹 **Download Full MP4 Video**: [`assets/module1_detection_tracking.mp4`](assets/module1_detection_tracking.mp4)

---

### 2️⃣ Module 2 - Virtual Line Crossing Counting Engine (IMPORTANT)
- **Features**: Real-time vector geometry tracking across a customizable virtual line. Prevents double-counting with stateful deduplication, displays direction arrows, and triggers `+1 COUNTED` visual pulse badges.
- **Demonstration**:

![Module 2 Line Crossing Counter Demo](assets/module2_line_crossing.gif)

> 📹 **Download Full MP4 Video**: [`assets/module2_line_crossing.mp4`](assets/module2_line_crossing.mp4)

---

### 3️⃣ Module 3 - Automatic Number Plate Recognition (ANPR)
- **Features**: Automated cropping of vehicle license plate regions, image contrast enhancement, and OCR text extraction using **EasyOCR** with confidence score filtering and noise regex cleaning.
- **Demonstration**:

![Module 3 License Plate ANPR Demo](assets/module3_license_plate.gif)

> 📹 **Download Full MP4 Video**: [`assets/module3_license_plate.mp4`](assets/module3_license_plate.mp4)

---

### 4️⃣ Module 4 - Real-Time Analytics Dashboard & CSV Exporter
- **Features**: Interactive Streamlit web interface with real-time KPI metrics (Total Vehicles, Cars, Buses, Trucks), live time-series trend line charts, and auto-updated CSV log downloads (`counting_data.csv` and `vehicle_plates.csv`).
- **Demonstration**:

![Module 4 Analytics Dashboard Demo](assets/module4_analytics_dashboard.gif)

> 📹 **Download Full MP4 Video**: [`assets/module4_analytics_dashboard.mp4`](assets/module4_analytics_dashboard.mp4)

---

## 📑 Table of Contents

- [Overview & Modular System Architecture](#-overview--modular-system-architecture)
- [Individual Module Video Demonstrations](#-individual-module-video-demonstrations)
- [Architecture & Pipeline](#-architecture--pipeline)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Deploying to Hugging Face Spaces](#-deploying-to-hugging-face-spaces)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)

---

## 🏗️ Architecture & Pipeline

```
  ┌─────────────────┐
  │   Video Stream  │  (Uploaded File or Sample Stream)
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │  YOLOv11 Model  │ ──► Multi-Object Detection & Tracking IDs
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │ EasyOCR Engine  │ ──► Cropped License Plate Text & Confidence Scores
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │ Streamlit UI &  │ ──► Real-Time Video + Metric Counters +
  │  CSV Exporters  │     counting_data.csv & vehicle_plates.csv
  └─────────────────┘
```

---

## 📁 Project Structure

```
├── README.md                           # Main documentation
├── app.py                              # Streamlit Web Application (Main Entrypoint)
├── requirements.txt                    # Core project Python dependencies
├── requirements-app.txt                # Lightweight app dependencies
├── bus.jpg                             # Sample image asset
├── counting_data.csv                   # Generated periodic counting report
├── vehicle_plates.csv                  # Generated plate recognition log
├── LICENSE                             # MIT License
├── assets/
│   ├── hero_banner.png                 # Main GitHub repo header
│   ├── module1_detection_tracking.gif # Module 1 animated demo
│   ├── module1_detection_tracking.mp4 # Module 1 HD video
│   ├── module2_line_crossing.gif      # Module 2 animated demo
│   ├── module2_line_crossing.mp4      # Module 2 HD video
│   ├── module3_license_plate.gif      # Module 3 animated demo
│   ├── module3_license_plate.mp4      # Module 3 HD video
│   ├── module4_analytics_dashboard.gif# Module 4 animated demo
│   ├── module4_analytics_dashboard.mp4# Module 4 HD video
│   ├── demo.gif                        # Overall animated preview
│   └── demo.mp4                        # Full video demonstration
├── models/
│   └── yolo11s.pt                      # Pre-trained YOLOv11 vehicle model
├── videos/
│   └── traffic_video.mp4               # Default sample traffic video
├── hf_deploy/                          # Deployment configuration for Hugging Face Spaces
└── Computer_vision_2nd_class_local.ipynb # Jupyter notebook for experimentation
```

---

## ⚙️ Installation

### 1. Clone the Repository
```bash
git clone https://github.com/hrqazi/Real-time-vehicle-counting-and-automatic-number-plate-recognition-ANPR-.git
cd Real-time-vehicle-counting-and-automatic-number-plate-recognition-ANPR-
```

### 2. Set Up Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

Run the Streamlit application:

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser to interactively control all 4 modules.

---

## ☁️ Deploying to Hugging Face Spaces

The `hf_deploy/` directory provides a ready-to-use bundle for deploying on **Hugging Face Spaces**:

1. Create a new Space on [Hugging Face](https://huggingface.co/spaces) with the **Streamlit** SDK.
2. Push the files inside `hf_deploy/` to your Space repository.

---

## 📄 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

---

## 🙏 Acknowledgments

- [Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics) - Real-time Object Detection & Tracking
- [JaidedAI EasyOCR](https://github.com/JaidedAI/EasyOCR) - Optical Character Recognition
- [Streamlit](https://streamlit.io/) - Fast & interactive Python web applications
