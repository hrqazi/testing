import os
import csv
import re
import time
from collections import defaultdict, deque

import cv2
import torch
import pandas as pd
import streamlit as st
from ultralytics import YOLO
import easyocr

st.set_page_config(
    page_title="Real-Time Vehicle Counting & ANPR System",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Real-Time Vehicle Counting & Automatic Number Plate Recognition (ANPR)")
st.caption("A multi-module computer vision & deep learning system powered by YOLOv11, ByteTrack, EasyOCR, and Streamlit.")

MODEL_PATH = "models/yolo11s.pt"
CSV_FILE = "counting_data.csv"
PLATES_CSV = "vehicle_plates.csv"
UPLOAD_DIR = "uploads"
DEFAULT_VIDEO = "videos/traffic_video.mp4"

@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    return YOLO(MODEL_PATH).to(device), device

@st.cache_resource
def load_ocr(use_gpu):
    return easyocr.Reader(["en"], gpu=use_gpu)

def read_plate(reader, frame, box, min_conf=0.3, crop_ratio=0.35):
    """Runs EasyOCR on the lower portion of vehicle bounding box to extract license plates."""
    x1, y1, x2, y2 = box
    h = y2 - y1
    crop_y1 = y1 + int(h * crop_ratio)
    crop = frame[max(0, crop_y1):y2, max(0, x1):x2]
    if crop.size == 0:
        return "UNREADABLE", 0.0
    detections = [d for d in reader.readtext(crop) if d[2] >= min_conf]
    detections = [d for d in detections if any(c.isdigit() for c in d[1])]
    if not detections:
        return "UNREADABLE", 0.0
    best = max(detections, key=lambda d: d[2])
    text = re.sub(r"[^A-Z0-9-]", "", best[1].upper())
    return text, best[2]

def is_crossing(p1, p2, line_y):
    """Checks vector sign change across the line between consecutive frames."""
    if p1 is None or p2 is None:
        return False
    side1, side2 = p1[1] - line_y, p2[1] - line_y
    if side1 == 0 and side2 == 0:
        return False
    return (side1 >= 0 and side2 < 0) or (side1 < 0 and side2 >= 0)

model, DEVICE = load_model()
ocr_reader = load_ocr(torch.cuda.is_available())

# --- SIDEBAR CONFIGURATIONS FOR THE 4 MODULES ---
st.sidebar.title("🛠️ Module Controls & Settings")
st.sidebar.caption(f"Hardware Compute Device: **{DEVICE.upper()}**")

# Input Video Selection
st.sidebar.subheader("📹 Video Source")
uploaded = st.sidebar.file_uploader("Upload video file (MP4, AVI, MOV)", type=["mp4", "avi", "mov"])
video_path = DEFAULT_VIDEO
if uploaded is not None:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    video_path = os.path.join(UPLOAD_DIR, uploaded.name)
    with open(video_path, "wb") as f:
        f.write(uploaded.read())
    st.sidebar.success(f"Using uploaded video: {uploaded.name}")
else:
    st.sidebar.info("Using sample video: traffic_video.mp4")

# Module 1: Detection & Tracking Settings
with st.sidebar.expander("🔍 Module 1: Detection & Tracking", expanded=True):
    enable_m1 = st.checkbox("Enable Vehicle Detection & Tracking", value=True)
    conf_thresh = st.slider("Detection Confidence", 0.10, 1.00, 0.25, 0.05)
    selected_classes = st.multiselect("Target Vehicle Classes", ["car", "bus", "truck", "motorcycle"], default=["car", "bus", "truck"])
    show_boxes = st.checkbox("Show Bounding Boxes & Track IDs", value=True)
    show_trails = st.checkbox("Show Motion Trajectory Trails", value=True)

# Module 2: Line Crossing Engine Settings (IMPORTANT)
with st.sidebar.expander("📏 Module 2: Line Crossing Counter", expanded=True):
    enable_m2 = st.checkbox("Enable Line Crossing Engine", value=True)
    line_pos_pct = st.slider("Line Position Y (% Height)", 10, 90, 55, 5)
    line_color_name = st.selectbox("Line Color", ["Red", "Neon Green", "Cyan", "Yellow"], index=0)
    show_pulse_badge = st.checkbox("Show '+1 COUNTED' Pulse Overlay", value=True)

color_map = {
    "Red": (0, 0, 255),
    "Neon Green": (0, 255, 0),
    "Cyan": (255, 255, 0),
    "Yellow": (0, 255, 255)
}
line_color_bgr = color_map[line_color_name]

# Module 3: License Plate ANPR Settings
with st.sidebar.expander("🪪 Module 3: License Plate ANPR", expanded=True):
    enable_m3 = st.checkbox("Enable Automatic Plate OCR", value=True)
    ocr_conf_thresh = st.slider("OCR Confidence Threshold", 0.10, 0.95, 0.30, 0.05)
    crop_region_name = st.selectbox("Plate Region Crop", ["Lower 40% Bounding Box", "Lower 50% Bounding Box", "Full Bounding Box"], index=0)

crop_ratios = {
    "Lower 40% Bounding Box": 0.40,
    "Lower 50% Bounding Box": 0.50,
    "Full Bounding Box": 0.0
}
crop_ratio_val = crop_ratios[crop_region_name]

# Module 4: Analytics Settings
with st.sidebar.expander("📊 Module 4: Analytics & Logging", expanded=True):
    interval_seconds = st.slider("CSV Interval Export (sec)", 1, 30, 5)

run_clicked = st.sidebar.button("▶ Start Processing Pipeline", type="primary", use_container_width=True)

# --- MAIN DASHBOARD LAYOUT ---
col_feed, col_metrics = st.columns([2, 1])

with col_feed:
    st.subheader("📹 Live Computer Vision Video Feed")
    video_placeholder = st.empty()

with col_metrics:
    st.subheader("📊 Live Telemetry & Metrics")
    kpi_col1, kpi_col2 = st.columns(2)
    metric_total = kpi_col1.metric("Total Vehicles", 0)
    metric_cars = kpi_col2.metric("Cars", 0)
    
    kpi_col3, kpi_col4 = st.columns(2)
    metric_buses = kpi_col3.metric("Buses", 0)
    metric_trucks = kpi_col4.metric("Trucks", 0)
    
    status_placeholder = st.empty()

st.divider()

# Tabs for Analytics & Tables
tab_charts, tab_counts, tab_plates = st.tabs([
    "📈 Real-Time Charts",
    "🔢 Interval Counts (counting_data.csv)",
    "🪪 License Plates Log (vehicle_plates.csv)"
])

with tab_charts:
    chart_placeholder = st.empty()

with tab_counts:
    counts_table = st.empty()
    counts_download = st.empty()

with tab_plates:
    plates_table = st.empty()
    plates_download = st.empty()

def refresh_tables():
    if os.path.exists(CSV_FILE):
        counts_table.dataframe(pd.read_csv(CSV_FILE), use_container_width=True)
    if os.path.exists(PLATES_CSV):
        plates_table.dataframe(pd.read_csv(PLATES_CSV), use_container_width=True)

def render_downloads():
    if os.path.exists(CSV_FILE):
        with open(CSV_FILE) as f:
            counts_download.download_button("📥 Download counting_data.csv", f.read(),
                                           file_name="counting_data.csv", mime="text/csv", key="dl_counts")
    if os.path.exists(PLATES_CSV):
        with open(PLATES_CSV) as f:
            plates_download.download_button("📥 Download vehicle_plates.csv", f.read(),
                                           file_name="vehicle_plates.csv", mime="text/csv", key="dl_plates")

if run_clicked:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error(f"Could not open video source: {video_path}")
    else:
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        line_y = int(frame_h * (line_pos_pct / 100.0))

        track_memory = defaultdict(lambda: deque(maxlen=20))
        counted_ids = set()
        total_counts = 0
        counts_by_type = {"car": 0, "bus": 0, "truck": 0, "motorcycle": 0}
        interval_counts = 0
        last_interval_time = time.time()
        time_series_data = []

        with open(CSV_FILE, "w", newline="") as f:
            csv.writer(f).writerow(["Timestamp", "Interval_Count", "Total_Count"])
        with open(PLATES_CSV, "w", newline="") as f:
            csv.writer(f).writerow(["Timestamp", "Track_ID", "Vehicle_Type", "Plate_Number", "Confidence"])

        status_placeholder.info("⚡ Pipeline actively running...")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if enable_m1:
                results = model.track(frame, persist=True, conf=conf_thresh, device=DEVICE, verbose=False)

                if results[0].boxes is not None and results[0].boxes.id is not None:
                    for box, track_id, cls_id in zip(results[0].boxes.xyxy, results[0].boxes.id, results[0].boxes.cls):
                        track_id = int(track_id.item())
                        x1, y1, x2, y2 = map(int, box)
                        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                        cls = results[0].names[int(cls_id)]
                        if cls not in selected_classes:
                            continue

                        track_memory[track_id].append((cx, cy))

                        # Module 2: Line Crossing Counter
                        if enable_m2 and len(track_memory[track_id]) >= 2 and track_id not in counted_ids:
                            p1 = track_memory[track_id][-2]
                            p2 = track_memory[track_id][-1]
                            if is_crossing(p1, p2, line_y):
                                counted_ids.add(track_id)
                                total_counts += 1
                                interval_counts += 1
                                counts_by_type[cls] = counts_by_type.get(cls, 0) + 1

                                # Module 3: License Plate ANPR
                                plate_text, plate_conf = "DISABLED", 0.0
                                if enable_m3:
                                    plate_text, plate_conf = read_plate(
                                        ocr_reader, frame, (x1, y1, x2, y2),
                                        min_conf=ocr_conf_thresh, crop_ratio=crop_ratio_val
                                    )

                                crossing_time = time.strftime("%Y-%m-%d %H:%M:%S")
                                with open(PLATES_CSV, "a", newline="") as f:
                                    csv.writer(f).writerow([crossing_time, track_id, cls, plate_text, f"{plate_conf:.2f}"])
                                refresh_tables()

                        # Visual Overlays
                        is_counted = track_id in counted_ids
                        box_color = (0, 255, 0) if is_counted else (200, 200, 200)

                        if show_boxes:
                            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                            cv2.putText(frame, f"{cls.upper()} #{track_id}", (x1, y1 - 8),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

                        if show_trails and len(track_memory[track_id]) > 1:
                            pts = list(track_memory[track_id])
                            for t in range(1, len(pts)):
                                cv2.line(frame, pts[t-1], pts[t], box_color, 2)

                        if enable_m2 and show_pulse_badge and is_counted and abs(cy - line_y) < 60:
                            cv2.rectangle(frame, (cx - 50, cy - 45), (cx + 50, cy - 20), (0, 255, 255), -1)
                            cv2.putText(frame, "+1 COUNTED", (cx - 45, cy - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)

            # Module 2: Virtual Line Overlay
            if enable_m2:
                cv2.line(frame, (0, line_y), (frame_w, line_y), line_color_bgr, 3)
                cv2.putText(frame, f"COUNTING LINE (Y={line_pos_pct}%)", (20, line_y - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, line_color_bgr, 2)

            # Module 4: Live Telemetry Update
            if time.time() - last_interval_time >= interval_seconds:
                timestamp = time.strftime("%H:%M:%S")
                with open(CSV_FILE, "a", newline="") as f:
                    csv.writer(f).writerow([timestamp, interval_counts, total_counts])
                time_series_data.append({"Time": timestamp, "Total": total_counts, "Interval": interval_counts})
                interval_counts = 0
                last_interval_time = time.time()
                refresh_tables()

                # Render Line Chart
                if time_series_data:
                    df_chart = pd.DataFrame(time_series_data)
                    chart_placeholder.line_chart(df_chart.set_index("Time"))

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

            metric_total.metric("Total Vehicles", total_counts)
            metric_cars.metric("Cars", counts_by_type.get("car", 0))
            metric_buses.metric("Buses", counts_by_type.get("bus", 0))
            metric_trucks.metric("Trucks", counts_by_type.get("truck", 0))

        cap.release()
        status_placeholder.success("🎉 Pipeline processing completed!")
        refresh_tables()
        render_downloads()
else:
    st.info("Configure module settings in the sidebar and click **▶ Start Processing Pipeline**.")
    refresh_tables()
    render_downloads()
