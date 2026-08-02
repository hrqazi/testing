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

st.set_page_config(page_title="Vehicle Counter & Plate Reader", layout="wide")
st.title("🚗 Vehicle Counter & Plate Reader")

MODEL_PATH = "models/yolo11s.pt"
CSV_FILE = "counting_data.csv"
PLATES_CSV = "vehicle_plates.csv"
TARGET_CLASS = ["car", "truck", "bus"]
MIN_PLATE_CONFIDENCE = 0.3
UPLOAD_DIR = "uploads"
LINE_COLOR = (0, 0, 255)  # red (BGR)


@st.cache_resource
def load_model():
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    return YOLO(MODEL_PATH).to(device), device


@st.cache_resource
def load_ocr(use_gpu):
    return easyocr.Reader(["en"], gpu=use_gpu)


def read_plate(reader, frame, box):
    """Runs OCR on the lower part of a vehicle's box (where plates sit) and returns the single
    highest-confidence digit-containing text found, to avoid picking up brand logos/badges."""
    x1, y1, x2, y2 = box
    h = y2 - y1
    crop_y1 = y1 + int(h * 0.35)
    crop = frame[max(0, crop_y1):y2, max(0, x1):x2]
    if crop.size == 0:
        return "UNREADABLE", 0.0
    detections = [d for d in reader.readtext(crop) if d[2] >= MIN_PLATE_CONFIDENCE]
    detections = [d for d in detections if any(c.isdigit() for c in d[1])]
    if not detections:
        return "UNREADABLE", 0.0
    best = max(detections, key=lambda d: d[2])
    text = re.sub(r"[^A-Z0-9-]", "", best[1].upper())
    return text, best[2]


def is_crossing(p1, p2, line_y):
    """Checks if a tracked point crossed the counting line between two consecutive frames.
    Treats a point landing exactly on the line as belonging to the 'below' side, so an exact
    hit on line_y does not get silently missed by a strict >/< comparison."""
    if p1 is None or p2 is None:
        return False
    side1, side2 = p1[1] - line_y, p2[1] - line_y
    if side1 == 0 and side2 == 0:
        return False
    return (side1 >= 0 and side2 < 0) or (side1 < 0 and side2 >= 0)


model, DEVICE = load_model()
ocr_reader = load_ocr(torch.cuda.is_available())

st.sidebar.header("Settings")
st.sidebar.caption(f"Running on device: **{DEVICE}**")
uploaded = st.sidebar.file_uploader("Upload a video (optional)", type=["mp4", "avi", "mov"])
interval_seconds = st.sidebar.slider("CSV interval (seconds)", 1, 30, 5)
run_clicked = st.sidebar.button("▶ Start Processing", type="primary", use_container_width=True)

default_video = "videos/traffic_video.mp4"
video_path = default_video
if uploaded is not None:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    video_path = os.path.join(UPLOAD_DIR, uploaded.name)
    with open(video_path, "wb") as f:
        f.write(uploaded.read())
    st.sidebar.success(f"Using uploaded video: {uploaded.name}")
else:
    st.sidebar.info(f"Using default: {default_video}")

col_video, col_stats = st.columns([2, 1])
with col_video:
    video_placeholder = st.empty()
with col_stats:
    total_metric = st.empty()
    status_placeholder = st.empty()

st.divider()
tab_counts, tab_plates = st.tabs(["🔢 Interval Counts (counting_data.csv)", "🪪 Vehicle Plates (vehicle_plates.csv)"])
with tab_counts:
    counts_table = st.empty()
    counts_download = st.empty()
with tab_plates:
    plates_table = st.empty()
    plates_download = st.empty()


def refresh_tables():
    """Updates the live-preview dataframes. Called many times per run (once per OCR attempt/interval),
    so it must NOT create widgets here - Streamlit forbids instantiating the same widget more than
    once per script run. Download buttons are rendered separately, exactly once, after processing ends."""
    if os.path.exists(CSV_FILE):
        counts_table.dataframe(pd.read_csv(CSV_FILE), use_container_width=True)
    if os.path.exists(PLATES_CSV):
        plates_table.dataframe(pd.read_csv(PLATES_CSV), use_container_width=True)


def render_downloads():
    if os.path.exists(CSV_FILE):
        with open(CSV_FILE) as f:
            counts_download.download_button("Download counting_data.csv", f.read(),
                                              file_name="counting_data.csv", mime="text/csv",
                                              key="download_counts")
    if os.path.exists(PLATES_CSV):
        with open(PLATES_CSV) as f:
            plates_download.download_button("Download vehicle_plates.csv", f.read(),
                                              file_name="vehicle_plates.csv", mime="text/csv",
                                              key="download_plates")


if run_clicked:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error(f"Could not open video: {video_path}")
    else:
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        line_y = frame_h // 2

        track_memory = defaultdict(lambda: deque(maxlen=2))
        counted_ids = set()  # a vehicle is only ever counted/logged once, even if it jitters across the line
        total_counts = 0
        interval_counts = 0
        last_interval_time = time.time()

        with open(CSV_FILE, "w", newline="") as f:
            csv.writer(f).writerow(["Timestamp", "Interval_Count", "Total_Count"])
        with open(PLATES_CSV, "w", newline="") as f:
            csv.writer(f).writerow(["Timestamp", "Track_ID", "Vehicle_Type", "Plate_Number", "Confidence"])

        status_placeholder.info("Processing...")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model.track(frame, persist=True, device=DEVICE, verbose=False)

            if results[0].boxes is not None and results[0].boxes.id is not None:
                for box, track_id, cls_id in zip(results[0].boxes.xyxy, results[0].boxes.id, results[0].boxes.cls):
                    track_id = int(track_id.item())
                    x1, y1, x2, y2 = map(int, box)
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    cls = results[0].names[int(cls_id)]
                    if cls not in TARGET_CLASS:
                        continue

                    track_memory[track_id].append((cx, cy))
                    if len(track_memory[track_id]) == 2 and track_id not in counted_ids:
                        p1, p2 = track_memory[track_id]
                        if is_crossing(p1, p2, line_y):
                            counted_ids.add(track_id)
                            total_counts += 1
                            interval_counts += 1
                            plate_text, plate_conf = read_plate(ocr_reader, frame, (x1, y1, x2, y2))
                            crossing_time = time.strftime("%Y-%m-%d %H:%M:%S")
                            with open(PLATES_CSV, "a", newline="") as f:
                                csv.writer(f).writerow([crossing_time, track_id, cls, plate_text, f"{plate_conf:.2f}"])
                            refresh_tables()

                    box_color = (0, 255, 0) if track_id in counted_ids else (200, 200, 200)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                    cv2.putText(frame, f"{cls}-{track_id}", (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

            cv2.line(frame, (0, line_y), (frame_w, line_y), LINE_COLOR, 3)
            cv2.putText(frame, f"Total Vehicles: {total_counts}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            if time.time() - last_interval_time >= interval_seconds:
                timestamp = time.strftime("%Y-%m-%d-%H-%M-%S")
                with open(CSV_FILE, "a", newline="") as f:
                    csv.writer(f).writerow([timestamp, interval_counts, total_counts])
                interval_counts = 0
                last_interval_time = time.time()
                refresh_tables()

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
            total_metric.metric("Total Vehicles", total_counts)

        cap.release()
        status_placeholder.success("Done!")
        refresh_tables()
        render_downloads()
else:
    st.info("Configure settings in the sidebar and click **Start Processing**.")
    refresh_tables()
    render_downloads()
