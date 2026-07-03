# Multi-Object Tracking with YOLOv8

A real-time multi-object tracking pipeline that combines **YOLOv8** for object detection with the **SORT (Simple Online and Realtime Tracking)** algorithm and **Kalman filtering** for robust, ID-consistent tracking across video frames.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Demo](#demo)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Configuration](#configuration)
- [Results](#results)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## Overview

This project implements a real-time multi-object tracking system by combining:

1. **YOLOv8** — for fast and accurate object detection on each video frame.
2. **SORT (Simple Online and Realtime Tracking)** — for associating detections across frames.
3. **Kalman Filter** — for predicting object motion and smoothing trajectories, ensuring consistent object IDs even during brief occlusions or fast movement.

The result is a lightweight pipeline capable of tracking multiple objects in a video stream with stable identities, running at **15+ FPS on CPU inference**.

---

## Features

- ✅ Real-time object detection using YOLOv8
- ✅ Multi-object tracking with the SORT algorithm
- ✅ Kalman filter–based motion prediction for smoother tracking
- ✅ Consistent object ID assignment across frames
- ✅ Handles temporary occlusion and fast-moving objects
- ✅ CPU-friendly — no GPU required for real-time performance
- ✅ Easily configurable detection confidence and IOU thresholds

---

## Demo

<p align="center">
  <img src="assets/demo.gif" alt="Multi-Object Tracking Demo" width="600"/>
</p>

*(Add your own demo GIF/video in the `assets/` folder and update the path above.)*

---

## Project Structure

```
multi-object-tracking-yolov8/
│
├── assets/                # Demo images/videos, sample outputs
├── data/                  # Input videos/images for testing
├── models/                # YOLOv8 weights (.pt files)
├── sort/                  # SORT tracker implementation
│   └── sort.py
├── src/
│   ├── detector.py        # YOLOv8 detection wrapper
│   ├── tracker.py         # Tracking logic (SORT + Kalman filter integration)
│   ├── utils.py           # Helper functions (drawing boxes, ID colors, etc.)
│   └── main.py            # Entry point — runs detection + tracking pipeline
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Requirements

- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-enabled GPU for faster inference

### Core Dependencies

```
ultralytics
opencv-python
numpy
scipy
filterpy
```

---

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/<your-username>/multi-object-tracking-yolov8.git
   cd multi-object-tracking-yolov8
   ```

2. **Create a virtual environment (recommended)**

   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Download YOLOv8 weights**

   ```bash
   # Downloads the pretrained YOLOv8n model into the models/ folder
   python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
   ```

   Or manually place a custom-trained `.pt` weights file inside the `models/` directory.

---

## Usage

### 1. Run tracking on a video file

```bash
python src/main.py --source data/sample_video.mp4 --weights models/yolov8n.pt
```

### 2. Run tracking on a live webcam feed

```bash
python src/main.py --source 0 --weights models/yolov8n.pt
```

### 3. Save the output video

```bash
python src/main.py --source data/sample_video.mp4 --weights models/yolov8n.pt --save --output outputs/result.mp4
```

### Command-line Arguments

| Argument      | Description                                  | Default            |
|---------------|-----------------------------------------------|---------------------|
| `--source`    | Path to video file or webcam index (`0`)      | `0`                 |
| `--weights`   | Path to YOLOv8 weights file                   | `models/yolov8n.pt` |
| `--conf`      | Detection confidence threshold                | `0.5`                |
| `--iou`       | IOU threshold for NMS                         | `0.45`               |
| `--save`      | Save output video                             | `False`              |
| `--output`    | Output video path (if `--save` is set)        | `outputs/result.mp4` |

---

## How It Works

1. **Detection** — Each video frame is passed through YOLOv8, which outputs bounding boxes, class labels, and confidence scores for detected objects.
2. **Tracking Association** — Detected bounding boxes are passed to the SORT tracker, which matches them to existing tracked objects using the **Hungarian algorithm** based on IOU overlap.
3. **Motion Prediction** — A **Kalman filter** is maintained for each tracked object to predict its next position, helping maintain identity through brief occlusions or missed detections.
4. **ID Assignment** — Each tracked object is assigned a unique, persistent ID that remains consistent across frames as long as the object stays in view (or briefly occluded).
5. **Visualization** — Bounding boxes, class labels, and tracking IDs are drawn on each frame and displayed/saved as output.

---

## Configuration

Key parameters can be adjusted in `src/tracker.py`:

```python
tracker = Sort(
    max_age=30,        # Max frames to keep a track alive without detection
    min_hits=3,         # Min detections before a track is confirmed
    iou_threshold=0.3   # Minimum IOU for match association
)
```

- Increase `max_age` for scenes with longer occlusions.
- Increase `min_hits` to reduce false-positive tracks.
- Adjust `iou_threshold` based on object density/overlap in your scenes.

---

## Results

| Metric                  | Value           |
|--------------------------|-----------------|
| Inference Speed (CPU)    | 15+ FPS          |
| Detection Model          | YOLOv8n          |
| Tracking Algorithm       | SORT + Kalman Filter |
| ID Consistency           | Stable across occlusions |

---

## Future Improvements

- [ ] Integrate **DeepSORT** for appearance-based re-identification
- [ ] Add support for multi-camera tracking
- [ ] Optimize pipeline for GPU/TensorRT deployment
- [ ] Add a Streamlit/Gradio web demo interface
- [ ] Benchmark against ByteTrack and StrongSORT



- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [SORT: Simple Online and Realtime Tracking](https://github.com/abewley/sort)
