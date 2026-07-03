"""
Multi-Object Tracking Script
Uses YOLOv8 for detection + SORT algorithm for tracking
Tracks unique IDs, handles occlusions, draws trajectories (last 30 frames)
"""

import cv2
import time
import argparse
import numpy as np
from collections import defaultdict
from ultralytics import YOLO

# SORT Tracker 
from scipy.optimize import linear_sum_assignment

def iou_batch(bb_test, bb_gt):
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)
    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    inter = w * h
    area_test = (bb_test[..., 2]-bb_test[..., 0])*(bb_test[..., 3]-bb_test[..., 1])
    area_gt   = (bb_gt[..., 2]-bb_gt[..., 0])*(bb_gt[..., 3]-bb_gt[..., 1])
    return inter / (area_test + area_gt - inter + 1e-6)


class KalmanBoxTracker:
    count = 0

    def __init__(self, bbox):
        import numpy as np
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.bbox = np.array(bbox, dtype=float)
        self.velocity = np.zeros(4)
        self.hits = 1
        self.no_losses = 0
        self.history = []

    def update(self, bbox):
        new_bbox = np.array(bbox, dtype=float)
        self.velocity = new_bbox - self.bbox
        self.bbox = new_bbox
        self.hits += 1
        self.no_losses = 0
        cx = int((self.bbox[0] + self.bbox[2]) / 2)
        cy = int((self.bbox[1] + self.bbox[3]) / 2)
        self.history.append((cx, cy))
        if len(self.history) > 30:
            self.history.pop(0)

    def predict(self):
        self.bbox = self.bbox + self.velocity * 0.5
        self.no_losses += 1
        return self.bbox.astype(int)

    def get_state(self):
        return self.bbox.astype(int)


class SORTTracker:
    def __init__(self, max_age=10, min_hits=2, iou_threshold=0.3):
        self.max_age       = max_age
        self.min_hits      = min_hits
        self.iou_threshold = iou_threshold
        self.trackers      = []
        KalmanBoxTracker.count = 0

    def update(self, detections):
        """
        detections: numpy array Nx5 [x1,y1,x2,y2,score]
        returns:    numpy array Mx5 [x1,y1,x2,y2,track_id]
        """
        # Predict all trackers
        predicted = np.array([t.predict() for t in self.trackers]) if self.trackers else np.empty((0, 4))

        matched, unmatched_dets, unmatched_trks = self._associate(detections, predicted)

        # Update matched trackers
        for d, t in matched:
            self.trackers[t].update(detections[d, :4])

        # Create new trackers for unmatched detections
        for d in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(detections[d, :4]))

        results = []
        to_del  = []
        for i, t in enumerate(self.trackers):
            state = t.get_state()
            if t.no_losses > self.max_age:
                to_del.append(i)
            elif t.hits >= self.min_hits or t.no_losses == 0:
                results.append([*state, t.id, t.history])

        for i in reversed(to_del):
            self.trackers.pop(i)

        return results

    def _associate(self, detections, predictions):
        if len(predictions) == 0:
            return [], list(range(len(detections))), []
        if len(detections) == 0:
            return [], [], list(range(len(predictions)))

        iou_mat = iou_batch(detections[:, :4], predictions[:, :4])
        row_ind, col_ind = linear_sum_assignment(-iou_mat)

        matched, unmatched_dets, unmatched_trks = [], [], []
        for d in range(len(detections)):
            if d not in row_ind:
                unmatched_dets.append(d)
        for t in range(len(predictions)):
            if t not in col_ind:
                unmatched_trks.append(t)
        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] < self.iou_threshold:
                unmatched_dets.append(r)
                unmatched_trks.append(c)
            else:
                matched.append([r, c])

        return matched, unmatched_dets, unmatched_trks


# Tracking Colors 
PALETTE = [
    (255, 56,  56),  (255, 157, 151), (255, 112, 31),
    (255, 178, 29),  (207, 210, 49),  (72,  249, 10),
    (146, 204, 23),  (61,  219, 134), (26,  147, 52),
    (0,   212, 187), (44,  153, 168), (0,   194, 255),
    (52,  69,  147), (100, 115, 255), (0,   24,  236),
    (132, 56,  255), (82,  0,   133), (203, 56,  255),
    (255, 149, 200), (255, 55,  199),
]

def track_color(track_id):
    return PALETTE[track_id % len(PALETTE)]


def draw_tracks(frame, tracks, fps, show_trajectory=True):
    active = len(tracks)

    for track in tracks:
        x1, y1, x2, y2, tid, history = track
        color = track_color(tid)

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # ID label
        label = f"ID:{tid}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Trajectory path (last 30 points)
        if show_trajectory and len(history) > 1:
            for i in range(1, len(history)):
                alpha = i / len(history)
                thickness = max(1, int(alpha * 3))
                cv2.line(frame, history[i-1], history[i], color, thickness)

        # Center dot
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        cv2.circle(frame, (cx, cy), 4, color, -1)

    # HUD
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (280, 80), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    cv2.putText(frame, f"FPS: {fps:.1f}",          (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
    cv2.putText(frame, f"Tracking: {active} objs", (10, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)

    return frame


def run_tracking(source, model_path, conf, iou, img_size, classes, save_output):
    print(f"\n[INFO] Loading model : {model_path}")
    model   = YOLO(model_path)
    tracker = SORTTracker(max_age=10, min_hits=2, iou_threshold=0.3)

    print(f"[INFO] Opening source: {source}")
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {source}")
        return

    w       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30

    writer = None
    if save_output:
        out_path = "tracking_output.mp4"
        writer = cv2.VideoWriter(out_path,
                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps_src, (w, h))
        print(f"[INFO] Saving output to {out_path}")

    print("[INFO] Running tracking — press Q to quit\n")
    fps       = 0.0
    frame_idx = 0
    t_prev    = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Stream ended.")
            break

        # Detect
        results = model.predict(
            frame,
            conf=conf,
            iou=iou,
            imgsz=img_size,
            classes=classes,
            verbose=False,
            device='cpu'
        )

        # Build detections array [x1,y1,x2,y2,conf]
        dets = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                score = float(box.conf[0])
                dets.append([x1, y1, x2, y2, score])

        dets = np.array(dets) if dets else np.empty((0, 5))

        # Update tracker
        tracks = tracker.update(dets)

        # FPS
        frame_idx += 1
        if frame_idx % 10 == 0:
            t_now  = time.time()
            fps    = 10 / (t_now - t_prev + 1e-6)
            t_prev = t_now

        frame = draw_tracks(frame, tracks, fps)

        cv2.imshow("Multi-Object Tracking", frame)
        if writer:
            writer.write(frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("[INFO] Tracking stopped.")


#  Entry Point 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 + SORT Multi-Object Tracking")
    parser.add_argument("--source",   default="street.mp4", help="video path or 0 for webcam")
    parser.add_argument("--model",    default="yolov8n.pt", help="yolov8n/s/m/l/x.pt")
    parser.add_argument("--conf",     default=0.35,  type=float)
    parser.add_argument("--iou",      default=0.45,  type=float)
    parser.add_argument("--img-size", default=480,   type=int)
    parser.add_argument("--classes",  default=None,  nargs="+", type=int)
    parser.add_argument("--save",     action="store_true", help="save output video")
    args = parser.parse_args()

    run_tracking(
        source=args.source,
        model_path=args.model,
        conf=args.conf,
        iou=args.iou,
        img_size=args.img_size,
        classes=args.classes,
        save_output=args.save
    )
