"""
Webcam sign-language (static handshape) detector — starter project.

Pipeline: webcam frame -> MediaPipe Hand Landmarker (21 points) -> normalized
features -> scikit-learn classifier -> predicted letter on screen.

Setup:
    pip install mediapipe opencv-python scikit-learn joblib numpy
    # download the hand model into this folder:
    curl -O https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

Usage:
    python sign_detector.py collect A     # record samples for label "A"
    python sign_detector.py collect B     # ...repeat for each sign
    python sign_detector.py train         # train + report accuracy
    python sign_detector.py run           # live prediction

Controls (collect mode): SPACE = start/stop recording, Q = quit.
"""
import csv
import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"
DATA_PATH = Path("data.csv")
CLF_PATH = Path("sign_model.joblib")

# Pairs of landmark indices to draw the hand skeleton (old mp.solutions drawing
# utils are gone in current MediaPipe, so we draw it ourselves).
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),
]


def make_landmarker():
    if not Path(MODEL_PATH).exists():
        sys.exit(f"Missing {MODEL_PATH} — download it (see top of file).")
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def detect(landmarker, frame_bgr, t0):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    ts_ms = int((time.monotonic() - t0) * 1000)
    result = landmarker.detect_for_video(image, ts_ms)
    return result.hand_landmarks[0] if result.hand_landmarks else None


def features(landmarks):
    """63 numbers that don't depend on where the hand is or how big it looks."""
    pts = np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)
    pts -= pts[0]                                  # wrist at origin
    scale = np.max(np.linalg.norm(pts, axis=1)) or 1.0
    return (pts / scale).flatten()


def draw_hand(frame, landmarks):
    h, w = frame.shape[:2]
    xy = [(int(p.x * w), int(p.y * h)) for p in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, xy[a], xy[b], (255, 255, 255), 2)
    for pt in xy:
        cv2.circle(frame, pt, 4, (0, 180, 255), -1)


def open_camera():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit("Could not open webcam.")
    return cap


def collect(label):
    landmarker, cap, t0 = make_landmarker(), open_camera(), time.monotonic()
    recording, count = False, 0
    new_file = not DATA_PATH.exists()
    with open(DATA_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["label"] + [f"f{i}" for i in range(63)])
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror view feels natural
            lm = detect(landmarker, frame, t0)
            if lm:
                draw_hand(frame, lm)
                if recording:
                    writer.writerow([label] + features(lm).tolist())
                    count += 1
            status = "REC" if recording else "paused (SPACE)"
            cv2.putText(frame, f"{label}: {count} samples  {status}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255) if recording else (0, 255, 0), 2)
            cv2.imshow("collect", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                recording = not recording
            elif key == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {count} samples for '{label}' to {DATA_PATH}")


def train():
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report
    from sklearn.model_selection import train_test_split

    if not DATA_PATH.exists():
        sys.exit("No data.csv yet — run collect first.")
    rows = list(csv.reader(open(DATA_PATH)))[1:]
    y = np.array([r[0] for r in rows])
    X = np.array([[float(v) for v in r[1:]] for r in rows])
    print(f"{len(y)} samples, classes: {dict(Counter(y))}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=0)
    clf = RandomForestClassifier(n_estimators=300, random_state=0)
    clf.fit(X_tr, y_tr)
    print(classification_report(y_te, clf.predict(X_te)))
    joblib.dump(clf, CLF_PATH)
    print(f"Model saved to {CLF_PATH}")


def run():
    import joblib
    if not CLF_PATH.exists():
        sys.exit("No trained model — run train first.")
    clf = joblib.load(CLF_PATH)
    landmarker, cap, t0 = make_landmarker(), open_camera(), time.monotonic()
    recent = deque(maxlen=10)  # majority vote over last frames = less flicker
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        lm = detect(landmarker, frame, t0)
        text = "no hand"
        if lm:
            draw_hand(frame, lm)
            probs = clf.predict_proba([features(lm)])[0]
            best = int(np.argmax(probs))
            if probs[best] > 0.6:
                recent.append(clf.classes_[best])
            if recent:
                label, n = Counter(recent).most_common(1)[0]
                text = f"{label}  ({probs[best]:.0%})"
        else:
            recent.clear()
        cv2.putText(frame, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1.5, (0, 255, 0), 3)
        cv2.imshow("sign detector (Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in {"collect", "train", "run"}:
        sys.exit(__doc__)
    if sys.argv[1] == "collect":
        if len(sys.argv) < 3:
            sys.exit("Usage: python sign_detector.py collect <LABEL>")
        collect(sys.argv[2])
    elif sys.argv[1] == "train":
        train()
    else:
        run()