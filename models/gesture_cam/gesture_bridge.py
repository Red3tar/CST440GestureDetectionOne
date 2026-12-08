# gesture_bridge.py - PC side for gesture_cam.ino.
# Reads camera frames from the Nano, runs MediaPipe Hands, sends the landmark window back,
# and shows the gesture the Nano's model returns. While the Nano reports PENCIL, the pen tip
# (thumb/index pinch, same formula as preprocess.pen_tip) is tracked and drawn as a red trail.
# Needs:  pip install pyserial opencv-python numpy mediapipe
# Close the Serial Monitor first. Keys: q quit, c clear pen trail, d / s toggle the camera decode switches.
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import serial

PORT = "COM6"
BAUD = 115200
CAMERA_RES = 64          # must match CAM_RES in gesture_cam.ino
SCALE = 8                # on-screen zoom
SEQ_LEN = 30             # must match config.py
SAMPLE_FPS = 15          # must match config.py
SEND_EVERY = 0.5         # seconds between windows sent to the Nano
GESTURES = ["IDLE_OPEN", "THUMBS_UP", "PENCIL", "ASL_U", "ASL_Y", "ASL_F"]   # must match config.py
PEN_EXTEND = 0.5                 # must match config.py
PEN_MIN_CONFIDENCE = 0.6         # must match config.py
PEN_SMOOTH = 0.5                 # 0..1, higher = smoother pen tip
PEN_TRAIL_MAX = 300
NUM_CLASSES = len(GESTURES)
HEADER = bytes([0xAA, 0x55, 0xAA, 0x55])
SPAN = (SEQ_LEN - 1) / SAMPLE_FPS      # seconds of history one window covers (1.93 s)


def read_exact(ser, n):
    data = bytearray()
    while len(data) < n:
        chunk = ser.read(n - len(data))
        if not chunk:
            raise TimeoutError("Serial timeout - is gesture_cam.ino running?")
        data.extend(chunk)
    return bytes(data)


def sync(ser):
    window = bytearray()
    while True:
        b = ser.read(1)
        if not b:
            raise TimeoutError("Serial timeout - is gesture_cam.ino running?")
        window = (window + b)[-4:]
        if bytes(window) == HEADER:
            return


def pen_tip(lm):
    """Thumb/index pinch midpoint pushed PEN_EXTEND x (index PIP -> index tip). lm: (21, 3)."""
    return (lm[4] + lm[8]) / 2 + PEN_EXTEND * (lm[8] - lm[6])


def build_window(hist):
    """The Nano cam is slower than 15 fps, so resample the landmark history to SAMPLE_FPS
    by linear interpolation. Returns (SEQ_LEN, 21, 3) float32, or None if not enough history."""
    if len(hist) < 2:
        return None
    ts = np.array([t for t, _ in hist])
    data = np.stack([lm for _, lm in hist]).reshape(len(hist), -1)
    if ts[-1] - ts[0] < SPAN:
        return None
    tt = ts[-1] - np.arange(SEQ_LEN - 1, -1, -1) / SAMPLE_FPS
    out = np.stack([np.interp(tt, ts, data[:, j]) for j in range(data.shape[1])], axis=1)
    return out.reshape(SEQ_LEN, 21, 3).astype(np.float32)


hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1, model_complexity=1,
                                 min_detection_confidence=0.5, min_tracking_confidence=0.5)
connections = mp.solutions.hands.HAND_CONNECTIONS

hist = deque()          # (time, landmarks[21,3]) of recent detections
last_seen = 0.0
last_send = 0.0
pen = None              # smoothed pen tip (x, y, z), None while the pen is up
trail = deque(maxlen=PEN_TRAIL_MAX)   # (x, y) points; None breaks the line between strokes

with serial.Serial(PORT, BAUD, timeout=5) as ser:
    time.sleep(2)
    ser.reset_input_buffer()
    print("Streaming. Press q in the window to quit.")

    while True:
        sync(ser)
        best = read_exact(ser, 1)[0]
        flags = read_exact(ser, 1)[0]
        probs = read_exact(ser, NUM_CLASSES)
        raw = np.frombuffer(read_exact(ser, CAMERA_RES * CAMERA_RES * 2), dtype="<u2").reshape(CAMERA_RES, CAMERA_RES)
        r = (((raw >> 11) & 0x1F) << 3).astype(np.uint8)
        g = (((raw >> 5) & 0x3F) << 2).astype(np.uint8)
        b = ((raw & 0x1F) << 3).astype(np.uint8)
        rgb = np.dstack([r, g, b])

        now = time.time()
        res = hands.process(rgb)             # raw frame, NOT mirrored (same as the browser front end)
        lm = res.multi_hand_landmarks[0] if res.multi_hand_landmarks else None
        if lm is not None:
            if hist and now - last_seen > 0.7:
                hist.clear()
            last_seen = now
            hist.append((now, np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)))
            while hist and now - hist[0][0] > SPAN + 1.0:
                hist.popleft()
        elif now - last_seen > 0.7:
            hist.clear()

        if hist and now - last_send >= SEND_EVERY:
            win = build_window(hist)
            if win is not None:
                last_send = now
                ser.write(b"L" + win.astype("<f4").tobytes())

        pen_down = (lm is not None and best < NUM_CLASSES and GESTURES[best] == "PENCIL"
                    and probs[best] / 255 >= PEN_MIN_CONFIDENCE)
        if pen_down:
            raw_tip = pen_tip(hist[-1][1])
            pen = raw_tip if pen is None else pen * PEN_SMOOTH + raw_tip * (1 - PEN_SMOOTH)
            trail.append((float(pen[0]), float(pen[1])))
        elif pen is not None:
            pen = None
            trail.append(None)

        big = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (CAMERA_RES * SCALE,) * 2,
                         interpolation=cv2.INTER_NEAREST)
        if lm is not None:
            h = CAMERA_RES * SCALE
            pts = [(int(p.x * h), int(p.y * h)) for p in lm.landmark]
            for a, c in connections:
                cv2.line(big, pts[a], pts[c], (240, 194, 53), 2)
            for pt in pts:
                cv2.circle(big, pt, 3, (102, 209, 255), -1)

        h = CAMERA_RES * SCALE
        for a, c in zip(trail, list(trail)[1:]):
            if a is not None and c is not None:
                cv2.line(big, (int(a[0] * h), int(a[1] * h)), (int(c[0] * h), int(c[1] * h)), (109, 77, 255), 3)
        if pen is not None:
            cv2.circle(big, (int(pen[0] * h), int(pen[1] * h)), 6, (109, 77, 255), -1)
            cv2.putText(big, f"pen x={pen[0]:.3f} y={pen[1]:.3f}", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (109, 77, 255), 1)

        if best < NUM_CLASSES:
            label = f"{GESTURES[best]} {probs[best] * 100 // 255}%"
        else:
            label = "waiting for a full window..." if lm is not None else "show your right hand"
        cv2.putText(big, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        for i, p in enumerate(probs):
            bar = int(p / 255 * 120)
            y = CAMERA_RES * SCALE - 15 - i * 18
            cv2.rectangle(big, (10, y - 12), (10 + bar, y), (0, 200, 255), -1)
            cv2.putText(big, GESTURES[i], (140, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        status = f"dummy={flags & 1} swap={(flags >> 1) & 1}  keys: d s = fix picture, c = clear pen, q = quit"
        cv2.putText(big, status, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow("Nano cam gesture detector", big)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            trail.clear()
        if key == ord("d"):
            ser.write(b"d")
        if key == ord("s"):
            ser.write(b"s")

cv2.destroyAllWindows()
