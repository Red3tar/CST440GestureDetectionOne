"""Shared settings for the gesture detector backend.

Every gesture starts from an OPEN RIGHT HAND and transitions to one of five
end poses. IDLE_OPEN is the sixth class: the hand is held open (or moving
without finishing a gesture), so the model has something to say when the user
is NOT making one of the five gestures.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_CSV = DATA_DIR / "gesture_data.csv"        # new recordings are appended here
# train_model.py trains on every CSV in data/ (gesture_data.csv, ReeceData.csv, ...).
# Samples that appear in more than one file (e.g. datacombined.csv) are used once.
MODEL_KERAS = ROOT / "models" / "gesture_model.keras"
MODEL_TFLITE = ROOT / "models" / "gesture_model_int8.tflite"
LABELS_JSON = ROOT / "models" / "labels.json"

GESTURES = ["IDLE_OPEN", "THUMBS_UP", "PENCIL", "ASL_U", "ASL_Y", "ASL_F"]

# One sample = SEQ_LEN frames sampled at SAMPLE_FPS (front end must use the
# same SAMPLE_FPS). 30 frames @ 15 fps = 2 seconds: start pose -> transition -> end pose.
SEQ_LEN = 30
SAMPLE_FPS = 15

NUM_LANDMARKS = 21          # MediaPipe Hands landmarks
COORDS = 3                  # x, y, z per landmark
NUM_RAW = NUM_LANDMARKS * COORDS        # 63 raw landmark values per frame

# Extra per-frame features (distances between landmarks after normalisation).
# They make the pinch (PENCIL / ASL_F) and finger curl explicit for the small model.
# Keep this list in sync with FEATURE_PAIRS in gesture_cam.ino.
THUMB_TIP, INDEX_PIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP = 4, 6, 8, 12, 16, 20
FEATURE_PAIRS = [
    (THUMB_TIP, INDEX_TIP),    # pinch: small for PENCIL and ASL_F
    (INDEX_TIP, 0),            # finger tip -> wrist: small when the finger is curled
    (MIDDLE_TIP, 0),           #   (separates PENCIL: curled, from ASL_F: extended)
    (RING_TIP, 0),
    (PINKY_TIP, 0),
    (THUMB_TIP, PINKY_TIP),    # thumb-pinky spread: large for ASL_Y
]
NUM_FEATURES = NUM_RAW + len(FEATURE_PAIRS)   # 69 values per frame fed to the model

# Pen-tip tracking (PENCIL gesture). The pen tip is the thumb/index pinch point,
# pushed along the index finger direction (index PIP -> index tip) by PEN_EXTEND.
# 0 = the pinch point itself. Mirrored in frontend/app.js and gesture_bridge.py.
PEN_EXTEND = 0.5
PEN_MIN_CONFIDENCE = 0.6     # only track the pen when PENCIL is predicted at least this confidently

# Landmark indices used for normalisation
WRIST = 0
MIDDLE_MCP = 9

# CSV header: sample_id,user_id,camera_res,frame,label,x0,y0,z0,...,x20,y20,z20
COORD_COLUMNS = [f"{a}{i}" for i in range(NUM_LANDMARKS) for a in "xyz"]
CSV_COLUMNS = ["sample_id", "user_id", "camera_res", "frame", "label"] + COORD_COLUMNS
