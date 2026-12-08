"""Train the gesture model (Collect -> Preprocess -> Design -> Train -> Optimize).

Run:  python train_model.py
Trains on every CSV in data/ (recorded with the front end, see README).
Writes the .keras model, the INT8 .tflite model and the Arduino header gesture_cam/gesture_model.h.
TensorFlow uses the GPU automatically when one is available.
"""
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from config import (DATA_DIR, MODEL_KERAS, MODEL_TFLITE, LABELS_JSON, GESTURES,
                    SEQ_LEN, NUM_FEATURES, COORD_COLUMNS, CSV_COLUMNS)
from preprocess import normalize_sequence

# ---------------------------------------------------------------- 1. load + preprocess
def read_csv(path):
    """Read one data CSV. Files exported without a header row get the expected column names."""
    df = pd.read_csv(path, header=None, names=CSV_COLUMNS, dtype={0: str})
    if len(df) and df.iloc[0]["sample_id"] == "sample_id":      # file has its own header row
        df = df.iloc[1:]
    df[COORD_COLUMNS] = df[COORD_COLUMNS].apply(pd.to_numeric)
    return df


frames = [read_csv(f) for f in sorted(DATA_DIR.glob("*.csv")) if f.stat().st_size > 0]
if not frames:
    raise SystemExit(f"No data in {DATA_DIR}. Record some samples in the app first.")
df = pd.concat(frames, ignore_index=True)
df["frame"] = pd.to_numeric(df["frame"])
# The same recording can sit in several files (datacombined.csv / gesture_data.csv hold copies of
# the per-person files). Keep each (sample_id, frame) once so copies cannot land in train AND test.
rows_before = len(df)
df = df.drop_duplicates(subset=["sample_id", "frame"], keep="first")
print(f"rows: {rows_before} -> {len(df)} after removing samples duplicated across files")
df = df[df["label"].isin(GESTURES)]          # drop malformed rows and classes not in GESTURES
X, y = [], []
for _, g in df.groupby("sample_id"):
    g = g.sort_values("frame")
    coords = g[COORD_COLUMNS].to_numpy(dtype=np.float32)
    X.append(normalize_sequence(coords.reshape(-1, 21, 3)))     # (SEQ_LEN, NUM_FEATURES)
    y.append(GESTURES.index(g["label"].iloc[0]))
if not X:
    raise SystemExit("No valid samples found in the CSV. Record some in the app first.")
X, y = np.stack(X), np.array(y)
counts = np.bincount(y, minlength=len(GESTURES))
too_few = [GESTURES[i] for i, c in enumerate(counts) if c < 6]
if too_few:
    raise SystemExit(f"Need at least 6 samples per class (20+ recommended). Too few: {too_few}")
print("samples:", X.shape, "per class:", np.bincount(y, minlength=len(GESTURES)))

# ---------------------------------------------------------------- 2. train / val / test
X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=1)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=1)


def augment(batch, label):
    """Small noise + scale jitter so the model tolerates different hands and speeds."""
    batch = batch * tf.random.uniform([], 0.9, 1.1)
    batch = batch + tf.random.normal(tf.shape(batch), stddev=0.01)
    return batch, label


train_ds = (tf.data.Dataset.from_tensor_slices((X_train, y_train))
            .shuffle(len(X_train)).batch(32).map(augment).prefetch(tf.data.AUTOTUNE))

# ---------------------------------------------------------------- 3. model (same pattern as the lecture slide)
# Filters were 32/64/32. 5-fold cross-validation on our data scored 16/32/16 the same (99.5%)
# with about a third of the weights, so the smaller model is used for the Nano.
tf.keras.utils.set_random_seed(1)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(SEQ_LEN, NUM_FEATURES)),
    tf.keras.layers.Conv1D(16, kernel_size=3, activation="relu"),
    tf.keras.layers.MaxPooling1D(2),
    tf.keras.layers.Conv1D(32, kernel_size=3, activation="relu"),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(len(GESTURES), activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# ---------------------------------------------------------------- 4. train + evaluate
# IDLE_OPEN has far fewer samples than the other classes: weight classes by inverse frequency
train_counts = np.bincount(y_train, minlength=len(GESTURES))
class_weight = {i: len(y_train) / (len(GESTURES) * c) for i, c in enumerate(train_counts)}
print("class weights:", {GESTURES[i]: round(w, 2) for i, w in class_weight.items()})
model.fit(train_ds, validation_data=(X_val, y_val), epochs=60, class_weight=class_weight,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)])
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"test accuracy: {acc:.3f}")
print("confusion matrix (rows = true, cols = predicted):", GESTURES)
print(confusion_matrix(y_test, model.predict(X_test, verbose=0).argmax(1), labels=range(len(GESTURES))))

MODEL_KERAS.parent.mkdir(exist_ok=True)
model.save(MODEL_KERAS)
LABELS_JSON.write_text(json.dumps(GESTURES))

# ---------------------------------------------------------------- 5. TensorFlow Lite + INT8 quantization
def representative_data():
    for i in range(min(100, len(X_train))):
        yield [X_train[i:i + 1]]


converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data
tflite_bytes = converter.convert()
MODEL_TFLITE.write_bytes(tflite_bytes)

# INT8 model accuracy on the same test set
interp = tf.lite.Interpreter(model_content=tflite_bytes)
interp.allocate_tensors()
inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
hits = 0
for xi, yi in zip(X_test, y_test):
    interp.set_tensor(inp["index"], xi[None, ...])
    interp.invoke()
    hits += int(np.argmax(interp.get_tensor(out["index"])[0]) == yi)
print(f"INT8 tflite test accuracy: {hits / len(y_test):.3f}")

# ---------------------------------------------------------------- 6. Arduino header for gesture_cam.ino
HEADER = MODEL_TFLITE.parent / "gesture_cam" / "gesture_model.h"
hex_rows = [", ".join(f"0x{b:02x}" for b in tflite_bytes[i:i + 12]) for i in range(0, len(tflite_bytes), 12)]
HEADER.write_text(
    "#ifndef GESTURE_MODEL_H\n#define GESTURE_MODEL_H\n\n"
    f"// {MODEL_TFLITE.name} ({len(tflite_bytes)} bytes), classes: {', '.join(GESTURES)}\n"
    f"// input {SEQ_LEN} x {NUM_FEATURES} float32, generated by train_model.py\n"
    "alignas(16) const unsigned char gesture_model[] = {\n  "
    + ",\n  ".join(hex_rows)
    + f"\n}};\nconst unsigned int gesture_model_len = {len(tflite_bytes)};\n\n#endif  // GESTURE_MODEL_H\n")

print(f"params: {model.count_params()}")
for f in (MODEL_KERAS, MODEL_TFLITE, HEADER):
    print(f"saved {f.name}: {f.stat().st_size:,} bytes")
