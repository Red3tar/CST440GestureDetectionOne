"""Preprocessing used by BOTH training and live inference (single source of truth).

The front end sends raw MediaPipe landmarks. All normalisation happens here so
the model never sees different preprocessing in training vs. deployment.
"""
import numpy as np
from config import (SEQ_LEN, NUM_LANDMARKS, COORDS, WRIST, MIDDLE_MCP, FEATURE_PAIRS,
                    NUM_FEATURES, THUMB_TIP, INDEX_PIP, INDEX_TIP, PEN_EXTEND)


def normalize_sequence(frames) -> np.ndarray:
    """frames: array-like (T, 21, 3) raw landmarks -> float32 (SEQ_LEN, NUM_FEATURES).

    1. Translate every frame so the wrist is the origin (hand position in the image is ignored).
    2. Divide by the wrist->middle-knuckle distance (hand size / distance from camera is ignored).
    3. Pad (repeat last frame) or trim to exactly SEQ_LEN frames.
    4. Append the FEATURE_PAIRS distances (63 landmark values + 6 distances = 69).
    """
    seq = np.asarray(frames, dtype=np.float32).reshape(-1, NUM_LANDMARKS, COORDS)
    if len(seq) == 0:
        raise ValueError("empty sequence")

    seq = seq - seq[:, WRIST:WRIST + 1, :]
    scale = np.linalg.norm(seq[:, MIDDLE_MCP, :2], axis=1)           # (T,)
    scale = np.clip(scale, 1e-6, None)[:, None, None]
    seq = seq / scale

    if len(seq) < SEQ_LEN:
        pad = np.repeat(seq[-1:], SEQ_LEN - len(seq), axis=0)
        seq = np.concatenate([seq, pad], axis=0)
    else:
        seq = seq[-SEQ_LEN:]

    a = np.array([i for i, _ in FEATURE_PAIRS])
    b = np.array([j for _, j in FEATURE_PAIRS])
    dist = np.linalg.norm(seq[:, a, :] - seq[:, b, :], axis=2)       # (SEQ_LEN, 6)

    out = np.concatenate([seq.reshape(SEQ_LEN, NUM_LANDMARKS * COORDS), dist], axis=1)
    assert out.shape[1] == NUM_FEATURES
    return out.astype(np.float32)


def pen_tip(landmarks) -> np.ndarray:
    """Pen-tip position for the PENCIL grip, in the same image coordinates as the input.

    landmarks: (21, 3) raw landmarks of ONE frame. Returns (x, y, z):
    the thumb/index pinch midpoint pushed PEN_EXTEND x (index PIP -> index tip) further.
    """
    lm = np.asarray(landmarks, dtype=np.float32).reshape(NUM_LANDMARKS, COORDS)
    pinch = (lm[THUMB_TIP] + lm[INDEX_TIP]) / 2
    return pinch + PEN_EXTEND * (lm[INDEX_TIP] - lm[INDEX_PIP])
