"""Shared settings and helpers for p1-p4 (b-boy move recognition, BlazePose 3D keypoints).

Folder layout (all relative to the pipeline root):
  data/keypoints_csv/<split>/<class>/<clip>.csv   p1 output, one CSV per clip (course p1 columns + time_s)
  data/sealed/demo3/<class>/<clip>.csv            the sealed final test set (p2 never reads it)
  data/dataset/                                   p2 output (windows), labels.json
  checkpoints/, results/                          p3 / p4 output
  config/trims.csv                                part of each clip that shows only the labelled move
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = ROOT.parent / "videos"                     # Final_plan/videos/{train,demo1,demo2,demo3}
CSV_DIR = ROOT / "data" / "keypoints_csv"
SEALED_DIR = ROOT / "data" / "sealed"
DATASET_DIR = ROOT / "data" / "dataset"
CKPT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
TRIMS_PATH = ROOT / "config" / "trims.csv"

CLASSES = ["toprock", "footwork", "windmill", "flare", "headspin", "freeze"]
CLASSES_KO = ["탑록", "풋워크", "윈드밀", "플레어", "헤드스핀", "프리즈"]
GROUP = np.array([0, 1, 2, 2, 2, 3])                   # 4 groups: toprock / footwork / powermove / freeze
SPLITS = ["train", "demo1", "demo2"]                   # demo3 is sealed and handled separately
SEALED_SPLITS = ["demo3", "self_test"]               # final tests: model only with --unseal, never trained on
CSV_COLUMNS = ["frame", "time_s", "landmark", "x", "y", "z", "visibility"]

SEQ_LENGTH = 30          # 1 s windows at 30 fps (course p2)
STRIDE = 15              # 0.5 s step (course p2)
FPS = 30.0               # every clip is resampled to this grid (some sources are 24/25/60 fps)
MAX_GAP = 5              # frames; shorter detection gaps are linearly interpolated
MAX_LEN = 15.0           # s; longer clips are cut so one long video cannot dominate its class

# left/right landmark pairs of BlazePose (used by the mirror augmentation)
LR_PAIRS = [(11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28),
            (29, 30), (31, 32), (1, 4), (2, 5), (3, 6), (7, 8), (9, 10)]


def heading_normalise(X):
    """(N, T, 33, 3) -> same; rotate each window about the vertical axis so that the first frame's
    left->right hip line points along +x. Removes the camera angle but keeps the turning inside the window."""
    v = X[:, 0, 24] - X[:, 0, 23]
    ang = np.arctan2(v[:, 2], v[:, 0])
    c, s = np.cos(-ang), np.sin(-ang)
    R = np.zeros((len(X), 3, 3), np.float32)
    R[:, 0, 0], R[:, 0, 2], R[:, 1, 1], R[:, 2, 0], R[:, 2, 2] = c, -s, 1, s, c
    return np.einsum("nij,ntkj->ntki", R, X).astype(np.float32)


def mirror(X):
    """(N, T, 33, 3) -> left/right mirrored copy (x negated, left and right landmarks swapped)."""
    M = X.copy()
    M[..., 0] *= -1
    for a, b in LR_PAIRS:
        M[:, :, [a, b]] = M[:, :, [b, a]]
    return M


def metrics(prob, y, clips):
    """window / macro (mean per-class recall) / clip (mean probability per clip) / 4-group accuracy."""
    pred = prob.argmax(1)
    rec = [np.mean(pred[y == c] == c) for c in np.unique(y)]
    names = sorted(set(clips))
    clip_pred = np.array([prob[clips == n].mean(0).argmax() for n in names])
    clip_true = np.array([y[clips == n][0] for n in names])
    return dict(window_acc=float(np.mean(pred == y)), macro_acc=float(np.mean(rec)),
                clip_acc=float(np.mean(clip_pred == clip_true)), group_acc=float(np.mean(GROUP[pred] == GROUP[y])))
