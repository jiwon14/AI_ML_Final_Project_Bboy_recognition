"""p2: keypoint CSVs -> 1 s windows (course p2: SEQ_LENGTH 30, STRIDE 15) for train / demo1 / demo2.

Changes from course p2 (each fixes a problem found while testing):
  - split by folder, not a random 20 % of videos: train / demo1 (validation) / demo2 (dev test) dancers never overlap
  - config/trims.csv: keep only the part of a clip that shows the labelled move (17 clips ended by standing up,
    an outro collage, a passer-by, ...)
  - clips longer than MAX_LEN (15 s) are cut so one long video cannot dominate its class
  - every clip is resampled to a 30 fps time grid (sources are 24/25/30/60 fps), so a window is always 1 s
  - detection gaps up to MAX_GAP (5) frames are interpolated; windows that still miss a frame are dropped
    (course p2 silently glued the remaining frames together)
demo3 (sealed final test) is never read here.

Output (data/dataset/): <split>_X.npy (N, 30, 33, 3) float32, <split>_y.npy, <split>_clip.npy, <split>_t0.npy,
                        labels.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLASSES, CSV_DIR, DATASET_DIR, FPS, MAX_GAP, MAX_LEN, SEQ_LENGTH, SPLITS,  # noqa: E402
                    STRIDE, TRIMS_PATH)


def load_trims():
    with open(TRIMS_PATH, encoding="utf-8") as fh:
        return {r["clip"]: (float(r["keep_start_s"]), float(r["keep_end_s"])) for r in csv.DictReader(fh)}


def load_csv(path):
    """-> pose (T, 33, 3) with NaN for undetected frames, t (T,) seconds."""
    d = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)        # frame, time_s, landmark, x, y, z, vis
    k = d[:, 0].astype(int)
    T = k.max() + 1
    pose = np.full((T, 33, 3), np.nan)
    pose[k, d[:, 2].astype(int)] = d[:, 3:6]
    t = np.full(T, np.nan)
    t[k] = d[:, 1]
    # undetected frames: time from the clip's frame step (median of detected steps)
    good = np.where(np.isfinite(t))[0]
    dt = np.median(np.diff(t[good]) / np.diff(good)) if len(good) > 1 else 1 / FPS
    t = np.where(np.isfinite(t), t, t[good[0]] + (np.arange(T) - good[0]) * dt)
    return pose, t


def fill_gaps(pose):
    ok = np.isfinite(pose[:, 0, 0])
    if ok.sum() < 2:
        return pose
    idx = np.arange(len(pose))
    good = idx[ok]
    fill = np.zeros(len(pose), bool)
    for i in idx[~ok]:
        left, right = good[good < i], good[good > i]
        fill[i] = len(left) and len(right) and right[0] - left[-1] - 1 <= MAX_GAP
    for a in range(33):
        for c in range(3):
            pose[fill, a, c] = np.interp(idx[fill], good, pose[ok, a, c])
    return pose


def resample(pose, t, keep=None):
    """Nearest-earlier frame on a 30 fps grid inside [keep start, keep end], at most MAX_LEN seconds."""
    a, b = (t[0], t[-1]) if keep is None else (max(t[0], keep[0]), min(t[-1], keep[1]))
    b = min(b, a + MAX_LEN)
    grid = np.arange(a, b + 1e-9, 1 / FPS)
    # 1e-5 s tolerance: times are stored with 6 decimals, a frame exactly on a grid point must not lose to rounding
    src = np.clip(np.searchsorted(t, grid + 1e-5, side="right") - 1, 0, len(t) - 1)
    return pose[src], grid


def sg_smooth(pose, window):
    """Assignment 3 step 2 (smooth_sg5): Savitzky-Golay, order 2, per joint and axis, on each run of valid frames."""
    from scipy.signal import savgol_filter
    ok = np.isfinite(pose[:, 0, 0])
    out = pose.copy()
    i = 0
    while i < len(pose):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < len(pose) and ok[j]:
            j += 1
        if j - i >= window:
            out[i:j] = savgol_filter(pose[i:j], window, 2, axis=0, mode="interp")
        i = j
    return out


# ---------------------------------------------------------------- joint post-processing (jitter fix)
LIMB = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


TORSO = [11, 12, 23, 24]          # shoulders + hips: never cross in real movement (legs do, e.g. toprock cross step)


def fix_lr_swaps(pose, ratio=0.5, min_move=0.10):
    """BlazePose swaps left/right body parts when the dancer is upside down.
    Going forward in time: if the left/right-swapped frame puts the TORSO (shoulders, hips) much closer to the
    previous (fixed) frame than the frame as given, use the swapped frame. A real 180-degree turn of the torso cannot
    happen within 1/30 s. (A first version compared all limbs and fired on crossed legs in toprock cross steps.)
    Returns the fixed pose and the number of frames that were swapped back."""
    from common import LR_PAIRS
    out, n = pose.copy(), 0
    for i in range(1, len(out)):
        if not (np.isfinite(out[i]).all() and np.isfinite(out[i - 1]).all()):
            continue
        sw = out[i].copy()
        for a, b in LR_PAIRS:
            sw[[a, b]] = sw[[b, a]]
        d_keep = np.linalg.norm(out[i, TORSO] - out[i - 1, TORSO], axis=1).mean()
        d_swap = np.linalg.norm(sw[TORSO] - out[i - 1, TORSO], axis=1).mean()
        if d_keep > min_move and d_swap < ratio * d_keep:
            out[i] = sw
            n += 1
    return out, n


def hampel(pose, half=2, k=3.0, floor=0.05):
    """Spike removal: a coordinate further than k robust standard deviations (and > floor metres) from the median of
    its +-half frame neighbourhood is replaced by that median. Keeps real motion, removes one-frame jumps."""
    out = pose.copy()
    T = len(pose)
    for i in range(T):
        lo, hi = max(0, i - half), min(T, i + half + 1)
        win = pose[lo:hi]
        med = np.nanmedian(win, axis=0)
        mad = np.nanmedian(np.abs(win - med), axis=0) * 1.4826
        bad = np.abs(pose[i] - med) > np.maximum(k * mad, floor)
        out[i][bad] = med[bad]
    return out


def clean_pose(pose, level):
    """level 1: left/right swap fix; 2: + spike removal; 3: + Savitzky-Golay 5 (light smoothing)."""
    n = 0
    if level >= 1:
        pose, n = fix_lr_swaps(pose)
    if level >= 2:
        pose = hampel(pose)
    if level >= 3:
        pose = sg_smooth(pose, 5)
    return pose, n


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sg", type=int, default=0, help="Savitzky-Golay window (frames on the 30 fps grid); 0 = off")
    ap.add_argument("--clean", type=int, default=0, help="joint post-processing level 1-3 (see clean_pose)")
    ap.add_argument("--seq", type=int, default=SEQ_LENGTH, help="window length in frames (60 = 2 s) -> dataset_seq<N>")
    ap.add_argument("--no-train-trims", action="store_true",
                    help="experiment: ignore trims.csv for TRAIN clips only (demos stay trimmed) -> data/dataset_rawtrain")
    # step-by-step chain (report): switch the later fixes off one by one
    ap.add_argument("--course-windows", action="store_true",
                    help="course p2 windows: only detected frames glued together, no 30 fps grid, no gap filling")
    ap.add_argument("--no-trims", action="store_true", help="ignore trims.csv for every split")
    ap.add_argument("--no-cap", action="store_true", help="no 15 s limit per clip")
    ap.add_argument("--no-airchair", action="store_true", help="leave the 2 airchair training clips out")
    ap.add_argument("--out", default="", help="output folder name -> data/dataset_<out>")
    a = ap.parse_args()
    global MAX_LEN
    if a.no_cap:
        MAX_LEN = 1e9
    out_dir = DATASET_DIR if not a.sg else DATASET_DIR.parent / f"dataset_sg{a.sg}"
    if a.no_train_trims:
        out_dir = DATASET_DIR.parent / "dataset_rawtrain"
    if a.clean:
        out_dir = DATASET_DIR.parent / f"dataset_clean{a.clean}"
    if a.seq != SEQ_LENGTH:
        out_dir = DATASET_DIR.parent / f"dataset_seq{a.seq}"
    if a.out:
        out_dir = DATASET_DIR.parent / f"dataset_{a.out}"
    swaps_total = 0
    trims = load_trims()
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp in SPLITS:
        X, y, clip, t0 = [], [], [], []
        for f in sorted((CSV_DIR / sp).glob("*/*.csv")):
            cls = f.parent.name
            name = f"{sp}/{cls}/{f.stem}"
            if a.no_airchair and sp == "train" and f.stem.startswith("airchair"):
                continue
            pose, t = load_csv(f)
            keep = None if (a.no_trims or (a.no_train_trims and sp == "train")) else trims.get(name)
            if a.course_windows:                      # course p2: detected frames only, glued, native frame rate
                ok = np.isfinite(pose[:, 0, 0])
                if keep is not None:
                    ok &= (t >= keep[0]) & (t <= keep[1])
                if not a.no_cap:
                    ok &= t <= t[0] + MAX_LEN
                pose, grid = pose[ok], t[ok]
            else:
                pose, grid = resample(fill_gaps(pose), t, keep)
            if a.sg:
                pose = sg_smooth(pose, a.sg)
            if a.clean:
                pose, nsw = clean_pose(pose, a.clean)
                swaps_total += nsw
            kept = dropped = 0
            for s in range(0, len(pose) - a.seq + 1, STRIDE):
                w = pose[s:s + a.seq]
                if not np.isfinite(w).all():
                    dropped += 1
                    continue
                X.append(w)
                y.append(CLASSES.index(cls))
                clip.append(name)
                t0.append(grid[s])
                kept += 1
            print(f"{sp:6s} {cls:9s} {f.stem:40s} {len(pose) / FPS:5.1f}s windows {kept:3d} dropped {dropped}")
        np.save(out_dir / f"{sp}_X.npy", np.asarray(X, np.float32))
        np.save(out_dir / f"{sp}_y.npy", np.asarray(y, np.int64))          # int64: CrossEntropyLoss needs Long
        np.save(out_dir / f"{sp}_clip.npy", np.asarray(clip))
        np.save(out_dir / f"{sp}_t0.npy", np.asarray(t0, np.float32))
        yy = np.asarray(y)
        print(f"== {sp}: {len(X)} windows", {c: int((yy == i).sum()) for i, c in enumerate(CLASSES)})
    if a.clean:
        print("left/right swaps fixed:", swaps_total)
    with open(out_dir / "labels.json", "w", encoding="utf-8") as fh:
        json.dump({c: i for i, c in enumerate(CLASSES)}, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
