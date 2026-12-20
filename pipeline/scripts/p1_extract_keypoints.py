"""p1: video clips -> BlazePose 3D keypoints, one CSV per clip (course p1 format + time_s).

Input : Final_plan/videos/<split>/<class>/<clip>.mp4 for train, Final_plan/videos/<split>/<class>_<dancer>.mp4 for demos
Output: data/keypoints_csv/<split>/<class>/<clip>.csv   (demo3 -> data/sealed/demo3/<class>/<clip>.csv)
        data/keypoints_csv/extract_log.csv               frames, detection rate, fps per clip
CSV columns: frame, time_s, landmark, x, y, z, visibility
  - world landmarks (metres, hip-centred), y flipped to point up (same as course p1 / Unity)
  - rows only for frames where a pose was detected (like course p1); frame = processed frame index
  - 60 fps sources are processed every 2nd frame (~30 fps); time_s keeps the real time, p2 resamples to 30 fps

Usage:
  python p1_extract_keypoints.py                 # train, demo1, demo2 (skips clips whose CSV exists)
  python p1_extract_keypoints.py --splits demo3  # sealed test set -> data/sealed/
  python p1_extract_keypoints.py --splits self_test   # self-filmed test clips (videos/self_test/<class>_...mp4) -> data/sealed/
  python p1_extract_keypoints.py --from-npz DIR  # convert existing experiment NPZ (same data) instead of re-running
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CSV_COLUMNS, CSV_DIR, SEALED_DIR, SEALED_SPLITS, VIDEO_DIR  # noqa: E402


def clip_list(splits):
    """(split, class, video path) for every clip; train uses class folders, demos use the <class>_ file prefix."""
    for sp in splits:
        for f in sorted((VIDEO_DIR / sp).glob("**/*.mp4")):
            cls = f.parent.name if sp == "train" else f.stem.split("_")[0]
            yield sp, cls, f


def out_path(split, cls, stem):
    base = SEALED_DIR if split in SEALED_SPLITS else CSV_DIR
    return base / split / cls / f"{stem}.csv"


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_COLUMNS)
        w.writerows(rows)


def extract(video_path, pose):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = 2 if fps > 45 else 1                     # 60 fps -> ~30 fps
    rows, k, detected, i = [], -1, 0, -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % step:
            continue
        k += 1
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            detected += 1
            t = round(i / fps, 6)                     # 6 decimals: p2 resamples on exact times
            for j, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append([k, t, j, lm.x, -lm.y, lm.z, lm.visibility])   # y flipped (course p1)
    cap.release()
    return rows, dict(frames=k + 1, detected=detected, det_rate=round(detected / max(k + 1, 1), 3),
                      fps_src=round(fps, 2), fps_used=round(fps / step, 2))


def from_npz(npz_path):
    """Same data from the experiment's NPZ (rows frame, landmark, x, -y, z, vis + t per frame)."""
    z = np.load(npz_path)
    d, t = z["data"], z["t"]
    rows = [[int(r[0]), round(float(t[int(r[0])]), 6), int(r[1]), r[2], r[3], r[4], r[5]] for r in d]
    det = int(np.isfinite(t).sum())
    return rows, dict(frames=len(t), detected=det, det_rate=round(det / max(len(t), 1), 3),
                      fps_src="", fps_used=round(float(z["fps"]), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "demo1", "demo2"])
    ap.add_argument("--from-npz", type=Path, help="experiment keypoint root (keypoints/<split>/<class>/<clip>.npz)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    pose = None
    if not a.from_npz:
        import mediapipe as mp
        pose_cfg = dict(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                        enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    log = []
    for sp, cls, f in clip_list(a.splits):
        dst = out_path(sp, cls, f.stem)
        if dst.exists() and not a.overwrite:
            continue
        if a.from_npz:
            src = a.from_npz / sp / cls / f"{f.stem}.npz"
            if not src.exists():
                print("missing NPZ, skipped:", src)
                continue
            rows, info = from_npz(src)
        else:
            pose = mp.solutions.pose.Pose(**pose_cfg)       # fresh tracker per clip (no carry-over between clips)
            rows, info = extract(f, pose)
            pose.close()
        write_csv(dst, rows)
        log.append(dict(split=sp, cls=cls, clip=f.stem, **info))
        print(f"{sp:6s} {cls:9s} {f.stem:40s} frames {info['frames']:4d} det {info['det_rate']:.3f}", flush=True)
    if log:
        lp = CSV_DIR / "extract_log.csv"
        old = list(csv.DictReader(open(lp, encoding="utf-8"))) if lp.exists() else []
        keep = [r for r in old if (r["split"], r["clip"]) not in {(x["split"], x["clip"]) for x in log}]
        lp.parent.mkdir(parents=True, exist_ok=True)
        with open(lp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(log[0]))
            w.writeheader()
            w.writerows(keep + log)


if __name__ == "__main__":
    main()
