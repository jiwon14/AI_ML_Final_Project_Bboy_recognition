"""p8: continuous test on ONE uncut self-filmed video (toprock -> footwork -> freeze with transitions and rests).

  python p8_continuous_test.py --extract                 # joints -> sealed folder + quality check (no model)
  python p8_continuous_test.py --dry                     # windows and ground truth only (no model)
  python p8_continuous_test.py --evaluate --unseal       # FINAL TEST: run once, after everything is frozen
  python p8_continuous_test.py --evaluate --unseal --final final_20ep   # same, with the final model (step 14)

Ground truth: videos/self_test/<video>_labels.csv (start_s, end_s, label). label "none" = not a move (getting
down, resting, entering / leaving the freeze): excluded from accuracy, but what the model says there is reported.
Every 1 s window (every 0.5 s) gets the label of its centre and a group:
  inside   : the whole window lies inside one move segment
  boundary : the window touches two different labels (a move starts / ends inside it)
  none     : centre lies in a "none" segment
Outputs (results/final_self_*): window predictions CSV, summary JSON, timeline figure.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_create_dataset as p2  # noqa: E402
from common import CKPT_DIR, CLASSES, CLASSES_KO, FPS, RESULT_DIR, SEALED_DIR, SEQ_LENGTH, STRIDE, VIDEO_DIR  # noqa: E402

VIDEO = VIDEO_DIR / "self_test" / "_raw" / "self_continuous_20261211_01.mp4"
LABELS = VIDEO_DIR / "self_test" / "self_continuous_20261211_01_labels.csv"
CSV_OUT = SEALED_DIR / "self_test" / "continuous" / f"{VIDEO.stem}.csv"


def extract():
    import mediapipe as mp
    import p1_extract_keypoints as p1
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                  enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    rows, info = p1.extract(VIDEO, pose)
    p1.write_csv(CSV_OUT, rows)
    print("saved", CSV_OUT, info)


def windows():
    segs = [(float(r["start_s"]), float(r["end_s"]), r["label"]) for r in csv.DictReader(open(LABELS, encoding="utf-8"))]
    lab_at = lambda t: next((l for a, b, l in segs if a <= t < b), "none")
    pose, t = p2.load_csv(CSV_OUT)
    p2_max, p2.MAX_LEN = p2.MAX_LEN, 1e9                 # whole video, no cap, no trims
    pose, grid = p2.resample(p2.fill_gaps(pose), t)
    p2.MAX_LEN = p2_max
    X, t0, label, group = [], [], [], []
    for s in range(0, len(pose) - SEQ_LENGTH + 1, STRIDE):
        w = pose[s:s + SEQ_LENGTH]
        if not np.isfinite(w).all():
            continue
        ts = grid[s:s + SEQ_LENGTH]
        labs = {lab_at(x) for x in ts}
        c = lab_at(grid[s + SEQ_LENGTH // 2])
        X.append(w)
        t0.append(grid[s])
        label.append(c)
        group.append("none" if c == "none" else ("inside" if len(labs) == 1 else "boundary"))
    return np.asarray(X, np.float32), np.asarray(t0), np.asarray(label), np.asarray(group), segs, grid[-1]


def evaluate(X, t0, label, group, segs, t_end, tag="D_cnn", final="", unsure=0.5):
    import torch
    from p3_train import build, predict, prepare, to_input
    if final:                                            # settings from the final model's json (p3 --final)
        fc = json.loads((CKPT_DIR / f"{final}.json").read_text(encoding="utf-8"))
        tag, mname, feat, variant = final, fc["model"], fc["feat"], fc["variant"]
    else:
        mname, feat, variant = "cnn", "pos", "D"
    ms = []
    for c in sorted(CKPT_DIR.glob(f"{tag}_seed*.pth")):
        m = build(mname, feat)
        m.load_state_dict(torch.load(c, map_location="cpu", weights_only=True))
        ms.append(m)
    P = np.mean([predict(m, to_input(prepare(X, variant), feat)) for m in ms], 0)
    pred_raw = np.array([CLASSES[i] for i in P.argmax(1)])
    pred = pred_raw.copy()                               # rule: prev == next != middle -> middle = prev (offline)
    if final:
        for j in range(1, len(pred_raw) - 1):
            if pred_raw[j - 1] == pred_raw[j + 1] != pred_raw[j]:
                pred[j] = pred_raw[j - 1]
    out = {"tag": tag, "windows": int(len(X)), "n_models": len(ms)}
    if final:
        move = group != "none"
        conf = P.max(1)
        out["raw"] = {g: dict(n=int((group == g).sum()), acc=float((pred_raw[group == g] == label[group == g]).mean()))
                      for g in ("inside", "boundary") if (group == g).any()}
        out["fix_isolated_changed"] = [f"{t0[i]:.1f}s {pred_raw[i]}->{pred[i]}" for i in np.where(pred != pred_raw)[0]]
        out["unsure"] = dict(threshold=unsure, n=int((move & (conf < unsure)).sum()),
                             wrong_among=int((move & (conf < unsure) & (pred_raw != label)).sum()))
    for g in ("inside", "boundary"):
        sel = group == g
        out[g] = dict(n=int(sel.sum()), acc=float((pred[sel] == label[sel]).mean()) if sel.any() else None,
                      errors=[f"{t0[i]:.1f}s {label[i]}->{pred[i]}" for i in np.where(sel & (pred != label))[0]])
    sel = group == "none"
    out["none"] = dict(n=int(sel.sum()), predicted={c: int((pred[sel] == c).sum()) for c in CLASSES if (pred[sel] == c).any()})
    out["per_move"] = {c: float((pred[(label == c) & (group == "inside")] == c).mean())
                       for c in ("toprock", "footwork", "freeze") if ((label == c) & (group == "inside")).any()}
    RESULT_DIR.mkdir(exist_ok=True)
    sfx = f"_{tag}" if final else ""
    (RESULT_DIR / f"final_self_summary{sfx}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(RESULT_DIR / f"final_self_windows{sfx}.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["t0_s", "group", "true", "pred", "pred_raw"] + [f"p_{c}" for c in CLASSES])
        for i in range(len(X)):
            w.writerow([round(float(t0[i]), 2), group[i], label[i], pred[i], pred_raw[i]] + [round(float(v), 4) for v in P[i]])
    plot(t0, label, pred, segs, t_end, sfx)
    print(json.dumps(out, indent=2, ensure_ascii=False))


def plot(t0, label, pred, segs, t_end, sfx=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
    col = {"toprock": "#8c8c8c", "footwork": "#f47230", "windmill": "#257de0", "flare": "#6a4ce2",
           "headspin": "#00b894", "freeze": "#008a17", "none": "#ffffff"}
    ko = dict(zip(CLASSES, CLASSES_KO), none="동작 아님")
    fig, ax = plt.subplots(figsize=(12, 2.6))
    for a, b, l in segs:
        ax.add_patch(plt.Rectangle((a, 1.1), b - a, 0.8, color=col[l], ec="#bbbbbb", lw=0.6))
        ax.text((a + b) / 2, 1.5, ko[l], ha="center", va="center", fontsize=8, color="#191919" if l == "none" else "white")
    for t, p, l in zip(t0, pred, label):
        ax.add_patch(plt.Rectangle((t + 0.25, 0.1), 0.5, 0.8, color=col[p], lw=0))
        if l != "none" and p != l:
            ax.plot(t + 0.5, -0.12, "^", color="#d73737", ms=4)
    ax.set_xlim(0, t_end)
    ax.set_ylim(-0.35, 2.0)
    ax.set_yticks([0.5, 1.5], ["예측", "정답"])
    ax.set_xlabel("시간 (초)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=col[c]) for c in CLASSES]
    ax.legend(handles, CLASSES_KO, ncol=6, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    ax.set_title("직접 촬영 연속 영상 · 1초 조각(0.5초 간격) · ▲ = 틀림 (동작 아닌 구간 제외)", loc="left", fontsize=10)
    fig.savefig(RESULT_DIR / f"final_self_timeline{sfx}.jpg", dpi=300, bbox_inches="tight", facecolor="white",
                pil_kwargs={"quality": 95, "subsampling": 0})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--unseal", action="store_true")
    ap.add_argument("--final", default="", help="final model from p3 --final (e.g. final_20ep); default old D_cnn")
    ap.add_argument("--unsure", type=float, default=0.5, help='count windows whose highest probability is below this ("?")')
    a = ap.parse_args()
    if a.extract:
        extract()
    if a.dry or a.evaluate:
        X, t0, label, group, segs, t_end = windows()
        print(f"{len(X)} windows | groups:", {g: int((group == g).sum()) for g in ("inside", "boundary", "none")},
              "| inside per move:", {c: int(((label == c) & (group == "inside")).sum()) for c in ("toprock", "footwork", "freeze")})
        if a.evaluate:
            if not a.unseal:
                sys.exit("self_test is sealed. Use --evaluate --unseal only at the very end, once.")
            evaluate(X, t0, label, group, segs, t_end, final=a.final, unsure=a.unsure)


if __name__ == "__main__":
    main()
