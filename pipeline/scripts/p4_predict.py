"""p4: predict the demo clips with trained checkpoints and analyse the labels (course p4 + evaluation).

  python p4_predict.py --variant D --split demo1          # validation
  python p4_predict.py --variant D --split demo2          # development test
  python p4_predict.py --variant D --split demo3 --unseal # SEALED final test: run once, at the very end
  python p4_predict.py --variant D --model cnn --feat posvel --aug rot scale --smooth 3   # other settings
  python p4_predict.py --final final_20ep --split demo1 [--fix-isolated]   # step 12: the final model (p3 --final)
--final NAME: load checkpoints/NAME_seed*.pth with the settings stored in checkpoints/NAME.json.
--fix-isolated: if the windows just before and after (same clip) got the same label and the middle one differs,
            give the middle one that label (removes one-window flips; needs the next window = 0.5 s delay live).
--smooth K: average each window's probabilities with its neighbours in the same clip (K windows, centred;
            K=3 looks 0.5 s back and ahead). Post-processing of the predictions, reported next to the raw scores.

Each window gets the average probability of the 5 seed checkpoints. Outputs (results/):
  pred_<split>_<variant>_<model>.csv      one row per 1 s window: clip, t0, true, pred, 6 probabilities
  eval_<split>_<variant>_<model>.json     window / macro / clip / 4-group accuracy, per-class recall, per-clip accuracy
  confusion_<split>_<variant>_<model>.jpg rows = truth (counts)
  timeline_<split>_<variant>_<model>.jpg  every clip as a row of windows: grey = right, red = wrong (+ what it said)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CKPT_DIR, CLASSES, CLASSES_KO, RESULT_DIR, SEALED_DIR, SEQ_LENGTH, STRIDE,  # noqa: E402
                    metrics)
import p3_train  # noqa: E402
from p3_train import MODELS, build, load_split, predict, prepare, tag_of, to_input  # noqa: E402

import p2_create_dataset as p2  # noqa: E402


def smooth(P, clip, t0, k):
    """Centred moving average of window probabilities inside each clip (k windows; edges use what exists)."""
    if k <= 1:
        return P
    out = P.copy()
    h = k // 2
    for n in set(clip):
        idx = np.where(clip == n)[0]
        idx = idx[np.argsort(t0[idx])]
        for j, i in enumerate(idx):
            out[i] = P[idx[max(0, j - h):j + h + 1]].mean(0)
    return out


def fix_isolated(pred, clip, t0):
    """prev == next != middle -> middle = prev (inside each clip, in time order). Returns new labels + changed mask."""
    out = pred.copy()
    for n in set(clip):
        idx = np.where(clip == n)[0]
        idx = idx[np.argsort(t0[idx])]
        for j in range(1, len(idx) - 1):
            a, b, c = pred[idx[j - 1]], pred[idx[j]], pred[idx[j + 1]]
            if a == c and b != a:
                out[idx[j]] = a
    return out, out != pred


def windows_from_csvs(root, split, sg=0, clean=0):
    """Build windows for a split straight from its CSVs (used for the sealed demo3; same rules as p2, no trims)."""
    X, y, clip, t0 = [], [], [], []
    for f in sorted((root / split).glob("*/*.csv")):
        pose, t = p2.load_csv(f)
        pose, grid = p2.resample(p2.fill_gaps(pose), t)
        if sg:
            pose = p2.sg_smooth(pose, sg)
        if clean:
            pose, _ = p2.clean_pose(pose, clean)
        for s in range(0, len(pose) - SEQ_LENGTH + 1, STRIDE):
            w = pose[s:s + SEQ_LENGTH]
            if np.isfinite(w).all():
                X.append(w)
                y.append(CLASSES.index(f.parent.name))
                clip.append(f"{split}/{f.parent.name}/{f.stem}")
                t0.append(grid[s])
    return np.asarray(X, np.float32), np.asarray(y, np.int64), np.asarray(clip), np.asarray(t0)


def plot_confusion(C, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
    R = C / np.maximum(C.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            if C[i, j]:
                ax.text(j, i, int(C[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if R[i, j] > 0.55 else "#222222")
    ax.set_xticks(range(6), CLASSES_KO, fontsize=8)
    ax.set_yticks(range(6), CLASSES_KO, fontsize=8)
    ax.set_xlabel("예측", fontsize=9)
    ax.set_ylabel("정답", fontsize=9)
    ax.set_title(title, fontsize=9, loc="left")
    fig.savefig(path, dpi=300, bbox_inches="tight", pil_kwargs={"quality": 95, "subsampling": 0})
    plt.close(fig)


def plot_timeline(prob, y, clip, t0, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
    names = [n for c in range(6) for n in sorted(set(clip[y == c]))]
    maxlen = max((clip == n).sum() for n in names)
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(names) + 0.8))
    pred = prob.argmax(1)
    labels = []
    for r, n in enumerate(names):
        idx = np.where(clip == n)[0]
        idx = idx[np.argsort(t0[idx])]
        c = y[idx[0]]
        labels.append(f"{CLASSES_KO[c]} · {n.split('/')[-1].split('_', 1)[-1]}")
        row = len(names) - 1 - r
        errs = {}
        for k, i in enumerate(idx):
            bad = pred[i] != c
            ax.add_patch(plt.Rectangle((k + 0.06, row + 0.14), 0.88, 0.72, color="#dc3c3d" if bad else "#d4d4d4", lw=0))
            if bad:
                errs[CLASSES_KO[pred[i]]] = errs.get(CLASSES_KO[pred[i]], 0) + 1
        note = f"{len(idx)}칸" + ("  틀림: " + ", ".join(f"{k} {v}" for k, v in errs.items()) if errs else "")
        ax.text(len(idx) + 0.6, row + 0.5, note, va="center", fontsize=7, color="#dc3c3d" if errs else "#666666")
    ax.set_xlim(0, maxlen + 16)
    ax.set_ylim(0, len(names))
    ax.set_yticks(np.arange(len(names)) + 0.5, labels[::-1], fontsize=7.5)
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title + "  (한 칸 = 1초 조각, 0.5초 간격 · 회색 맞음 / 빨강 틀림)", loc="left", fontsize=9)
    fig.savefig(path, dpi=300, bbox_inches="tight", pil_kwargs={"quality": 95, "subsampling": 0})
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="D")
    ap.add_argument("--model", default="mlp", choices=list(MODELS))
    ap.add_argument("--feat", default="pos", choices=["pos", "posvel", "posrot", "size", "noface"])
    ap.add_argument("--aug", nargs="*", default=[])
    ap.add_argument("--data", default="", metavar="NAME")
    ap.add_argument("--smooth", type=int, default=1, help="odd number of windows to average (1 = off)")
    ap.add_argument("--split", default="demo1", choices=["demo1", "demo2", "demo3", "self_test"])
    ap.add_argument("--unseal", action="store_true", help="required for demo3 (final test, run once)")
    ap.add_argument("--final", default="", metavar="NAME", help="final model from p3 --final, e.g. final_20ep")
    ap.add_argument("--fix-isolated", action="store_true", help="post-processing: remove one-window flips")
    a = ap.parse_args()
    if a.final:                                          # model settings come from the final model's json
        fc = json.loads((CKPT_DIR / f"{a.final}.json").read_text(encoding="utf-8"))
        a.variant, a.model, a.feat, a.aug, a.data = fc["variant"], fc["model"], fc["feat"], fc["aug"], fc["data"]

    if a.split in ("demo3", "self_test"):
        if not a.unseal:
            sys.exit(f"{a.split} is a sealed final test. Re-run with --unseal only when everything else is frozen.")
        X, y, clip, t0 = windows_from_csvs(SEALED_DIR, a.split, 5 if a.data == "sg5" else 0,
                                          int(a.data[-1]) if a.data.startswith("clean") else 0)
    else:
        if a.data:
            p3_train.DATA_DIR = p3_train.DATASET_DIR.parent / f"dataset_{a.data}"
        X, y, clip, t0 = load_split(a.split)
    p3_train.WIN = int(X.shape[1])                       # models that depend on the window length (MLP)
    Xn = to_input(prepare(X, a.variant), a.feat)

    mtag = a.final or tag_of(a.variant, a.model, a.feat, a.aug, a.data)
    ckpts = sorted(CKPT_DIR.glob(f"{mtag}_seed*.pth"))
    if not ckpts:
        sys.exit(f"no checkpoints for {mtag}; run p3_train.py with the same settings first")
    probs, per_seed = [], []
    for c in ckpts:
        model = build(a.model, a.feat)
        model.load_state_dict(torch.load(c, map_location="cpu", weights_only=True))
        p = smooth(predict(model, Xn), clip, t0, a.smooth)
        probs.append(p)
        per_seed.append(metrics(p, y, clip))
    P = np.mean(probs, 0)
    pred_raw = P.argmax(1)
    pred, changed = fix_isolated(pred_raw, clip, t0) if a.fix_isolated else (pred_raw, np.zeros(len(y), bool))

    tag = f"{a.split}_{mtag}" + (f"_smooth{a.smooth}" if a.smooth > 1 else "") + ("_fix" if a.fix_isolated else "")
    RESULT_DIR.mkdir(exist_ok=True)
    with open(RESULT_DIR / f"pred_{tag}.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "t0_s", "true", "pred", "pred_raw"] + [f"p_{c}" for c in CLASSES])
        for i in np.lexsort((t0, clip)):
            w.writerow([clip[i], round(float(t0[i]), 2), CLASSES[y[i]], CLASSES[pred[i]], CLASSES[pred_raw[i]]]
                       + [round(float(v), 4) for v in P[i]])
    C = np.zeros((6, 6), int)
    for t, p in zip(y, pred):
        C[t, p] += 1
    ev = dict(split=a.split, tag=mtag, smooth=a.smooth, n_windows=int(len(y)), n_clips=int(len(set(clip))),
              per_seed_mean={k: [float(np.mean([r[k] for r in per_seed])), float(np.std([r[k] for r in per_seed]))]
                             for k in per_seed[0]},
              seed_average=metrics(P, y, clip),
              per_class_recall={CLASSES[c]: round(float(C[c, c] / max(C[c].sum(), 1)), 3) for c in range(6)},
              per_clip_acc={n: round(float((pred[clip == n] == y[clip == n]).mean()), 3) for n in sorted(set(clip))},
              confusion=C.tolist())
    if a.fix_isolated:
        rec = lambda q: float(np.mean([(q[y == c] == c).mean() for c in range(6) if (y == c).any()]))
        ev["fix_isolated"] = dict(changed=int(changed.sum()), fixed=int((changed & (pred == y)).sum()),
                                  broken=int((changed & (pred_raw == y)).sum()),
                                  window_acc=[float((pred_raw == y).mean()), float((pred == y).mean())],
                                  macro_acc=[rec(pred_raw), rec(pred)])
    (RESULT_DIR / f"eval_{tag}.json").write_text(json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8")
    title = f"{mtag} · {a.split}" + (f" · 평활 {a.smooth}" if a.smooth > 1 else "")
    title += " · 앞뒤 같으면 가운데 맞춤" if a.fix_isolated else ""
    plot_confusion(C, title + f" ({len(ckpts)}개 시드 평균 확률)", RESULT_DIR / f"confusion_{tag}.jpg")
    plot_timeline(np.eye(6)[pred], y, clip, t0, title, RESULT_DIR / f"timeline_{tag}.jpg")
    m = ev["per_seed_mean"]
    print(f"{tag}: macro {m['macro_acc'][0]:.3f}+-{m['macro_acc'][1]:.3f}  window {m['window_acc'][0]:.3f}  "
          f"clip {m['clip_acc'][0]:.3f}  4-group {m['group_acc'][0]:.3f}")
    print("per-class recall (seed-averaged probs):", ev["per_class_recall"])
    if a.fix_isolated:
        print("fix-isolated:", ev["fix_isolated"])


if __name__ == "__main__":
    main()
