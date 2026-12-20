"""p3: train a move classifier on the train windows (course p3 + what testing showed was needed).

  python p3_train.py --variant D                         # course MLP, 5 seeds, best epoch on demo1 (course p3 rule)
  python p3_train.py --variant D --cv                    # dancer-held-out cross-validation (use this to CHOOSE)
  python p3_train.py --variant D --model cnn --feat posvel --aug rot scale speed

Input processing (step 5, "variant"):
  A  course baseline: raw world coordinates
  B  + heading normalisation (camera angle removed per window, turning inside the window kept)
  C  B + class-balanced loss (classes have 91-159 windows)
  D  C + left/right mirror augmentation (doubles the training windows)
Features (step 4): pos = 33 joints x 3 (99 per frame, course); posvel = + joint velocity (198 per frame)
Models (step 4): mlp (course ActionMLP), mlp_reg (wider + dropout), cnn (1-D conv over time), gru (recurrent),
  cnn_ex2 (the assignment-2 MNIST CNN moved to 1-D)
Random augmentation per batch (step 5, --aug): rot = yaw +-20 deg, scale = body size x0.85-1.15,
  speed = time-warp x0.8-1.25 (same move done faster/slower)

Why two modes: demo1 has only 2 clips per class, so picking the epoch or the setting on demo1 alone can follow
one video's quirks (with 1 clip per class it picked the worst variant). --cv holds out one dancer per class at a
time (6 folds, fixed epochs, no peeking) and is the main selection rule; demo1 is the sanity check.
Outputs: checkpoints/<tag>_seed<k>.pth, results/train_<tag>.json, results/cv_<tag>.json
         tag = <variant>_<model>[_vel][_aug-...]   (e.g. D_mlp, D_cnn_vel_aug-rot-scale)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CKPT_DIR, DATASET_DIR, FPS, RESULT_DIR, SEQ_LENGTH, heading_normalise,  # noqa: E402
                    metrics, mirror)

VARIANTS = {"A": dict(norm=False, bal=False, mir=False), "B": dict(norm=True, bal=False, mir=False),
            "C": dict(norm=True, bal=True, mir=False), "D": dict(norm=True, bal=True, mir=True),
            "E": dict(norm=True, bal=False, mir=True)}          # E = D without the class-balanced loss
BATCH_SIZE, EPOCHS, LEARNING_RATE = 16, 30, 1e-3          # course p3
CV_EPOCHS = 20
VEL_SCALE = 0.25
WIN = SEQ_LENGTH                                          # frames per window; set from the data in main()                                          # velocity in m/s x 0.25 -> roughly the size of positions


# ---------------------------------------------------------------- models (step 4)
class ActionMLP(nn.Module):                               # identical to course p3
    def __init__(self, in_ch=99, num_classes=6):
        super().__init__()
        self.network = nn.Sequential(nn.Flatten(), nn.Linear(WIN * in_ch, 128), nn.ReLU(),
                                     nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, x):
        return self.network(x)


class ActionMLPReg(nn.Module):
    """Wider MLP with dropout: same idea as the course model, less prone to memorising 36 dancers."""
    def __init__(self, in_ch=99, num_classes=6):
        super().__init__()
        self.network = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(WIN * in_ch, 256), nn.ReLU(),
                                     nn.Dropout(0.5), nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3),
                                     nn.Linear(64, num_classes))

    def forward(self, x):
        return self.network(x)


class ActionCNN(nn.Module):
    """1-D convolution over time: looks for short movement patterns (~0.3 s) anywhere in the window."""
    def __init__(self, in_ch=99, num_classes=6):
        super().__init__()
        self.features = nn.Sequential(nn.Conv1d(in_ch, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
                                      nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
                                      nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64 * 2, num_classes))

    def forward(self, x):                                  # x: (N, 30, C)
        h = self.features(x.transpose(1, 2))               # (N, 64, 30)
        return self.head(torch.cat([h.mean(2), h.amax(2)], 1))   # average + strongest response over time


class ActionGRU(nn.Module):
    """Recurrent model: reads the window frame by frame and keeps a memory of the movement so far."""
    def __init__(self, in_ch=99, num_classes=6):
        super().__init__()
        self.gru = nn.GRU(in_ch, 64, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out.mean(1))


class ActionCNNEx2(nn.Module):
    """The CNN from assignment 2 (MNIST: Conv2d 32 3x3 -> ReLU -> MaxPool 2 -> Linear 128 -> ReLU -> Dropout 0.1),
    moved to 1-D over time: Conv1d(99 -> 32, k=3) -> ReLU -> MaxPool1d(2) -> Linear(32*15 -> 128) -> Dropout 0.1."""
    def __init__(self, in_ch=99, num_classes=6):
        super().__init__()
        self.network = nn.Sequential(nn.Conv1d(in_ch, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
                                     nn.Flatten(), nn.Linear(32 * (WIN // 2), 128), nn.ReLU(),
                                     nn.Dropout(p=0.1), nn.Linear(128, num_classes))

    def forward(self, x):                                  # x: (N, 30, C) -> conv over time
        return self.network(x.transpose(1, 2))


class ActionCNNEx2Deep(nn.Module):
    """Ablation A: assignment-2 CNN but 3 conv layers with kernel 5 (sees ~0.4 s), still Flatten (position-specific)."""
    def __init__(self, in_ch=99, num_classes=6):
        super().__init__()
        self.network = nn.Sequential(nn.Conv1d(in_ch, 32, 5, padding=2), nn.ReLU(), nn.Conv1d(32, 32, 5, padding=2),
                                     nn.ReLU(), nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                                     nn.Flatten(), nn.Linear(32 * (WIN // 2), 128), nn.ReLU(),
                                     nn.Dropout(p=0.1), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.network(x.transpose(1, 2))


class ActionCNNEx2Pool(nn.Module):
    """Ablation B: assignment-2 CNN (1 conv layer, kernel 3) but global average+max pooling over time instead of
    Flatten, so the same pattern counts wherever it appears in the 1 s window."""
    def __init__(self, in_ch=99, num_classes=6):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(in_ch, 32, 3, padding=1), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(p=0.1), nn.Linear(128, num_classes))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2))
        return self.head(torch.cat([h.mean(2), h.amax(2)], 1))


class ChainCNN(nn.Module):
    """Step-by-step bridge from the assignment-2 CNN with global pooling (cnn_ex2_pool) to the chosen 1D-CNN (cnn).
    One setting changes per step: kernel 3 -> 5, 1 -> 3 conv layers, + BatchNorm, 32 -> 64 channels, head
    (Linear 128 + Dropout 0.1 + Linear  ->  Dropout 0.3 + Linear). With every option at its final value this is
    exactly ActionCNN."""
    def __init__(self, in_ch=99, num_classes=6, ch=32, k=3, layers=1, bn=False, head="fc128"):
        super().__init__()
        mods, c = [], in_ch
        for _ in range(layers):
            mods += [nn.Conv1d(c, ch, k, padding=k // 2)] + ([nn.BatchNorm1d(ch)] if bn else []) + [nn.ReLU()]
            c = ch
        self.features = nn.Sequential(*mods)
        self.head = (nn.Sequential(nn.Linear(2 * ch, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, num_classes))
                     if head == "fc128" else nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * ch, num_classes)))

    def forward(self, x):
        h = self.features(x.transpose(1, 2))
        return self.head(torch.cat([h.mean(2), h.amax(2)], 1))


def _chain(**kw):
    return lambda in_ch=99, num_classes=6: ChainCNN(in_ch, num_classes, **kw)


class StepMLP2CNN(nn.Module):
    """Step 7, course MLP -> assignment-2 CNN one change at a time.
    conv: Conv1d(in -> 32, k=3) + ReLU in front | pool: MaxPool1d(2) | h64: keep the course hidden layer 64 |
    drop: Dropout after the 128 layer.  conv=False, pool=False, h64=True, drop=0 is the course MLP;
    conv=True, pool=True, h64=False, drop=0.1 is the assignment-2 CNN (ActionCNNEx2)."""
    def __init__(self, in_ch=99, num_classes=6, conv=False, pool=False, h64=True, drop=0.0, gpool=False,
                 k=3, ch=32, bn=False, conv2=False, inproj=0, fc=128, fc_extra=False):
        super().__init__()
        self.gpool = gpool                                 # gpool: Flatten -> global mean + max over time
        mods, c, t = [], in_ch, WIN
        if inproj:                                         # input layer: per-frame Linear (99 -> inproj) + ReLU
            mods += [nn.Conv1d(in_ch, inproj, kernel_size=1), nn.ReLU()]
            in_ch = c = inproj
        if conv:                                           # k: frames per filter | ch: filters | bn: BatchNorm
            mods += [nn.Conv1d(in_ch, ch, kernel_size=k, padding=k // 2)] + ([nn.BatchNorm1d(ch)] if bn else [])
            mods += [nn.ReLU()]
            c = ch
        if conv2:                                          # a second conv layer on top of the first
            mods += [nn.Conv1d(c, c, kernel_size=k, padding=k // 2)] + ([nn.BatchNorm1d(c)] if bn else [])
            mods += [nn.ReLU()]
        if pool:
            mods += [nn.MaxPool1d(2)]
            t //= 2
        self.features = nn.Sequential(*mods)
        head = ([nn.Linear(2 * c, fc)] if gpool else [nn.Flatten(), nn.Linear(c * t, fc)]) + [nn.ReLU()]
        head += [nn.Dropout(drop)] if drop else []
        head += [nn.Linear(fc, fc), nn.ReLU()] if fc_extra else []      # one more fully connected layer
        head += [nn.Linear(fc, 64), nn.ReLU(), nn.Linear(64, num_classes)] if h64 else [nn.Linear(fc, num_classes)]
        self.head = nn.Sequential(*head)

    def forward(self, x):                                  # x: (N, 30, C)
        h = self.features(x.transpose(1, 2))
        if self.gpool:
            h = torch.cat([h.mean(2), h.amax(2)], 1)
        return self.head(h)


def _s7(**kw):
    return lambda in_ch=99, num_classes=6: StepMLP2CNN(in_ch, num_classes, **kw)


MODELS = {"mlp": ActionMLP, "mlp_reg": ActionMLPReg, "cnn": ActionCNN, "gru": ActionGRU, "cnn_ex2": ActionCNNEx2,
          "cnn_ex2_deep": ActionCNNEx2Deep, "cnn_ex2_pool": ActionCNNEx2Pool,
          # chain steps (each changes one thing from the previous one)
          "c_k5": _chain(k=5),
          "c_k5_l3": _chain(k=5, layers=3),
          "c_k5_l3_bn": _chain(k=5, layers=3, bn=True),
          "c_k5_l3_bn_ch64": _chain(k=5, layers=3, bn=True, ch=64),
          "c_final": _chain(k=5, layers=3, bn=True, ch=64, head="drop03"),
          # step 7 (MLP -> CNN one change at a time)
          "s7_conv": _s7(conv=True),
          "s7_conv_pool": _s7(conv=True, pool=True),
          "s7_conv_pool_noh": _s7(conv=True, pool=True, h64=False),
          "s7_conv_pool_noh_d01": _s7(conv=True, pool=True, h64=False, drop=0.1),
          # step 6 candidates on top of 6-1 (conv): one change each
          "s6_gpool": _s7(conv=True, gpool=True),
          "s6_drop03": _s7(conv=True, drop=0.3),
          # round 2 candidates on top of a (conv + global pooling): one change each
          "r2_bn": _s7(conv=True, gpool=True, bn=True),
          "r2_k5": _s7(conv=True, gpool=True, k=5),
          "r2_conv2": _s7(conv=True, gpool=True, conv2=True),
          "r2_ch64": _s7(conv=True, gpool=True, ch=64),
          "r2_noh": _s7(conv=True, gpool=True, h64=False),
          # round 3 candidates on top of b (conv + global pooling + BatchNorm), with demo2 added: one change each
          "r3_drop03": _s7(conv=True, gpool=True, bn=True, drop=0.3),
          "r3_k5": _s7(conv=True, gpool=True, bn=True, k=5),
          "r3_conv2": _s7(conv=True, gpool=True, bn=True, conv2=True),
          "r3_ch64": _s7(conv=True, gpool=True, bn=True, ch=64),
          # round 5 (run with --cos): add one layer / widen one layer on top of b
          "r5_inproj": _s7(conv=True, gpool=True, bn=True, inproj=64),
          "r5_fcx": _s7(conv=True, gpool=True, bn=True, fc_extra=True),
          "r5_fc256": _s7(conv=True, gpool=True, bn=True, fc=256)}


# ---------------------------------------------------------------- data
DATA_DIR = DATASET_DIR            # p2 output; --data sg5 -> data/dataset_sg5 (keypoints smoothed, assignment 3)


def load_split(sp):
    g = lambda k: np.load(DATA_DIR / f"{sp}_{k}.npy")
    return g("X"), g("y").astype(np.int64), g("clip"), g("t0")


def tag_of(variant, model, feat="pos", aug=(), data=""):
    return (f"{variant}_{model}" + {"posvel": "_vel", "posrot": "_rot", "size": "_size", "noface": "_noface"}.get(feat, "") + (f"_aug-{'-'.join(aug)}" if aug else "")
            + (f"_{data}" if data else ""))


def prepare(X, variant):
    """(N, 30, 33, 3) -> same shape after the variant's normalisation (keep 4-D: mirror needs the joint axis)."""
    return heading_normalise(X) if VARIANTS[variant]["norm"] else X.astype(np.float32)


def augment(X, y, variant):
    """Fixed training-set augmentation on 4-D windows (N, 30, 33, 3)."""
    if VARIANTS[variant]["mir"]:
        X, y = np.concatenate([X, mirror(X)]), np.concatenate([y, y])
    return X, y


def random_aug(X, kinds, rng):
    """Random per-batch augmentation on 4-D windows (step 5)."""
    X = X.copy()
    n = len(X)
    if "speed" in kinds:                                   # time-warp around the window centre, linear interpolation
        s = rng.uniform(0.8, 1.25, n)
        T, c0 = X.shape[1], (X.shape[1] - 1) / 2
        pos = np.clip(c0 + (np.arange(T)[None] - c0) * s[:, None], 0, T - 1)
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, T - 1)
        w = (pos - lo)[:, :, None, None]
        idx = np.arange(n)[:, None]
        X = X[idx, lo] * (1 - w) + X[idx, hi] * w
    if "rot" in kinds:                                     # small yaw change (heading estimate is noisy)
        a = np.deg2rad(rng.uniform(-20, 20, n))
        c, s_ = np.cos(a), np.sin(a)
        x, z = X[..., 0].copy(), X[..., 2].copy()
        X[..., 0] = c[:, None, None] * x - s_[:, None, None] * z
        X[..., 2] = s_[:, None, None] * x + c[:, None, None] * z
    if "scale" in kinds:                                   # different body sizes
        X = X * rng.uniform(0.85, 1.15, n)[:, None, None, None]
    return X.astype(np.float32)


def to_input(X, feat):
    """(N, 30, 33, 3) -> model input (N, 30, 99) [pos] or (N, 30, 198) [posvel]."""
    if feat == "size":                                     # body-size normalisation: torso length -> 0.45 m
        hip = (X[:, :, 23] + X[:, :, 24]) / 2
        tl = np.linalg.norm((X[:, :, 11] + X[:, :, 12]) / 2 - hip, axis=-1).mean(1)
        X = X * (0.45 / np.maximum(tl, 1e-3))[:, None, None, None]
    if feat == "noface":                                   # drop the 11 face landmarks (0-10): 22 body joints
        X = X[:, :, 11:]
    P = X.reshape(len(X), X.shape[1], -1)
    if feat == "posvel":
        V = np.diff(P, axis=1, prepend=P[:, :1]) * FPS * VEL_SCALE
        P = np.concatenate([P, V], 2)
    if feat == "posrot":
        P = np.concatenate([P, rotation_features(X)], 2)
    return np.ascontiguousarray(P, dtype=np.float32)


def rotation_features(X):
    """(N, T, 33, 3) -> (N, T, 4) 'is the body turning?' seen from above, independent of the camera direction:
    hip line and shoulder line, each = angle turned since the window's first frame (/pi) and turning speed (rad/s x 0.1)."""
    out = []
    for a, b in ((23, 24), (11, 12)):                      # left/right hip, left/right shoulder
        v = X[:, :, b] - X[:, :, a]
        ang = np.unwrap(np.arctan2(v[..., 2], v[..., 0]), axis=1)
        out += [(ang - ang[:, :1]) / np.pi, np.diff(ang, axis=1, prepend=ang[:, :1]) * FPS * 0.1]
    return np.stack(out, 2)


def flat(X):                                               # kept for p4/p5 (course-style 99-feature input)
    return to_input(X, "pos")


def class_weights(y, variant):
    if not VARIANTS[variant]["bal"]:
        return None
    cnt = np.bincount(y, minlength=6)
    return torch.tensor(cnt.sum() / (6 * np.maximum(cnt, 1)), dtype=torch.float32)


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(X)), 1).numpy()


def build(model_name, feat):
    return MODELS[model_name](in_ch={"posvel": 198, "posrot": 103, "noface": 66}.get(feat, 99), num_classes=6)


def fit(X4, ytr, seed, weight, cfg, epochs, val=None):
    """Train on 4-D windows X4. If val=(X_input, y, clip) is given keep the best-macro epoch (course p3 rule)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(cfg["model"], cfg["feat"])
    has_bn = any(isinstance(m, nn.BatchNorm1d) for m in model.modules())
    crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.get("ls", 0.0))   # ls: label smoothing
    opt = (torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=cfg["wd"]) if cfg.get("wd")
           else torch.optim.Adam(model.parameters(), lr=LEARNING_RATE))                # wd: weight decay
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs) if cfg.get("cos") else None
    static = None if cfg["aug"] else torch.from_numpy(to_input(X4, cfg["feat"]))
    yt = torch.from_numpy(ytr)
    g = torch.Generator().manual_seed(seed)
    best, best_state, best_ep = -1, None, epochs
    curve = []                                             # learning curve: (train loss, val macro) per epoch
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(yt), generator=g)
        run_loss, nb = 0.0, 0
        for i in range(0, len(yt), BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            if len(b) < 2 and has_bn:                      # BatchNorm needs >= 2 samples
                continue
            xb = static[b] if static is not None else torch.from_numpy(
                to_input(random_aug(X4[b.numpy()], cfg["aug"], rng), cfg["feat"]))
            opt.zero_grad()
            loss = crit(model(xb), yt[b])
            loss.backward()
            opt.step()
            run_loss, nb = run_loss + loss.item(), nb + 1
        if sched is not None:
            sched.step()
        if val is not None:
            m = metrics(predict(model, val[0]), val[1], val[2])["macro_acc"]
            curve.append([round(run_loss / max(nb, 1), 4), round(m, 4)])
            if m > best:
                best, best_ep = m, ep + 1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.curve = curve
    return model, best_ep


def summarise(runs):
    return {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))] for k in runs[0]}


# ---------------------------------------------------------------- modes
def train_mode(a, cfg, tag):
    Xtr, ytr, _, _ = load_split("train")
    Xva, yva, cva, _ = load_split("demo1")
    X4, ytr = augment(prepare(Xtr, a.variant), ytr, a.variant)
    Xva = to_input(prepare(Xva, a.variant), cfg["feat"])
    w = class_weights(ytr, a.variant)
    CKPT_DIR.mkdir(exist_ok=True)
    runs, epochs, curves = [], [], []
    for s in a.seeds:
        model, ep = fit(X4, ytr, s, w, cfg, EPOCHS, val=(Xva, yva, cva))
        torch.save(model.state_dict(), CKPT_DIR / f"{tag}_seed{s}.pth")
        runs.append(metrics(predict(model, Xva), yva, cva))
        epochs.append(ep)
        curves.append(model.curve)
        print(f"seed {s}: best epoch {ep:2d}  demo1 macro {runs[-1]['macro_acc']:.3f}", flush=True)
    out = dict(tag=tag, **cfg, variant=a.variant, seeds=a.seeds, best_epoch=epochs, demo1=summarise(runs),
               learning_curve_train_loss_demo1_macro=curves)
    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / f"train_{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{tag} demo1 macro {out['demo1']['macro_acc'][0]:.3f} +- {out['demo1']['macro_acc'][1]:.3f}")


def final_mode(a, cfg, tag):
    """Step 10/11: final model = ALL training videos (train 36 + demo2 12 with --extra), a FIXED number of epochs
    (no best-epoch picking), seeds 0/1/2 -> checkpoints/final_<E>ep_seed<s>.pth + final_<E>ep.json (model settings).
    demo1 is only scored to check the epoch count (step 11)."""
    X, y, _, _ = load_split("train")
    if a.extra:
        X2, y2, _, _ = load_split("demo2")
        X, y = np.concatenate([X, X2]), np.concatenate([y, y2])
    X4, ytr = augment(prepare(X, a.variant), y, a.variant)
    Xva, yva, cva, _ = load_split("demo1")
    Xva = to_input(prepare(Xva, a.variant), cfg["feat"])
    CKPT_DIR.mkdir(exist_ok=True)
    rows = []
    for E in a.final_epochs:
        P = np.zeros((len(yva), 6))
        for s in a.cv_seeds:
            model, _ = fit(X4, ytr, s, class_weights(ytr, a.variant), cfg, E)
            torch.save(model.state_dict(), CKPT_DIR / f"final_{E}ep_seed{s}.pth")
            P += predict(model, Xva) / len(a.cv_seeds)
        m = metrics(P, yva, cva)
        pc = [float((P.argmax(1)[yva == c] == c).mean()) for c in range(6)]
        rows.append(dict(epochs=E, demo1_macro=m["macro_acc"], demo1_window=m["window_acc"], demo1_per_class=pc))
        cfg_out = dict(tag=tag, **cfg, variant=a.variant, epochs=E, seeds=a.cv_seeds, n_train_windows=int(len(y)))
        (CKPT_DIR / f"final_{E}ep.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")
        print(f"{E:3d} epochs: demo1 macro {m['macro_acc']:.3f} window {m['window_acc']:.3f} "
              f"per class {np.round(np.array(pc) * 100).astype(int)}", flush=True)
    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / "final_epoch_check_demo1.json").write_text(json.dumps(dict(tag=tag, rows=rows), indent=2),
                                                           encoding="utf-8")


def cv_mode(a, cfg, tag):
    X, y, clip, t0 = load_split("train")
    n_train = len(y)
    if a.extra:                                          # demo2 (12 clips, 2 new dancers per class) as training data
        X2, y2, c2, t2 = load_split("demo2")
        X, y, clip, t0 = (np.concatenate([X, X2]), np.concatenate([y, y2]), np.concatenate([clip, c2]),
                          np.concatenate([t0, t2]))
    Xn = prepare(X, a.variant)
    fold = np.zeros(len(y), int)
    cv_part = np.arange(len(y)) < n_train if a.extra == "demo2_train" else np.ones(len(y), bool)
    for c in range(6):                                   # fold k holds out the k-th clip (dancer) of every class
        for k, n in enumerate(sorted(set(clip[(y == c) & cv_part]))):
            fold[clip == n] = k % a.folds                 # classes with more clips than folds share folds
    fold[~cv_part] = -1                                  # demo2_train: demo2 is always training, never held out
    runs, per_clip, train_macro = [], {}, []
    P_all = np.zeros((len(y), 6))                        # held-out probabilities (mean over seeds) for ensembles
    for k in range(fold.max() + 1):
        te = fold == k
        X4, ytr = augment(Xn[~te], y[~te], a.variant)
        Xte = to_input(Xn[te], cfg["feat"])
        for s in a.cv_seeds:
            model, _ = fit(X4, ytr, s, class_weights(ytr, a.variant), cfg, CV_EPOCHS)
            p = predict(model, Xte)
            P_all[te] += p / len(a.cv_seeds)
            runs.append(metrics(p, y[te], clip[te]))
            train_macro.append(metrics(predict(model, to_input(Xn[~te], cfg["feat"])), y[~te], clip[~te])["macro_acc"])
            for n in set(clip[te]):
                sel = clip[te] == n
                per_clip.setdefault(n, []).append(float((p[sel].argmax(1) == y[te][sel]).mean()))
        print(f"fold {k}: held-out macro {np.mean([r['macro_acc'] for r in runs[-len(a.cv_seeds):]]):.3f}", flush=True)
    # per-class recall from the per-clip numbers (each held-out clip weighs the same)
    cls_of = {n: n.split("/")[1] for n in per_clip}
    per_class = {c: round(float(np.mean([np.mean(v) for n, v in per_clip.items() if cls_of[n] == c])), 3)
                 for c in sorted(set(cls_of.values()))}
    out = dict(tag=tag, **cfg, variant=a.variant, cv=summarise(runs), train_macro=float(np.mean(train_macro)),
               per_class_clipmean=per_class,
               per_clip_acc={n: round(float(np.mean(v)), 3) for n, v in sorted(per_clip.items())})
    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / f"cv_{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savez(RESULT_DIR / f"cvprob_{tag}.npz", prob=P_all, y=y, clip=clip, fold=fold, t0=t0)
    print(f"{tag} CV macro {out['cv']['macro_acc'][0]:.3f} +- {out['cv']['macro_acc'][1]:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="D", choices=list(VARIANTS))
    ap.add_argument("--model", default="mlp", choices=list(MODELS))
    ap.add_argument("--feat", default="pos", choices=["pos", "posvel", "posrot", "size", "noface"])
    ap.add_argument("--aug", nargs="*", default=[], choices=["rot", "scale", "speed"])
    ap.add_argument("--data", default="", metavar="NAME", help="sg5 = keypoints smoothed in p2 (--sg 5)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--cv", action="store_true", help="dancer-held-out cross-validation instead of training")
    ap.add_argument("--final", action="store_true", help="final model on all training data, fixed epochs, demo1 check")
    ap.add_argument("--final-epochs", type=int, nargs="+", default=[CV_EPOCHS])
    ap.add_argument("--cv-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--extra", default="", choices=["", "demo2_train", "demo2_cv"],
                    help="demo2_train: demo2 always in training (36-video folds unchanged) | "
                         "demo2_cv: demo2 joins the cross-validation (48 videos)")
    ap.add_argument("--ls", type=float, default=0.0, help="label smoothing")
    ap.add_argument("--wd", type=float, default=0.0, help="weight decay (AdamW)")
    ap.add_argument("--cos", action="store_true", help="cosine learning-rate decay to 0 over the epochs")
    ap.add_argument("--folds", type=int, default=6, help="CV folds (8 with demo2_cv = one dancer per class per fold)")
    a = ap.parse_args()
    global DATA_DIR, WIN
    if a.data:
        DATA_DIR = DATASET_DIR.parent / f"dataset_{a.data}"
    WIN = int(np.load(DATA_DIR / "train_X.npy", mmap_mode="r").shape[1])
    cfg = dict(model=a.model, feat=a.feat, aug=list(a.aug), data=a.data)
    tag = tag_of(a.variant, a.model, a.feat, a.aug, a.data)
    tag += {"demo2_train": "_x2tr", "demo2_cv": "_x2cv"}.get(a.extra, "") + (f"_f{a.folds}" if a.folds != 6 else "")
    cfg.update(extra=a.extra, folds=a.folds, ls=a.ls, wd=a.wd, cos=a.cos)
    tag += (f"_ls{a.ls:g}" if a.ls else "") + (f"_wd{a.wd:g}" if a.wd else "") + ("_cos" if a.cos else "")
    if a.final:
        final_mode(a, cfg, tag)
    else:
        cv_mode(a, cfg, tag) if a.cv else train_mode(a, cfg, tag)


if __name__ == "__main__":
    main()
