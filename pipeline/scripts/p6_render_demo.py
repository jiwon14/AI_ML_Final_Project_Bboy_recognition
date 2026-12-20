"""p6: render a demo split as ONE video with the model's label on screen (step 6, for the presentation).

  python p6_render_demo.py --split demo1 --tag D_cnn          ->  results/demo_video_demo1_D_cnn.mp4
  (needs results/pred_<split>_<tag>.csv from p4_predict.py; demo3 needs --unseal, final test only)

The 12 clips are stitched in class order exactly as the model saw them (trims.csv, 15 s cap, 30 fps grid).
Layout (1280x720): top = clip / true label / predicted label (green right, red wrong) + confidence;
left = original video; right = the 3D joints the model receives (front view) + 6 class probabilities;
bottom = timeline of the whole demo (every 1 s window: grey right, red wrong) with a playhead.
Label at time t = the 1 s window whose centre is closest to t (windows every 0.5 s), so a label can lead or lag
the move by up to 0.25 s. Predictions are the raw model output (no smoothing), so every mistake stays visible.

Live mode (step 13-4):
  python p6_render_demo.py --split demo1 --live final_20ep [--unsure 0.5]
      ->  results/demo_video_demo1_live_final_20ep.mp4 + live_demo1_final_20ep.json
The 12 clips are joined into ONE continuous sequence. At every frame the model sees only the PAST 1 s (the 30 frames
ending at that frame, also across the joins), as a camera app would. Highest probability < --unsure -> "?".
No post-processing. First second: no answer yet ("준비 중").
"""
import json
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_create_dataset as p2  # noqa: E402
from common import CLASSES, CLASSES_KO, CSV_DIR, FPS, RESULT_DIR, SEALED_DIR, STRIDE, VIDEO_DIR  # noqa: E402

W, H = 1280, 720
TOP, BOT = 92, 92
VID_W = 860
FONT = "C:/Windows/Fonts/malgun.ttf"
FONT_B = "C:/Windows/Fonts/malgunbd.ttf"
BG, INK, INK2 = (255, 255, 255), (25, 25, 25), (110, 110, 110)
GOOD, BAD, NEUT = (34, 150, 80), (215, 55, 55), (205, 205, 205)
BONES = [(11, 12), (12, 14), (14, 16), (11, 13), (13, 15), (11, 23), (12, 24), (23, 24),      # same as the course
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)]     # Viser (+ feet)
LEFT = {11, 13, 15, 23, 25, 27, 29, 31}
ROLE = {"demo1": "개발 중 확인", "demo2": "개발용 테스트", "demo3": "최종 테스트", "self_test": "직접 촬영 테스트"}


def f(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def load(split, tag, trims, clean=0):
    root = SEALED_DIR if split in ("demo3", "self_test") else CSV_DIR
    preds = {}
    with open(RESULT_DIR / f"pred_{split}_{tag}.csv", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            preds.setdefault(r["clip"], []).append((float(r["t0_s"]), CLASSES.index(r["pred"]),
                                                    np.array([float(r[f"p_{c}"]) for c in CLASSES])))
    clips = []
    for fcsv in sorted((root / split).glob("*/*.csv"), key=lambda p: (CLASSES.index(p.parent.name), p.stem)):
        name = f"{split}/{fcsv.parent.name}/{fcsv.stem}"
        pose, t = p2.load_csv(fcsv)
        pose, grid = p2.resample(p2.fill_gaps(pose), t, trims.get(name))
        if clean:
            pose, _ = p2.clean_pose(pose, clean)
        w = sorted(preds.get(name, []), key=lambda x: x[0])
        rel = grid - grid[0]
        win = np.clip(np.round((rel - 0.5) / (STRIDE / FPS)).astype(int), 0, max(len(w) - 1, 0))  # nearest centre
        clips.append(dict(name=name, cls=CLASSES.index(fcsv.parent.name), pose=pose, t=grid,
                          video=VIDEO_DIR / split / f"{fcsv.stem}.mp4", wins=w,
                          pred=np.array([w[i][1] for i in win]), prob=np.array([w[i][2] for i in win])))
    return clips


def frames_at(path, times):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    want = [int(round(t * fps)) for t in times]
    out, i, k, last = [], 0, 0, None
    while k < len(want):
        ok, im = cap.read()
        if not ok:
            break
        while k < len(want) and want[k] == i:
            out.append(im)
            k += 1
        last = im
        i += 1
    cap.release()
    out += [last] * (len(want) - len(out))
    return out


def fit(im, w, h):
    s = min(w / im.shape[1], h / im.shape[0])
    im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
    canvas = np.full((h, w, 3), 24, np.uint8)
    y0, x0 = (h - im.shape[0]) // 2, (w - im.shape[1]) // 2
    canvas[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
    return canvas


def draw_skeleton(d, pose, box, col, scale, trail=()):
    """Front view of the hip-centred world joints with ONE scale per clip (the old version re-fitted every frame,
    which made the figure jump). Left side drawn lighter so left/right swaps are visible."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for age, old in enumerate(trail[::-1], 1):            # afterimages: older frames fainter, drawn underneath
        fade = tuple(int(v + (255 - v) * min(0.55 + 0.12 * age, 0.9)) for v in col)
        qo = [(cx + a * scale, cy - b * scale) for a, b in old[:, :2]]
        for a, b in BONES:
            d.line([qo[a], qo[b]], fill=fade, width=3)
    q = [(cx + a * scale, cy - b * scale) for a, b in pose[:, :2]]
    light = tuple(int(v + (255 - v) * 0.45) for v in col)
    for a, b in BONES:
        d.line([q[a], q[b]], fill=light if a in LEFT and b in LEFT else col, width=4)
    for j in (0, 15, 16, 31, 32):
        d.ellipse([q[j][0] - 4, q[j][1] - 4, q[j][0] + 4, q[j][1] + 4], fill=col)


def timeline_base(clips, total):
    """Static bottom strip: every window of every clip, grey = right, red = wrong."""
    img = Image.new("RGB", (W, BOT), BG)
    d = ImageDraw.Draw(img)
    x, scale = 20, (W - 40) / total
    spans = []
    for c in clips:
        n = len(c["t"])
        spans.append((x, x + n * scale))
        for (t0, p, _) in c["wins"]:
            a = x + t0 * FPS * scale
            d.rectangle([a, 38, a + 0.5 * FPS * scale - 1, 62], fill=BAD if p != c["cls"] else NEUT)
        d.text((x + 2, 66), CLASSES_KO[c["cls"]], font=f(13), fill=INK2)
        x += n * scale
    d.text((20, 10), "전체 타임라인 · 0.5초 칸 · 회색 맞음 / 빨강 틀림", font=f(14), fill=INK2)
    return img, spans


def live_predict(pose, final):
    """pose (N, 33, 3) continuous -> prob (N, 6) for the window ENDING at each frame (NaN rows = no answer)."""
    import torch
    import p3_train as p3
    from common import CKPT_DIR
    cfg = json.loads((CKPT_DIR / f"{final}.json").read_text(encoding="utf-8"))
    p3.WIN = win = 30
    models = []
    for ck in sorted(CKPT_DIR.glob(f"{final}_seed*.pth")):
        m = p3.build(cfg["model"], cfg["feat"])
        m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        models.append(m)
    ends = [e for e in range(win - 1, len(pose)) if np.isfinite(pose[e - win + 1:e + 1]).all()]
    X = np.stack([pose[e - win + 1:e + 1] for e in ends]).astype(np.float32)
    Xi = p3.to_input(p3.prepare(X, cfg["variant"]), cfg["feat"])
    prob = np.full((len(pose), 6), np.nan)
    prob[ends] = np.mean([p3.predict(m, Xi) for m in models], 0)
    return prob


def main_live(a):
    if a.split in ("demo3", "self_test") and not a.unseal:
        sys.exit("demo3 is sealed (final test). Use --unseal only at the very end.")
    trims = p2.load_trims()
    root = SEALED_DIR if a.split in ("demo3", "self_test") else CSV_DIR
    clips = []
    for fcsv in sorted((root / a.split).glob("*/*.csv"), key=lambda p: (CLASSES.index(p.parent.name), p.stem)):
        name = f"{a.split}/{fcsv.parent.name}/{fcsv.stem}"
        pose, t = p2.load_csv(fcsv)
        pose, grid = p2.resample(p2.fill_gaps(pose), t, trims.get(name))
        clips.append(dict(name=name, cls=CLASSES.index(fcsv.parent.name), pose=pose, t=grid,
                          video=VIDEO_DIR / a.split / f"{fcsv.stem}.mp4"))
    P = np.concatenate([c["pose"] for c in clips])
    truth = np.concatenate([[c["cls"]] * len(c["t"]) for c in clips])
    prob = live_predict(P, a.live)
    has = np.isfinite(prob[:, 0])
    pred = np.where(has, np.nan_to_num(prob).argmax(1), -1)
    conf = np.where(has, np.nan_to_num(prob).max(1), 0)
    shown = np.where(has & (conf < a.unsure), -2, pred)            # -2 = "?", -1 = no answer yet
    # numbers for the report
    ans = shown >= 0
    changes = np.where(np.diff(truth) != 0)[0] + 1
    lags = []
    for T in changes:
        for fr in range(T, min(len(truth), T + 3 * int(FPS))):
            if (shown[fr:fr + int(FPS) // 2] == truth[T]).all():
                lags.append(round((fr - T) / FPS, 2))
                break
    stats = dict(final=a.live, split=a.split, unsure=a.unsure, frames=int(len(truth)),
                 no_answer_frames=int((shown == -1).sum()), unsure_frames=int((shown == -2).sum()),
                 shown_acc=float((shown[ans] == truth[ans]).mean()),
                 all_frames_acc=float((pred[has] == truth[has]).mean()),
                 change_lag_s=lags, change_lag_mean_s=float(np.mean(lags)) if lags else None)
    tag = f"live_{a.live}"
    (RESULT_DIR / f"live_{a.split}_{a.live}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats))

    # static bottom strip: every frame's shown label (grey right, red wrong, amber "?", white no answer)
    total = len(truth)
    base = Image.new("RGB", (W, BOT), BG)
    d = ImageDraw.Draw(base)
    scale = (W - 40) / total
    AMB = (235, 165, 40)
    for fr in range(total):
        col = BG if shown[fr] == -1 else AMB if shown[fr] == -2 else NEUT if shown[fr] == truth[fr] else BAD
        d.rectangle([20 + fr * scale, 38, 20 + (fr + 1) * scale, 62], fill=col)
    x = 20
    spans = []
    for c in clips:
        spans.append((x, x + len(c["t"]) * scale))
        d.text((x + 2, 66), CLASSES_KO[c["cls"]], font=f(13), fill=INK2)
        d.line([(x, 34), (x, 64)], fill=(255, 255, 255), width=2)
        x += len(c["t"]) * scale
    d.text((20, 10), "전체 타임라인 · 프레임마다 · 회색 맞음 / 빨강 틀림 / 주황 ? (확신 부족)", font=f(14), fill=INK2)

    tmp = RESULT_DIR / f"_tmp_{a.split}_{tag}.mp4"
    out = RESULT_DIR / (a.out or f"demo_video_{a.split}_{tag}.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    g = 0
    for ci, c in enumerate(clips):
        frames = frames_at(c["video"], c["t"])
        dancer = c["name"].split("/")[-1].split("_", 1)[1]
        ext = np.nanmax(np.abs(c["pose"][:, :, :2]))
        sc = 0.46 * 270 / max(ext, 0.6)
        for k, im in enumerate(frames):
            img = Image.new("RGB", (W, H), BG)
            img.paste(Image.fromarray(fit(im, VID_W, H - TOP - BOT)[:, :, ::-1]), (0, TOP))
            d = ImageDraw.Draw(img)
            sh, pr = int(shown[g]), int(pred[g])
            d.text((20, 10), f"{a.split} ({ROLE[a.split]}) · 실시간 모드 (지난 1초만 보고 판단, 확신 {a.unsure * 100:.0f}% 미만 = ?) · "
                             f"클립 {ci + 1}/{len(clips)} · {dancer}", font=f(16), fill=INK2)
            d.text((20, 38), f"정답  {CLASSES_KO[c['cls']]}", font=f(30, True), fill=INK)
            if sh == -1:
                col, word, note = INK2, "준비 중", "첫 1초 모으는 중"
            elif sh == -2:
                col, word, note = AMB, "?", f"확신 부족 (최고 {CLASSES_KO[pr]} {conf[g] * 100:.0f}%)"
            else:
                ok = sh == c["cls"]
                col, word, note = (GOOD if ok else BAD), CLASSES_KO[sh], f"{'맞음' if ok else '틀림'} · 확신 {conf[g] * 100:.0f}%"
            d.text((330, 38), f"화면  {word}", font=f(30, True), fill=col)
            d.text((640, 46), note, font=f(20, True), fill=col)
            px = VID_W + 20
            d.text((px, TOP + 6), "모델 입력: 3D 관절 (정면)", font=f(13), fill=INK2)
            d.text((px, TOP + 24), "정면 보기 · 연한 선 = 왼쪽 팔다리", font=f(12), fill=INK2)
            draw_skeleton(d, c["pose"][k], (px, TOP + 30, W - 20, TOP + 300), col if sh >= 0 else INK2, sc)
            for j in range(6):
                y = TOP + 320 + j * 34
                pj = prob[g, j] if has[g] else 0.0
                d.text((px, y), CLASSES_KO[j], font=f(16, j == pr and has[g]), fill=INK)
                bw = int(pj * (W - px - 140))
                d.rectangle([px + 90, y + 6, px + 90 + bw, y + 24], fill=col if (j == pr and has[g]) else (180, 180, 180))
                d.text((px + 96 + bw, y + 2), f"{pj * 100:.0f}%", font=f(14), fill=INK2)
            xline = 20 + (a.unsure * (W - px - 140)) + px + 90 - 20
            d.line([(xline, TOP + 320), (xline, TOP + 320 + 6 * 34)], fill=AMB, width=1)
            img.paste(base, (0, H - BOT))
            xx = spans[ci][0] + k * (spans[ci][1] - spans[ci][0]) / len(frames)
            d.line([(xx, H - BOT + 32), (xx, H - BOT + 68)], fill=INK, width=3)
            vw.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
            g += 1
        print(f"{ci + 1:2d}/{len(clips)} {c['name']}  {len(frames)} frames", flush=True)
    vw.release()
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264",
                    "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", str(out)], check=True)
    tmp.unlink()
    print("saved", out, f"({total / FPS:.0f} s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="demo1", choices=["demo1", "demo2", "demo3", "self_test"])
    ap.add_argument("--tag", default="D_cnn", help="prediction tag (results/pred_<split>_<tag>.csv)")
    ap.add_argument("--unseal", action="store_true")
    ap.add_argument("--clean", type=int, default=0, help="draw joints after p2 post-processing level 1-3")
    ap.add_argument("--trail", type=int, default=0, help="afterimages: draw the previous N frames faintly")
    ap.add_argument("--out", default=None, help="output file name (default demo_video_<split>_<tag>.mp4)")
    ap.add_argument("--live", default="", metavar="FINAL", help="live mode with this final model (e.g. final_20ep)")
    ap.add_argument("--unsure", type=float, default=0.5, help='live mode: highest probability below this -> "?"')
    a = ap.parse_args()
    if a.live:
        return main_live(a)
    if a.split in ("demo3", "self_test") and not a.unseal:
        sys.exit("demo3 is sealed (final test). Use --unseal only at the very end.")
    clips = load(a.split, a.tag, p2.load_trims(), a.clean)
    total = sum(len(c["t"]) for c in clips)
    base, spans = timeline_base(clips, total)
    role = ROLE[a.split]
    tmp = RESULT_DIR / f"_tmp_{a.split}_{a.tag}.mp4"
    out = RESULT_DIR / (a.out or f"demo_video_{a.split}_{a.tag}.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for ci, c in enumerate(clips):
        frames = frames_at(c["video"], c["t"])
        dancer = c["name"].split("/")[-1].split("_", 1)[1]
        ext = np.nanmax(np.abs(c["pose"][:, :, :2]))                    # one scale for the whole clip
        scale = 0.46 * 270 / max(ext, 0.6)
        for k, im in enumerate(frames):
            img = Image.new("RGB", (W, H), BG)
            img.paste(Image.fromarray(fit(im, VID_W, H - TOP - BOT)[:, :, ::-1]), (0, TOP))
            d = ImageDraw.Draw(img)
            pr, prob = int(c["pred"][k]), c["prob"][k]
            ok = pr == c["cls"]
            d.text((20, 10), f"{a.split} ({role}) · 클립 {ci + 1}/{len(clips)} · {dancer}", font=f(16), fill=INK2)
            d.text((20, 38), f"정답  {CLASSES_KO[c['cls']]}", font=f(30, True), fill=INK)
            d.text((330, 38), f"예측  {CLASSES_KO[pr]}", font=f(30, True), fill=GOOD if ok else BAD)
            d.text((640, 46), f"{'맞음' if ok else '틀림'} · 확신 {prob[pr] * 100:.0f}%", font=f(20, True),
                   fill=GOOD if ok else BAD)
            # right panel: what the model sees + probabilities
            px = VID_W + 20
            d.text((px, TOP + 6), ("3D 관절 · 표시용 후처리 (좌우 보정 + 튀는 값 제거 + 평활)" if a.clean
                                   else "모델 입력: 3D 관절 (정면)") + "", font=f(13), fill=INK2)
            d.text((px, TOP + 24), "정면 보기 · 연한 선 = 왼쪽 팔다리", font=f(12), fill=INK2)
            trail = [c["pose"][k - j] for j in range(a.trail, 0, -1) if k - j >= 0]
            draw_skeleton(d, c["pose"][k], (px, TOP + 30, W - 20, TOP + 300), GOOD if ok else BAD, scale, trail)
            for j in range(6):
                y = TOP + 320 + j * 34
                d.text((px, y), CLASSES_KO[j], font=f(16, j == pr), fill=INK)
                bw = int(prob[j] * (W - px - 140))
                d.rectangle([px + 90, y + 6, px + 90 + bw, y + 24],
                            fill=(GOOD if ok else BAD) if j == pr else (180, 180, 180))
                d.text((px + 96 + bw, y + 2), f"{prob[j] * 100:.0f}%", font=f(14), fill=INK2)
            # bottom: timeline with playhead
            img.paste(base, (0, H - BOT))
            x = spans[ci][0] + k * (spans[ci][1] - spans[ci][0]) / len(frames)
            d.line([(x, H - BOT + 32), (x, H - BOT + 68)], fill=INK, width=3)
            vw.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
        print(f"{ci + 1:2d}/{len(clips)} {c['name']}  {len(frames)} frames", flush=True)
    vw.release()
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264",
                    "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", str(out)], check=True)
    tmp.unlink()
    print("saved", out, f"({total / FPS:.0f} s)")


if __name__ == "__main__":
    main()
