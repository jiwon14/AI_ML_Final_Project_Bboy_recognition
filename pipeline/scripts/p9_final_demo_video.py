"""p9: final demonstration video (about 2:30) = demo 3 (12 public clips) + the self-filmed video, one mp4, no cards.

  python p9_final_demo_video.py --final final_20ep --unseal
      ->  results/final_demo_video_final_20ep.mp4

Nothing is re-predicted. It draws the predictions made once in step 14:
  results/pred_demo3_<final>_fix.csv            (p4_predict.py --final <final> --split demo3 --unseal --fix-isolated)
  results/final_self_windows_<final>.csv        (p8_continuous_test.py --evaluate --unseal --final <final>)
Same layout as p6 (label at time t = the 1 s window whose centre is closest).
Shortening (display only, the reported numbers use the full videos):
  demo 3   : every clip cut to its first DEMO_CAP s, except the windmill clips (they hold all the mistakes) -> kept whole
  self     : SELF_KEEP time ranges (start of the toprock and the end cut, the rest continuous). The predictions come from
             the uncut video, so the cuts do not change what the model saw.
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_create_dataset as p2  # noqa: E402
import p6_render_demo as p6  # noqa: E402
import p8_continuous_test as p8  # noqa: E402
from p6_render_demo import BAD, BG, BOT, GOOD, H, INK, INK2, NEUT, TOP, VID_W, W, draw_skeleton, f, fit, frames_at  # noqa: E402
from common import CLASSES, CLASSES_KO, FPS, RESULT_DIR  # noqa: E402

DEMO_CAP = 9.5
KEEP_WHOLE = ("windmill",)
SELF_KEEP = [(10.5, 45.0)]       # one continuous stretch: toprock 10.5-16, down, footwork, rest, headstand entry, freeze to 45
TRANS = (150, 150, 150)


def demo3_parts(final):
    clips = p6.load("demo3", f"{final}_fix", p2.load_trims())
    parts = []
    for c in clips:
        cls = CLASSES[c["cls"]]
        n = len(c["t"]) if cls in KEEP_WHOLE else min(len(c["t"]), int(round(DEMO_CAP * FPS)))
        dancer = c["name"].split("/")[-1].split("_", 1)[1]
        ext = np.nanmax(np.abs(c["pose"][:n, :, :2]))
        cells = [(t0 + 0.25, NEUT if p == c["cls"] else BAD) for t0, p, _ in c["wins"] if t0 + 0.75 <= n / FPS]
        parts.append(dict(video=c["video"], times=c["t"][:n], pose=c["pose"][:n], pred=c["pred"][:n],
                          prob=c["prob"][:n], truth=[cls] * n, sc=0.46 * 270 / max(ext, 0.6), cells=cells,
                          label=CLASSES_KO[c["cls"]], head=lambda k, d=dancer: f"demo3 (최종 테스트) · {d}"))
    return parts


def self_parts(final):
    segs = [(float(r["start_s"]), float(r["end_s"]), r["label"]) for r in csv.DictReader(open(p8.LABELS, encoding="utf-8"))]
    lab_at = lambda t: next((l for a, b, l in segs if a <= t < b), "none")
    rows = list(csv.DictReader(open(RESULT_DIR / f"final_self_windows_{final}.csv", encoding="utf-8-sig")))
    wt0 = np.array([float(r["t0_s"]) for r in rows])
    wpred = np.array([CLASSES.index(r["pred"]) for r in rows])
    wprob = np.array([[float(r[f"p_{c}"]) for c in CLASSES] for r in rows])
    wtrue = [r["true"] for r in rows]
    pose, t = p2.load_csv(p8.CSV_OUT)
    keep, p2.MAX_LEN = p2.MAX_LEN, 1e9
    pose, grid = p2.resample(p2.fill_gaps(pose), t)
    p2.MAX_LEN = keep
    sc = 0.46 * 270 / max(np.nanmax(np.abs(pose[:, :, :2])), 0.6)
    parts = []
    for a, b in SELF_KEEP:
        sel = np.where((grid >= a) & (grid < b))[0]
        win = np.array([int(np.argmin(np.abs(wt0 + 0.5 - grid[k]))) for k in sel])
        cells = [(t0 + 0.25 - a, TRANS if tr == "none" else (NEUT if CLASSES[p] == tr else BAD))
                 for t0, p, tr in zip(wt0, wpred, wtrue) if a <= t0 + 0.25 and t0 + 0.75 <= b]
        parts.append(dict(video=p8.VIDEO, times=grid[sel], pose=pose[sel], pred=wpred[win], prob=wprob[win],
                          truth=[lab_at(grid[k]) for k in sel], sc=sc, cells=cells,
                          label="직접 촬영" if a == SELF_KEEP[0][0] else "",
                          head=lambda k, g=grid[sel]: f"직접 촬영 테스트 · 한 번에 이어 찍은 영상 · {g[k]:4.1f}초"))
    return parts


def timeline(parts, total):
    img = Image.new("RGB", (W, BOT), BG)
    d = ImageDraw.Draw(img)
    s = (W - 40) / total
    x, spans = 20, []
    for p in parts:
        n = len(p["times"])
        spans.append((x, x + n * s))
        for t, col in p["cells"]:
            a = x + t * FPS * s
            d.rectangle([a, 38, a + 0.5 * FPS * s - 1, 62], fill=col)
        if p["label"]:
            d.text((x + 2, 66), p["label"], font=f(13), fill=INK2)
        d.line([(x, 34), (x, 64)], fill=BG, width=2)
        x += n * s
    d.text((20, 10), "전체 타임라인 · 0.5초 칸 · 회색 맞음 / 빨강 틀림 / 진회색 = 동작 사이 전환", font=f(14), fill=INK2)
    return img, spans


def draw(p, k, base, x):
    pr, prob, truth = int(p["pred"][k]), p["prob"][k], p["truth"][k]
    if truth == "none":
        col, ans, note = INK, "전환 중", f"확신 {prob[pr] * 100:.0f}%"
    else:
        ok = CLASSES[pr] == truth
        col, ans, note = (GOOD if ok else BAD), CLASSES_KO[CLASSES.index(truth)], f"{'맞음' if ok else '틀림'} · 확신 {prob[pr] * 100:.0f}%"
    img = Image.new("RGB", (W, H), BG)
    img.paste(Image.fromarray(fit(p["frames"][k], VID_W, H - TOP - BOT)[:, :, ::-1]), (0, TOP))
    d = ImageDraw.Draw(img)
    d.text((20, 10), p["head"](k), font=f(16), fill=INK2)
    d.text((20, 38), f"정답  {ans}", font=f(30, True), fill=INK if truth != "none" else INK2)
    d.text((330, 38), f"예측  {CLASSES_KO[pr]}", font=f(30, True), fill=col)
    d.text((640, 46), note, font=f(20, True), fill=col)
    px = VID_W + 20
    d.text((px, TOP + 6), "모델 입력: 3D 관절 (정면)", font=f(13), fill=INK2)
    d.text((px, TOP + 24), "정면 보기 · 연한 선 = 왼쪽 팔다리", font=f(12), fill=INK2)
    if np.isfinite(p["pose"][k]).all():
        draw_skeleton(d, p["pose"][k], (px, TOP + 30, W - 20, TOP + 300), col, p["sc"])
    for j in range(6):
        y = TOP + 320 + j * 34
        d.text((px, y), CLASSES_KO[j], font=f(16, j == pr), fill=INK)
        bw = int(prob[j] * (W - px - 140))
        d.rectangle([px + 90, y + 6, px + 90 + bw, y + 24], fill=col if j == pr else (180, 180, 180))
        d.text((px + 96 + bw, y + 2), f"{prob[j] * 100:.0f}%", font=f(14), fill=INK2)
    img.paste(base, (0, H - BOT))
    d.line([(x, H - BOT + 32), (x, H - BOT + 68)], fill=INK, width=3)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="final_20ep")
    ap.add_argument("--unseal", action="store_true")
    a = ap.parse_args()
    if not a.unseal:
        sys.exit("demo3 / self_test are sealed final tests. Use --unseal.")
    parts = demo3_parts(a.final) + self_parts(a.final)
    total = sum(len(p["times"]) for p in parts)
    print(f"total {total / FPS:.1f} s", flush=True)
    base, spans = timeline(parts, total)
    tmp = RESULT_DIR / "_tmp_final_demo.mp4"
    out = RESULT_DIR / f"final_demo_video_{a.final}.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for p, (x0, x1) in zip(parts, spans):
        p["frames"] = frames_at(p["video"], p["times"])
        n = len(p["times"])
        for k in range(n):
            vw.write(draw(p, k, base, x0 + k * (x1 - x0) / n))
        del p["frames"]
    vw.release()
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264",
                    "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", str(out)], check=True)
    tmp.unlink()
    print("saved", out)


if __name__ == "__main__":
    main()
