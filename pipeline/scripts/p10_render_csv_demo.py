"""Render the final test as a skeleton-only demonstration from CSV files."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from common import CLASSES, CLASSES_KO, FPS, RESULT_DIR
from p6_render_demo import draw_skeleton, f
from p9_final_demo_video import demo3_parts, self_parts


WIDTH, HEIGHT = 960, 540
BACKGROUND = "#F4F7FA"
INK = "#172D43"
MUTED = "#516578"
BLUE = (23, 110, 174)
GREEN = "#16704D"
RED = "#B33732"
SKELETON_BOX = (28, 100, 566, 464)


def draw_frame(part, frame, elapsed, duration, fonts):
    """Draw the label and probability already selected for this frame by p9."""
    pose = part["pose"][frame]
    actual = part["truth"][frame]
    predicted = int(part["pred"][frame])
    probabilities = part["prob"][frame]
    confidence = float(probabilities[predicted])
    has_move = actual in CLASSES
    correct = has_move and CLASSES[predicted] == actual
    status, accent = ("전환 · 휴식", MUTED)
    if has_move:
        status, accent = ("정답", GREEN) if correct else ("오답", RED)

    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    title, label, large, detail = fonts
    draw.text((28, 16), "비보잉 동작 분류 시연", font=title, fill=INK)
    draw.text((28, 59), part["head"](frame), font=detail, fill=MUTED)
    draw.rounded_rectangle(SKELETON_BOX, radius=14, fill="white")
    draw.text((46, 112), "3D 관절 · 정면", font=detail, fill=MUTED)
    if np.isfinite(pose).all():
        # p9 scales its 270 px skeleton area per clip. Use the same scale rule
        # for the taller pane, with room for the heading above the skeleton.
        draw_skeleton(draw, pose, (43, 141, 551, 452), BLUE, part["sc"] * (311 / 270))
    else:
        draw.text((297, 293), "이 프레임의 관절 좌표 없음", font=detail, fill=MUTED, anchor="mm")

    draw.rounded_rectangle((583, 100, 932, 464), radius=14, fill="white")
    draw.text((607, 113), "정답 동작", font=label, fill=MUTED)
    truth_name = CLASSES_KO[CLASSES.index(actual)] if has_move else "동작 없음"
    draw.text((607, 139), truth_name, font=large, fill=INK)
    draw.line((607, 193, 908, 193), fill="#D7E1EB", width=1)
    draw.text((607, 202), "모델 예측", font=label, fill=MUTED)
    draw.text((908, 205), status, font=detail, fill=accent, anchor="ra")
    draw.text((607, 226), CLASSES_KO[predicted], font=large, fill=accent)
    draw.text((908, 226), f"{confidence:.1%}", font=large, fill=accent, anchor="ra")

    draw.line((607, 280, 908, 280), fill="#D7E1EB", width=1)
    draw.text((607, 291), "다른 동작의 확률", font=label, fill=MUTED)
    other_labels = (index for index in range(len(CLASSES_KO)) if index != predicted)
    for row, index in enumerate(other_labels):
        y = 322 + 24 * row
        probability = float(probabilities[index])
        draw.text((607, y), CLASSES_KO[index], font=detail, fill=INK)
        draw.rounded_rectangle((725, y + 8, 831, y + 14), radius=3, fill="#E6EEF5")
        bar_width = round(106 * probability)
        if bar_width:
            draw.rounded_rectangle((725, y + 8, 725 + bar_width, y + 14), radius=3, fill=BLUE)
        draw.text((908, y), f"{probability:.1%}", font=detail, fill=MUTED, anchor="ra")

    draw.rounded_rectangle((29, 491, 931, 499), radius=4, fill="#D7E1EB")
    marker = 29 + round(902 * (elapsed + 1 / FPS) / duration)
    draw.rounded_rectangle((29, 491, marker, 499), radius=4, fill=BLUE)
    mins, secs = divmod(int(elapsed), 60)
    total_mins, total_secs = divmod(int(duration), 60)
    draw.text((29, 509), f"{mins:02d}:{secs:02d} / {total_mins:02d}:{total_secs:02d}", font=detail, fill=MUTED)
    return image


def render(parts, output):
    """Encode frames directly and replace the output only after FFmpeg succeeds."""
    total_frames = sum(len(part["times"]) for part in parts)
    if not total_frames:
        raise ValueError("No demo frames were found.")
    duration = total_frames / FPS
    fonts = (f(30, True), f(19), f(38, True), f(16))
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
        "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast",
        "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    ]
    with TemporaryDirectory(prefix="csv-demo-", dir=output.parent) as work:
        staged = Path(work) / output.name
        frame_number = 0
        with subprocess.Popen(command + [str(staged)], stdin=subprocess.PIPE) as encoder:
            try:
                for part in parts:
                    print(part["head"](0), flush=True)
                    for frame in range(len(part["times"])):
                        image = draw_frame(part, frame, frame_number / FPS, duration, fonts)
                        encoder.stdin.write(image.tobytes())
                        frame_number += 1
                encoder.stdin.close()
                status = encoder.wait()
            except BaseException:
                encoder.kill()
                raise
        if status:
            raise RuntimeError(f"FFmpeg failed with exit code {status}.")
        staged.replace(output)
    print(f"Saved {output} ({total_frames} frames, {duration:.1f} s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", default="final_20ep")
    parser.add_argument("--unseal", action="store_true", help="include the final test data")
    args = parser.parse_args()
    if not args.unseal:
        parser.error("The demo uses final-test CSVs. Pass --unseal to render it.")
    required = (
        RESULT_DIR / f"pred_demo3_{args.final}_fix.csv",
        RESULT_DIR / f"final_self_windows_{args.final}.csv",
    )
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        parser.error(f"Missing {', '.join(missing)}. Run p4 and p8 as described in README.md.")
    # These builders read poses, labels and predictions. Only p9's later
    # frames_at() step reads original videos, so it is not called here.
    parts = demo3_parts(args.final) + self_parts(args.final)
    render(parts, RESULT_DIR / f"csv_demo_{args.final}.mp4")


if __name__ == "__main__":
    main()
