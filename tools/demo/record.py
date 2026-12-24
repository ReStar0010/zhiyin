#!/usr/bin/env python3
"""Render tools/demo/demo.html frame by frame into docs/demo.mp4 and docs/demo.gif.

The page is driven by its own timeline (renderAt), one screenshot per frame,
so the video is smooth however long a screenshot takes. Needs Google Chrome
(Playwright drives it headless, with a throwaway profile) and ffmpeg.

Usage (Playwright is not one of the project's dependencies):
  uv run --no-project --with playwright python tools/demo/record.py [--trace FILE] [--fps 30] [--out-dir docs]
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
WIDTH, HEIGHT = 1280, 720  # demo.html's stage, in CSS pixels
SCALE = 1.5                # 1920x1080 frames
GIF_WIDTH, GIF_FPS = 960, 15


def render_frames(trace, frames_dir, fps):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=SCALE)
        page.add_init_script("window.RECORDING = true;")
        page.goto("file://" + os.path.join(HERE, "demo.html"))
        page.wait_for_function("document.fonts.status === 'loaded'")
        duration = page.evaluate("trace => window.setupDemo(trace)", trace)
        count = int(duration * fps / 1000) + 1
        for i in range(count):
            page.evaluate("ms => window.renderAt(ms)", i * 1000 / fps)
            page.screenshot(path=os.path.join(frames_dir, f"{i:05d}.png"))
        browser.close()
    return count, duration


def encode(frames_dir, fps, mp4, gif):
    frames = os.path.join(frames_dir, "%05d.png")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", frames,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", mp4],
                   check=True)
    # One palette for the whole clip keeps the GIF small and its colors steady.
    scale = f"fps={GIF_FPS},scale={GIF_WIDTH}:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", mp4, "-filter_complex",
                    f"[0:v]{scale},split[a][b];[a]palettegen=max_colors=160:stats_mode=full[p];"
                    "[b][p]paletteuse=dither=none:diff_mode=rectangle", gif],
                   check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trace", default=os.path.join(HERE, "trace.json"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "docs"))
    args = ap.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found")
    with open(args.trace, encoding="utf-8") as f:
        trace = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    mp4 = os.path.join(args.out_dir, "demo.mp4")
    gif = os.path.join(args.out_dir, "demo.gif")
    with tempfile.TemporaryDirectory(prefix="zhiyin_demo_") as frames_dir:
        count, duration = render_frames(trace, frames_dir, args.fps)
        encode(frames_dir, args.fps, mp4, gif)
    for path in (mp4, gif):
        print(f"wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    print(f"{count} frames, {duration / 1000:.1f} s")


if __name__ == "__main__":
    main()
