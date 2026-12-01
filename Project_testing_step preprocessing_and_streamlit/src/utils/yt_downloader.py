# =============================================================
#   YouTube Downloader & Video Cutter (FINAL PIPELINE)
#
#   STEP 1: Download → original_videos/
#   STEP 2: Resize + FPS → processed_videos/
#   STEP 3: Cut → data_testing/real/
#
# =============================================================

import cv2
import os
import argparse
import logging
import subprocess
from pathlib import Path
from tqdm import tqdm

# ───────────────── Logging ─────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ───────────────── DOWNLOAD ─────────────────
def download_video(url: str, output_dir: str, filename: str = None):
    os.makedirs(output_dir, exist_ok=True)

    out_template = (
        os.path.join(output_dir, f"{filename}.%(ext)s")
        if filename else
        os.path.join(output_dir, "%(title)s.%(ext)s")
    )

    # PERBAIKAN: Format dikunci ke video 720p terbaik + audio terbaik untuk kualitas dataset maksimal
    cmd = [
        "yt-dlp",
        "-f", "bestvideo[height<=720]+bestaudio/best[height<=720]",
        "--merge-output-format", "mp4",
        "-o", out_template,
        "--no-playlist",
        "--print", "after_move:filepath",
        url
    ]

    log.info(f"Downloading: {url}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        log.error(result.stderr)
        return None

    filepath = result.stdout.strip().split("\n")[-1]

    if os.path.exists(filepath):
        log.info(f"Saved: {filepath}")
        return filepath

    return None


def download_from_links(links_file: str, output_root: str):
    output_dir = os.path.join(output_root, "original_videos")
    os.makedirs(output_dir, exist_ok=True)

    with open(links_file, "r") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        parts = line.split(maxsplit=1)
        url = parts[0]
        prefix = parts[1] if len(parts) > 1 else None

        download_video(url, output_dir, filename=prefix)


# ───────────────── PROCESS (RESIZE + FPS) ─────────────────
def process_video(input_path: str, output_dir: str, fps=30, scale=640):
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, Path(input_path).name)

    cmd = [
        "ffmpeg",
        "-i", input_path,
        "-vf", f"scale={scale}:-1",
        "-r", str(fps),
        "-c:v", "libx264",
        "-crf", "23",
        "-preset", "fast",
        "-c:a", "aac",
        "-y",
        output_path
    ]

    try:
        log.info(f"Processing: {Path(input_path).name}")
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        if os.path.exists(output_path):
            return output_path
    except Exception as e:
        log.error(e)

    return None


def process_folder(input_dir: str, output_root: str, fps=30, scale=640):
    input_path = Path(input_dir)
    output_dir = os.path.join(output_root, "processed_videos")
    os.makedirs(output_dir, exist_ok=True)

    files = list(input_path.glob("*.mp4"))
    log.info(f"Processing {len(files)} videos...")

    for f in tqdm(files):
        process_video(str(f), output_dir, fps, scale)


# ───────────────── CUT ─────────────────
def get_video_duration(path: str):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except:
        return 0.0


def cut_video(input_path: str, output_dir: str, duration_sec=15, prefix=None):
    os.makedirs(output_dir, exist_ok=True)

    total_dur = get_video_duration(input_path)
    if total_dur < 5:
        return []

    num_segments = max(1, int(total_dur // duration_sec))
    name = prefix or Path(input_path).stem

    segments = []

    for i in range(num_segments):
        start = i * duration_sec

        if (total_dur - start) < (duration_sec * 0.5):
            continue

        out_name = f"{name}_{i:03d}.mp4"
        out_path = os.path.join(output_dir, out_name)

        cmd = [
            "ffmpeg",
            "-ss", str(start),
            "-i", input_path,
            "-t", str(duration_sec),
            "-c", "copy",
            "-y",
            out_path,
        ]

        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        if os.path.exists(out_path) and os.path.getsize(out_path) > 10000:
            segments.append(out_path)
        else:
            if os.path.exists(out_path):
                os.remove(out_path)

    return segments


def cut_folder(input_dir: str, output_root: str, duration_sec=15):
    input_path = Path(input_dir)
    output_dir = os.path.join(output_root, "data_testing", "real")
    os.makedirs(output_dir, exist_ok=True)

    files = list(input_path.glob("*.mp4"))
    log.info(f"Cutting {len(files)} videos...")

    total_segments = 0

    for f in tqdm(files):
        segs = cut_video(str(f), output_dir, duration_sec)
        total_segments += len(segs)

    log.info(f"Total segments: {total_segments}")


# ───────────────── MAIN ─────────────────
def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")

    dl = sub.add_parser("download")
    dl.add_argument("--links", required=True)
    dl.add_argument("--output", required=True)

    proc = sub.add_parser("process")
    proc.add_argument("--input", required=True)
    proc.add_argument("--output", required=True)
    proc.add_argument("--fps", type=int, default=15)
    proc.add_argument("--scale", type=int, default=640)

    cut = sub.add_parser("cut")
    cut.add_argument("--input", required=True)
    cut.add_argument("--output", required=True)
    cut.add_argument("--duration", type=float, default=15)

    args = parser.parse_args()

    if args.cmd == "download":
        download_from_links(args.links, args.output)

    elif args.cmd == "process":
        process_folder(args.input, args.output, args.fps, args.scale)

    elif args.cmd == "cut":
        cut_folder(args.input, args.output, args.duration)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()