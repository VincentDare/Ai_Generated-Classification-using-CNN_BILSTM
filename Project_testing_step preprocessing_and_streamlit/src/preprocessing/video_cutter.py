# src/preprocessing/video_cutter.py
# =============================================================
#   Tahap 1 & 2 — Persiapan Video & Ekstraksi Frame
#
#   Fungsi:
#   - Scan semua video dari data_testing/real & ai_generated
#   - Potong video menjadi segmen (durasi configurable)
#   - Ekstrak N frame per segmen secara uniform
#   - Simpan frame ke data/frames/real & data/frames/ai_generated
#
#   Jalankan:
#   python src/preprocessing/video_cutter.py \
#          --config configs/config.yaml \
#          --data_root data_testing
# =============================================================

import cv2
import os
import yaml
import argparse
import logging
import json
from pathlib import Path
from tqdm import tqdm
from datetime import datetime


# ── Logging ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Config ────────────────────────────────────────────────────
def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ── Video utilities ───────────────────────────────────────────
def get_video_info(video_path: str) -> dict:
    """Ambil metadata video: fps, total frame, durasi, resolusi."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration     = total_frames / fps
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    return {
        "fps":          fps,
        "total_frames": total_frames,
        "duration":     duration,
        "width":        width,
        "height":       height,
    }


def extract_frames_uniform(
    video_path:   str,
    start_sec:    float,
    end_sec:      float,
    num_frames:   int,
    output_dir:   str,
    video_id:     str,
    segment_idx:  int,
    jpeg_quality: int = 95,
) -> int:
    """
    Ekstrak num_frames secara merata dari segmen [start_sec, end_sec].
    Simpan sebagai JPEG ke output_dir.
    Kembalikan jumlah frame yang berhasil disimpan.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0

    fps         = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start_frame = int(start_sec * fps)
    end_frame   = int(end_sec   * fps)
    seg_len     = end_frame - start_frame

    if seg_len <= 0:
        cap.release()
        return 0

    # Uniform sampling positions
    if num_frames == 1:
        positions = [start_frame + seg_len // 2]
    else:
        step      = seg_len / (num_frames - 1)
        positions = [int(start_frame + i * step) for i in range(num_frames)]
        positions[-1] = min(end_frame - 1, positions[-1])

    os.makedirs(output_dir, exist_ok=True)
    saved = 0

    for idx, fpos in enumerate(positions):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fpos)
        ret, frame = cap.read()
        if not ret:
            continue
        fname    = f"{video_id}_seg{segment_idx:03d}_f{idx:03d}.jpg"
        out_path = os.path.join(output_dir, fname)
        cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        saved += 1

    cap.release()
    return saved


# ── Proses satu folder kelas ──────────────────────────────────
def process_class(
    input_dir:         str,
    output_dir:        str,
    segment_duration:  float,
    num_frames:        int,
    min_duration:      float,
    supported_formats: list,
    jpeg_quality:      int,
    class_label:       str,
) -> dict:
    """
    Proses semua video dalam satu folder kelas.
    Kembalikan dict statistik hasil pemrosesan.
    """
    input_path  = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Kumpulkan semua video (case-insensitive ekstensi)
    video_files = []
    for fmt in supported_formats:
        video_files.extend(input_path.glob(f"*{fmt}"))
        video_files.extend(input_path.glob(f"*{fmt.upper()}"))
    video_files = sorted(set(video_files))

    if not video_files:
        log.warning(f"[{class_label}] Tidak ada video di: {input_dir}")
        return {"videos": 0, "segments": 0, "frames": 0, "skipped": 0, "details": []}

    log.info(f"[{class_label}] {len(video_files)} video ditemukan")

    stats = {
        "videos":   len(video_files),
        "segments": 0,
        "frames":   0,
        "skipped":  0,
        "details":  [],
    }

    for video_path in tqdm(video_files, desc=f"  [{class_label}]", unit="video"):
        info = get_video_info(str(video_path))

        if info is None:
            log.warning(f"  Skip (tidak bisa dibaca): {video_path.name}")
            stats["skipped"] += 1
            continue

        if info["duration"] < min_duration:
            log.warning(
                f"  Skip (terlalu pendek {info['duration']:.1f}s): {video_path.name}"
            )
            stats["skipped"] += 1
            continue

        video_id     = video_path.stem
        duration     = info["duration"]
        num_segments = max(1, int(duration // segment_duration))

        log.info(
            f"  {video_path.name} | "
            f"{duration:.1f}s | {info['fps']:.0f}fps | "
            f"{info['width']}x{info['height']} | "
            f"{num_segments} segmen"
        )

        video_frames = 0
        video_segs   = 0

        for seg_idx in range(num_segments):
            start_sec = seg_idx * segment_duration
            end_sec   = min(start_sec + segment_duration, duration)

            # Skip sisa segmen yang terlalu pendek (< 50% durasi segmen)
            if (end_sec - start_sec) < (segment_duration * 0.5):
                continue

            saved = extract_frames_uniform(
                video_path   = str(video_path),
                start_sec    = start_sec,
                end_sec      = end_sec,
                num_frames   = num_frames,
                output_dir   = str(output_path),
                video_id     = video_id,
                segment_idx  = seg_idx,
                jpeg_quality = jpeg_quality,
            )

            if saved > 0:
                video_segs   += 1
                video_frames += saved

        stats["segments"] += video_segs
        stats["frames"]   += video_frames
        stats["details"].append({
            "video":    video_path.name,
            "duration": round(duration, 2),
            "segments": video_segs,
            "frames":   video_frames,
        })

    return stats


# ── Simpan laporan JSON ───────────────────────────────────────
def save_report(stats_real: dict, stats_ai: dict, output_dir: str, cfg: dict):
    """Simpan laporan hasil ekstraksi ke JSON."""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {
        "timestamp": timestamp,
        "config": {
            "num_frames":       cfg["frame_extraction"]["num_frames"],
            "segment_duration": cfg["video"]["segment"]["duration_sec"],
            "strategy":         cfg["frame_extraction"]["strategy"],
        },
        "real":         {k: v for k, v in stats_real.items() if k != "details"},
        "ai_generated": {k: v for k, v in stats_ai.items()  if k != "details"},
        "total_frames": stats_real["frames"] + stats_ai["frames"],
        "details": {
            "real":         stats_real.get("details", []),
            "ai_generated": stats_ai.get("details", []),
        },
    }
    report_path = os.path.join(output_dir, f"extraction_report_{timestamp}.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    log.info(f"Laporan disimpan: {report_path}")
    return report_path


# ── Main ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Tahap 1-2: Persiapan video & ekstraksi frame"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path ke config.yaml",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Folder dataset, misal: data_testing (harus punya subfolder real/ dan ai_generated/)",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=None,
        help="Override jumlah frame per segmen",
    )
    parser.add_argument(
        "--segment_duration",
        type=float,
        default=None,
        help="Override durasi segmen (detik)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Parameter — bisa di-override via argumen CLI
    num_frames       = args.num_frames       or cfg["frame_extraction"]["num_frames"]
    segment_duration = args.segment_duration or cfg["video"]["segment"]["duration_sec"]
    min_duration     = cfg["video"]["min_duration_sec"]
    supported_fmt    = cfg["video"]["supported_formats"]
    jpeg_quality     = cfg["frame_extraction"]["jpeg_quality"]

    # Path input
    if args.data_root:
        real_input = os.path.join(args.data_root, "real")
        ai_input   = os.path.join(args.data_root, "ai_generated")
    else:
        real_input = cfg["paths"]["raw_real"]
        ai_input   = cfg["paths"]["raw_ai"]

    real_output = cfg["paths"]["frames_real"]
    ai_output   = cfg["paths"]["frames_ai"]

    log.info("=" * 60)
    log.info("  TAHAP 1-2: Persiapan Video & Ekstraksi Frame")
    log.info("=" * 60)
    log.info(f"  Input real        : {real_input}")
    log.info(f"  Input AI          : {ai_input}")
    log.info(f"  Output real       : {real_output}")
    log.info(f"  Output AI         : {ai_output}")
    log.info(f"  Durasi segmen     : {segment_duration} detik")
    log.info(f"  Frame per segmen  : {num_frames}")
    log.info(f"  Format didukung   : {supported_fmt}")
    log.info("=" * 60)

    # Proses kelas real
    log.info("\n[1/2] Memproses kelas REAL...")
    stats_real = process_class(
        input_dir         = real_input,
        output_dir        = real_output,
        segment_duration  = segment_duration,
        num_frames        = num_frames,
        min_duration      = min_duration,
        supported_formats = supported_fmt,
        jpeg_quality      = jpeg_quality,
        class_label       = "REAL",
    )

    # Proses kelas AI-generated
    log.info("\n[2/2] Memproses kelas AI-GENERATED...")
    stats_ai = process_class(
        input_dir         = ai_input,
        output_dir        = ai_output,
        segment_duration  = segment_duration,
        num_frames        = num_frames,
        min_duration      = min_duration,
        supported_formats = supported_fmt,
        jpeg_quality      = jpeg_quality,
        class_label       = "AI",
    )

    # Ringkasan
    log.info("\n" + "=" * 60)
    log.info("  RINGKASAN HASIL EKSTRAKSI")
    log.info("=" * 60)
    log.info(f"  [REAL]")
    log.info(f"    Video diproses  : {stats_real['videos'] - stats_real['skipped']}/{stats_real['videos']}")
    log.info(f"    Segmen          : {stats_real['segments']}")
    log.info(f"    Frame           : {stats_real['frames']}")
    log.info(f"  [AI-GENERATED]")
    log.info(f"    Video diproses  : {stats_ai['videos'] - stats_ai['skipped']}/{stats_ai['videos']}")
    log.info(f"    Segmen          : {stats_ai['segments']}")
    log.info(f"    Frame           : {stats_ai['frames']}")
    log.info(f"  TOTAL FRAME       : {stats_real['frames'] + stats_ai['frames']}")
    log.info("=" * 60)

    save_report(stats_real, stats_ai, cfg["paths"]["reports_dir"], cfg)
    log.info("\nTahap 1-2 selesai! Lanjut ke: python src/preprocessing/face_detector.py")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1:
        sys.argv = [
            "video_cutter.py",
            "--config",    "configs/config.yaml",
            "--data_root", "data_testing",
        ]
    main()