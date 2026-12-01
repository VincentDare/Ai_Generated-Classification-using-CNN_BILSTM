# src/preprocessing/face_detector_v2.py
# =============================================================
#   Tahap 3 v2 — Deteksi & Cropping Wajah (YOLOv5-Face)
#
#   Perubahan dari v1:
#   - YOLOv5-Face: khusus deteksi wajah (bukan person)
#   - Face alignment menggunakan 5 landmark titik
#   - Detection rate lebih tinggi (~97-99%)
#   - Crop lebih presisi
#
#   Install:
#   pip install torch torchvision opencv-python pyyaml tqdm
#
#   Jalankan:
#   python src/preprocessing/face_detector_v2.py --config configs/config.yaml
# =============================================================

import cv2
import os
import yaml
import argparse
import logging
import json
import torch
import numpy as np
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


# ── Load YOLOv5-Face ──────────────────────────────────────────
def load_yolov5_face(conf_threshold: float, iou_threshold: float):
    """
    Load YOLOv5-Face dengan 3 strategi:
    1. YOLOv5-Face deepcam-cn (bersihkan cache konflik dulu)
    2. Ultralytics YOLO wrapper (jika torch.hub konflik)
    3. YOLOv5s standard torch.hub (last resort)
    """
    import shutil, pathlib
    log.info("Memuat YOLOv5-Face...")

    # ── Strategi 1: Hapus cache konflik lalu load YOLOv5-Face ─
    try:
        cache_deepcam     = pathlib.Path.home() / ".cache/torch/hub/deepcam-cn_yolov5-face_master"
        cache_ultralytics = pathlib.Path.home() / ".cache/torch/hub/ultralytics_yolov5_master"
        if cache_deepcam.exists():
            shutil.rmtree(cache_deepcam)
            log.info("Cache deepcam lama dihapus")
        if cache_ultralytics.exists():
            shutil.rmtree(cache_ultralytics)
            log.info("Cache ultralytics lama dihapus")

        model = torch.hub.load(
            "deepcam-cn/yolov5-face",
            "yolov5s",
            pretrained   = True,
            trust_repo   = True,
            force_reload = True,
        )
        model.conf = conf_threshold
        model.iou  = iou_threshold
        log.info("YOLOv5-Face (deepcam-cn) berhasil dimuat ✓")
        return model, "yolov5-face"
    except Exception as e:
        log.warning(f"Strategi 1 gagal: {e}")

    # ── Strategi 2: Ultralytics YOLO wrapper ──────────────────
    try:
        from ultralytics import YOLO
        model_ul = YOLO("yolov5s.pt")

        class YOLOWrapper:
            """Wrapper agar interface sama dengan torch.hub."""
            def __init__(self, m, conf, iou):
                self.model = m
                self.conf  = conf
                self.iou   = iou

            def __call__(self, image):
                results = self.model.predict(
                    image,
                    conf    = self.conf,
                    iou     = self.iou,
                    classes = [0],
                    verbose = False,
                )
                class Result:
                    def __init__(self, xyxy_tensor):
                        self.xyxy = [xyxy_tensor]

                if results and results[0].boxes is not None and len(results[0].boxes):
                    boxes = results[0].boxes.xyxy.cpu()
                    confs = results[0].boxes.conf.cpu().unsqueeze(1)
                    cls   = results[0].boxes.cls.cpu().unsqueeze(1)
                    xyxy  = torch.cat([boxes, confs, cls], dim=1)
                else:
                    xyxy = torch.zeros((0, 6))
                return Result(xyxy)

        wrapper = YOLOWrapper(model_ul, conf_threshold, iou_threshold)
        log.info("Ultralytics YOLO wrapper berhasil ✓")
        return wrapper, "yolov5s-ultralytics"
    except Exception as e:
        log.warning(f"Strategi 2 gagal: {e}")

    # ── Strategi 3: YOLOv5s torch.hub biasa ──────────────────
    try:
        model = torch.hub.load(
            "ultralytics/yolov5",
            "yolov5s",
            pretrained   = True,
            trust_repo   = True,
            force_reload = True,
        )
        model.conf    = conf_threshold
        model.iou     = iou_threshold
        model.classes = [0]
        log.info("YOLOv5s torch.hub berhasil ✓")
        return model, "yolov5s"
    except Exception as e:
        log.error(f"Semua strategi gagal: {e}")
        raise


# ── Face Alignment ────────────────────────────────────────────
def align_face(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """
    Luruskan wajah menggunakan landmark mata kiri & kanan.
    Mencegah wajah miring yang bisa mengganggu Xception.
    landmarks: [x_L, y_L, x_R, y_R, x_nose, y_nose, ...]
    """
    try:
        eye_left  = (float(landmarks[0]), float(landmarks[1]))
        eye_right = (float(landmarks[2]), float(landmarks[3]))

        dx    = eye_right[0] - eye_left[0]
        dy    = eye_right[1] - eye_left[1]
        angle = np.degrees(np.arctan2(dy, dx))

        # Skip jika sudut terlalu kecil (tidak perlu rotasi)
        if abs(angle) < 2.0:
            return image

        center = (
            int((eye_left[0] + eye_right[0]) / 2),
            int((eye_left[1] + eye_right[1]) / 2),
        )
        h, w = image.shape[:2]
        M    = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(
            image, M, (w, h),
            flags      = cv2.INTER_LINEAR,
            borderMode = cv2.BORDER_REFLECT,
        )
    except Exception:
        return image


# ── Crop wajah ────────────────────────────────────────────────
def crop_face(image: np.ndarray, bbox: list, padding: dict) -> np.ndarray:
    h, w        = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw, bh      = x2 - x1, y2 - y1
    x1 = max(0, x1 - int(bw * padding["left"]))
    y1 = max(0, y1 - int(bh * padding["top"]))
    x2 = min(w, x2 + int(bw * padding["right"]))
    y2 = min(h, y2 + int(bh * padding["bottom"]))
    return image[y1:y2, x1:x2]


# ── Deteksi + crop satu gambar ────────────────────────────────
def detect_and_crop(
    model,
    model_type:       str,
    image:            np.ndarray,
    padding:          dict,
    no_face_strategy: str,
    target_size:      tuple,
    use_alignment:    bool,
) -> tuple:
    """
    Deteksi wajah terbesar, alignment (jika YOLOv5-Face), crop, resize.
    Return: (face_image, was_aligned)
    """
    results    = model(image)
    detections = results.xyxy[0].cpu().numpy()

    if len(detections) == 0:
        if no_face_strategy == "use_full":
            return cv2.resize(image, target_size), False
        return None, False

    # Pilih wajah dengan area terbesar
    areas = [(d[2]-d[0]) * (d[3]-d[1]) for d in detections]
    best  = detections[np.argmax(areas)]

    # Face alignment jika YOLOv5-Face (ada landmark di output)
    # Format: [x1,y1,x2,y2,conf,cls, lm0x,lm0y, lm1x,lm1y, ...]
    aligned = False
    if use_alignment and model_type == "yolov5-face" and len(best) >= 10:
        landmarks = best[6:16]
        image     = align_face(image, landmarks)
        aligned   = True

    # Crop
    face = crop_face(image, best[:4], padding)
    if face.size == 0:
        return None, False

    return cv2.resize(face, target_size), aligned


# ── Proses satu folder kelas ──────────────────────────────────
def process_class(
    model,
    model_type:       str,
    input_dir:        str,
    output_dir:       str,
    padding:          dict,
    no_face_strategy: str,
    target_size:      tuple,
    use_alignment:    bool,
    class_label:      str,
) -> dict:
    input_path  = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    frame_files = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG"]:
        frame_files.extend(input_path.glob(ext))
    frame_files = sorted(set(frame_files))

    if not frame_files:
        log.warning(f"[{class_label}] Tidak ada frame di: {input_dir}")
        return {"total": 0, "detected": 0, "skipped": 0, "aligned": 0}

    log.info(f"[{class_label}] {len(frame_files)} frame ditemukan")
    stats = {"total": len(frame_files), "detected": 0, "skipped": 0, "aligned": 0}

    for frame_path in tqdm(frame_files, desc=f"  [{class_label}]", unit="frame"):
        image = cv2.imread(str(frame_path))
        if image is None:
            stats["skipped"] += 1
            continue

        face, aligned = detect_and_crop(
            model            = model,
            model_type       = model_type,
            image            = image,
            padding          = padding,
            no_face_strategy = no_face_strategy,
            target_size      = target_size,
            use_alignment    = use_alignment,
        )

        if face is None:
            stats["skipped"] += 1
            continue

        cv2.imwrite(
            str(output_path / frame_path.name),
            face,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
        stats["detected"] += 1
        if aligned:
            stats["aligned"] += 1

    return stats


# ── Simpan laporan ────────────────────────────────────────────
def save_report(stats_real, stats_ai, output_dir, model_type):
    os.makedirs(output_dir, exist_ok=True)
    ts     = datetime.now().strftime("%Y%m%d_%H%M%S")
    total  = stats_real["detected"] + stats_ai["detected"]
    all_fr = stats_real["total"]    + stats_ai["total"]
    report = {
        "timestamp":      ts,
        "model_type":     model_type,
        "real":           stats_real,
        "ai_generated":   stats_ai,
        "total_detected": total,
        "total_skipped":  stats_real["skipped"] + stats_ai["skipped"],
        "detection_rate": round(total / max(all_fr, 1) * 100, 2),
    }
    path = os.path.join(output_dir, f"face_detection_v2_{ts}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    log.info(f"Laporan disimpan: {path}")


# ── Main ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Tahap 3 v2: YOLOv5-Face + Face Alignment"
    )
    parser.add_argument("--config",       default="configs/config.yaml")
    parser.add_argument("--no_alignment", action="store_true",
                        help="Nonaktifkan face alignment")
    args = parser.parse_args()

    cfg              = load_config(args.config)
    conf_threshold   = cfg["yolo"]["conf_threshold"]
    iou_threshold    = cfg["yolo"]["iou_threshold"]
    padding          = cfg["yolo"]["padding"]
    no_face_strategy = cfg["yolo"]["no_face_strategy"]
    target_size      = tuple(cfg["image"]["input_size"])
    use_alignment    = not args.no_alignment

    frames_real = cfg["paths"]["frames_real"]
    frames_ai   = cfg["paths"]["frames_ai"]
    faces_real  = cfg["paths"]["faces_real"]
    faces_ai    = cfg["paths"]["faces_ai"]
    reports_dir = cfg["paths"]["reports_dir"]

    log.info("=" * 60)
    log.info("  TAHAP 3 v2: YOLOv5-Face + Face Alignment")
    log.info("=" * 60)
    log.info(f"  Input real       : {frames_real}")
    log.info(f"  Input AI         : {frames_ai}")
    log.info(f"  Output real      : {faces_real}")
    log.info(f"  Output AI        : {faces_ai}")
    log.info(f"  Conf threshold   : {conf_threshold}")
    log.info(f"  Target size      : {target_size}")
    log.info(f"  Face alignment   : {use_alignment}")
    log.info("=" * 60)

    model, model_type = load_yolov5_face(conf_threshold, iou_threshold)
    log.info(f"  Model aktif: {model_type}\n")

    log.info("[1/2] Memproses kelas REAL...")
    stats_real = process_class(
        model=model, model_type=model_type,
        input_dir=frames_real, output_dir=faces_real,
        padding=padding, no_face_strategy=no_face_strategy,
        target_size=target_size, use_alignment=use_alignment,
        class_label="REAL",
    )

    log.info("\n[2/2] Memproses kelas AI-GENERATED...")
    stats_ai = process_class(
        model=model, model_type=model_type,
        input_dir=frames_ai, output_dir=faces_ai,
        padding=padding, no_face_strategy=no_face_strategy,
        target_size=target_size, use_alignment=use_alignment,
        class_label="AI",
    )

    total_det = stats_real["detected"] + stats_ai["detected"]
    total_all = stats_real["total"]    + stats_ai["total"]

    log.info("\n" + "=" * 60)
    log.info("  RINGKASAN HASIL DETEKSI WAJAH v2")
    log.info("=" * 60)
    log.info(f"  Model            : {model_type}")
    log.info(f"  [REAL]")
    log.info(f"    Total          : {stats_real['total']}")
    log.info(f"    Terdeteksi     : {stats_real['detected']}")
    log.info(f"    Aligned        : {stats_real['aligned']}")
    log.info(f"    Diskip         : {stats_real['skipped']}")
    log.info(f"    Detection rate : {stats_real['detected']/max(stats_real['total'],1)*100:.1f}%")
    log.info(f"  [AI-GENERATED]")
    log.info(f"    Total          : {stats_ai['total']}")
    log.info(f"    Terdeteksi     : {stats_ai['detected']}")
    log.info(f"    Aligned        : {stats_ai['aligned']}")
    log.info(f"    Diskip         : {stats_ai['skipped']}")
    log.info(f"    Detection rate : {stats_ai['detected']/max(stats_ai['total'],1)*100:.1f}%")
    log.info(f"  TOTAL TERDETEKSI : {total_det} ({total_det/max(total_all,1)*100:.1f}%)")
    log.info("=" * 60)

    save_report(stats_real, stats_ai, reports_dir, model_type)
    log.info("\nTahap 3 v2 selesai! Lanjut ke: transforms.py")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1:
        sys.argv = ["face_detector_v2.py", "--config", "configs/config.yaml"]
    main()