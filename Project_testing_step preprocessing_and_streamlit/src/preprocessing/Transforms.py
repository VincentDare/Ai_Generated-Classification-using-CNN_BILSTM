# src/preprocessing/transforms.py
# =============================================================
#   Tahap 4 — Normalisasi & Transformasi Citra
#
#   Fungsi:
#   - Baca crop wajah hasil Tahap 3 (data/faces/)
#   - Normalisasi pixel values (ImageNet mean/std)
#   - Augmentasi untuk data training
#   - Simpan hasil ke data/augmented/
#   - Buat dataset split (train/val/test) → simpan ke CSV
#
#   Jalankan:
#   python src/preprocessing/transforms.py --config configs/config.yaml
# =============================================================

import cv2
import os
import yaml
import argparse
import logging
import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from sklearn.model_selection import train_test_split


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


# ── Augmentasi manual dengan OpenCV ──────────────────────────
def augment_image(image: np.ndarray, aug_cfg: dict, seed: int = None) -> np.ndarray:
    """
    Terapkan augmentasi pada gambar menggunakan OpenCV.
    Hanya digunakan untuk data training.
    """
    if seed is not None:
        np.random.seed(seed)

    img = image.copy()

    # Horizontal flip
    if aug_cfg.get("horizontal_flip") and np.random.random() > 0.5:
        img = cv2.flip(img, 1)

    # Rotasi
    angle = aug_cfg.get("rotation_degrees", 0)
    if angle > 0 and np.random.random() > 0.5:
        rot_angle = np.random.uniform(-angle, angle)
        h, w     = img.shape[:2]
        M        = cv2.getRotationMatrix2D((w / 2, h / 2), rot_angle, 1.0)
        img      = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Brightness & Contrast jitter
    brightness = aug_cfg.get("brightness_jitter", 0)
    contrast   = aug_cfg.get("contrast_jitter", 0)
    if brightness > 0 or contrast > 0:
        alpha = 1.0 + np.random.uniform(-contrast,   contrast)    # contrast
        beta  =       np.random.uniform(-brightness, brightness) * 255  # brightness
        img   = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    # Saturation & Hue jitter
    sat = aug_cfg.get("saturation_jitter", 0)
    hue = aug_cfg.get("hue_jitter", 0)
    if sat > 0 or hue > 0:
        hsv      = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] += np.random.uniform(-hue * 180, hue * 180)    # hue
        hsv[..., 1] *= 1.0 + np.random.uniform(-sat, sat)          # saturation
        hsv          = np.clip(hsv, 0, 255).astype(np.uint8)
        img          = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # Random crop & resize
    if aug_cfg.get("random_crop"):
        scale      = aug_cfg.get("crop_scale", [0.85, 1.0])
        crop_scale = np.random.uniform(scale[0], scale[1])
        h, w       = img.shape[:2]
        ch, cw     = int(h * crop_scale), int(w * crop_scale)
        y0         = np.random.randint(0, h - ch + 1)
        x0         = np.random.randint(0, w - cw + 1)
        img        = img[y0:y0+ch, x0:x0+cw]
        img        = cv2.resize(img, (w, h))

    # Random erasing (simulasi oklusi)
    if aug_cfg.get("random_erasing") and np.random.random() < aug_cfg.get("erasing_prob", 0.15):
        h, w   = img.shape[:2]
        er_h   = np.random.randint(int(h * 0.1), int(h * 0.3))
        er_w   = np.random.randint(int(w * 0.1), int(w * 0.3))
        y0     = np.random.randint(0, h - er_h)
        x0     = np.random.randint(0, w - er_w)
        img[y0:y0+er_h, x0:x0+er_w] = np.random.randint(0, 255, (er_h, er_w, 3), dtype=np.uint8)

    # JPEG compression simulation
    if aug_cfg.get("jpeg_compression") and np.random.random() > 0.5:
        q_range = aug_cfg.get("jpeg_quality_range", [70, 95])
        quality = np.random.randint(q_range[0], q_range[1])
        encode_param = [cv2.IMWRITE_JPEG_QUALITY, quality]
        _, enc = cv2.imencode(".jpg", img, encode_param)
        img    = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    return img


# ── Normalisasi ───────────────────────────────────────────────
def normalize_image(image: np.ndarray, mean: list, std: list) -> np.ndarray:
    """
    Normalisasi gambar dengan ImageNet mean/std.
    Input : BGR uint8 [0-255]
    Output: RGB float32 [normalized]
    """
    # BGR → RGB
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # [0,255] → [0,1]
    img = img.astype(np.float32) / 255.0
    # Normalisasi per channel
    mean = np.array(mean, dtype=np.float32)
    std  = np.array(std,  dtype=np.float32)
    img  = (img - mean) / std
    return img


# ── Proses & simpan satu kelas ────────────────────────────────
def process_class(
    input_dir:   str,
    output_dir:  str,
    target_size: tuple,
    aug_cfg:     dict,
    mean:        list,
    std:         list,
    class_label: str,
    split:       str = "train",
) -> list:
    input_path  = Path(input_dir)
    output_path = Path(output_dir) / split
    output_path.mkdir(parents=True, exist_ok=True)
    frame_files = sorted(list(input_path.glob("*.jpg")) +
                         list(input_path.glob("*.jpeg")) +
                         list(input_path.glob("*.png")))
    if not frame_files:
        log.warning(f"[{class_label}/{split}] Tidak ada file di: {input_dir}")
        return []
    processed_paths = []
    for idx, frame_path in enumerate(tqdm(frame_files, desc=f"  [{class_label}/{split}]", unit="frame")):
        img = cv2.imread(str(frame_path))
        if img is None:
            continue
        img = cv2.resize(img, target_size)
        if split == "train" and aug_cfg.get("enabled"):
            img = augment_image(img, aug_cfg, seed=idx)
        img_norm = normalize_image(img, mean, std)
        out_name = frame_path.stem + ".npy"
        out_path = output_path / out_name
        np.save(str(out_path), img_norm)
        processed_paths.append(str(out_path))
    return processed_paths


# ── Buat CSV split dataset ────────────────────────────────────
def create_dataset_csv(
    faces_real:  str,
    faces_ai:    str,
    output_dir:  str,
    split_cfg:   dict,
    seed:        int = 42,
) -> dict:
    """
    Buat CSV untuk train/val/test split.
    Split dilakukan per VIDEO dengan prefix kelas
    untuk menghindari data leakage dan overlap!
    """

    def get_video_id(filepath, label):
        """
        Ekstrak video_id dengan prefix kelas.
        Prefix 'real_' atau 'ai_' mencegah overlap
        antara file real dan AI yang punya nama sama.

        Real: ahok_001_000_seg000_f000.jpg    → real_ahok_001_000
        AI  : prabowo_003_001_seg000_f015.jpg → ai_prabowo_003_001
        AI  : id1_id0_0006_seg002_f000.jpg    → ai_id1_id0_0006
        """
        fname = Path(filepath).stem
        parts = fname.split('_')
        video_parts = []
        for p in parts:
            if p.startswith('seg'):
                break
            video_parts.append(p)
        prefix = 'real' if label == 0 else 'ai'
        return f"{prefix}_{'_'.join(video_parts)}"

    def get_seg_id(filepath, label):
        """
        Ekstrak seg_id dengan prefix kelas.

        Real: ahok_001_000_seg000_f000.jpg    → real_ahok_001_000_seg000
        AI  : prabowo_003_001_seg000_f015.jpg → ai_prabowo_003_001_seg000
        """
        fname = Path(filepath).stem
        parts = fname.split('_')
        seg_parts = []
        for p in parts:
            if p.startswith('f') and p[1:].isdigit():
                break
            seg_parts.append(p)
        prefix = 'real' if label == 0 else 'ai'
        return f"{prefix}_{'_'.join(seg_parts)}"

    # ── Kumpulkan semua file ──────────────────────────────────
    real_files = sorted(Path(faces_real).glob("*.jpg"))
    ai_files   = sorted(Path(faces_ai).glob("*.jpg"))

    real_data = [{
        "path"    : str(f),
        "label"   : 0,
        "class"   : "real",
        "video_id": get_video_id(str(f), 0),
        "seg_id"  : get_seg_id(str(f), 0),
    } for f in real_files]

    ai_data = [{
        "path"    : str(f),
        "label"   : 1,
        "class"   : "ai_generated",
        "video_id": get_video_id(str(f), 1),
        "seg_id"  : get_seg_id(str(f), 1),
    } for f in ai_files]

    df = pd.DataFrame(real_data + ai_data)

    if df.empty:
        log.error("Tidak ada data!")
        return {}

    log.info(f"  Total frame    : {len(df)}")
    log.info(f"  Total video    : {df['video_id'].nunique()}")
    log.info(f"  Total segmen   : {df['seg_id'].nunique()}")

    # ── Split per VIDEO dengan kontrol rasio segmen ─────────────
    train_ratio = split_cfg["train"]
    val_ratio   = split_cfg["val"]
    test_ratio  = split_cfg["test"]

    train_vids, val_vids, test_vids = set(), set(), set()

    for label in [0, 1]:
        class_name = "real" if label == 0 else "AI"
        class_df   = df[df.label == label].copy()

        # Hitung segmen per video
        segs_per_vid = class_df.groupby('video_id')['seg_id'].nunique()
        vids_sorted  = segs_per_vid.sort_values().index.tolist()

        # Shuffle dengan seed
        np.random.seed(seed)
        np.random.shuffle(vids_sorted)

        # Total segmen kelas ini
        total_segs  = segs_per_vid.sum()
        target_val  = int(total_segs * val_ratio)
        target_test = int(total_segs * test_ratio)

        # Assign video ke val dulu, lalu test, sisanya train
        # dengan kontrol jumlah segmen (bukan jumlah video)
        val_segs_count  = 0
        test_segs_count = 0
        temp_val, temp_test, temp_train = [], [], []

        for vid in vids_sorted:
            n_segs = segs_per_vid[vid]
            if val_segs_count < target_val:
                temp_val.append(vid)
                val_segs_count += n_segs
            elif test_segs_count < target_test:
                temp_test.append(vid)
                test_segs_count += n_segs
            else:
                temp_train.append(vid)

        train_vids.update(temp_train)
        val_vids.update(temp_val)
        test_vids.update(temp_test)

        train_segs_n = segs_per_vid[temp_train].sum()
        val_segs_n   = segs_per_vid[temp_val].sum()
        test_segs_n  = segs_per_vid[temp_test].sum()

        log.info(
            f"  [{class_name}] video → "
            f"train:{len(temp_train)}({train_segs_n}seg) "
            f"val:{len(temp_val)}({val_segs_n}seg) "
            f"test:{len(temp_test)}({test_segs_n}seg)"
        )

    # ── Filter frame berdasarkan video split ──────────────────
    df_train = df[df['video_id'].isin(train_vids)].copy()
    df_val   = df[df['video_id'].isin(val_vids)].copy()
    df_test  = df[df['video_id'].isin(test_vids)].copy()

    # ── Cek rasio real:AI per split ───────────────────────────
    def check_ratio(split_df, name):
        real_segs = split_df[split_df.label==0]['seg_id'].nunique()
        ai_segs   = split_df[split_df.label==1]['seg_id'].nunique()
        ratio     = ai_segs / max(real_segs, 1)
        status    = '✅' if ratio <= 1.3 else '⚠️'
        log.info(f"  {status} {name}: real={real_segs} ai={ai_segs} rasio=1:{ratio:.2f}")
        return ratio

    log.info(f"\n  === RASIO SEGMEN PER SPLIT ===")
    r_train = check_ratio(df_train, 'Train')
    r_val   = check_ratio(df_val,   'Val  ')
    r_test  = check_ratio(df_test,  'Test ')

    if max(r_train, r_val, r_test) > 1.3:
        log.warning("  ⚠️ Rasio > 1.3! Pertimbangkan undersampling AI")
    else:
        log.info("  ✅ Semua rasio ≤ 1.3, distribusi aman!")

    # ── Verifikasi TIDAK ada overlap ──────────────────────────
    train_segs = set(df_train['seg_id'])
    val_segs   = set(df_val['seg_id'])
    test_segs  = set(df_test['seg_id'])

    overlap_tv = train_segs & val_segs
    overlap_tt = train_segs & test_segs
    overlap_vt = val_segs   & test_segs

    log.info(f"\n  === VERIFIKASI OVERLAP ===")
    log.info(f"  Train-Val  : {len(overlap_tv)}  ← harus 0!")
    log.info(f"  Train-Test : {len(overlap_tt)} ← harus 0!")
    log.info(f"  Val-Test   : {len(overlap_vt)}  ← harus 0!")

    if len(overlap_tv) == 0 and len(overlap_tt) == 0 and len(overlap_vt) == 0:
        log.info("  ✅ Tidak ada overlap! Split valid.")
    else:
        log.error("  ⚠️ Masih ada overlap!")

    # ── Simpan CSV ────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    splits    = {"train": df_train, "val": df_val, "test": df_test}
    csv_paths = {}

    for name, data in splits.items():
        csv_path = os.path.join(output_dir, f"{name}.csv")
        data[['path', 'label']].to_csv(csv_path, index=False)
        csv_paths[name] = csv_path
        log.info(
            f"  {name:5s}: {len(data):6d} frame | "
            f"real={len(data[data.label==0])} "
            f"ai={len(data[data.label==1])}"
        )

    return csv_paths


# ── Main ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Tahap 4: Normalisasi & transformasi citra")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    target_size = tuple(cfg["image"]["input_size"])
    mean        = cfg["image"]["normalize"]["mean"]
    std         = cfg["image"]["normalize"]["std"]
    aug_cfg     = cfg["image"]["augmentation"]
    split_cfg   = cfg["dataset"]["split"]
    seed        = cfg["project"]["seed"]

    faces_real  = cfg["paths"]["faces_real"]
    faces_ai    = cfg["paths"]["faces_ai"]
    reports_dir = cfg["paths"]["reports_dir"]
    metrics_dir = cfg["paths"]["metrics_dir"]

    log.info("=" * 60)
    log.info("  TAHAP 4: Normalisasi & Transformasi Citra")
    log.info("=" * 60)
    log.info(f"  Input real    : {faces_real}")
    log.info(f"  Input AI      : {faces_ai}")
    log.info(f"  Target size   : {target_size}")
    log.info(f"  Augmentasi    : {aug_cfg.get('enabled')}")
    log.info("=" * 60)

    log.info("\n[1/2] Membuat dataset split (train/val/test)...")
    csv_paths = create_dataset_csv(
        faces_real = faces_real,
        faces_ai   = faces_ai,
        output_dir = metrics_dir,
        split_cfg  = split_cfg,
        seed       = seed,
    )

    if not csv_paths:
        log.error("Gagal membuat split!")
        return

    log.info("\n[2/2] Split dataset selesai:")
    total = 0
    for name, path in csv_paths.items():
        df  = pd.read_csv(path)
        n   = len(df)
        total += n
        log.info(f"  {name:5s} → {path} ({n} frame)")

    norm_info = {
        "timestamp":            datetime.now().strftime("%Y%m%d_%H%M%S"),
        "target_size":          list(target_size),
        "mean":                 mean,
        "std":                  std,
        "augmentation_enabled": aug_cfg.get("enabled"),
        "csv_paths":            csv_paths,
        "total_frames":         total,
    }
    os.makedirs(reports_dir, exist_ok=True)
    report_path = os.path.join(reports_dir, f"transform_report_{norm_info['timestamp']}.json")
    with open(report_path, "w") as f:
        json.dump(norm_info, f, indent=2)

    log.info("\n" + "=" * 60)
    log.info("  RINGKASAN TAHAP 4")
    log.info("=" * 60)
    log.info(f"  Total frame    : {total}")
    log.info(f"  CSV train      : {csv_paths.get('train')}")
    log.info(f"  CSV val        : {csv_paths.get('val')}")
    log.info(f"  CSV test       : {csv_paths.get('test')}")
    log.info(f"  Laporan        : {report_path}")
    log.info("=" * 60)
    log.info("\nTahap 4 selesai! Lanjut ke Colab untuk Tahap 5: Xception")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1:
        sys.argv = ["transforms.py", "--config", "configs/config.yaml"]
    main()