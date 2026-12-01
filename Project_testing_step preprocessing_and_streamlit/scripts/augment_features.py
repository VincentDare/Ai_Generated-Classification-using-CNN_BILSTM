# augment_local.py — jalankan di VSCode lokal
# Simpan sebagai scripts/augment_features.py

import numpy as np
import cv2
import os
import json
import pandas as pd
from tqdm import tqdm
from tensorflow.keras.applications import Xception
from tensorflow.keras.applications.xception import preprocess_input

# ── Config ────────────────────────────────────────────────────
CFG = {
    'img_size'   : (299, 299),
    'num_frames' : 20,
    'feature_dim': 2048,
}

AUG_CONFIG = {
    'flip'            : True,
    'brightness_range': 0.2,
    'contrast_range'  : 0.15,
}

# ── PATH LOKAL — sesuaikan ────────────────────────────────────
FACES_DIR    = r'C:\Project\Project_testing\data\faces'
METRICS_DIR  = r'C:\Project\Project_testing\results\metrics'
FEATURES_DIR = r'C:\Project\Project_testing\results\features'

# Output
aug_X_path = os.path.join(FEATURES_DIR, 'train', 'X_balanced.npy')
aug_y_path = os.path.join(FEATURES_DIR, 'train', 'y_balanced.npy')

# ── Cek apakah sudah ada ─────────────────────────────────────
if os.path.exists(aug_X_path):
    print('✅ X_balanced.npy sudah ada!')
    X = np.load(aug_X_path)
    y = np.load(aug_y_path)
    print(f'   Shape: {X.shape}')
    print(f'   Real={int((y==0).sum())}, AI={int((y==1).sum())}')
    exit(0)

# ── Load fitur train asli ─────────────────────────────────────
print('Load fitur train...')
X_train = np.load(os.path.join(FEATURES_DIR, 'train', 'X.npy'))
y_train = np.load(os.path.join(FEATURES_DIR, 'train', 'y.npy'))

real_idx = np.where(y_train == 0)[0]
ai_idx   = np.where(y_train == 1)[0]
n_aug    = len(ai_idx) - len(real_idx)

print(f'Real: {len(real_idx)} | AI: {len(ai_idx)} | Gap: {n_aug}')

# ── Load Xception ─────────────────────────────────────────────
print('Load Xception (CPU)...')
xception = Xception(
    include_top  = False,
    weights      = 'imagenet',
    input_shape  = (*CFG['img_size'], 3),
    pooling      = 'avg',
)
xception.trainable = False
print('Xception loaded ✓')

# ── Fungsi augmentasi ─────────────────────────────────────────
def augment_frame(img):
    aug = img.copy()
    if AUG_CONFIG['flip'] and np.random.random() > 0.5:
        aug = cv2.flip(aug, 1)
    factor = 1.0 + np.random.uniform(
        -AUG_CONFIG['brightness_range'],
         AUG_CONFIG['brightness_range']
    )
    aug = np.clip(aug * factor, 0, 255).astype(np.uint8)
    mean_val = aug.mean()
    factor   = 1.0 + np.random.uniform(
        -AUG_CONFIG['contrast_range'],
         AUG_CONFIG['contrast_range']
    )
    aug = np.clip(
        (aug.astype(np.float32) - mean_val) * factor + mean_val,
        0, 255
    ).astype(np.uint8)
    return aug

def augment_segment(img_paths):
    feats = []
    for p in img_paths[:CFG['num_frames']]:
        img = cv2.imread(p)
        if img is None:
            feats.append(np.zeros(CFG['feature_dim'], dtype=np.float32))
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, CFG['img_size'])
        img = augment_frame(img)
        img = preprocess_input(img.astype(np.float32))
        img = np.expand_dims(img, 0)
        feat = xception.predict(img, verbose=0)[0]
        feats.append(feat)
    while len(feats) < CFG['num_frames']:
        feats.append(np.zeros(CFG['feature_dim'], dtype=np.float32))
    return np.array(feats[:CFG['num_frames']], dtype=np.float32)

# ── Load CSV ──────────────────────────────────────────────────
def fix_path(p):
    p = p.replace('\\', '/')
    f = os.path.basename(p)
    folder = 'ai_generated' if 'ai_generated' in p else 'real'
    return os.path.join(FACES_DIR, folder, f)

def get_seg_id(p):
    return '_'.join(os.path.basename(p).split('_')[:-1])

df = pd.read_csv(os.path.join(METRICS_DIR, 'train.csv'))
df['path']   = df['path'].apply(fix_path)
df['seg_id'] = df['path'].apply(get_seg_id)

real_df   = df[df.label == 0]
real_segs = real_df.groupby('seg_id')
real_keys = sorted(real_segs.groups.keys())
print(f'Segmen real di CSV: {len(real_keys)}')

# Verifikasi file ada
valid = real_df['path'].apply(os.path.exists).sum()
print(f'File valid: {valid}/{len(real_df)}')

# ── Augmentasi dengan CHECKPOINT ─────────────────────────────
# Checkpoint agar bisa resume jika laptop mati/crash
checkpoint_dir = os.path.join(FEATURES_DIR, 'train', 'aug_checkpoint')
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_f   = os.path.join(checkpoint_dir, 'progress.json')
X_temp_f       = os.path.join(checkpoint_dir, 'X_aug_temp.npy')
y_temp_f       = os.path.join(checkpoint_dir, 'y_aug_temp.npy')

SAVE_EVERY = 50  # simpan tiap 50 segmen

# Cek resume
start_idx      = 0
X_aug_list     = []
y_aug_list     = []

if os.path.exists(checkpoint_f):
    with open(checkpoint_f) as f:
        cp = json.load(f)
    start_idx  = cp['last_idx'] + 1
    X_aug_list = list(np.load(X_temp_f))
    y_aug_list = list(np.load(y_temp_f))
    print(f'✅ Resume dari {start_idx}/{n_aug}')
else:
    print(f'Mulai augmentasi {n_aug} segmen...')

np.random.seed(42)
aug_keys = np.random.choice(
    real_keys,
    size    = n_aug,
    replace = n_aug > len(real_keys)
)

for i in tqdm(range(start_idx, n_aug), initial=start_idx, total=n_aug):
    key   = aug_keys[i]
    group = real_segs.get_group(key).sort_values('path')
    paths = group['path'].tolist()
    feat  = augment_segment(paths)
    X_aug_list.append(feat)
    y_aug_list.append(0)

    # Checkpoint tiap SAVE_EVERY
    if (i + 1) % SAVE_EVERY == 0 or i == n_aug - 1:
        np.save(X_temp_f, np.array(X_aug_list, dtype=np.float32))
        np.save(y_temp_f, np.array(y_aug_list, dtype=np.float32))
        with open(checkpoint_f, 'w') as f:
            json.dump({'last_idx': i, 'total': n_aug}, f)
        pct = (i+1)/n_aug*100
        print(f'  [Checkpoint] {i+1}/{n_aug} ({pct:.1f}%)')

# ── Gabungkan & simpan ────────────────────────────────────────
X_aug = np.array(X_aug_list, dtype=np.float32)
y_aug = np.array(y_aug_list, dtype=np.float32)

X_balanced = np.concatenate([X_train, X_aug], axis=0)
y_balanced = np.concatenate([y_train, y_aug], axis=0)

idx = np.random.permutation(len(X_balanced))
X_balanced = X_balanced[idx]
y_balanced = y_balanced[idx]

np.save(aug_X_path, X_balanced)
np.save(aug_y_path, y_balanced)

# Hapus checkpoint
import shutil
shutil.rmtree(checkpoint_dir)

# ── Ringkasan ─────────────────────────────────────────────────
real_after = int((y_balanced == 0).sum())
ai_after   = int((y_balanced == 1).sum())

print(f'\n{"="*45}')
print(f'  RINGKASAN AUGMENTASI')
print(f'{"="*45}')
print(f'  SEBELUM:')
print(f'    Total  : {len(y_train)}')
print(f'    Real   : {len(real_idx)}')
print(f'    AI     : {len(ai_idx)}')
print(f'    Rasio  : 1:{len(ai_idx)/len(real_idx):.2f}')
print(f'\n  SESUDAH:')
print(f'    Total  : {len(y_balanced)}')
print(f'    Real   : {real_after}')
print(f'    AI     : {ai_after}')
print(f'    Rasio  : 1:{ai_after/real_after:.2f}')
print(f'{"="*45}')
print(f'\n✅ Tersimpan:')
print(f'   {aug_X_path}')
print(f'   {aug_y_path}')