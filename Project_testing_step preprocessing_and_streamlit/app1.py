

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time
import tensorflow as tf
import torch
import plotly.graph_objects as go

from pathlib import Path
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (
    Bidirectional, LSTM, Dense, Dropout,
    BatchNormalization, Layer
)
from tensorflow.keras.applications import Xception
from tensorflow.keras.applications.xception import preprocess_input
from tensorflow.keras.regularizers import l2

st.set_page_config(
    page_title            = "DeepFake Detector",
    layout                = "wide",
    initial_sidebar_state = "expanded",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;500;600&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .main-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.2rem; font-weight: 700;
    letter-spacing: -1px; color: #0f172a; margin-bottom: 0;
  }
  .subtitle { font-size: 0.95rem; color: #64748b; margin-top: 4px; margin-bottom: 2rem; }
  .result-card { border-radius: 16px; padding: 32px; margin: 12px 0; text-align: center; }
  .result-real { background: linear-gradient(135deg, #d1fae5, #a7f3d0); border: 2px solid #10b981; }
  .result-fake { background: linear-gradient(135deg, #fee2e2, #fecaca); border: 2px solid #ef4444; }
  .result-label { font-family: 'Space Mono', monospace; font-size: 2.4rem; font-weight: 700; margin: 8px 0; }
  .result-real .result-label { color: #065f46; }
  .result-fake .result-label { color: #991b1b; }
  .confidence-text { font-size: 1.2rem; font-weight: 500; color: #374151; }
  .metric-box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px; text-align: center; }
  .metric-value { font-family: 'Space Mono', monospace; font-size: 1.6rem; font-weight: 700; color: #0f172a; }
  .metric-label { font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; }
  .stProgress > div > div { border-radius: 99px; }
  .step-text { font-size: 0.9rem; color: #475569; margin: 4px 0; }
</style>
""", unsafe_allow_html=True)

CONFIG = {
    'model_path_face': r'C:\Project\Project_testing\models\exports\best_model_Class_Weight.keras',
    'model_path_full': r'C:\Project\Project_testing\models\exports\best_model_m6.keras',
    'img_size'       : (299, 299),
    'num_frames'     : 20,
    'feature_dim'    : 2048,
    'segment_sec'    : 3,
    'conf_threshold' : 0.5,
    'iou_threshold'  : 0.45,
    'padding'        : {'top': 0.15, 'bottom': 0.10, 'left': 0.10, 'right': 0.10},
    'box_color'      : (0, 200, 255),   # warna netral untuk box + confidence per segmen (bukan berdasarkan kelas)
    'color_real'     : (0, 200, 100),   # hanya dipakai untuk label keseluruhan REAL
    'color_fake'     : (0, 60, 255),    # hanya dipakai untuk label keseluruhan FAKE
}

# ── Loader Model ────────────────────────────────────────────
@st.cache_resource
def load_yolo():
    try:
        import shutil
        for c in [
            Path.home() / ".cache/torch/hub/deepcam-cn_yolov5-face_master",
            Path.home() / ".cache/torch/hub/ultralytics_yolov5_master",
        ]:
            if c.exists(): shutil.rmtree(c)
        model = torch.hub.load("deepcam-cn/yolov5-face", "yolov5s",
                                pretrained=True, trust_repo=True, force_reload=True)
        model.conf = CONFIG['conf_threshold']
        model.iou  = CONFIG['iou_threshold']
        return model, "yolov5-face"
    except Exception:
        pass
    try:
        from ultralytics import YOLO
        model_ul = YOLO("yolov5s.pt")
        class Wrapper:
            def __init__(self, m):
                self.model = m
                self.conf  = CONFIG['conf_threshold']
                self.iou   = CONFIG['iou_threshold']
            def __call__(self, img):
                res = self.model.predict(img, conf=self.conf, iou=self.iou, classes=[0], verbose=False)
                class R:
                    def __init__(self, t): self.xyxy = [t]
                if res and res[0].boxes is not None and len(res[0].boxes):
                    b = res[0].boxes.xyxy.cpu()
                    c = res[0].boxes.conf.cpu().unsqueeze(1)
                    k = res[0].boxes.cls.cpu().unsqueeze(1)
                    return R(torch.cat([b, c, k], dim=1))
                return R(torch.zeros((0, 6)))
        return Wrapper(model_ul), "yolov5s"
    except Exception as e:
        st.error(f"Gagal load YOLO: {e}")
        return None, None

@st.cache_resource
def load_xception():
    xception = Xception(include_top=False, weights='imagenet',
                        input_shape=(*CONFIG['img_size'], 3), pooling='avg')
    xception.trainable = False
    return xception

@st.cache_resource
def load_classifier(model_path):
    if not os.path.exists(model_path):
        st.warning(f"Model tidak ditemukan: {model_path}")
        return None

    class TemporalAttention(Layer):
        def __init__(self, units, **kwargs):
            super().__init__(**kwargs)
            self.units = units
            self.W = Dense(units, activation='tanh', kernel_regularizer=l2(1e-4))
            self.V = Dense(1, activation='linear', use_bias=False)
        def call(self, inputs, training=None):
            score   = self.V(self.W(inputs))
            weights = tf.nn.softmax(score, axis=1)
            context = tf.reduce_sum(inputs * weights, axis=1)
            return context, weights
        def get_config(self):
            cfg = super().get_config()
            cfg['units'] = self.units
            return cfg
        @classmethod
        def from_config(cls, config):
            return cls(**config)

    try:
        return tf.keras.models.load_model(model_path,
               custom_objects={'TemporalAttention': TemporalAttention}, safe_mode=False)
    except Exception:
        pass
    try:
        inp  = Input(shape=(20, 2048), name='feature_input')
        x    = BatchNormalization(name='bn_input')(inp)
        x    = Bidirectional(LSTM(256, return_sequences=True, dropout=0.5,
                 recurrent_dropout=0.1, kernel_regularizer=l2(1e-4)), name='bilstm_1')(x)
        x    = Dropout(0.3, name='drop_lstm')(x)
        attn = TemporalAttention(64, name='temporal_attention')
        context, _ = attn(x)
        x    = BatchNormalization(name='bn_attn')(context)
        x    = Dense(128, activation='relu', kernel_regularizer=l2(1e-4), name='fc_1')(x)
        x    = Dropout(0.5, name='drop_fc_1')(x)
        x    = Dense(64,  activation='relu', kernel_regularizer=l2(1e-4), name='fc_2')(x)
        x    = Dropout(0.3, name='drop_fc_2')(x)
        out  = Dense(1, activation='sigmoid', name='output')(x)
        model = Model(inputs=inp, outputs=out)
        model.load_weights(model_path)
        return model
    except Exception as e:
        st.error(f"Gagal load model: {e}")
        return None

# ── Fungsi Deteksi & Ekstraksi Fitur ──────────────────────────
def detect_face(yolo_model, frame):
    results    = yolo_model(frame)
    detections = results.xyxy[0].cpu().numpy()
    if len(detections) == 0: return None, None
    areas = [(d[2]-d[0])*(d[3]-d[1]) for d in detections]
    best  = detections[np.argmax(areas)]
    return best[:4], float(best[4])

def crop_face(frame, bbox):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    pad = CONFIG['padding']
    bw, bh = x2-x1, y2-y1
    return frame[
        max(0, y1-int(bh*pad['top'])):min(h, y2+int(bh*pad['bottom'])),
        max(0, x1-int(bw*pad['left'])):min(w, x2+int(bw*pad['right']))
    ]

def extract_feature(xception_model, img_bgr):
    """Resize + preprocess + ekstraksi fitur Xception. Dipakai untuk face-crop maupun frame penuh."""
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, CONFIG['img_size'])
    img = preprocess_input(img.astype(np.float32))
    return xception_model.predict(np.expand_dims(img, 0), verbose=0)[0]

# ── Fungsi Overlay ─────────────────────────────────────────────
def draw_box_confidence(frame, bbox, confidence):

    x1, y1, x2, y2 = [int(v) for v in bbox]

    color = (0,200,255)

    cv2.rectangle(
        frame,
        (x1,y1),
        (x2,y2),
        color,
        2
    )

    text = f"{confidence*100:.1f}%"

    font = cv2.FONT_HERSHEY_SIMPLEX

    scale = 0.55

    thick = 2

    (tw,th), _ = cv2.getTextSize(
        text,
        font,
        scale,
        thick
    )

    cv2.rectangle(
        frame,
        (x1, y1-24),
        (x1+tw+10, y1),
        color,
        -1
    )

    cv2.putText(
        frame,
        text,
        (x1+5, y1-7),
        font,
        scale,
        (0,0,0),
        thick,
        cv2.LINE_AA
    )

    return frame

def draw_corner_confidence(frame, confidence):
    """Untuk mode frame penuh: confidence segmen saja di pojok kiri atas (tanpa REAL/FAKE, tanpa beda warna)."""
    color      = CONFIG['box_color']
    text       = f"{confidence*100:.1f}%"
    font       = cv2.FONT_HERSHEY_SIMPLEX
    margin     = 10
    (tw, th), baseline = cv2.getTextSize(text, font, 0.75, 2)
    cv2.rectangle(frame, (margin, margin), (margin+tw+16, margin+th+baseline+12), color, -1)
    cv2.putText(frame, text, (margin+8, margin+th+4), font, 0.75, (0,0,0), 2)
    return frame

def draw_overall_persistent(frame, is_fake, confidence):
    color = CONFIG['color_fake'] if is_fake else CONFIG['color_real']
    label = "FAKE" if is_fake else "REAL"

    h, w = frame.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX

    label_scale = 0.85
    conf_scale = 0.55

    margin = 20

    text1 = label
    text2 = f"Confidence : {confidence*100:.1f}%"

    (tw1, th1), _ = cv2.getTextSize(text1, font, label_scale, 2)
    (tw2, th2), _ = cv2.getTextSize(text2, font, conf_scale, 1)

    box_w = max(tw1, tw2) + 20
    box_h = th1 + th2 + 28

    x = margin
    y = h - margin - box_h

    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x, y),
        (x + box_w, y + box_h),
        (25,25,25),
        -1
    )

    cv2.addWeighted(overlay,0.55,frame,0.45,0,frame)

    cv2.putText(
        frame,
        text1,
        (x+10, y+th1+2),
        font,
        label_scale,
        color,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        text2,
        (x+10, y+box_h-10),
        font,
        conf_scale,
        (255,255,255),
        1,
        cv2.LINE_AA
    )

    return frame

# ── Pipeline Utama ───────────────────────────────────────────
def process_video(video_path, yolo_model, xception_model, classifier, use_face_crop):
    cap          = cv2.VideoCapture(video_path)
    fps          = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration     = total_frames / fps
    seg_dur      = CONFIG['segment_sec']
    num_frames   = CONFIG['num_frames']
    num_segs     = max(1, int(duration // seg_dur))

    prog_bar  = st.progress(0)
    prog_text = st.empty()
    step1_msg = ("Tahap 1/3 — Deteksi wajah & ekstraksi fitur..." if use_face_crop
                 else "Tahap 1/3 — Ekstraksi fitur frame penuh...")
    prog_text.markdown(f'<p class="step-text">{step1_msg}</p>', unsafe_allow_html=True)

    all_frames = {}
    fi = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        all_frames[fi] = frame.copy()
        fi += 1
    cap.release()

    # Simpan bbox per-frame supaya tidak deteksi YOLO dua kali (sekali untuk fitur, sekali untuk render)
    bbox_cache = {}

    segments_features = []
    for seg_idx in range(num_segs):
        start_f = int(seg_idx * seg_dur * fps)
        end_f   = int(min((seg_idx+1) * seg_dur * fps, total_frames))
        seg_len = end_f - start_f
        if seg_len <= 0: continue
        positions = ([start_f + seg_len//2] if num_frames == 1 else
                     [int(start_f + i*seg_len/(num_frames-1)) for i in range(num_frames)])
        if num_frames > 1: positions[-1] = min(end_f-1, positions[-1])

        feats = []
        for pos in positions:
            frame = all_frames.get(pos)
            if frame is None:
                feats.append(np.zeros(CONFIG['feature_dim'], dtype=np.float32)); continue

            if use_face_crop:
                bbox, _ = detect_face(yolo_model, frame)
                bbox_cache[pos] = bbox
                if bbox is not None:
                    face = crop_face(frame, bbox)
                    feats.append(extract_feature(xception_model, face) if face.size > 0
                                 else np.zeros(CONFIG['feature_dim'], dtype=np.float32))
                else:
                    feats.append(np.zeros(CONFIG['feature_dim'], dtype=np.float32))
            else:
                feats.append(extract_feature(xception_model, frame))

        while len(feats) < num_frames:
            feats.append(np.zeros(CONFIG['feature_dim'], dtype=np.float32))
        segments_features.append(np.array(feats[:num_frames], dtype=np.float32))
        prog_bar.progress((seg_idx+1)/num_segs*0.6)

    prog_text.markdown('<p class="step-text">Tahap 2/3 — Prediksi BiLSTM + Attention...</p>',
                       unsafe_allow_html=True)
    X           = np.array(segments_features, dtype=np.float32)
    predictions = classifier.predict(X, verbose=0).flatten()
    seg_results = []
    for i, pred in enumerate(predictions):
        is_fake = pred > 0.5
        seg_results.append({
            'seg_idx': i, 'pred': float(pred), 'is_fake': is_fake,
            'confidence': float(pred) if is_fake else float(1-pred),
        })
    avg_pred     = float(np.mean([r['pred'] for r in seg_results]))
    overall_fake = avg_pred > 0.5
    overall_conf = avg_pred if overall_fake else 1 - avg_pred
    prog_bar.progress(0.7)

    prog_text.markdown('<p class="step-text">Tahap 3/3 — Render video dengan overlay...</p>',
                       unsafe_allow_html=True)
    out_path = tempfile.mktemp(suffix='_result.mp4')
    out_vid  = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    frame_to_seg = {}
    for seg_idx in range(num_segs):
        start_f = int(seg_idx * seg_dur * fps)
        end_f   = int(min((seg_idx+1) * seg_dur * fps, total_frames))
        for f in range(start_f, end_f): frame_to_seg[f] = seg_idx

    for f_idx in range(total_frames):
        frame = all_frames.get(f_idx)
        if frame is None: continue
        seg_idx = frame_to_seg.get(f_idx)

        # Overlay confidence per-segmen (bounding box jika face-crop, label pojok jika frame penuh)
        if seg_idx is not None and seg_idx < len(seg_results):
            result = seg_results[seg_idx]
            if use_face_crop:
                bbox = bbox_cache.get(f_idx)
                if bbox is None:
                    bbox, _ = detect_face(yolo_model, frame)
                if bbox is not None:
                    frame = draw_box_confidence(frame, bbox, result['confidence'])
                else:
                    frame = draw_corner_confidence(frame, result['confidence'])
            else:
                frame = draw_corner_confidence(frame, result['confidence'])

        # Label REAL/FAKE + confidence keseluruhan — selalu tampil, tidak berubah di sepanjang video
        frame = draw_overall_persistent(frame, overall_fake, overall_conf)

        out_vid.write(frame)
        if f_idx % 30 == 0:
            prog_bar.progress(min(0.7 + (f_idx/total_frames)*0.3, 0.99))

    out_vid.release()
    prog_bar.progress(1.0)
    prog_text.markdown('<p class="step-text">Selesai!</p>', unsafe_allow_html=True)

    return {
        'output_video'  : out_path,
        'seg_results'   : seg_results,
        'overall_fake'  : overall_fake,
        'overall_conf'  : overall_conf,
        'fake_segments' : sum(1 for r in seg_results if r['is_fake']),
        'real_segments' : sum(1 for r in seg_results if not r['is_fake']),
        'total_segments': len(seg_results),
        'avg_pred'      : avg_pred,
    }

# ── UI ────────────────────────────────────────────────────────
def main():
    st.markdown('<h1 class="main-title"> DeepFake Video Detector</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">YOLOv5-Face / Frame Penuh + Xception + BiLSTM + Temporal Attention</p>',
                unsafe_allow_html=True)
    st.divider()

    with st.sidebar:
        st.markdown("### Mode Deteksi")
        mode = st.selectbox(
            "Pilih pipeline yang digunakan:",
            options=["Deteksi Wajah (YOLOv5-Face)", "Frame Penuh (Tanpa YOLO)"],
            help=(
                "Deteksi Wajah: crop area wajah dulu sebelum ekstraksi fitur (model M3)\n"
                "Frame Penuh: seluruh frame langsung diproses tanpa deteksi wajah (model M6)"
            )
        )
        use_face_crop = (mode == "Deteksi Wajah (YOLOv5-Face)")

        st.divider()
        st.markdown("### Konfigurasi")
        if use_face_crop:
            model_path = st.text_input("Path model M3 (.keras)", value=CONFIG['model_path_face'])
            CONFIG['model_path_face'] = model_path
            conf_thresh = st.slider("YOLO confidence threshold", 0.1, 0.9,
                                    value=CONFIG['conf_threshold'], step=0.05)
            CONFIG['conf_threshold'] = conf_thresh
        else:
            model_path = st.text_input("Path model M6 (.keras)", value=CONFIG['model_path_full'])
            CONFIG['model_path_full'] = model_path

        seg_dur = st.slider("Durasi segmen (detik)", 2, 10, value=CONFIG['segment_sec'])
        CONFIG['segment_sec'] = seg_dur

        st.divider()
        st.markdown("### Info Model")
        if use_face_crop:
            st.markdown(f"""
            - **Pipeline**  : YOLOv5-Face + Xception (FT) + BiLSTM + Attention
            - **Input**     : {CONFIG['num_frames']} frame wajah/segmen
            """)
        else:
            st.markdown(f"""
            - **Pipeline**  : Xception (FT) + BiLSTM + Attention (frame penuh)
            - **Input**     : {CONFIG['num_frames']} frame/segmen, tanpa crop
            """)
        if not os.path.exists(model_path):
            st.error(f"Model tidak ditemukan:\n`{model_path}`")
        else:
            st.success("Model ditemukan ✓")

    with st.spinner("Memuat model..."):
        yolo_model     = load_yolo()[0] if use_face_crop else None
        xception_model = load_xception()
        classifier     = load_classifier(model_path)

    if classifier is None:
        st.error("Model tidak bisa dimuat. Pastikan path model benar di sidebar!")
        st.stop()

    st.markdown("### Upload Video")
    uploaded = st.file_uploader("Upload video untuk dianalisis",
                                type=['mp4', 'avi', 'mov', 'mkv'])

    if uploaded is None:
        st.info("Upload video untuk memulai analisis")
        col1, col2, col3 = st.columns(3)
        with col1: st.markdown("**1. Upload Video**\nUpload video (MP4/AVI/MOV)")
        with col2: st.markdown("**2. Proses Otomatis**\nEkstraksi fitur, prediksi BiLSTM + Attention")
        with col3: st.markdown("**3. Lihat Hasil**\nREAL/FAKE dengan confidence score")
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    col_orig, col_info = st.columns([2, 1])
    with col_orig:
        st.markdown("**Video Original:**")
        st.video(tmp_path)
    with col_info:
        cap = cv2.VideoCapture(tmp_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        st.markdown("**Info Video:**")
        st.markdown(f"""
        | Parameter | Nilai |
        |-----------|-------|
        | Resolusi  | {w}×{h} |
        | FPS       | {fps:.0f} |
        | Durasi    | {tot/fps:.1f} detik |
        | Segmen    | ~{max(1, int(tot/fps//CONFIG['segment_sec']))} |
        | Mode      | {mode} |
        """)

    if st.button("Analisis Video", type="primary", use_container_width=True):
        st.divider()
        st.markdown("### Memproses Video...")
        start_time = time.time()
        results    = process_video(tmp_path, yolo_model, xception_model, classifier, use_face_crop)
        elapsed    = time.time() - start_time

        st.divider()
        st.markdown("### Hasil Klasifikasi")

        col_verdict, col_stats = st.columns([1, 2])
        with col_verdict:
            is_fake    = results['overall_fake']
            conf       = results['overall_conf']
            label      = "❌ AI-GENERATED" if is_fake else "✅ REAL"
            card_class = "result-fake" if is_fake else "result-real"
            st.markdown(f"""
            <div class="result-card {card_class}">
                <div style="font-size:0.9rem;color:#374151;">Hasil Klasifikasi</div>
                <div class="result-label">{label}</div>
                <div class="confidence-text">Confidence: {conf*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

        with col_stats:
            c1, c2, c3, c4 = st.columns(4)
            for col, val, label_m, color in [
                (c1, results['total_segments'], 'Total Segmen', '#0f172a'),
                (c2, results['fake_segments'],  'Segmen Fake',  '#ef4444'),
                (c3, results['real_segments'],  'Segmen Real',  '#10b981'),
                (c4, f"{elapsed:.1f}s",         'Waktu Proses', '#0f172a'),
            ]:
                with col:
                    st.markdown(
                        f'<div class="metric-box"><div class="metric-value" style="color:{color}">'
                        f'{val}</div><div class="metric-label">{label_m}</div></div>',
                        unsafe_allow_html=True
                    )

        st.divider()
        st.markdown("**Video Hasil:**")
        st.caption("Label REAL/FAKE di bagian bawah video mewakili hasil keseluruhan video "
                   "(tidak berubah). Angka di atas wajah / pojok kiri atas adalah confidence "
                   "per segmen saja.")
        out_path_web = results['output_video'].replace('.mp4', '_web.mp4')
        os.system(f'ffmpeg -i {results["output_video"]} -vcodec libx264 -acodec aac '
                  f'-y {out_path_web} -loglevel quiet')
        st.video(out_path_web if os.path.exists(out_path_web) else results['output_video'])

        st.divider()
        st.markdown("**Timeline Probabilitas per Segmen:**")
        segs = results['seg_results']
        fig  = go.Figure()
        fig.add_trace(go.Bar(
            x            = [f"Seg {r['seg_idx']+1}" for r in segs],
            y            = [r['pred'] for r in segs],
            marker_color = ['#ef4444' if r['is_fake'] else '#10b981' for r in segs],
            text         = [f"{r['pred']*100:.1f}%" for r in segs],
            textposition = 'outside',
        ))
        fig.add_hline(y=0.5, line_dash='dash', line_color='#94a3b8',
                      annotation_text="Threshold (0.5)")
        fig.update_layout(
            yaxis_title='Probabilitas AI-Generated', yaxis_range=[0, 1.1],
            plot_bgcolor='#f8fafc', paper_bgcolor='#ffffff',
            height=300, margin=dict(t=20, b=20), showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.divider()
        vid_to_dl = out_path_web if os.path.exists(out_path_web) else results['output_video']
        with open(vid_to_dl, 'rb') as f:
            st.download_button("⬇ Download Video Hasil", f,
                               file_name=f"deepfake_result_{uploaded.name}", mime="video/mp4")
        if os.path.exists(tmp_path): os.remove(tmp_path)

if __name__ == "__main__":
    main()