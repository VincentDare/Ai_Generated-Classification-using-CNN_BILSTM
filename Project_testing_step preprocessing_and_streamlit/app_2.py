# app_2.py
# =============================================================
#   AI Video Classifier — Streamlit UI (Model M6)
#   Deteksi Video Real vs AI-Generated
#   Xception (Frame Penuh) + BiLSTM + Temporal Attention
#   TANPA YOLOv5-Face dan TANPA Bounding Box
#
#   Install:
#   pip install streamlit opencv-python tensorflow plotly
#
#   Jalankan:
#   streamlit run app_2.py
# =============================================================

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time
import tensorflow as tf
import plotly.graph_objects as go

from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (
    Bidirectional, LSTM, Dense, Dropout,
    BatchNormalization, Layer
)
from tensorflow.keras.applications.xception import preprocess_input
from tensorflow.keras.regularizers import l2

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title            = "DeepFake Detector M6",
    layout                = "wide",
    initial_sidebar_state = "expanded",
)

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;500;600&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .main-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.2rem;
    font-weight: 700;
    letter-spacing: -1px;
    color: #0f172a;
    margin-bottom: 0;
  }

  .subtitle {
    font-size: 0.95rem;
    color: #64748b;
    margin-top: 4px;
    margin-bottom: 2rem;
  }

  .result-card {
    border-radius: 16px;
    padding: 24px;
    margin: 12px 0;
    text-align: center;
  }

  .result-real {
    background: linear-gradient(135deg, #d1fae5, #a7f3d0);
    border: 2px solid #10b981;
  }

  .result-fake {
    background: linear-gradient(135deg, #fee2e2, #fecaca);
    border: 2px solid #ef4444;
  }

  .result-label {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    margin: 8px 0;
  }

  .result-real .result-label { color: #065f46; }
  .result-fake .result-label { color: #991b1b; }

  .confidence-text {
    font-size: 1.1rem;
    font-weight: 500;
    color: #374151;
  }

  .seg-badge-real {
    background: #d1fae5; color: #065f46;
    border: 1px solid #10b981; border-radius: 8px;
    padding: 4px 10px; font-size: 0.8rem;
    font-weight: 600; display: inline-block; margin: 2px;
  }

  .seg-badge-fake {
    background: #fee2e2; color: #991b1b;
    border: 1px solid #ef4444; border-radius: 8px;
    padding: 4px 10px; font-size: 0.8rem;
    font-weight: 600; display: inline-block; margin: 2px;
  }

  .metric-box {
    background: #f8fafc; border: 1px solid #e2e8f0;
    border-radius: 12px; padding: 16px; text-align: center;
  }

  .metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 1.6rem; font-weight: 700; color: #0f172a;
  }

  .metric-label {
    font-size: 0.8rem; color: #94a3b8;
    text-transform: uppercase; letter-spacing: 1px;
  }

  .stProgress > div > div { border-radius: 99px; }
  .step-text { font-size: 0.9rem; color: #475569; margin: 4px 0; }

  .info-box {
    background: #eff6ff; border: 1px solid #bfdbfe;
    border-radius: 10px; padding: 12px 16px;
    font-size: 0.88rem; color: #1e40af;
    margin-bottom: 1rem;
  }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# KONFIGURASI GLOBAL
# ══════════════════════════════════════════════════════════════
CONFIG = {
    'model_path' : r'C:\Project\Project_testing\models\exports\best_model_m6.keras',
    'img_size'   : (299, 299),
    'num_frames' : 20,
    'feature_dim': 2048,
    'segment_sec': 3,
    'color_real' : (0, 220, 100),   # hijau
    'color_fake' : (0, 60, 255),    # merah
}


# ══════════════════════════════════════════════════════════════
# DEFINISI CUSTOM LAYER (Registrasi via utils untuk Kompatibilitas Versi)
# ══════════════════════════════════════════════════════════════
@tf.keras.utils.register_keras_serializable(package="CustomLayers", name="TemporalAttention")
class TemporalAttention(Layer):
    def __init__(self, units=64, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.W = Dense(self.units, activation='tanh',
                       kernel_regularizer=l2(1e-4))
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


# ══════════════════════════════════════════════════════════════
# LOAD MODEL
# ══════════════════════════════════════════════════════════════
@st.cache_resource
def load_xception_m6():
    """Load murni Xception ImageNet untuk ekstraksi fitur frame penuh."""
    from tensorflow.keras.applications import Xception
    try:
        # Menggunakan arsitektur asli Xception tanpa top classifier (global average pooling)
        # Menghasilkan output dimensi 2048 sesuai dengan CONFIG['feature_dim']
        xception = Xception(
            include_top  = False,
            weights      = 'imagenet',
            input_shape  = (*CONFIG['img_size'], 3),
            pooling      = 'avg',
        )
        xception.trainable = False
        return xception
    except Exception as e:
        st.error(f"Gagal memuat arsitektur ekstraktor Xception: {e}")
        st.stop()


@st.cache_resource
def load_classifier():
    """Load BiLSTM + Temporal Attention classifier (M6 architecture)."""
    model_path = CONFIG['model_path']
    if not os.path.exists(model_path):
        st.warning(f"Model tidak ditemukan: {model_path}")
        return None

    try:
        model = tf.keras.models.load_model(
            model_path,
            custom_objects = {'TemporalAttention': TemporalAttention},
            safe_mode      = False,
        )
        return model
    except Exception as e:
        st.error(f"Gagal load classifier utama: {e}")
        return None


# ══════════════════════════════════════════════════════════════
# FUNGSI INFERENCE — TANPA YOLO
# ══════════════════════════════════════════════════════════════
def extract_feature_frame(xception_model, frame_bgr):
    """Ekstrak fitur dari FRAME PENUH (tanpa crop wajah)."""
    img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, CONFIG['img_size'])
    img = preprocess_input(img.astype(np.float32))
    img = np.expand_dims(img, 0)
    return xception_model.predict(img, verbose=0)[0]


def draw_label_only(frame, label, confidence, is_fake):
    """Tampilkan label prediksi di sudut kiri atas frame tanpa bounding box."""
    color      = CONFIG['color_fake'] if is_fake else CONFIG['color_real']
    label_text = f"{'FAKE' if is_fake else 'REAL'}  {confidence*100:.1f}%"

    font      = cv2.FONT_HERSHEY_SIMPLEX
    scale     = 0.75
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(label_text, font, scale, thickness)

    margin = 10
    x1_box = margin
    y1_box = margin
    x2_box = margin + tw + 16
    y2_box = margin + th + baseline + 12

    cv2.rectangle(frame, (x1_box, y1_box), (x2_box, y2_box), color, -1)
    cv2.rectangle(frame, (x1_box, y1_box), (x2_box, y2_box), (255,255,255), 1)

    cv2.putText(
        frame, label_text,
        (x1_box + 8, y2_box - baseline - 4),
        font, scale, (255, 255, 255), thickness,
    )
    return frame


def process_video_m6(video_path, xception_model, classifier):
    """Pipeline M6 — Frame penuh tanpa YOLO."""
    cap          = cv2.VideoCapture(video_path)
    fps          = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration     = total_frames / fps

    seg_dur  = CONFIG['segment_sec']
    n_frames = CONFIG['num_frames']
    num_segs = max(1, int(duration // seg_dur))

    prog_bar  = st.progress(0)
    prog_text = st.empty()

    # ── Tahap 1: Baca frame + ekstraksi fitur ─────────────────
    prog_text.markdown(
        '<p class="step-text">Tahap 1/3 — Ekstraksi fitur frame penuh...</p>',
        unsafe_allow_html=True
    )

    all_frames = {}
    frame_idx  = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        all_frames[frame_idx] = frame.copy()
        frame_idx += 1
    cap.release()

    segments_features = []

    for seg_idx in range(num_segs):
        start_f = int(seg_idx * seg_dur * fps)
        end_f   = int(min((seg_idx + 1) * seg_dur * fps, total_frames))
        seg_len = end_f - start_f

        if seg_len <= 0:
            continue

        if n_frames == 1:
            positions = [start_f + seg_len // 2]
        else:
            step      = seg_len / (n_frames - 1)
            positions = [int(start_f + i * step) for i in range(n_frames)]
            positions[-1] = min(end_f - 1, positions[-1])

        feats = []
        for pos in positions:
            frame = all_frames.get(pos)
            if frame is not None:
                feat = extract_feature_frame(xception_model, frame)
                feats.append(feat)
            else:
                feats.append(np.zeros(CONFIG['feature_dim'], dtype=np.float32))

        while len(feats) < n_frames:
            feats.append(np.zeros(CONFIG['feature_dim'], dtype=np.float32))

        segments_features.append(np.array(feats[:n_frames], dtype=np.float32))

        prog = (seg_idx + 1) / num_segs * 0.6
        prog_bar.progress(prog)

    # ── Tahap 2: Prediksi BiLSTM ──────────────────────────────
    prog_text.markdown(
        '<p class="step-text">Tahap 2/3 — Prediksi BiLSTM + Attention...</p>',
        unsafe_allow_html=True
    )

    X           = np.array(segments_features, dtype=np.float32)
    predictions = classifier.predict(X, verbose=0).flatten()

    seg_results = []
    for i, pred in enumerate(predictions):
        is_fake    = pred > 0.5
        confidence = float(pred) if is_fake else float(1 - pred)
        seg_results.append({
            'seg_idx'   : i,
            'pred'      : float(pred),
            'is_fake'   : is_fake,
            'confidence': confidence,
            'label'     : 'FAKE' if is_fake else 'REAL',
        })

    prog_bar.progress(0.7)

    # ── Tahap 3: Render video dengan label overlay ────────────
    prog_text.markdown(
        '<p class="step-text">Tahap 3/3 — Render video dengan label...</p>',
        unsafe_allow_html=True
    )

    out_path = tempfile.mktemp(suffix='_m6_result.mp4')
    fourcc   = cv2.VideoWriter_fourcc(*'mp4v')
    out_vid  = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    frame_to_seg = {}
    for seg_idx in range(num_segs):
        start_f = int(seg_idx * seg_dur * fps)
        end_f   = int(min((seg_idx + 1) * seg_dur * fps, total_frames))
        for f in range(start_f, end_f):
            frame_to_seg[f] = seg_idx

    for f_idx in range(total_frames):
        frame   = all_frames.get(f_idx)
        if frame is None:
            continue

        seg_idx = frame_to_seg.get(f_idx)
        if seg_idx is not None and seg_idx < len(seg_results):
            result  = seg_results[seg_idx]
            frame = draw_label_only(
                frame,
                result['label'],
                result['confidence'],
                result['is_fake'],
            )

        out_vid.write(frame)

        if f_idx % 30 == 0:
            prog = 0.7 + (f_idx / total_frames) * 0.3
            prog_bar.progress(min(prog, 0.99))

    out_vid.release()
    prog_bar.progress(1.0)
    prog_text.markdown(
        '<p class="step-text">Selesai!</p>',
        unsafe_allow_html=True
    )

    fake_count   = sum(1 for r in seg_results if r['is_fake'])
    real_count   = len(seg_results) - fake_count
    avg_pred     = float(np.mean([r['pred'] for r in seg_results]))
    overall_fake = avg_pred > 0.5
    overall_conf = avg_pred if overall_fake else 1 - avg_pred

    return {
        'output_video'  : out_path,
        'seg_results'   : seg_results,
        'overall_fake'  : overall_fake,
        'overall_conf'  : overall_conf,
        'fake_segments' : fake_count,
        'real_segments' : real_count,
        'total_segments': len(seg_results),
        'avg_pred'      : avg_pred,
    }


# ══════════════════════════════════════════════════════════════
# UI LAYOUT
# ══════════════════════════════════════════════════════════════
def main():
    st.markdown('<h1 class="main-title">DeepFake Video Detector</h1>',
                unsafe_allow_html=True)
    st.markdown(
        '<p class="subtitle">Deteksi video AI-Generated menggunakan '
        'Xception (Frame Penuh) + BiLSTM + Temporal Attention — Model M6</p>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-box">
        <b>Model M6</b> — Analisis seluruh frame video tanpa deteksi wajah (no YOLO).
        Model ini cocok untuk video yang tidak selalu mengandung wajah manusia
        sebagai objek utama.
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Sidebar ───────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### Konfigurasi")
        model_path = st.text_input(
            "Path model M6 (.keras)",
            value=CONFIG['model_path']
        )
        CONFIG['model_path'] = model_path

        seg_dur = st.slider(
            "Durasi segmen (detik)", 2, 10,
            value=CONFIG['segment_sec']
        )
        CONFIG['segment_sec'] = seg_dur

        st.divider()
        st.markdown("### Info Model M6")
        st.markdown(f"""
        - **Arsitektur** : BiLSTM + Temporal Attention
        - **Input** : {CONFIG['num_frames']} frame/segmen
        - **Fitur** : Xception fine-tuned (2048-dim)
        - **YOLO** : Tidak digunakan
        - **Bounding Box**: Tidak ada
        - **Input frame** : Frame penuh (tanpa crop)
        """)

        if not os.path.exists(model_path):
            st.error(f"Model tidak ditemukan:\n`{model_path}`")
        else:
            st.success("Model ditemukan ✓")

    # ── Load model ────────────────────────────────────────────
    with st.spinner("Memuat model M6..."):
        # Kedua fungsi di bawah sekarang aman dari error inisialisasi Functional Keras Graf
        xception_model = load_xception_m6()
        classifier     = load_classifier()

    if classifier is None:
        st.error("Model tidak bisa dimuat. Pastikan path model benar di sidebar!")
        st.stop()

    # ── Upload video ──────────────────────────────────────────
    st.markdown("### Upload Video")
    uploaded = st.file_uploader(
        "Upload video untuk dianalisis",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Format: MP4, AVI, MOV, MKV"
    )

    if uploaded is None:
        st.info("Upload video untuk memulai analisis")
        st.markdown("### Cara Penggunaan")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**1. Upload Video**\nUpload video yang ingin dianalisis")
        with col2:
            st.markdown("**2. Proses Otomatis**\nSistem mengekstrak fitur dari seluruh frame")
        with col3:
            st.markdown("**3. Lihat Hasil**\nVideo hasil dengan label prediksi per segmen")
        return

    # ── Proses video ──────────────────────────────────────────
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
        dur = tot / fps

        st.markdown("**Info Video:**")
        st.markdown(f"""
        | Parameter | Nilai |
        |-----------|-------|
        | Resolusi  | {w}×{h} |
        | FPS       | {fps:.0f} |
        | Durasi    | {dur:.1f} detik |
        | Segmen    | ~{max(1, int(dur//CONFIG['segment_sec']))} |
        | Mode      | Frame Penuh |
        """)

    if st.button("Analisis Video", type="primary", use_container_width=True):
        st.divider()
        st.markdown("### Memproses Video...")

        start_time = time.time()
        results    = process_video_m6(tmp_path, xception_model, classifier)
        elapsed    = time.time() - start_time

        st.divider()
        st.markdown("### Hasil Analisis")

        col_verdict, col_stats = st.columns([1, 2])
        with col_verdict:
            is_fake    = results['overall_fake']
            conf       = results['overall_conf']
            label      = "❌ AI-GENERATED" if is_fake else "✅ REAL"
            card_class = "result-fake" if is_fake else "result-real"
            st.markdown(f"""
            <div class="result-card {card_class}">
                <div style="font-size:0.9rem;color:#374151;">Hasil Keseluruhan</div>
                <div class="result-label">{label}</div>
                <div class="confidence-text">Confidence: {conf*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

        with col_stats:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(f'<div class="metric-box"><div class="metric-value">'
                            f'{results["total_segments"]}</div>'
                            f'<div class="metric-label">Total Segmen</div></div>',
                            unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="metric-box"><div class="metric-value" '
                            f'style="color:#ef4444">{results["fake_segments"]}</div>'
                            f'<div class="metric-label">Fake</div></div>',
                            unsafe_allow_html=True)
            with c3:
                st.markdown(f'<div class="metric-box"><div class="metric-value" '
                            f'style="color:#10b981">{results["real_segments"]}</div>'
                            f'<div class="metric-label">Real</div></div>',
                            unsafe_allow_html=True)
            with c4:
                st.markdown(f'<div class="metric-box"><div class="metric-value">'
                            f'{elapsed:.1f}s</div>'
                            f'<div class="metric-label">Waktu Proses</div></div>',
                            unsafe_allow_html=True)

        st.divider()

        col_vid, col_seg = st.columns([3, 2])
        with col_vid:
            st.markdown("**Video Hasil (dengan Label):**")
            out_path_web = results['output_video'].replace('.mp4', '_web.mp4')
            os.system(
                f'ffmpeg -i {results["output_video"]} '
                f'-vcodec libx264 -acodec aac '
                f'-y {out_path_web} -loglevel quiet'
            )
            if os.path.exists(out_path_web):
                st.video(out_path_web)
            else:
                st.video(results['output_video'])

        with col_seg:
            st.markdown("**Hasil per Segmen:**")
            badges = ""
            for r in results['seg_results']:
                cls    = "seg-badge-fake" if r['is_fake'] else "seg-badge-real"
                icon   = "❌" if r['is_fake'] else "✅"
                badges += (f'<span class="{cls}">'
                           f'{icon} Seg {r["seg_idx"]+1}: '
                           f'{r["confidence"]*100:.0f}%</span>')
            st.markdown(badges, unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            for r in results['seg_results']:
                st.markdown(f"**Seg {r['seg_idx']+1} — {'FAKE' if r['is_fake'] else 'REAL'}**")
                st.progress(r['confidence'])

        st.divider()
        st.markdown("**Timeline Prediksi per Segmen:**")

        segs   = results['seg_results']
        x_vals = [f"Seg {r['seg_idx']+1}" for r in segs]
        y_vals = [r['pred'] for r in segs]
        colors = ['#ef4444' if r['is_fake'] else '#10b981' for r in segs]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=x_vals, y=y_vals,
            marker_color=colors,
            text=[f"{v*100:.1f}%" for v in y_vals],
            textposition='outside',
            name='Prediksi',
        ))
        fig.add_hline(
            y=0.5, line_dash='dash',
            line_color='#94a3b8',
            annotation_text="Threshold (0.5)"
        )
        fig.update_layout(
            yaxis_title   = "Probabilitas AI-Generated",
            yaxis_range   = [0, 1.1],
            plot_bgcolor  = '#f8fafc',
            paper_bgcolor = '#ffffff',
            height        = 300,
            margin        = dict(t=20, b=20),
            showlegend    = False,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.divider()
        vid_to_dl = out_path_web if os.path.exists(out_path_web) \
                    else results['output_video']
        with open(vid_to_dl, 'rb') as f:
            st.download_button(
                label     = "⬇ Download Video Hasil",
                data      = f,
                file_name = f"deepfake_m6_{uploaded.name}",
                mime      = "video/mp4",
            )

        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    main()