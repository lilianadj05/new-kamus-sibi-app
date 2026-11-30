"""
Kamus SIBI — Prediksi Isyarat (Model M4: Transformer Encoder + noise Gaussian statis)
Aplikasi Streamlit untuk mengenali 17 kosakata SIBI (SRHR) dari video unggahan maupun webcam.
Fitur masukan: koordinat 2D (x, y) 21 landmark x 2 tangan dari MediaPipe Hands = 84 dimensi,
30 frame per sekuens, normalisasi B0.
"""

import collections
import os
import tempfile
import threading

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_option_menu import option_menu
from streamlit_webrtc import webrtc_streamer, WebRtcMode

from utils.constants import (
    MODEL_INFO, WEIGHTS_DIR, KATA_SULIT,
    WEBCAM_BUFFER_SECONDS, WEBCAM_APPROX_FPS,
    MIN_HAND_DETECTION_RATIO,
)
from utils.preprocessing import (
    MODE_SATU, sequence_to_segments,
    make_live_hands_model, extract_and_annotate, extract_video_sequence,
)
from utils.model_utils import (
    discover_weight_files, get_class_names, load_ensemble, load_meta, predict_segments,
)
from utils.ui import inject_global_css, render_topbar, section_header, ACCENT_BLUE

# UNTUK CLOUD TAMBAH INIIIIIIIII!!!!!!
from twilio.rest import Client

@st.cache_data(ttl=3000)
def get_ice_servers():
    """Generate TURN credentials dari Twilio."""
    try:
        account_sid = st.secrets["TWILIO_ACCOUNT_SID"]
        api_key = st.secrets["TWILIO_API_KEY"]
        api_secret = st.secrets["TWILIO_API_SECRET"]
    except KeyError as e:
        st.error(f"Kredensial Twilio belum di-set: {e}")
        return [{"urls": ["stun:stun.l.google.com:19302"]}]
    
    client = Client(api_key, api_secret, account_sid)
    token = client.tokens.create(ttl=3600)
    
    ice_servers = []
    for server in token.ice_servers:
        entry = {"urls": server["urls"]}
        if "username" in server:
            entry["username"] = server["username"]
            entry["credential"] = server["credential"]
        ice_servers.append(entry)
    
    return ice_servers


st.set_page_config(
    page_title="Kamus SIBI - Prediksi Isyarat",
    page_icon="🖐️",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_global_css()

MODE = MODE_SATU   # seluruh klip dianggap satu gerakan isyarat


# ════════════════════════════════════════════════════════════════
# HELPER RENDER HASIL PREDIKSI (dipakai Upload Video & Webcam)
# ════════════════════════════════════════════════════════════════

def render_badge_card(badge_label, confidence=None, extra_caption=""):
    conf_html = (
        f'<p style="margin-top:10px;">Keyakinan: <b>{confidence*100:.1f}%</b></p>'
        if confidence is not None else ""
    )
    st.markdown(f"""
        <div class="sibi-card" style="text-align:center;">
        <p class="sibi-caption">Hasil Prediksi</p>
        <span class="sibi-result-badge">{badge_label}</span>
        {conf_html}
        <p class="sibi-caption">{extra_caption}</p>
        </div>
    """, unsafe_allow_html=True)


def render_diagnostics_caption(diagnostics):
    parts = [f"Margin top-1 vs top-2: {diagnostics['margin']*100:.1f} poin"]
    if diagnostics["n_models"] > 1:
        n_agree = int(round(diagnostics["agreement"] * diagnostics["n_models"]))
        parts.append(f"Kesepakatan ensemble: {n_agree}/{diagnostics['n_models']} model")
    st.caption(" | ".join(parts))


def render_topk_list(results):
    section_header("Top-5 Kemungkinan Kosakata")
    for label, prob in results:
        st.write(f"**{label}**")
        st.progress(min(prob, 1.0), text=f"{prob*100:.1f}%")


def run_prediction(raw_seq, MODE, models, class_names, n_frames, detection_ratio, annotated):
    """Jalankan pipeline preprocessing + model; return dict hasil untuk ditampilkan."""
    base = {"n_frames": n_frames, "detection_ratio": detection_ratio, "annotated": annotated}
    if n_frames == 0 or detection_ratio < MIN_HAND_DETECTION_RATIO:
        return {**base, "status": "not_detected"}
    # segments = sequence_to_segments(raw_seq, mode)
    segments = sequence_to_segments(raw_seq, MODE)
    if not segments:
        return {**base, "status": "no_segment"}
    results, diag, per_segment = predict_segments(models, segments, class_names, top_k=5)
    return {
        **base, "status": "ok" if diag["is_confident"] else "unknown",
        "results": results, "diag": diag, "per_segment": per_segment,
    }


def render_result(res, mode_label_frames="Frame"):
    """Tampilkan hasil dari run_prediction (badge, peringatan, top-5, per segmen)."""
    status = res["status"]
    extra_caption = (
        f"Rasio deteksi tangan: {res['detection_ratio']*100:.0f}% "
        f"| {mode_label_frames}: {res['n_frames']}"
    )
    col_res1, col_res2 = st.columns([1, 1])
    with col_res1:
        if res.get("annotated") is not None:
            st.image(cv2.cvtColor(res["annotated"], cv2.COLOR_BGR2RGB),
                     caption="Frame dengan landmark tangan")

    if status == "not_detected":
        with col_res2:
            render_badge_card("Tidak Terdeteksi", extra_caption=extra_caption)
        st.warning(
            "Tangan tidak terdeteksi (atau terlalu jarang terdeteksi). Pastikan tangan "
            "sepenuhnya terlihat, pencahayaan cukup, lalu coba lagi."
        )
        return
    if status == "no_segment":
        with col_res2:
            render_badge_card("Tidak Terdeteksi", extra_caption=extra_caption)
        st.warning("Gerakan tidak dapat dipotong menjadi segmen yang valid. Coba rekam ulang.")
        return

    diag, results = res["diag"], res["results"]
    is_ok = status == "ok"
    badge_label = results[0][0] if is_ok else "Isyarat Tidak Dikenali"
    with col_res2:
        render_badge_card(badge_label, confidence=diag["confidence"], extra_caption=extra_caption)
    render_diagnostics_caption(diag)

    if not is_ok:
        st.warning(
            "Gerakan ini tidak cukup meyakinkan cocok dengan salah satu dari 17 kosakata yang "
            "dikenali. Berikut kemungkinan terdekat (belum tentu benar):"
        )
    elif results[0][0] in KATA_SULIT:
        st.info(
            "Catatan: Buah Zakar, Ereksi, dan Penis memiliki gerakan yang sangat mirip dan "
            "paling sering tertukar pada evaluasi model (F1 ≈ 0,47). Periksa juga kandidat lain di bawah."
        )
    render_topk_list(results)


# ════════════════════════════════════════════════════════════════
# SIDEBAR NAVIGASI
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<div class="sibi-sidebar-title">🤟 Kamus SIBI</div>', unsafe_allow_html=True)
    page = option_menu(
        menu_title=None,
        options=["Home", "Petunjuk", "Prediksi", "Tentang Model"],
        icons=["house", "info-circle", "camera-video", "bar-chart-line"],
        default_index=0,
        styles={
            "container": {"padding": "0", "background-color": "#2b3542"},
            "icon": {"color": "#c7ccd4", "font-size": "16px"},
            "nav-link": {
                "font-size": "15px", "color": "#e4e7eb", "text-align": "left",
                "margin": "2px 0", "padding": "10px 16px", "border-radius": "0px",
                "--hover-color": "#232b36",
            },
            "nav-link-selected": {"background-color": "#1e88e5", "color": "white", "font-weight": "600"},
        },
    )

CLASS_LIST = get_class_names(WEIGHTS_DIR)

# ════════════════════════════════════════════════════════════════
# HALAMAN: HOME
# ════════════════════════════════════════════════════════════════
if page == "Home":
    render_topbar("Home", "Beranda")
    st.markdown("""
        <div class="sibi-card">
        <h3 style="margin-top:0;">Selamat datang di Kamus SIBI — Prediksi Isyarat</h3>
        <p>Aplikasi ini mengenali kosakata Bahasa Isyarat Indonesia (SIBI) bertema kesehatan
        reproduksi dari gerakan tangan menggunakan model <b>Transformer Encoder</b> yang dilatih
        pada koordinat 2D kedua tangan hasil ekstraksi MediaPipe Hands.
        Aplikasi mendukung dua mode input: unggah video dan webcam langsung.</p>
        </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Akurasi Model (rata-rata 5-fold)", f"{MODEL_INFO['avg_accuracy']*100:.1f}%")
    col2.metric("F1-Score Macro", f"{MODEL_INFO['avg_f1']*100:.1f}%")
    col3.metric("Jumlah Kosakata", MODEL_INFO["jumlah_kelas"])
    st.caption("Rata-rata 5-fold × 3 seed, subject-independent (subjek uji tidak ada di data latih).")

    section_header("Daftar Kosakata yang Dikenali")
    cols = st.columns(4)
    for i, name in enumerate(CLASS_LIST):
        cols[i % 4].markdown(f"- {name}")

# ════════════════════════════════════════════════════════════════
# HALAMAN: PETUNJUK
# ════════════════════════════════════════════════════════════════
elif page == "Petunjuk":
    render_topbar("Petunjuk Penggunaan", "Home / Petunjuk")
    section_header("Cara Menggunakan Aplikasi")
    st.markdown("""
        <div class="sibi-card">
        <ol>
        <li>Buka menu <b>Prediksi</b> di sidebar.</li>
        <li>Pilih tab <b>Upload Video</b> atau <b>Webcam</b>.</li>
        <li>Untuk upload video: pilih file berformat MP4/MOV/AVI berisi satu gerakan isyarat, lalu klik <b>Prediksi Video Ini</b>.</li>
        <li>Untuk webcam: klik <b>START</b> di bawah video, izinkan akses kamera, lakukan
            gerakan isyarat, lalu klik <b>STOP</b> — prediksi otomatis muncul.</li>
        <li>Sistem akan menampilkan kosakata hasil prediksi beserta tingkat keyakinan (confidence).</li>
        </ol>
        </div>
        <div class="sibi-card">
        <h4 style="margin-top:0;">Tips agar prediksi lebih akurat</h4>
        <ul>
        <li>Pastikan pencahayaan cukup terang dan latar belakang tidak terlalu ramai.</li>
        <li>Posisikan kedua tangan sepenuhnya terlihat dalam bingkai kamera.</li>
        <li>Lakukan gerakan dengan tempo wajar, tidak terlalu cepat, dan jangan terlalu banyak
            jeda diam di awal atau akhir.</li>
        <li>Jika hasil deteksi tangan rendah (lihat "Rasio deteksi tangan"), coba ulangi rekaman
            dengan posisi tangan lebih jelas.</li>
        <li>Buah Zakar, Ereksi, dan Penis gerakannya sangat mirip sehingga paling sering tertukar;
            perhatikan daftar top-5.</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
# HALAMAN: PREDIKSI
# ════════════════════════════════════════════════════════════════
elif page == "Prediksi":
    render_topbar("Prediksi Isyarat", "Home / Prediksi")

    all_weight_files = discover_weight_files(WEIGHTS_DIR)
    if not all_weight_files:
        st.error(
            f"⚠️ Tidak ada file bobot (deploy_m4_seed*.weights.h5) di folder `{WEIGHTS_DIR}`. "
            "Letakkan file seperti `deploy_m4_seed42.weights.h5` (dan `deploy_meta.json`) hasil "
            "notebook NEW_deploy di folder tersebut."
        )
        st.stop()

    try:
        models = load_ensemble(tuple(all_weight_files))
    except Exception as e:
        st.error(
            "Gagal memuat bobot. Pastikan file berasal dari notebook NEW_deploy "
            "(arsitektur 1 blok, kd=74, 84 fitur × 30 frame). "
            f"Detail: {type(e).__name__}: {e}"
        )
        st.stop()

    st.session_state.setdefault("input_mode", "📁 Upload Video")
    input_mode = st.radio(
        "Mode input", ["📁 Upload Video", "📷 Webcam"],
        horizontal=True, label_visibility="collapsed", key="input_mode",
    )

    # ── MODE: UPLOAD VIDEO ───────────────────────────────────────
    if input_mode == "📁 Upload Video":
        section_header("Unggah Video Isyarat")
        video_file = st.file_uploader(
            "Pilih file video (MP4, MOV, AVI) berisi satu gerakan isyarat",
            type=["mp4", "mov", "avi"],
        )

        if video_file is not None:
            col_a, _ = st.columns([1, 1])
            with col_a:
                st.video(video_file)

            if st.button("🔍 Prediksi Video Ini", type="primary"):
                suffix = os.path.splitext(video_file.name)[1] or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(video_file.getvalue())
                    tmp_path = tmp.name
                try:
                    bar = st.progress(0.0, text="Mengekstrak landmark tangan...")
                    raw_seq, ratio, n_frames, annotated = extract_video_sequence(
                        tmp_path, progress_cb=lambda f: bar.progress(f, text="Mengekstrak landmark tangan..."))
                    bar.empty()
                finally:
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

                if raw_seq is None:
                    st.warning("Tidak ada frame yang berhasil dibaca dari video ini.")
                else:
                    with st.spinner("Menjalankan prediksi..."):
                        res = run_prediction(raw_seq, MODE, models, CLASS_LIST, n_frames, ratio, annotated)
                    render_result(res, mode_label_frames="Frame asli")

    # ── MODE: WEBCAM ─────────────────────────────────────────────
    elif input_mode == "📷 Webcam":
        section_header("Prediksi via Webcam")
        st.markdown(
            '<p class="sibi-caption">Klik <b>START</b> di bawah video, izinkan akses kamera, lalu '
            'lakukan gerakan isyarat (kotak hijau & tulisan di video menandakan tangan sudah '
            'terdeteksi). Klik <b>STOP</b> saat selesai — prediksi otomatis muncul begitu kamera '
            'berhenti.</p>',
            unsafe_allow_html=True,
        )
        buffer_len = WEBCAM_BUFFER_SECONDS * WEBCAM_APPROX_FPS  # fixed, tidak ada opsi

        st.session_state.setdefault("cam_was_playing", False)
        st.session_state.setdefault("cam_processor_ref", None)
        st.session_state.setdefault("webcam_result", None)

        # ── Video processor: ekstrak landmark, status deteksi per frame ────
        class HandBufferProcessor:
            def __init__(self):
                self.lock = threading.Lock()
                self.feature_buffer = collections.deque(maxlen=buffer_len)
                self.detected_buffer = collections.deque(maxlen=buffer_len)
                self.last_annotated = None
                self._hands_model = make_live_hands_model()

            def recv(self, frame):
                img = frame.to_ndarray(format="bgr24")
                feat, detected, annotated = extract_and_annotate(
                    img, self._hands_model, draw=True
                )
                with self.lock:
                    self.feature_buffer.append(feat)
                    self.detected_buffer.append(detected)
                    self.last_annotated = annotated
                return av.VideoFrame.from_ndarray(annotated, format="bgr24")

        # UNTUK CLOUD TAMBAH INIIIIIIIII!!!!!!
        ctx = webrtc_streamer(
            key="sibi-webcam",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration={"iceServers": get_ice_servers()},  # ← TAMBAHKAN BARIS INI
            video_processor_factory=HandBufferProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

        was_playing = st.session_state.cam_was_playing
        now_playing = ctx.state.playing

        # Sesi baru dimulai (user klik START) -> bersihkan hasil lama
        if now_playing and not was_playing:
            st.session_state.webcam_result = None

        # Simpan referensi processor SELAGI kamera masih aktif. WAJIB:
        # begitu STOP diklik, library ini langsung melepas ctx.video_processor
        # (di dalam pemanggilan webrtc_streamer() itu sendiri) sebelum kode
        # kita sempat membaca buffer-nya — jadi harus disimpan lebih dulu.
        if now_playing and ctx.video_processor is not None:
            st.session_state.cam_processor_ref = ctx.video_processor

        # User baru saja klik STOP -> jalankan prediksi otomatis
        if was_playing and not now_playing:
            proc = st.session_state.cam_processor_ref
            if proc is None:
                st.session_state.webcam_result = {
                    "status": "not_detected", "n_frames": 0,
                    "detection_ratio": 0.0, "annotated": None,
                }
            else:
                with proc.lock:
                    raw_seq = np.array(list(proc.feature_buffer), dtype=np.float32)
                    detected_list = list(proc.detected_buffer)
                    last_annotated = proc.last_annotated

                n_frames = len(detected_list)
                detection_ratio = (sum(detected_list) / n_frames) if n_frames else 0.0
                with st.spinner("Menjalankan prediksi..."):
                    st.session_state.webcam_result = run_prediction(
                        raw_seq, MODE, models, CLASS_LIST,
                        n_frames, detection_ratio, last_annotated,
                    )
            st.session_state.cam_processor_ref = None

        st.session_state.cam_was_playing = now_playing

        # ── Tampilkan hasil prediksi terakhir ──────────────────────
        res = st.session_state.webcam_result
        if res is not None:
            render_result(res, mode_label_frames="Frame di buffer")

        st.caption(
            "Catatan: koneksi webcam menggunakan WebRTC dan server STUN publik. "
            "Pada beberapa jaringan kantor/kampus dengan firewall ketat, koneksi kamera "
            "bisa gagal — gunakan mode Upload Video sebagai alternatif."
        )

# ════════════════════════════════════════════════════════════════
# HALAMAN: TENTANG MODEL
# ════════════════════════════════════════════════════════════════
elif page == "Tentang Model":
    render_topbar("Tentang Model", "Home / Tentang Model")
    meta = load_meta(WEIGHTS_DIR)
    n_files = len(discover_weight_files(WEIGHTS_DIR))

    section_header("Ringkasan Arsitektur")
    st.markdown(f"""
        <div class="sibi-card">
        <ul>
        <li><b>Arsitektur</b>: {MODEL_INFO['arsitektur']} — 1 attention block, 2 heads,
            key_dim=74, Learned Positional Encoding, FFN berdimensi 84, Global Average Pooling,
            keluaran softmax 17 kelas ({MODEL_INFO['n_parameter']:,} parameter).</li>
        <li><b>Input</b>: sekuens {MODEL_INFO['seq_len']} frame × {MODEL_INFO['feature_dim']}
            fitur (koordinat x,y dari 21 landmark MediaPipe Hands × 2 tangan, urutan [kanan | kiri]).</li>
        <li><b>Loss function</b>: Categorical Cross-Entropy.</li>
        <li><b>Optimizer</b>: Adam (LR 0,001) dengan Cosine Annealing Warm Restarts (T₀=10), batch 32.</li>
        <li><b>Dropout</b>: 0,0 (regularisasi lewat augmentasi data).</li>
        <li><b>Augmentasi data (M4)</b>: noise Gaussian statis (σ=0,005) pada koordinat
            ternormalisasi, hanya pada landmark yang terdeteksi (landmark hilang tetap 0);
            1 salinan bersih + 2 salinan ber-noise, dibuat sekali sebelum training.
            Tidak ada augmentasi saat inferensi.</li>
        <li><b>Validasi</b>: 5-fold cross-validation subject-independent (30 subjek) × 3 seed (42, 7, 123).</li>
        <li><b>Model deploy</b>: dilatih ulang pada seluruh 1020 sekuens (30 subjek)
            dengan jumlah epoch tetap{f" ({meta['n_epochs']} epoch)" if meta.get("n_epochs") else ""}
            dan konfigurasi yang dibekukan dari hasil CV. File bobot terdeteksi: {n_files}.</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)

    section_header("Hasil Evaluasi (rata-rata 5-fold × 3 seed, 17 kelas)")
    col1, col2, col3 = st.columns(3)
    col1.metric("F1-Score Macro (17 kelas)", f"{MODEL_INFO['avg_f1']*100:.2f}%")
    col2.metric("Akurasi", f"{MODEL_INFO['avg_accuracy']*100:.2f}%")
    col3.metric("Gap F1 (latih − uji)", f"{MODEL_INFO['gap_f1']:.4f}")
    col4, col5, _ = st.columns(3)
    col4.metric("F1 (14 kelas tanpa 3 kelas sulit)", f"{MODEL_INFO['f1_14']*100:.2f}%")
    col5.metric("F1 (3 kelas sulit)", f"{MODEL_INFO['f1_3']*100:.2f}%")
    st.caption(
        f"Std F1-17 antar seed = {MODEL_INFO['std_f1']:.4f} (n = 3, kasar). Tiga kelas sulit: "
        f"{', '.join(KATA_SULIT)} — gerakannya sangat mirip dan saling tertukar. "
        "Gap F1 = F1 data latih dikurangi F1 data uji (indikator overfitting)."
    )

    section_header("Pipeline Ekstraksi Fitur")
    st.markdown("""
        <div class="sibi-card">
        <ol>
        <li>Ekstraksi landmark tangan 2D (MediaPipe Hands, 21 titik × 2 tangan; tangan tak terdeteksi = 0).</li>
        <li>Pemangkasan frame idle berdasarkan energi gerak (ambang 0,15, smoothing 5, padding 3).</li>
        <li>Resampling temporal ke 30 frame (nearest-neighbor).</li>
        <li>Normalisasi spasial B0: pusat dan rentang per sumbu dari landmark terdeteksi
            dalam satu sekuens; landmark hilang tetap 0.</li>
        <li>Prediksi per segmen, lalu probabilitas dirata-rata antar segmen
            (dan antar file bobot bila lebih dari satu).</li>
        </ol>
        </div>
    """, unsafe_allow_html=True)
