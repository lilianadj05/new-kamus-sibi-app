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
    MODEL_INFO, WEIGHTS_DIR,
    WEBCAM_BUFFER_SECONDS, WEBCAM_APPROX_FPS,
    MIN_HAND_DETECTION_RATIO, PANDUAN_LINKS,
)
from utils.preprocessing import (
    MODE_SATU, sequence_to_segments,
    make_live_hands_model, extract_and_annotate, extract_video_sequence,
)
from utils.model_utils import (
    discover_weight_files, get_class_names, load_ensemble, predict_segments,
)
from utils.ui import inject_global_css, render_topbar, section_header

# ════════════════════════════════════════════════════════════════
# CLOUD: ICE/TURN server (Twilio) untuk WebRTC
# ════════════════════════════════════════════════════════════════
import logging
for name in ("streamlit_webrtc", "aiortc", "aioice"):
    logging.getLogger(name).setLevel(logging.DEBUG)

try:
    from twilio.rest import Client
except ImportError:
    Client = None

DEBUG_ICE = True   # True -> tampilkan daftar server ICE di halaman Webcam (untuk debug)
FALLBACK_ICE = [{"urls": ["stun:stun.l.google.com:19302"]}]


@st.cache_data(ttl=3000, show_spinner=False)
def _fetch_twilio_ice():
    """Ambil kredensial TURN dari Twilio. Exception tidak di-cache."""
    client = Client(
        st.secrets["TWILIO_API_KEY"],
        st.secrets["TWILIO_API_SECRET"],
        st.secrets["TWILIO_ACCOUNT_SID"],
    )
    token = client.tokens.create(ttl=3600)
    out = []
    for server in token.ice_servers:
        entry = {"urls": server["urls"]}
        if "username" in server:
            entry["username"] = server["username"]
            entry["credential"] = server["credential"]
        out.append(entry)
    return out


def get_ice_servers():
    if Client is None:
        logging.warning("Paket twilio tidak terpasang, memakai STUN saja")
        return FALLBACK_ICE
    try:
        return _fetch_twilio_ice()
    except Exception:
        logging.exception("Gagal mengambil TURN dari Twilio, memakai STUN saja")
        return FALLBACK_ICE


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
        **base, "status": "ok",   # tanpa penolakan keras; keyakinan rendah ditandai lewat diag["is_confident"]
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
    with col_res2:
        render_badge_card(results[0][0], confidence=diag["confidence"], extra_caption=extra_caption)
    render_diagnostics_caption(diag)

    if not diag["is_confident"]:
        st.warning(
            "Keyakinan model rendah. Hasil di atas belum tentu benar dan gerakan ini mungkin "
            "bukan salah satu dari 17 kosakata. Periksa kandidat lain di bawah."
        )
    render_topk_list(results)


# ════════════════════════════════════════════════════════════════
# SIDEBAR NAVIGASI
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    # st.markdown('<div class="sibi-sidebar-title">🤟 Kamus SIBI</div>', unsafe_allow_html=True)
    page = option_menu(
        menu_title=None,
        options=["Home", "Petunjuk", "Prediksi"],
        icons=["house", "info-circle", "camera-video"],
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
    render_topbar("Home")
    st.markdown("""
        <div class="sibi-card">
        <h3 style="margin-top:0;">Selamat datang di Sistem Deteksi SIBI</h3>
        <p>Aplikasi ini mengenali kosakata bahasa isyarat SIBI (Sistem Isyarat Bahasa Indonesia) bertema SRHR (Sexual and Reproductive Health and Rights) 
        dari gerakan tangan menggunakan model Transformer Encoder-only yang dilatih pada koordinat 2D kedua tangan hasil ekstraksi Mediapipe Hands.
        Aplikasi mendukung dua mode input: unggah video dan webcam langsung.</p>
        </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    col1.metric("F1-Score Macro", f"{MODEL_INFO['avg_f1']*100:.1f}%")
    col2.metric("Jumlah Kosakata", MODEL_INFO["jumlah_kelas"])
    st.caption("Rata-rata 5-fold × 3 seed, subject-independent (subjek uji tidak ada di data latih).")

    section_header("Daftar Kosakata yang Dikenali")
    cols = st.columns(4)
    for i, name in enumerate(CLASS_LIST):
        url = PANDUAN_LINKS.get(name, "")
        cols[i % 4].markdown(f"- [{name}]({url})" if url else f"- {name}")
    st.caption("Klik kosakata untuk membuka panduan gerakannya.")

# ════════════════════════════════════════════════════════════════
# HALAMAN: PETUNJUK
# ════════════════════════════════════════════════════════════════
elif page == "Petunjuk":
    render_topbar("Petunjuk Penggunaan")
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
        </ul>
        </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
# HALAMAN: PREDIKSI
# ════════════════════════════════════════════════════════════════
elif page == "Prediksi":
    render_topbar("Prediksi Isyarat")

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

        ice_servers = get_ice_servers()
        if DEBUG_ICE:
            st.caption(f"ICE: {[srv['urls'] for srv in ice_servers]}")

        import importlib.metadata as md
        st.caption({p: md.version(p) for p in ["aiortc", "aioice", "av", "streamlit-webrtc"]})


        ctx = webrtc_streamer(
            key="sibi-webcam",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration={"iceServers": ice_servers},
            video_processor_factory=HandBufferProcessor,
            media_stream_constraints={"video": True, "audio": False},
            video_html_attrs={
                "style": {"width": "100%", "max-width": "480px", "margin": "0"},
                "controls": False,
                "autoPlay": True,
            },
            async_processing=True,
        )
        if DEBUG_ICE:
            st.caption(f"state: playing={ctx.state.playing}, signalling={ctx.state.signalling}")

        # st.write("TES: tanpa prosesor")
        # webrtc_streamer(
        #     key="tes-polos",
        #     mode=WebRtcMode.SENDRECV,
        #     rtc_configuration={"iceServers": ice_servers},
        #     media_stream_constraints={"video": True, "audio": False},
        # )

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
            "Catatan: koneksi webcam menggunakan WebRTC dengan server TURN. "
            "Jika koneksi kamera gagal, gunakan mode Upload Video sebagai alternatif."
        )
