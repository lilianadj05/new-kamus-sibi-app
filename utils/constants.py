"""
Konstanta aplikasi Kamus SIBI — Model M4 (Transformer encoder 1 blok + noise Gaussian statis).
Semua nilai pipeline di bawah ini identik dengan notebook NEW_deploy / NEW_model_final.
"""
import os

# ── Path ──────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_DIR = os.path.join(BASE_DIR, "models", "weights")
META_FILENAME = "deploy_meta.json"                     # keluaran sel 12 notebook deploy
WEIGHT_FILE_PATTERN = "deploy_m4_seed*.weights.h5"     # keluaran sel 12 notebook deploy

# ── Pipeline & model (harus sama persis dengan training) ──────────
SEQ_LEN = 30            # jumlah frame setelah resample
MIN_FRAMES = 30         # ambang minimal segmen untuk trimming/split
N_COORD = 84            # 21 landmark x (x, y) x 2 tangan; urutan [kanan | kiri]
NUM_CLASSES = 17
HS = (slice(0, 42), slice(42, 84))    # blok tangan kanan | tangan kiri

MODEL_CFG = dict(kd=74, layers=1, rate=0.0, num_heads=2)

# ── MediaPipe Hands (sama dengan saat ekstraksi cache) ────────────
MP_MAX_HANDS = 2
MP_MIN_DETECTION_CONF = 0.7
MP_MIN_TRACKING_CONF = 0.5

# ── Daftar kelas ──────────────────────────────────────────────────
# Urutan = LabelEncoder (sorted string). Jika deploy_meta.json ada di folder bobot,
# daftar kelas dari file itu yang dipakai (lebih otoritatif daripada daftar ini).
CLASS_NAMES = [
    "AIDS", "Buah Zakar", "Dubur", "Ereksi", "Gairah", "Gonorrhoeae", "HIV",
    "Hamil", "Hormon", "IMS", "IUD", "Impoten", "Penis", "Rahim", "Seks",
    "Selaput Dara", "Vagina",
]

# ── Webcam ────────────────────────────────────────────────────────
WEBCAM_BUFFER_SECONDS = 6
WEBCAM_APPROX_FPS = 15
MIN_HAND_DETECTION_RATIO = 0.05  # di bawah ini = "Tidak Terdeteksi", model tidak dijalankan

# ── Penolakan input di luar kosakata (closed-set softmax) ─────────
# Nilai sama dengan deploy lama (confidence, margin, kesepakatan ensemble).
OOD_CONFIDENCE_THRESHOLD = 0.35   # probabilitas top-1 minimum
OOD_MARGIN_THRESHOLD = 0.12       # selisih top-1 vs top-2 minimum
OOD_AGREEMENT_THRESHOLD = 0.60    # proporsi model yang sepakat (hanya bila > 1 file bobot)

# ── Info untuk halaman Home / Tentang Model ───────────────────────
# Angka performa model = hasil cross-validation per subjek (NEW_model_final: 5 fold x 3 seed).
MODEL_INFO = {
    "arsitektur": "Transformer Encoder-Only",
    "seq_len": SEQ_LEN,
    "feature_dim": N_COORD,
    "jumlah_kelas": NUM_CLASSES,
    "n_parameter": 68_837,
    "avg_accuracy": 0.8186,
    "avg_f1": 0.8177,        # F1-17 (macro, 17 kelas)
    "std_f1": 0.0045,        # std antar seed (n=3)
    "f1_14": 0.8925,
    "f1_3": 0.4686,
    "gap_f1": 0.1240,        # F1 latih - F1 uji (indikator overfitting)
}

# Tiga kelas yang saling tertukar (F1-3)
KATA_SULIT = ["Buah Zakar", "Ereksi", "Penis"]

# ── Link panduan per kosakata (halaman Home) ──────────────────────
# Isi URL panduan tiap kata. Kunci HARUS sama persis dengan nama kelas di CLASS_NAMES.
# Kosakata dengan URL kosong ("") ditampilkan sebagai teks biasa (tidak bisa diklik).
PANDUAN_LINKS = {
    "AIDS": "https://drive.google.com/file/d/1QiMN7umyOUz8JajpatRibJxsyFYFkdsm/view?usp=sharing",
    "Buah Zakar": "https://drive.google.com/file/d/1hgjxOrsyEQC-v3RLWFIyTWNP1JK-A6xk/view?usp=sharing",
    "Dubur": "https://drive.google.com/file/d/146rqBdMcQVfDhcbS2cMoxTmU8CQ7BRoE/view?usp=drive_link",
    "Ereksi": "https://drive.google.com/file/d/1dBJ9Ss1RwaP3ikBByb7UzI4GxbepOLkX/view?usp=drive_link",
    "Gairah": "https://drive.google.com/file/d/1CcDUR8TR9awrbMx0WBWYgsLSKsSgbwyu/view?usp=drive_link",
    "Gonorrhoeae": "https://drive.google.com/file/d/1BVSdbpyptucojnqUtmp68s4HeXhTdmgW/view?usp=drive_link",
    "HIV": "https://drive.google.com/file/d/110t0cgtZvNYtgIReZAZM67pcP1B2AsAi/view?usp=drive_link",
    "Hamil": "https://drive.google.com/file/d/1Qr7vchagXPzA59lQ8wTXyGdBo21z1UoK/view?usp=drive_link",
    "Hormon": "https://drive.google.com/file/d/1CqaWHcDJDB0o4rgvOb8LTX7XiB9BPHxn/view?usp=drive_link",
    "IMS": "https://drive.google.com/file/d/1wmat3CHDkXAQUIAc2cM9jU3NS5yNil0_/view?usp=drive_link",
    "IUD": "https://drive.google.com/file/d/1zAA8obt7BCjhrZRHQb_LhV1DuOepyQEg/view?usp=drive_link",
    "Impoten": "https://drive.google.com/file/d/1e9X4PpZ3hAQpRulVKPiWE0hwOUyHHfn7/view?usp=drive_link",
    "Penis": "https://drive.google.com/file/d/1Cex-Jt4Deau-J0QtnvM4fM0knvYGCyaG/view?usp=drive_link",
    "Rahim": "https://drive.google.com/file/d/1W14tBC8xDf3lAjNmAmOCkvavN3zuQ5Gc/view?usp=drive_link",
    "Seks": "https://drive.google.com/file/d/1Cv2xAMxgs1PriL60Gdi667wDW3OQ6u1J/view?usp=drive_link",
    "Selaput Dara": "https://drive.google.com/file/d/12l9hqSUeFwgwUhaf7DtUtBpXz4ShKgoY/view?usp=drive_link",
    "Vagina": "https://drive.google.com/file/d/1q22lfj7DnFM2aL0W9dFY4G_vinjHaoh6/view?usp=drive_link",
}
