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
    "arsitektur": "Transformer Encoder-Only (1 blok)",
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
