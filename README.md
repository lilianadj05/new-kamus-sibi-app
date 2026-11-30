# Kamus SIBI — Prediksi Isyarat (Model M4)

Aplikasi web Streamlit untuk mengenali 17 kosakata SIBI (SRHR) dari video unggahan maupun webcam,
memakai **M4 final**: Transformer Encoder-Only 1 blok (kd=74, 2 head, 68.837 parameter) yang dilatih
pada koordinat 2D (x, y) 21 landmark × 2 tangan MediaPipe Hands (84 fitur × 30 frame), dengan augmentasi
noise Gaussian statis (σ=0,005, 2 salinan). Model deploy dilatih pada seluruh 30 subjek (notebook `NEW_deploy`).

## Struktur Proyek

```
kamus-sibi-app/
├── app.py                     # Aplikasi utama Streamlit
├── requirements.txt           # Dependency Python
├── packages.txt               # Dependency sistem (apt) untuk Streamlit Cloud
├── .streamlit/config.toml     # Tema aplikasi
├── models/
│   ├── weights/               # ← LETAKKAN deploy_m4_seed*.weights.h5 + deploy_meta.json DI SINI
│   └── README.md
└── utils/
    ├── constants.py           # Parameter pipeline, daftar kelas, ambang OOD, info performa
    ├── preprocessing.py       # MediaPipe → trim → resample 30 → B0 (salinan notebook)
    ├── model_utils.py         # Arsitektur M4 + loader bobot + prediksi/ensemble + cek OOD
    └── ui.py                  # Styling (warna & font Calibri)
```

## Langkah 1 — Siapkan File Bobot

Jalankan notebook `NEW_deploy`, lalu salin keluarannya ke `models/weights/`:

```
models/weights/deploy_m4_seed42.weights.h5
models/weights/deploy_meta.json
```

> **Jumlah epoch deploy.** Notebook `NEW_deploy` memakai `EPOCH_FALLBACK = 60` bila file
> `m4_3seed_per_run.csv` tidak ditemukan. Median epoch terbaik pada CV (`NEW_model_final`) adalah **6**, yang
> menurut aturan notebook dibulatkan ke kelipatan T0=10, yaitu **10 epoch**. Latih ulang dengan
> `EPOCHS_MANUAL = 10` (atau salin CSV-nya ke `WORK_DIR`) sebelum deploy.

## Langkah 2 — Jalankan Secara Lokal

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`. Mode webcam meminta izin kamera.

## Langkah 3 — Push ke GitHub

```bash
git init
git add .
git commit -m "Kamus SIBI - Prediksi Isyarat (M4 final)"
git branch -M main
git remote add origin https://github.com/<username>/<nama-repo>.git
git push -u origin main
```

File bobot M4 kecil (68.837 parameter, sekitar 330 KB per file), jadi Git LFS tidak diperlukan.

## Langkah 4 — Deploy ke Streamlit Community Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io), login dengan GitHub.
2. **New app** → pilih repository, branch `main`, file utama `app.py`.
3. **Deploy**. Build membaca `requirements.txt` dan `packages.txt` (3–7 menit).

## Format Rekaman

Aplikasi menganggap seluruh klip sebagai **satu gerakan isyarat** (trim idle → resample 30 frame → B0).
Unggah/rekam satu isyarat saja, tanpa mengulang depan dan samping.

## Mode Webcam

- Buffer **6 detik terakhir**; tombol START/STOP bawaan komponen webcam; prediksi otomatis saat STOP.
- Kotak hijau + tulisan "Tangan Terdeteksi" sebagai feedback langsung.
- Jika rasio frame dengan tangan terdeteksi di bawah `MIN_HAND_DETECTION_RATIO`, hasil = "Tidak Terdeteksi".
- Memakai WebRTC + STUN publik; di jaringan dengan firewall ketat gunakan Upload Video.

## Penolakan Input di Luar 17 Kosakata

Model closed-set (softmax selalu memilih satu dari 17 kelas). Sebuah prediksi diterima hanya bila
**confidence** ≥ `OOD_CONFIDENCE_THRESHOLD` dan **margin** (top-1 − top-2) ≥ `OOD_MARGIN_THRESHOLD`
(dan, bila ada >1 file bobot, **kesepakatan ensemble** ≥ `OOD_AGREEMENT_THRESHOLD`).
Nilai di `utils/constants.py` sama dengan deploy lama (0,35 / 0,12 / 0,6); sesuaikan bila perlu setelah mencoba isyarat di luar kosakata.

## Catatan Teknis

- Preprocessing disalin dari notebook (sel 04, 05, 13). Augmentasi hanya saat training; tidak ada di inferensi.
- MediaPipe Hands memakai konfigurasi ekstraksi cache: `static_image_mode=False`, 2 tangan,
  deteksi 0,7, tracking 0,5. Label handedness dipakai langsung: `Right` → kolom 0–41, `Left` → 42–83,
  tanpa flip horizontal. Bila hasil webcam terasa aneh, cek apakah kiri/kanan tertukar dibanding data latih.
- Angka performa di aplikasi = hasil model pada cross-validation 5-fold × 3 seed (F1-17 0,8177 ± 0,0045; akurasi 0,8186);
  model deploy dilatih ulang pada semua data dengan konfigurasi yang sama.
- Tiga kelas (Buah Zakar, Ereksi, Penis) saling tertukar (F1-3 ≈ 0,47); aplikasi menampilkan catatan khusus.
- Prediksi berjalan di CPU; model kecil sehingga inferensi sangat cepat. Ekstraksi MediaPipe yang
  mendominasi waktu proses video.
