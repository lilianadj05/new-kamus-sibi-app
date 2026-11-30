# Folder bobot model

Letakkan hasil notebook **NEW_deploy** (sel 12) di `models/weights/`:

```
models/weights/deploy_m4_seed42.weights.h5   # wajib (boleh lebih dari satu seed -> ensemble)
models/weights/deploy_meta.json              # disarankan (daftar kelas + jumlah epoch)
```

- Pola yang dikenali: `deploy_m4_seed*.weights.h5` (lihat `WEIGHT_FILE_PATTERN` di `utils/constants.py`).
- Bila ada beberapa file seed, probabilitas dirata-ratakan (ensemble).
- `deploy_meta.json` dipakai untuk urutan kelas (LabelEncoder) dan info epoch di halaman *Tentang Model*.
  Tanpa file ini aplikasi memakai daftar kelas bawaan di `utils/constants.py`.
- File `.keras` tidak dipakai (berisi layer Lambda); aplikasi membangun ulang arsitektur lalu memuat `.weights.h5`.
- **Jangan** campur dengan bobot Model 4 lama (164 fitur × 45 frame, 2 blok): arsitekturnya tidak kompatibel.
