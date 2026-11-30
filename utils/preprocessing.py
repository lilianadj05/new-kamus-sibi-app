"""
Pipeline preprocessing M4 — identik dengan NEW_deploy (sel 04, 05, 13):

  frame -> MediaPipe Hands -> vektor 84 (x,y; 21 landmark; [kanan | kiri]; hilang = 0)
        -> (opsional) split depan/samping lewat lembah energi gerak (40-60%)
        -> trim frame idle -> resample 30 frame -> normalisasi B0

Fungsi energi / trim / split / resample / B0 disalin APA ADANYA dari notebook.
"""
import math

import cv2
import numpy as np

from utils.constants import (
    HS, MIN_FRAMES, N_COORD, SEQ_LEN,
    MP_MAX_HANDS, MP_MIN_DETECTION_CONF, MP_MIN_TRACKING_CONF,
)

# ════════════════════════════════════════════════════════════════
# FUNGSI INTI (salinan notebook — jangan diubah)
# ════════════════════════════════════════════════════════════════

def compute_motion_energy(seq_xy, hand_slices):
    if seq_xy.shape[0] < 2:
        return np.zeros(seq_xy.shape[0], dtype=np.float32)
    energy = np.zeros(seq_xy.shape[0], dtype=np.float32)
    for sl in hand_slices:
        block = seq_xy[:, sl]
        diffs = np.diff(block, axis=0)
        mag = np.linalg.norm(diffs.reshape(diffs.shape[0], -1, 2), axis=2)
        energy[1:] += mag.mean(axis=1)
    return energy


def trim_idle_frames(seq_xy, hand_slices, threshold_ratio=0.15, smooth_window=5,
                     padding=3, min_frames=MIN_FRAMES):
    T = seq_xy.shape[0]
    if T <= min_frames:
        return (0, T)
    energy = compute_motion_energy(seq_xy, hand_slices)
    if smooth_window > 1:
        energy_smooth = np.convolve(energy, np.ones(smooth_window) / smooth_window, mode="same")
    else:
        energy_smooth = energy
    max_e = energy_smooth.max()
    if max_e <= 1e-8:
        return (0, T)
    active_idx = np.where(energy_smooth > threshold_ratio * max_e)[0]
    if len(active_idx) == 0:
        return (0, T)
    start = max(0, int(active_idx[0]) - padding)
    end = min(T, int(active_idx[-1]) + padding + 1)
    if (end - start) < min_frames:
        return (0, T)
    return (start, end)


def split_ranges(seq_xy, hand_slices):
    """Return (rentang_depan, rentang_samping) sebagai (start, end) frame absolut atau None."""
    T = seq_xy.shape[0]
    energy = compute_motion_energy(seq_xy, hand_slices)
    energy_smooth = np.convolve(energy, np.ones(11) / 11, mode="same")
    start_search, end_search = int(0.40 * T), int(0.60 * T)
    if start_search >= end_search or T < 60:
        return trim_idle_frames(seq_xy, hand_slices), None
    valley = start_search + int(np.argmin(energy_smooth[start_search:end_search]))
    fa, fb = trim_idle_frames(seq_xy[:valley], hand_slices)
    sa, sb = trim_idle_frames(seq_xy[valley:], hand_slices)
    front = (fa, fb) if (fb - fa) >= MIN_FRAMES else None
    side = (valley + sa, valley + sb) if (sb - sa) >= MIN_FRAMES else None
    return front, side


def temporal_normalize(seq, dim, target_len):
    T = seq.shape[0]
    if T == 0:
        return np.zeros((target_len, dim), dtype=np.float32)
    idx = [min(int(math.floor(i * T / target_len)), T - 1) for i in range(target_len)]
    return seq[idx].astype(np.float32)


def hands_spatial(seq, ncoord=2):
    """B0 (statistik dari elemen != 0): pusat dan rentang per sumbu dari landmark terdeteksi;
    landmark hilang tetap tepat 0."""
    mask = seq != 0.0
    out = seq.copy()
    stats_ = []
    for a in range(ncoord):
        v = seq[:, a::ncoord][mask[:, a::ncoord]]
        if len(v) == 0:
            return seq
        r = float(v.max() - v.min())
        stats_.append((float(v.mean()), r if r > 1e-6 else 1.0))
    for a, (m, s) in enumerate(stats_):
        out[:, a::ncoord] = (out[:, a::ncoord] - m) / s
    return (out * mask).astype(np.float32)


# ════════════════════════════════════════════════════════════════
# SEKUENS MENTAH (T, 84) -> SEGMEN SIAP MODEL
# ════════════════════════════════════════════════════════════════

MODE_DUA = "dua"      # dua eksekusi: depan lalu samping (seperti data latih)
MODE_SATU = "satu"    # satu gerakan saja


def segment_to_input(seg):
    """Segmen mentah (T,84) -> input model (30, 84): resample 30 frame lalu B0."""
    return hands_spatial(temporal_normalize(seg, N_COORD, SEQ_LEN), 2)


def sequence_to_segments(raw_seq, mode=MODE_DUA):
    """
    raw_seq : array (T, 84) koordinat 2D mentah (x,y MediaPipe; hilang = 0; [kanan | kiri]).
    mode    : MODE_DUA  -> split depan/samping persis seperti training (prediksi_dari_landmark)
              MODE_SATU -> seluruh klip dianggap satu gerakan: trim idle -> resample -> B0
    Return list dict {sudut, frame, x} dengan x berbentuk (30, 84).
    """
    raw_seq = np.asarray(raw_seq, dtype=np.float32)
    if raw_seq.ndim != 2 or raw_seq.shape[0] == 0:
        return []
    if mode == MODE_SATU:
        ranges = [("gerakan", trim_idle_frames(raw_seq, HS))]
    else:
        front, side = split_ranges(raw_seq, HS)
        ranges = [("depan", front), ("samping", side)]
    out = []
    for name, rg in ranges:
        if rg is None:
            continue
        seg = raw_seq[rg[0]:rg[1]]
        out.append({"sudut": name, "frame": (int(rg[0]), int(rg[1])), "x": segment_to_input(seg)})
    return out


# ════════════════════════════════════════════════════════════════
# MEDIAPIPE HANDS (ekstraksi per frame)
# ════════════════════════════════════════════════════════════════

def _mp():
    import mediapipe as mp   # import malas: halaman non-prediksi tidak perlu memuat MediaPipe
    return mp


def make_hands_model():
    """Instans baru MediaPipe Hands (mode video) dengan konfigurasi yang sama dengan ekstraksi cache."""
    return _mp().solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=MP_MAX_HANDS,
        min_detection_confidence=MP_MIN_DETECTION_CONF,
        min_tracking_confidence=MP_MIN_TRACKING_CONF,
    )


make_live_hands_model = make_hands_model   # nama lama dipertahankan untuk webcam


def frame_to_feature(img_bgr, hands_model):
    """
    Satu frame BGR -> (vektor (84,), terdeteksi: bool, hasil MediaPipe).
    Label handedness MediaPipe dipakai langsung: 'Right' -> kolom 0-41, 'Left' -> 42-83.
    """
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    res = hands_model.process(rgb)
    feat = np.zeros(N_COORD, dtype=np.float32)
    detected = False
    if res.multi_hand_landmarks and res.multi_handedness:
        for lms, handed in zip(res.multi_hand_landmarks, res.multi_handedness):
            label = handed.classification[0].label
            block = 0 if label == "Right" else 1
            xy = np.array([[p.x, p.y] for p in lms.landmark], dtype=np.float32).reshape(-1)
            feat[block * 42:(block + 1) * 42] = xy
            detected = True
    return feat, detected, res


def annotate_frame(img_bgr, res, detected):
    """Gambar landmark + kotak hijau & status deteksi pada salinan frame."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    if detected and res is not None and res.multi_hand_landmarks:
        mp = _mp()
        xs, ys = [], []
        for lms in res.multi_hand_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(
                out, lms, mp.solutions.hands.HAND_CONNECTIONS)
            xs += [p.x for p in lms.landmark]
            ys += [p.y for p in lms.landmark]
        x0, x1 = int(max(0, min(xs)) * w) - 12, int(min(1, max(xs)) * w) + 12
        y0, y1 = int(max(0, min(ys)) * h) - 12, int(min(1, max(ys)) * h) + 12
        cv2.rectangle(out, (max(0, x0), max(0, y0)), (min(w - 1, x1), min(h - 1, y1)), (0, 200, 0), 2)
        cv2.putText(out, "Tangan Terdeteksi", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
    else:
        cv2.putText(out, "Tangan Tidak Terdeteksi", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return out


def extract_and_annotate(img_bgr, hands_model, draw=True):
    """Dipakai webcam: return (vektor (84,), terdeteksi, frame teranotasi)."""
    feat, detected, res = frame_to_feature(img_bgr, hands_model)
    annotated = annotate_frame(img_bgr, res, detected) if draw else img_bgr
    return feat, detected, annotated


def extract_video_sequence(video_path, progress_cb=None):
    """
    Baca video frame demi frame -> (raw_seq (T,84), detection_ratio, n_frame, frame_terakhir_teranotasi).
    Instans MediaPipe baru per video agar status tracking tidak bocor antarrekaman.
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    hands = make_hands_model()
    feats, flags, last_annot = [], [], None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            feat, det, res = frame_to_feature(frame, hands)
            feats.append(feat)
            flags.append(det)
            if det or last_annot is None:
                last_annot = annotate_frame(frame, res, det)
            if progress_cb and total and len(feats) % 20 == 0:
                progress_cb(min(len(feats) / total, 1.0))
    finally:
        cap.release()
        hands.close()
    if not feats:
        return None, 0.0, 0, None
    raw_seq = np.stack(feats).astype(np.float32)
    return raw_seq, float(np.mean(flags)), len(feats), last_annot
