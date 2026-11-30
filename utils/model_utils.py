"""
Arsitektur M4 (A0 NEW_8: Transformer encoder-only 1 blok), loader bobot, dan prediksi + penolakan OOD.
Arsitektur disalin dari notebook NEW_deploy sel 08 — jumlah parameter harus 68.837.
"""
import glob
import json
import os

import numpy as np
import streamlit as st

from utils.constants import (
    CLASS_NAMES, META_FILENAME, MODEL_CFG, N_COORD, NUM_CLASSES, SEQ_LEN,
    OOD_AGREEMENT_THRESHOLD, OOD_CONFIDENCE_THRESHOLD, OOD_MARGIN_THRESHOLD,
    WEIGHT_FILE_PATTERN,
)


# ════════════════════════════════════════════════════════════════
# ARSITEKTUR
# ════════════════════════════════════════════════════════════════

def _define_layers():
    import tensorflow as tf

    class LearnedPositionalEncoding(tf.keras.layers.Layer):
        def __init__(self, max_len, d_model, **kwargs):
            super().__init__(**kwargs)
            self.max_len, self.d_model = max_len, d_model
            self.pos_emb = tf.keras.layers.Embedding(
                input_dim=max_len, output_dim=d_model, embeddings_initializer="glorot_uniform")

        def call(self, x):
            return x + self.pos_emb(tf.range(start=0, limit=self.max_len, delta=1))

        def get_config(self):
            cfg = super().get_config()
            cfg.update({"max_len": self.max_len, "d_model": self.d_model})
            return cfg

    return tf, LearnedPositionalEncoding


def build_transformer_model(feature_dim=N_COORD, seq_len=SEQ_LEN, kd=MODEL_CFG["kd"],
                            layers=MODEL_CFG["layers"], rate=MODEL_CFG["rate"],
                            num_heads=MODEL_CFG["num_heads"], num_classes=NUM_CLASSES):
    tf, LearnedPositionalEncoding = _define_layers()
    L = tf.keras.layers
    inp = tf.keras.Input(shape=(seq_len, feature_dim))
    x = L.Lambda(lambda t: t * tf.math.sqrt(tf.cast(feature_dim, tf.float32)))(inp)
    x = LearnedPositionalEncoding(max_len=seq_len, d_model=feature_dim)(x)
    for _ in range(layers):
        attn = L.MultiHeadAttention(num_heads=num_heads, key_dim=kd, dropout=rate)(x, x)
        attn = L.Dropout(rate)(attn)
        x = L.LayerNormalization(epsilon=1e-6)(L.Add()([x, attn]))
        ffn = L.Dense(feature_dim, activation="relu")(x)
        ffn = L.Dense(feature_dim, activation=None)(ffn)
        ffn = L.Dropout(rate)(ffn)
        x = L.LayerNormalization(epsilon=1e-6)(L.Add()([x, ffn]))
    x = L.GlobalAveragePooling1D()(x)
    x = L.Dropout(rate)(x)
    out = L.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out, name="transformer_encoder_only")


# ════════════════════════════════════════════════════════════════
# BOBOT & METADATA
# ════════════════════════════════════════════════════════════════

def discover_weight_files(weights_dir):
    return sorted(glob.glob(os.path.join(weights_dir, WEIGHT_FILE_PATTERN)))


def load_meta(weights_dir):
    """deploy_meta.json (opsional) — berisi daftar kelas urutan LabelEncoder & jumlah epoch deploy."""
    path = os.path.join(weights_dir, META_FILENAME)
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def get_class_names(weights_dir):
    classes = load_meta(weights_dir).get("classes")
    if classes and len(classes) == NUM_CLASSES:
        return [str(c) for c in classes]
    return list(CLASS_NAMES)


@st.cache_resource(show_spinner="Memuat model M4...")
def load_ensemble(weight_files):
    """Bangun arsitektur sekali per file bobot lalu muat bobotnya. Return list model Keras."""
    models = []
    for path in weight_files:
        m = build_transformer_model()
        m.load_weights(path)
        models.append(m)
    return models


# ════════════════════════════════════════════════════════════════
# PREDIKSI
# ════════════════════════════════════════════════════════════════

def _ensemble_probs(models, x):
    """x: (N, 30, 84) -> (probabilitas rata-rata (N,17), probabilitas per model (M,N,17))."""
    x = np.asarray(x, dtype=np.float32)
    per_model = np.stack([np.asarray(m(x, training=False)) for m in models])
    return per_model.mean(axis=0), per_model


def predict_segments(models, segments, class_names, top_k=5):
    """
    segments: list dict dari sequence_to_segments(). Setiap segmen diprediksi sendiri-sendiri;
    hasil akhir = rata-rata probabilitas antar segmen (depan & samping), lalu cek OOD.
    """
    x = np.stack([s["x"] for s in segments])
    probs_seg, per_model = _ensemble_probs(models, x)        # (S,17), (M,S,17)
    probs = probs_seg.mean(axis=0)                            # (17,)

    def top(p, k):
        order = np.argsort(p)[::-1][:k]
        return [(class_names[i], float(p[i])) for i in order]

    order = np.argsort(probs)[::-1]
    confidence = float(probs[order[0]])
    margin = float(probs[order[0]] - probs[order[1]])
    n_models = len(models)
    final_idx = int(order[0])
    # kesepakatan: proporsi (model x segmen) yang argmax-nya sama dengan hasil akhir
    agreement = float((per_model.argmax(axis=2) == final_idx).mean())

    is_confident = (confidence >= OOD_CONFIDENCE_THRESHOLD) and (margin >= OOD_MARGIN_THRESHOLD)
    if n_models > 1:
        is_confident = is_confident and (agreement >= OOD_AGREEMENT_THRESHOLD)

    diag = {
        "confidence": confidence, "margin": margin, "agreement": agreement,
        "n_models": n_models, "is_confident": bool(is_confident),
    }
    per_segment = [
        {"sudut": s["sudut"], "frame": s["frame"], "top": top(probs_seg[i], 3)}
        for i, s in enumerate(segments)
    ]
    return top(probs, top_k), diag, per_segment
