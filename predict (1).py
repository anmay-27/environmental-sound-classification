"""
predict.py — Inference helpers for ESC-50 Gradio app
Handles feature extraction + model loading + prediction
"""

import os
import pickle
import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")

# ── ESC-50 class list (alphabetical, matches training label_encoder) ──────────
ESC50_CLASSES = sorted([
    "airplane", "breathing", "brushing_teeth", "can_opening", "car_horn",
    "cat", "chainsaw", "chirping_birds", "church_bells", "clapping",
    "clock_alarm", "clock_tick", "coughing", "cow", "crackling_fire",
    "crickets", "crow", "crying_baby", "dog", "door_wood_creaks",
    "door_wood_knock", "drinking_sipping", "engine", "fireworks", "footsteps",
    "frog", "glass_breaking", "hand_saw", "helicopter", "hen",
    "insects", "keyboard_typing", "laughing", "mouse_click", "pig",
    "pouring_water", "rain", "rooster", "sea_waves", "sheep",
    "siren", "sneezing", "snoring", "thunderstorm", "toilet_flush",
    "train", "vacuum_cleaner", "washing_machine", "water_drops", "wind"
])

# ── Constants (must match training) ──────────────────────────────────────────
SR         = 22050
DURATION   = 5
N_MELS     = 128
N_FFT      = 2048
HOP_LENGTH = 512
IMG_SIZE   = 128

# ── Paths to saved model files ────────────────────────────────────────────────
MODELS_DIR  = os.path.join(os.path.dirname(__file__), "models")
CNN_MLP_PATH    = os.path.join(MODELS_DIR, "cnn_mlp_esc50.keras")
SVM_PATH        = os.path.join(MODELS_DIR, "svm_esc50.pkl")
SCALER_PATH     = os.path.join(MODELS_DIR, "scaler.pkl")


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────────────────────────────────────

def load_audio(filepath, sr=SR, duration=DURATION):
    """Load audio, pad/trim to fixed length."""
    y, _ = librosa.load(filepath, sr=sr, duration=duration)
    target = sr * duration
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)))
    else:
        y = y[:target]
    return y


def extract_flat_features(y, sr=SR):
    """MFCC + Chroma + Spectral Contrast + ZCR → flat vector (for SVM)."""
    mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    sc     = librosa.feature.spectral_contrast(y=y, sr=sr)
    zcr    = librosa.feature.zero_crossing_rate(y)
    return np.hstack([
        np.mean(mfcc,   axis=1), np.std(mfcc,   axis=1),
        np.mean(chroma, axis=1), np.std(chroma, axis=1),
        np.mean(sc,     axis=1),
        np.mean(zcr),            np.std(zcr)
    ])


def extract_mel_image(y, sr=SR, img_size=IMG_SIZE):
    """Mel Spectrogram → normalised (img_size × img_size) array (for CNN)."""
    from PIL import Image
    mel    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS,
                                             n_fft=N_FFT, hop_length=HOP_LENGTH)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    img    = Image.fromarray(mel_db).resize((img_size, img_size))
    arr    = np.array(img, dtype=np.float32)
    arr    = (arr - arr.min()) / (arr.max() - arr.min() + 1e-6)
    return arr


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_models():
    """
    Load all available trained models from the /models directory.
    Returns a dict: { model_name: model_object_or_dict }
    Missing model files are skipped with a warning.
    """
    loaded = {}

    # SVM + scaler
    if os.path.exists(SVM_PATH) and os.path.exists(SCALER_PATH):
        with open(SVM_PATH,    "rb") as f: svm    = pickle.load(f)
        with open(SCALER_PATH, "rb") as f: scaler = pickle.load(f)
        loaded["SVM (Traditional)"] = {"model": svm, "scaler": scaler, "type": "svm"}
        print("  ✅ SVM loaded")
    else:
        print(f"  ⚠️  SVM not found at {SVM_PATH} — skipping")

    # CNN + MLP
    if os.path.exists(CNN_MLP_PATH):
        import tensorflow as tf
        loaded["CNN + MLP"] = {
            "model": tf.keras.models.load_model(CNN_MLP_PATH),
            "type": "cnn"
        }
        print("  ✅ CNN+MLP loaded")
    else:
        print(f"  ⚠️  CNN+MLP not found at {CNN_MLP_PATH} — skipping")
    return loaded


# ─────────────────────────────────────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────────────────────────────────────

def predict_single(audio_path, model_info):
    """
    Run inference for one model.
    Returns: { prediction, confidence, top_probs }
    """
    y = load_audio(audio_path)

    if model_info["type"] == "svm":
        feat    = extract_flat_features(y).reshape(1, -1)
        feat_sc = model_info["scaler"].transform(feat)
        proba   = model_info["model"].predict_proba(feat_sc)[0]

    elif model_info["type"] == "cnn":
        mel = extract_mel_image(y)[np.newaxis, ..., np.newaxis]  # (1,128,128,1)
        proba = model_info["model"].predict(mel, verbose=0)[0]

    else:
        raise ValueError(f"Unknown model type: {model_info['type']}")

    pred_idx    = int(np.argmax(proba))
    pred_class  = ESC50_CLASSES[pred_idx]
    confidence  = float(proba[pred_idx])

    # Build top-5 probability dict
    top5_idx   = np.argsort(proba)[::-1][:5]
    top_probs  = {ESC50_CLASSES[i]: float(proba[i]) for i in top5_idx}

    return {
        "prediction": pred_class,
        "confidence": confidence,
        "top_probs":  top_probs
    }


def predict_all(audio_path, all_models, selected_model_names):
    """
    Run inference across all selected models.
    Returns: { model_name: predict_single result }
    """
    results = {}
    for name in selected_model_names:
        if name not in all_models:
            results[name] = {
                "prediction": "Model not loaded",
                "confidence": 0.0,
                "top_probs": {}
            }
            continue
        try:
            results[name] = predict_single(audio_path, all_models[name])
        except Exception as e:
            results[name] = {
                "prediction": f"Error: {str(e)[:60]}",
                "confidence": 0.0,
                "top_probs": {}
            }
    return results
