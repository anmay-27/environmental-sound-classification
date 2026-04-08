# 🎵 ESC-50 Audio Classifier — Gradio GUI

A local Gradio web app that classifies environmental sounds using three models:
**SVM** (traditional) · **CNN + MLP** · **CNN + BiLSTM**

---

## 📁 Project Structure

```
esc50_app/
├── app.py              ← Gradio UI (run this)
├── predict.py          ← Feature extraction + inference logic
├── export_models.py    ← Helper to export models from Colab
├── requirements.txt    ← Python dependencies
├── models/             ← Place your trained model files here
│   ├── svm_esc50.pkl
│   ├── scaler.pkl
│   ├── cnn_mlp_esc50.keras
│   └── cnn_bilstm_esc50.keras
└── examples/           ← Optional: drop sample .wav files here
    ├── dog_bark.wav
    ├── rain.wav
    └── siren.wav
```

---

## 🚀 Setup (Step-by-Step)

### Step 1 — Train models in Colab
Run the `ESC50_Audio_Classification.ipynb` notebook in Google Colab.
At the end of training, paste the export snippet from `export_models.py`
into a new cell to save all model files to your Google Drive.

### Step 2 — Download model files
Download these 4 files from your Google Drive (`ESC50_Results/models/`):
- `svm_esc50.pkl`
- `scaler.pkl`
- `cnn_mlp_esc50.keras`
- `cnn_bilstm_esc50.keras`

Place them inside the `models/` folder in this project.

### Step 3 — Set up Python environment in VS Code

```bash
# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 4 — Run the app

```bash
python app.py
```

Then open your browser at: **http://localhost:7860**

---

## 🎛️ Features

| Feature | Details |
|---|---|
| Audio upload | WAV, MP3, FLAC, OGG |
| Waveform display | Time-domain amplitude plot |
| Mel Spectrogram | 128-band log-mel visual |
| Multi-model prediction | Toggle SVM / CNN+MLP / CNN+BiLSTM |
| Top-5 confidence chart | Bar chart per selected model |
| Model agreement badge | Shows if models agree on class |
| 50 sound classes | Full ESC-50 taxonomy |

---

## 🔧 VS Code Tips

- Install the **Python** extension by Microsoft
- Install the **Pylance** extension for type hints
- Open the integrated terminal: `` Ctrl+` ``
- If you want to debug `app.py`, use **Run > Start Debugging**

---

## 📌 Notes

- Audio is trimmed/padded to exactly **5 seconds** at **22050 Hz** (matching training)
- If a model file is missing, the app skips it and still runs with available models
- Set `share=True` in `app.py` to generate a public Gradio URL for demos
