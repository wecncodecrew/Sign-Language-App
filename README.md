# Sign Language Recognition

Real-time sign language recognition from a webcam. Hand landmarks are detected with **MediaPipe**, turned into normalized feature vectors, and classified by a **TensorFlow LSTM** model. Point your camera at your hands and the app reads the sign you're making — live.

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white">
  <img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-2.16-FF6F00?logo=tensorflow&logoColor=white">
  <img alt="MediaPipe" src="https://img.shields.io/badge/MediaPipe-0.10-00897B?logo=google&logoColor=white">
  <img alt="Platform" src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey">
  <img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-green">
</p>

---

## Features

- **Real-time recognition** — continuous webcam inference with a sliding-window classifier and a voting filter so one gesture produces one clean result.
- **Motion-aware** — an LSTM over 30-frame (1-second) sequences recognizes *dynamic* signs (e.g. waving "Hello"), not just static poses.
- **Robust normalization** — landmarks are centered on the wrist and scaled by palm width, so recognition is invariant to where your hand is in the frame and how far it is from the camera.
- **Built-in data collection** — a guided webcam tool for recording your own labeled training sequences.
- **Portable training** — train in the cloud (Google Colab), run locally; only model *weights* are transferred, avoiding TensorFlow/Keras version coupling.

## Supported Signs

| Static (alphabet) | Dynamic (words)         | Special                     |
|-------------------|-------------------------|-----------------------------|
| A, B, C, D, E     | Hello, ThankYou, Please | `_Neutral` (resting/no sign) |

*Phase 1 covers these 8 signs (hands only). See the [Roadmap](#roadmap).*

## How It Works

```
Webcam frame
   │
   ▼
MediaPipe Holistic ──► hand landmarks (21 points × 2 hands)
   │
   ▼
Normalize ──► center on wrist, scale by palm width ──► 126-dim feature vector
   │
   ▼
Rolling buffer ──► last 30 frames (1 second)
   │
   ▼
LSTM model ──► softmax over signs ──► confidence filter + voting ──► result
```

During recognition the model runs on a **sliding 30-frame window** every few frames. Each prediction is a "vote"; a sign is only shown once several consecutive votes agree on the same confident, non-`_Neutral` sign — which filters out the noisy, flickering predictions that occur mid-gesture.

## Requirements

- Python 3.10+
- A webcam
- See [`requirements.txt`](requirements.txt) for pinned dependencies (NumPy, OpenCV, MediaPipe, TensorFlow-CPU, Matplotlib).

> **Note:** TensorFlow is pinned to the 2.16 line because MediaPipe and newer TensorFlow have conflicting `protobuf` requirements. Don't upgrade TensorFlow without checking `requirements.txt`.

## Installation

```bash
git clone https://github.com/Wecncode/Sign-Language-App.git
cd Sign-Language-App

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

For a detailed, beginner-friendly walkthrough (including troubleshooting), see **[SETUP_GUIDE.md](SETUP_GUIDE.md)**.

## Usage

### Run real-time recognition

This is the main app. It needs the trained model files (`best_model.weights.h5` and `labels.pkl`) in the `models/` folder — see [Training](#training).

```bash
python -m src.recognize
```

| Key | Action                       |
|-----|------------------------------|
| `Q` | Quit                         |
| `C` | Clear buffer / reset state   |
| `D` | Toggle debug info panel      |
| `T` | Toggle top-3 probabilities   |

### Collect training data

```bash
python -m src.collect_data
```

| Key     | Action                     |
|---------|----------------------------|
| `SPACE` | Start/stop recording       |
| `N`     | Next sign                  |
| `P`     | Previous sign              |
| `R`     | Retry (delete last sample) |
| `0-9`   | Jump to sign by number     |
| `Q`     | Quit                       |

A 3-second countdown plays before each recording. Each recording captures 30 frames (1 second at 30 FPS) and saves a `.npy` sequence to `data/sequences/<sign_name>/`.

### Module self-tests

Each core module runs a standalone self-test (several open the webcam). Run them as modules from the project root:

```bash
python -m config                  # Print/verify configuration
python -m core.holistic_detector  # Test hand detection (webcam)
python -m core.landmark_extractor # Test feature extraction (webcam)
python -m core.frame_buffer       # Test frame buffering
python -m core.predictor          # Test model inference (needs model files)
python -m utils.preprocessing     # Test normalization
python -m utils.visualization     # Test UI overlay (webcam)
```

Press `Q` to quit any webcam test.

## Training

Training runs in **`train_model.ipynb` on Google Colab**, not as a local script. To avoid Keras-version coupling between Colab's TensorFlow and the locally pinned `tensorflow-cpu`, only model **weights** are transferred — the app rebuilds the identical architecture locally (`core/model.py`) and loads the weights.

End-to-end workflow:

1. **Collect** data locally: `python -m src.collect_data`
2. **Zip** the `data/sequences/` folder and upload it to Colab.
3. **Train** by running `train_model.ipynb` on Colab.
4. **Download** the two output files — `best_model.weights.h5` and `labels.pkl` — into your local `models/` folder.
5. **Recognize**: `python -m src.recognize`

> Don't have the model files? Ask the project lead for a pre-trained `best_model.weights.h5` + `labels.pkl`, or train your own with the steps above.

## Project Structure

```
config.py                # Central configuration (all tunable parameters)
core/
  holistic_detector.py   # MediaPipe wrapper with left/right hand-swap correction
  landmark_extractor.py  # Landmark extraction and normalization (→ 126-dim vector)
  frame_buffer.py        # Circular buffer for frame sequences + motion scoring
  model.py               # LSTM architecture (shared with the training notebook)
  predictor.py           # Model loading and inference
src/
  collect_data.py        # Data collection application
  recognize.py           # Real-time recognition application
utils/
  preprocessing.py       # Normalization and data augmentation
  visualization.py       # OpenCV drawing helpers
train_model.ipynb        # Training notebook (Google Colab)
data/sequences/          # Collected training data (.npy files, git-ignored)
models/                  # Trained weights + label mapping (git-ignored)
requirements.txt         # Python dependencies
```

## Configuration

All tunable parameters live in [`config.py`](config.py) — camera index/resolution, confidence thresholds, sequence length, the signs to collect, and the recognition voting parameters. Edit there rather than hunting for magic numbers in the code.

## Roadmap

- **Phase 1 — current:** hands only, 126 features, 8 signs.
- **Phase 2 — planned:** add facial-expression features (204 features total) via a `USE_FACE` flag.
- **Phase 3 — done:** real-time recognition app (`src/recognize.py`).

## Contributing

Issues and pull requests are welcome. If you change `normalize_hand_landmarks()` or the model architecture, note that **data collection, training, and inference must stay in sync** — see `CLAUDE.md` for the normalization and weights-transfer invariants.

## License

Licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.
