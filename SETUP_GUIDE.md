# Setup Guide - Sign Language Recognition App

A step-by-step guide for downloading and running this project on your laptop.

## Prerequisites

Before you begin, make sure you have the following installed:

1. **Python 3.10 or higher** — Download from [python.org](https://www.python.org/downloads/)
   - During installation, check **"Add Python to PATH"**
   - To verify: open a terminal and run `python --version`

2. **Git** — Download from [git-scm.com](https://git-scm.com/downloads)
   - To verify: open a terminal and run `git --version`

3. **A webcam** — Built-in or external (required for data collection and testing)

## Step 1: Clone the Repository

Open a terminal (Command Prompt, PowerShell, or Git Bash on Windows; Terminal on Mac/Linux).

First, navigate to the folder where you want to download the project. For example:

```bash
cd D:\Projects
```

> Replace `D:\Projects` with whatever folder you prefer. On Mac/Linux it might look like `cd ~/Projects`.

Then clone the repository:

```bash
git clone https://github.com/Wecncode/Sign-Language-App.git
```

This creates a `Sign-Language-App` folder inside your chosen directory. Navigate into it:

```bash
cd Sign-Language-App
```

## Step 2: Create a Virtual Environment

A virtual environment keeps this project's packages separate from your system Python.

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**Mac / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

You should see `(.venv)` at the beginning of your terminal prompt. This means the virtual environment is active.

> **Note:** Every time you open a new terminal to work on this project, you need to activate the virtual environment again using the activate command above.

## Step 3: Install Dependencies

With the virtual environment activated, run:

```bash
pip install -r requirements.txt
```

This installs all required packages: NumPy, OpenCV, MediaPipe, TensorFlow, Matplotlib, etc.

## Step 4: Verify the Installation

Run the configuration test to make sure everything is working:

```bash
python -m config
```

You should see a printout of all configuration settings with no errors.

> Run module self-tests with `python -m <dotted.path>` from the project root (e.g. `python -m core.predictor`), not `python core/predictor.py`. The modules import `from config import Config`, which only resolves when the project root is on `sys.path`; the bare-script form fails with `ModuleNotFoundError: No module named 'config'`.

## Step 5: Test Your Webcam

Run the hand detection test to verify your webcam works with MediaPipe:

```bash
python -m core.holistic_detector
```

A window should open showing your webcam feed with hand detection. Hold up your hands and check that they are detected. Press **Q** to quit.

## Step 6: Obtain Model Files

The trained model files are **not included** in the repository due to their size. You need to obtain these files separately and place them in the `models/` folder:

```
models/
├── best_model.weights.h5    (trained LSTM weights, from the Colab notebook)
└── labels.pkl               (label mapping file)
```

> Ask your instructor or project lead for the model files or the link to download them.

If the `models/` folder doesn't exist, create it:

**Windows:**
```bash
mkdir models
```

**Mac / Linux:**
```bash
mkdir -p models
```

## Step 7: Run the Real-Time Recognizer

This is the main app. With the model files in place (Step 6), start live recognition:

```bash
python -m src.recognize
```

A window opens showing your webcam. Make a sign and hold it briefly; the recognized sign appears at the top of the screen.

### Keyboard Controls

| Key | Action                     |
|-----|----------------------------|
| `Q` | Quit                       |
| `C` | Clear buffer / reset state |
| `D` | Toggle debug info panel    |
| `T` | Toggle top-3 probabilities |

## Step 8: Collect Your Own Training Data (Optional)

If you want to train your own model, start by collecting labeled sequences:

```bash
python -m src.collect_data
```

### Keyboard Controls

| Key     | Action                     |
|---------|----------------------------|
| `SPACE` | Start/stop recording       |
| `N`     | Next sign                  |
| `P`     | Previous sign              |
| `R`     | Retry (delete last sample) |
| `0-9`   | Jump to sign by number     |
| `Q`     | Quit                       |

## Step 9: Train a Model (Optional)

Training runs on **Google Colab** using `train_model.ipynb`, not locally. Only the model
*weights* are transferred back, so your local TensorFlow version doesn't need to match Colab's.
The full loop:

1. Collect data with Step 8.
2. Zip the `data/sequences/` folder and upload it to Colab.
3. Run `train_model.ipynb` on Colab.
4. Download the outputs — `best_model.weights.h5` and `labels.pkl` — into your local `models/` folder.
5. Run the recognizer again (Step 7).

## Updating the Project

When new updates are pushed to the repository, you can download them while keeping your local changes.

**If you have no uncommitted changes:**
```bash
git pull --rebase
```

**If you have uncommitted work in progress:**
```bash
git stash
git pull --rebase
git stash pop
```

This saves your local changes temporarily, pulls the latest updates, then reapplies your changes on top.

**If you have already committed your changes locally:**
```bash
git pull --rebase
```

This places the new updates from the repository underneath your local commits, so your work stays on top. If there are conflicts (i.e., you and the repo changed the same lines), Git will ask you to resolve them. Open the conflicting files, fix the marked sections, then:

```bash
git add .
git rebase --continue
```

## Project Structure

```
Sign-Language-App/
├── config.py              # All settings and configuration
├── core/
│   ├── holistic_detector.py   # Hand detection (MediaPipe)
│   ├── landmark_extractor.py  # Feature extraction
│   ├── frame_buffer.py        # Frame sequence buffer
│   ├── model.py               # LSTM architecture (shared with notebook)
│   └── predictor.py           # Model inference
├── utils/
│   ├── preprocessing.py       # Normalization functions
│   └── visualization.py       # UI drawing functions
├── src/
│   ├── collect_data.py        # Data collection app
│   └── recognize.py           # Real-time recognition app
├── train_model.ipynb          # Training notebook (Google Colab)
├── data/sequences/            # Training data (created at runtime)
├── models/                    # Model files (not in repo)
├── requirements.txt           # Python dependencies
└── README.md
```

## Testing Individual Modules

Each module can be run independently to test it:

```bash
python -m core.holistic_detector    # Test hand detection (webcam)
python -m core.landmark_extractor   # Test feature extraction (webcam)
python -m core.frame_buffer         # Test frame buffering
python -m core.predictor            # Test model inference (needs model files)
python -m utils.preprocessing       # Test normalization
python -m utils.visualization       # Test UI overlay (webcam)
```

Press **Q** to quit any webcam test.

## Troubleshooting

### "python" is not recognized
- Make sure Python is added to your PATH. Reinstall Python and check "Add Python to PATH".
- On Mac/Linux, try `python3` instead of `python`.

### pip install fails with permission errors
- Make sure your virtual environment is activated (you should see `(.venv)` in your prompt).
- If still failing, try: `pip install --user -r requirements.txt`

### Webcam not opening
- Check that no other app is using your webcam (Zoom, Teams, etc.).
- If you have multiple cameras, change `CAMERA_INDEX` in `config.py` (try 1 or 2 instead of 0).

### MediaPipe not detecting hands
- Make sure you have good lighting.
- Keep your hands within the camera frame.
- Try lowering `MIN_DETECTION_CONFIDENCE` in `config.py` (e.g., from 0.7 to 0.5).

### ModuleNotFoundError
- Make sure your virtual environment is activated.
- Run `pip install -r requirements.txt` again.

### Model files not found
- You need to place `best_model.weights.h5` and `labels.pkl` in the `models/` folder.
- These files are not included in the repository (see Step 6).
