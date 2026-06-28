"""
=============================================================================
REAL-TIME SIGN RECOGNITION APPLICATION (Phase 3)
=============================================================================

This is the "inference" counterpart to collect_data.py. Instead of RECORDING
labelled sequences, it watches the webcam continuously and PREDICTS which sign
you are making, using the trained LSTM weights.

HOW IT WORKS (the short version):
---------------------------------
1. Read a webcam frame and mirror it (so it feels like a mirror).
2. Detect hands (MediaPipe) and turn them into a 126-dim feature vector.
3. Push that vector into a rolling FrameBuffer (the last ~2 seconds).
4. Every few frames, run the model on the most recent 30 frames -- a sliding
   1-second window. As you perform a sign, this window sweeps across the
   motion, which is the SAME kind of 1-second clip the model was trained on.
5. Collect a short "vote" of recent predictions. When several in a row agree on
   the same confident, non-_Neutral sign, show it, then go quiet for a brief
   cooldown so one gesture produces one result.


CONTROLS:
---------
    Q : Quit
    C : Clear the buffer / reset the state machine
    D : Toggle the debug info panel
    T : Toggle the top-3 probabilities list

RUN IT (from the project root, as a module):
    python -m src.recognize
=============================================================================
"""

import cv2
import numpy as np
import time
from collections import deque

# Import our own modules (same building blocks collect_data.py uses)
from config import Config
from core.holistic_detector import HolisticDetector
from core.landmark_extractor import LandmarkExtractor
from core.frame_buffer import FrameBuffer
from core.predictor import Predictor
from utils.visualization import (
    draw_landmarks,
    draw_info_panel,
    draw_instructions,
    draw_message,
)


class SignRecognizer:
    """
    Main application class for real-time sign recognition.

    Responsibilities:
    - Capture webcam frames
    - Detect hands and extract normalized features
    - Run the sliding-window prediction + voting logic
    - Draw the result and debug info on screen
    """

    def __init__(self):
        """
        Initialize the recognizer: load the model, open the webcam, and set up
        the state machine variables.
        """

        print("=" * 60)
        print("SIGN LANGUAGE RECOGNIZER")
        print("=" * 60)

        # =====================================================================
        # INITIALIZE COMPONENTS
        # =====================================================================
        print("\n🔧 Initializing components...")

        # MediaPipe detector (flip_hands=True pairs with the cv2.flip() below,
        # so left/right match the user's point of view in the mirrored image).
        self.detector = HolisticDetector()

        # Turns MediaPipe results into the 126-dim normalized feature vector.
        self.extractor = LandmarkExtractor(Config)

        # Rolling buffer of recent frames. BUFFER_SIZE (60) = ~2 seconds, which
        # is plenty to grab the last 30 frames to feed the model each time.
        self.buffer = FrameBuffer(
            size=Config.BUFFER_SIZE,
            features_per_frame=Config.FEATURES_PER_FRAME,
        )

        # =====================================================================
        # LOAD THE TRAINED MODEL
        # =====================================================================
        # Predictor() builds the architecture (core/model.py) and loads
        # models/best_model.weights.h5 + models/labels.pkl. It raises a clear
        # FileNotFoundError if either file is missing.
        print("\n🧠 Loading model...")
        self.predictor = Predictor()

        # Safety check: the loaded model must match the features/sequence shape
        # this app produces. Catch a mismatched model now, not mid-loop.
        if (self.predictor.sequence_length != Config.SEQUENCE_LENGTH or
                self.predictor.features_per_frame != Config.FEATURES_PER_FRAME):
            raise ValueError(
                f"Model expects input "
                f"({self.predictor.sequence_length}, {self.predictor.features_per_frame}) "
                f"but this app produces "
                f"({Config.SEQUENCE_LENGTH}, {Config.FEATURES_PER_FRAME}). "
                f"Retrain or check the model files."
            )

        # =====================================================================
        # WEBCAM SETUP
        # =====================================================================
        print("\n📷 Opening webcam...")
        self.cap = cv2.VideoCapture(Config.CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, Config.FPS)

        if not self.cap.isOpened():
            raise RuntimeError("Could not open webcam! Check if it's connected.")

        # =====================================================================
        # STATE MACHINE VARIABLES
        # =====================================================================

        # "READY"    = actively predicting on the sliding window.
        # "COOLDOWN" = we just emitted a sign; pause briefly so one gesture
        #              produces one result (no repeats).
        self.state = "READY"

        # Counts frames so we only run the model every PREDICTION_INTERVAL
        # frames (throttle to save CPU).
        self.frame_counter = 0

        # Rolling vote of the most recent predictions. We emit a sign only when
        # the last VOTE_CONSECUTIVE entries all agree. Each entry is a sign
        # name, or None for "not confident enough / _Neutral".
        self.votes = deque(maxlen=Config.VOTE_CONSECUTIVE)

        # Frames left to wait during COOLDOWN before going back to READY.
        self.cooldown_count = 0

        # The last EMITTED prediction (passed voting). Stored as
        # (label, confidence); shown on screen until it "fades".
        self.current_prediction = None
        self.prediction_display_until = 0.0  # timestamp when it fades away
        self.PREDICTION_HOLD_SECONDS = 3.0   # how long to keep showing a result

        # The most recent RAW prediction (label, confidence), shown in the debug
        # panel whether or not it was confident enough to count as a vote.
        self.last_pred = None

        # Top-3 (label, prob) list from the most recent prediction (debug view).
        self.top_k = []

        # Running list of recognized signs this session (for a small history line).
        self.history = []

        # UI toggles
        self.show_debug = Config.SHOW_DEBUG_INFO
        self.show_top_k = False

        # Transient on-screen message (e.g. "Show your hands").
        self.message = ""
        self.message_type = "info"
        self.message_time = 0.0

        # FPS calculation
        self.fps = 0.0
        self.prev_time = time.time()

        print("\n✅ Recognizer ready!")
        print(f"   Known signs: {self.predictor.get_class_names()}")
        print(f"   Press 'Q' to quit\n")

    # =========================================================================
    # SMALL HELPERS
    # =========================================================================

    def _show_message(self, text, msg_type="info", duration=1.5):
        """Show a temporary message on screen for `duration` seconds."""
        self.message = text
        self.message_type = msg_type
        self.message_time = time.time() + duration

    def _reset_state(self):
        """Reset the buffer and state machine (used by the 'C' key)."""
        self.buffer.clear()
        self.state = "READY"
        self.votes.clear()
        self.frame_counter = 0
        self.cooldown_count = 0
        self._show_message("Reset", "info", 1.0)

    # =========================================================================
    # CORE PIPELINE
    # =========================================================================

    def _process_frame(self, frame):
        """
        Detect hands and extract features for a single frame.

        Returns:
            results: MediaPipe detection results (used for drawing landmarks)
            features: (126,) feature vector, or None if no hand was detected
        """
        results = self.detector.detect(frame)

        if self.extractor.hands_detected(results):
            features = self.extractor.extract_and_normalize(results)
        else:
            features = None

        return results, features

    def _update_recognition(self, features):
        """
        The heart of the app: feed the buffer and run the sliding-window
        prediction + voting logic.

        Args:
            features: (126,) vector if a hand is present, else None.
        """

        # ---------------------------------------------------------------------
        # 1) Keep the rolling buffer moving every frame. If no hand is detected
        #    we still push zeros so the sliding window stays in sync with real
        #    time (a hand-less window predicts _Neutral, which never votes).
        # ---------------------------------------------------------------------
        if features is not None:
            self.buffer.add(features)
        else:
            self.buffer.add(np.zeros(Config.FEATURES_PER_FRAME, dtype=np.float32))

        # ---------------------------------------------------------------------
        # 2) COOLDOWN state: we just emitted a sign. Count down, do nothing
        #    else, so one gesture doesn't fire repeatedly.
        # ---------------------------------------------------------------------
        if self.state == "COOLDOWN":
            self.cooldown_count -= 1
            if self.cooldown_count <= 0:
                self.state = "READY"
                self.votes.clear()
            return

        # ---------------------------------------------------------------------
        # 3) READY state: predict on the sliding window.
        # ---------------------------------------------------------------------
        # Need a full 30-frame window before the model can run.
        if not self.buffer.is_ready(Config.SEQUENCE_LENGTH):
            return

        # Throttle: only run the model every PREDICTION_INTERVAL frames. The
        # result barely changes frame-to-frame, so this saves CPU.
        self.frame_counter += 1
        if self.frame_counter % Config.PREDICTION_INTERVAL != 0:
            return

        self._predict_and_vote()

    def _predict_and_vote(self):
        """
        Run the model on the most recent 30 frames, record the result as a
        "vote", and emit a sign once enough recent votes agree.

        A vote only counts toward emitting if the prediction is:
          - confident enough (>= Config.MIN_CONFIDENCE), and
          - a real sign (not in Config.IGNORE_CLASSES, e.g. "_Neutral").
        Anything else is recorded as None, which breaks an agreement streak.
        """
        # Grab exactly the window shape the model was trained on: (30, 126).
        sequence = self.buffer.get_last_n(Config.SEQUENCE_LENGTH)
        if sequence is None:
            return

        label, confidence, _ = self.predictor.predict(sequence)
        self.top_k = self.predictor.predict_top_k(sequence, k=3)
        self.last_pred = (label, confidence)  # for the debug panel

        # Decide whether this prediction is a usable vote.
        if confidence >= Config.MIN_CONFIDENCE and label not in Config.IGNORE_CLASSES:
            candidate = label
        else:
            candidate = None

        self.votes.append(candidate)

        # Emit only when the vote window is full AND every entry is the SAME
        # real sign. This filters out the noisy, flickering predictions that
        # occur mid-gesture and fires once the model has settled on one sign.
        if (len(self.votes) == self.votes.maxlen
                and candidate is not None
                and all(v == candidate for v in self.votes)):
            self._emit_prediction(candidate, confidence)

    def _emit_prediction(self, label, confidence):
        """Accept a voted sign: show it, log it, and enter cooldown."""
        self.current_prediction = (label, confidence)
        self.prediction_display_until = time.time() + self.PREDICTION_HOLD_SECONDS

        # Don't log the same sign twice in a row in the history line.
        if not self.history or self.history[-1] != label:
            self.history.append(label)

        # Go quiet briefly so one gesture yields exactly one result.
        self.state = "COOLDOWN"
        self.cooldown_count = Config.COOLDOWN_FRAMES
        self.votes.clear()

    # =========================================================================
    # DRAWING
    # =========================================================================

    def _draw_prediction(self, frame):
        """Draw the big current-sign result in the centre-top of the frame."""
        height, width = frame.shape[:2]

        # Has the last result "faded" (been on screen long enough)?
        if self.current_prediction is None or time.time() > self.prediction_display_until:
            return frame

        label, confidence = self.current_prediction
        text = f"{label}  ({confidence:.0%})"

        # Center the text horizontally near the top.
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 1.5
        thickness = 3
        (text_w, text_h), _ = cv2.getTextSize(text, font, scale, thickness)
        x = (width - text_w) // 2
        y = 70

        # Dark outline first (for readability over any background), then the
        # green text on top.
        cv2.putText(frame, text, (x, y), font, scale, (0, 0, 0), thickness + 3)
        cv2.putText(frame, text, (x, y), font, scale, Config.SUCCESS_COLOR, thickness)
        return frame

    def _draw_ui(self, frame, results):
        """Draw landmarks, the result, debug panel, history and instructions."""
        height, width = frame.shape[:2]

        # 1) Hand landmark skeleton.
        if Config.SHOW_LANDMARKS:
            frame = draw_landmarks(frame, results)

        # 2) The big current prediction.
        frame = self._draw_prediction(frame)

        # 3) Debug panel (toggle with 'D'): shows the recognizer internals.
        if self.show_debug:
            # Compact view of the vote window, e.g. "AAA_" (first letter of each
            # voted sign, '_' for a None / unconfident vote).
            votes_str = "".join("_" if v is None else v[0] for v in self.votes)
            last = (f"{self.last_pred[0]} {self.last_pred[1]:.0%}"
                    if self.last_pred else "-")
            info = {
                "State": self.state,
                "Last": last,
                "Votes": f"{votes_str:<{Config.VOTE_CONSECUTIVE}}",
                "Buffer": f"{len(self.buffer)}/{Config.SEQUENCE_LENGTH}",
                "FPS": f"{self.fps:.1f}",
            }
            frame = draw_info_panel(frame, info, position="top")

        # 4) Optional top-3 probabilities (toggle with 'T').
        if self.show_top_k and self.top_k:
            y = 150
            for rank, (label, prob) in enumerate(self.top_k, start=1):
                cv2.putText(
                    frame, f"{rank}. {label}: {prob:.0%}",
                    (width - 200, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (200, 200, 200), 1,
                )
                y += 25

        # 5) Small "recognized so far" history line near the bottom.
        if self.history:
            recent = " ".join(self.history[-8:])  # last 8 signs
            cv2.putText(
                frame, f"History: {recent}",
                (10, height - 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 0), 2,
            )

        # 6) Transient message (e.g. "Show your hands").
        if time.time() < self.message_time:
            frame = draw_message(frame, self.message, self.message_type)

        # 7) Controls reminder at the very bottom.
        frame = draw_instructions(
            frame,
            ["[Q] Quit | [C] Clear | [D] Debug | [T] Top-3"],
        )
        return frame

    # =========================================================================
    # INPUT
    # =========================================================================

    def _handle_input(self, key):
        """
        Handle a key press.

        Returns:
            bool: False if the app should quit, True to keep running.
        """
        if key == ord('q') or key == ord('Q'):
            return False
        elif key == ord('c') or key == ord('C'):
            self._reset_state()
        elif key == ord('d') or key == ord('D'):
            self.show_debug = not self.show_debug
        elif key == ord('t') or key == ord('T'):
            self.show_top_k = not self.show_top_k
        return True

    # =========================================================================
    # MAIN LOOP
    # =========================================================================

    def run(self):
        """Run the real-time recognition loop until the user quits."""

        print("=" * 60)
        print("Starting recognition... Press 'Q' to quit.")
        print("=" * 60 + "\n")

        try:
            while True:
                # --- read a frame ------------------------------------------
                ret, frame = self.cap.read()
                if not ret:
                    print("Error: Could not read frame!")
                    break

                # Mirror the image so it feels like a mirror. The detector is
                # configured (flip_hands=True) to match this flip.
                frame = cv2.flip(frame, 1)

                # --- FPS ----------------------------------------------------
                current_time = time.time()
                self.fps = 1 / max(current_time - self.prev_time, 0.001)
                self.prev_time = current_time

                # --- detect + extract --------------------------------------
                results, features = self._process_frame(frame)

                # --- run the sliding-window recognizer ---------------------
                self._update_recognition(features)

                # Gentle hint when there's nothing to work with.
                if features is None and self.state == "READY":
                    self._show_message("Show your hand(s)", "info", 0.2)

                # --- draw + display ----------------------------------------
                frame = self._draw_ui(frame, results)
                cv2.imshow("Sign Language Recognizer", frame)

                # --- input --------------------------------------------------
                key = cv2.waitKey(1) & 0xFF
                if not self._handle_input(key):
                    break

        finally:
            # --- cleanup ----------------------------------------------------
            self.cap.release()
            cv2.destroyAllWindows()
            self.detector.release()

            print("\n" + "=" * 60)
            print("SESSION SUMMARY")
            print("=" * 60)
            print(f"  Signs recognized: {len(self.history)}")
            if self.history:
                print(f"  Sequence: {' '.join(self.history)}")
            print("=" * 60)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main():
    """Create and run the recognizer, with friendly error handling."""
    try:
        recognizer = SignRecognizer()
        recognizer.run()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
    except FileNotFoundError as e:
        # Most common first-run problem: model files not downloaded yet.
        print(f"\n\n❌ {e}")
    except Exception as e:
        print(f"\n\nError: {e}")
        raise


if __name__ == "__main__":
    main()
