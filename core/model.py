"""
=============================================================================
MODEL ARCHITECTURE - Single Source of Truth for the LSTM Classifier
=============================================================================

This module defines the network architecture in ONE place so that training
(Google Colab notebook) and inference (this app) build an identical graph.

WHY THIS EXISTS:
----------------
We train on Colab (modern TensorFlow / numpy 2.x) but run the app locally on
an older, pinned stack (tensorflow-cpu 2.16.2 / numpy 1.26.4). A full ``.keras``
file saved by a newer Keras can fail to load in the older one. To avoid that
version coupling we only move *weights* between environments:

    Colab:  build_model(...) -> train -> save best_model.weights.h5
    Local:  build_model(...) -> load_weights("best_model.weights.h5")

Weight arrays are stable across Keras versions; the graph is rebuilt locally by
this same function, so only the layer structure has to match.

⚠️ INVARIANT:
-------------
The architecture in the training notebook MUST stay byte-for-byte equivalent to
``build_model()`` here. If you change layers/units here, update the notebook
(and vice versa) and retrain — otherwise ``load_weights`` will fail or, worse,
silently load into the wrong shapes.
=============================================================================
"""

from tensorflow import keras
from tensorflow.keras import layers

from config import Config


def build_model(num_classes,
                sequence_length=None,
                features_per_frame=None):
    """
    Build the (uncompiled-for-inference / compilable-for-training) LSTM model.

    Args:
        num_classes: Number of output classes (signs).
        sequence_length: Frames per sequence (default: Config.SEQUENCE_LENGTH = 30).
        features_per_frame: Features per frame (default: Config.FEATURES_PER_FRAME = 126).

    Returns:
        keras.Sequential model with input shape (sequence_length, features_per_frame)
        and a softmax output of size num_classes.
    """
    if sequence_length is None:
        sequence_length = Config.SEQUENCE_LENGTH
    if features_per_frame is None:
        features_per_frame = Config.FEATURES_PER_FRAME

    model = keras.Sequential([
        layers.Input(shape=(sequence_length, features_per_frame)),
        # Missing-hand frames are all zeros; Masking lets the LSTM skip them.
        layers.Masking(mask_value=0.0),
        # use_cudnn=False: missing-hand frames can be zero anywhere in a
        # sequence, producing non-right-padded masks that cuDNN rejects.
        layers.LSTM(64, return_sequences=True, use_cudnn=False),
        layers.Dropout(0.3),
        layers.LSTM(32, use_cudnn=False),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dense(num_classes, activation='softmax'),
    ])
    return model


# =============================================================================
# QUICK TEST
# =============================================================================
if __name__ == "__main__":
    m = build_model(num_classes=8)
    m.summary()
    print(f"\nInput shape:  {m.input_shape}")
    print(f"Output shape: {m.output_shape}")
