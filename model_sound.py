"""Classify the sound in an audio file with Google's YAMNet model."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

YAMNET_URL = "https://tfhub.dev/google/yamnet/1"
SAMPLE_RATE = 16000  # YAMNet expects 16 kHz mono audio

DIR_PATH = os.path.dirname(os.path.realpath(__file__))
DEFAULT_AUDIO = os.path.join(DIR_PATH, "samples", "clapping.wav")
DEFAULT_LABELS = os.path.join(DIR_PATH, "yamnet_class_map.csv")


def load_labels(csv_file: str) -> list[str]:
    """Return the human-readable class names, ordered by class index."""
    with open(csv_file, newline="", encoding="utf-8") as f:
        return [row["display_name"] for row in csv.DictReader(f)]


def load_audio(file_path: str) -> np.ndarray:
    """Load an audio file as a 16 kHz mono float32 waveform."""
    import librosa

    waveform, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
    return waveform


def load_model(url: str = YAMNET_URL) -> Any:
    """Download (or load from cache) the YAMNet model from TensorFlow Hub."""
    # TensorFlow 2.16 imports distutils, which Python 3.12+ only gets from
    # setuptools. setuptools normally installs it through a .pth file, which
    # Python skips in some setups (for example, files flagged as hidden on
    # macOS). Importing setuptools first provides distutils either way.
    import setuptools  # noqa: F401
    import tensorflow_hub as hub

    return hub.load(url)


def top_predictions(
    model: Any, waveform: np.ndarray, labels: Sequence[str], k: int = 3
) -> list[tuple[str, float]]:
    """Return the k classes with the highest scores averaged over time.

    Scores are independent per class (0 to 1), so they need not add up to 1.
    """
    scores, _embeddings, _spectrogram = model(waveform)
    class_scores = np.asarray(scores).mean(axis=0)
    best = np.argsort(class_scores)[::-1][:k]
    return [(labels[int(i)], float(class_scores[i])) for i in best]


def predict_sound(model: Any, waveform: np.ndarray, labels: Sequence[str]) -> str:
    """Return the label of the class with the highest score averaged over time."""
    return top_predictions(model, waveform, labels, k=1)[0][0]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "audio_file",
        nargs="?",
        default=DEFAULT_AUDIO,
        help="path to the audio file (default: the bundled clapping sample)",
    )
    parser.add_argument(
        "--labels", default=DEFAULT_LABELS, help="path to the YAMNet class map CSV"
    )
    args = parser.parse_args(argv)

    for path in (args.audio_file, args.labels):
        if not os.path.isfile(path):
            print(f"Error: file not found: {path}", file=sys.stderr)
            return 1

    labels = load_labels(args.labels)
    waveform = load_audio(args.audio_file)
    model = load_model()
    top = top_predictions(model, waveform, labels, k=3)
    print(f"Predicted sound: {top[0][0]}")
    print("Top 3 (average model score per class):")
    for label, score in top:
        print(f"  {label:<30} {score:6.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
