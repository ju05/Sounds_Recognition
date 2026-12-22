import numpy as np
import pytest

import model_sound


class FakeModel:
    """Stands in for YAMNet: returns fixed per-frame scores."""

    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=np.float32)

    def __call__(self, waveform):
        return self.scores, None, None


def test_load_labels_returns_display_names_in_index_order():
    labels = model_sound.load_labels(model_sound.DEFAULT_LABELS)
    assert len(labels) == 521
    assert labels[0] == "Speech"
    assert labels[1] == "Child speech, kid speaking"
    assert "Laughter" in labels


def test_predict_sound_picks_highest_mean_score():
    labels = ["Speech", "Laughter", "Music"]
    # Frame 1 favours Speech, but Laughter wins on average.
    model = FakeModel([[0.9, 0.5, 0.0], [0.1, 0.8, 0.0]])
    assert model_sound.predict_sound(model, np.zeros(16000), labels) == "Laughter"


def test_top_predictions_returns_k_best_with_scores():
    labels = ["Speech", "Laughter", "Music"]
    model = FakeModel([[0.9, 0.5, 0.0], [0.1, 0.8, 0.2]])
    top = model_sound.top_predictions(model, np.zeros(16000), labels, k=2)
    assert [label for label, _ in top] == ["Laughter", "Speech"]
    assert top[0][1] == pytest.approx(0.65)
    assert top[1][1] == pytest.approx(0.5)


def test_main_reports_missing_audio_file(tmp_path, capsys):
    missing = tmp_path / "nope.wav"
    assert model_sound.main([str(missing)]) == 1
    assert "file not found" in capsys.readouterr().err


def test_main_prints_prediction(monkeypatch, capsys):
    monkeypatch.setattr(model_sound, "load_audio", lambda path: np.zeros(16000))
    scores = np.zeros((2, 521))
    scores[:, 3] = 1.0
    monkeypatch.setattr(model_sound, "load_model", lambda: FakeModel(scores))
    assert model_sound.main([]) == 0
    out = capsys.readouterr().out
    assert "Predicted sound: Narration, monologue" in out
    assert "Top 3" in out
    assert "100.0%" in out
