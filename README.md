# Sounds Recognition

A small Python script that identifies the sound in an audio file (for example
laughter, clapping or a baby crying) using Google's pretrained
[YAMNet](https://www.kaggle.com/models/google/yamnet) model, which recognizes
521 sound classes from the AudioSet ontology.

## How it works

1. The audio is loaded with [librosa](https://librosa.org/) and resampled to
   16 kHz mono, the format YAMNet expects.
2. YAMNet scores every class on short frames of the audio.
3. The scores are averaged over time, and the classes with the highest
   averages are printed.

## Requirements

- Python 3.10 to 3.13 (TensorFlow 2.22 has no builds for Python 3.15 or later)
- Windows, Linux or macOS. On Intel Macs use Python 3.10 to 3.12: TensorFlow
  stopped shipping Intel Mac builds after 2.16, so they get TensorFlow 2.16.2
- Internet access on the first run, to download the model from TensorFlow Hub
  (it is cached afterwards)

## Setup

```bash
git clone https://github.com/ju05/Sounds_Recognition.git
cd Sounds_Recognition
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If `pip install` says `No matching distribution found for tensorflow`, your
Python version is not supported. Check it with `python3 --version`, install a
supported one (for example `brew install python@3.12` on macOS), and create the
virtual environment with it: `python3.12 -m venv .venv`.

## Usage

```bash
# Classify the bundled clapping sample
python model_sound.py

# Classify the bundled laughter sample
python model_sound.py samples/laughter.wav

# Classify your own file
python model_sound.py path/to/audio.wav
```

The script prints the predicted class and the three highest-scoring classes:

```
Predicted sound: <class name>
Top 3 (average model score per class):
  <class name>   <score>
  ...
```

Each score is the model's confidence for that class on its own (0 to 100%),
averaged over the clip. The classes are scored independently, so the
percentages don't add up to 100%.

## Development

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

The tests use a fake model, so they run without TensorFlow or a network
connection.

## Project structure

| File | Purpose |
|---|---|
| `model_sound.py` | Loads the audio and model, prints the prediction |
| `yamnet_class_map.csv` | YAMNet class index to name mapping |
| `tests/` | Unit tests |
| `samples/clapping.wav` | Sample recording (made by the author) |
| `samples/laughter.wav` | Public-domain laughter sample (see Credits) |

## Credits

- YAMNet model and `yamnet_class_map.csv` by Google, from the
  [TensorFlow Models](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet)
  repository, licensed under Apache 2.0.
- `samples/clapping.wav` was recorded by the author and is covered by this
  project's license.
- `samples/laughter.wav` is a 5-second excerpt of
  [Bursting out laughing](https://commons.wikimedia.org/wiki/File:Bursting_out_laughing.ogg)
  by ezwa (originally from pdsounds.org), released into the **public domain**
  by its author. It was trimmed and converted to 16 kHz mono WAV. It is not
  covered by this project's MIT license.

## License

The code is released under the [MIT License](LICENSE).
