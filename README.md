# Interface

Estimating how clenched a hand is (0 = open, 1 = fist) from 4-channel forearm
EMG. Training labels come from a webcam hand tracker (MediaPipe), so no manual
labeling is needed.

## How it works

1. An Arduino streams 4 EMG channels over serial.
2. While you record, a webcam tracks your hand and labels each EMG sample with
   its clench value.
3. The EMG is cut into short windows, and standard time-domain features are
   computed for each one.
4. A random forest learns to map those features to clench, then runs live on
   the incoming EMG.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Set your serial port in `config.py`.

## Usage

```bash
python main.py                 # live view of the raw EMG
python data_collection.py      # record EMG + webcam labels
python feature_extraction.py   # turn the recording into features
python train_regression.py     # train the model
python realtime_curl.py        # live clench prediction
```

`ica_decomposition.py` is an experimental attempt at splitting the EMG into
individual motor-unit spike trains.

Recordings and trained models are not included in the repo.
