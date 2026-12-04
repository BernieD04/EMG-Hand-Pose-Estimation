# Interface: EMG hand-clench decoding

Predicts how clenched your hand is (0 = open, 1 = fist) from 4-channel forearm
surface EMG, using a webcam hand tracker to label the training data
automatically. Also includes a live EMG viewer with an optional
muscle-activated mouse click, and an exploratory motor-unit decomposition.

![Held-out regression result](data/regression_result.png)

## How it works

```
Arduino (4 EMG channels, ~970 Hz)            Webcam
        │  "v1,v2,v3,v4\n" over serial          │  MediaPipe hand landmarks
        ▼                                       ▼
   emg_reader.py ──────────► data_collection.py ◄── hand_tracker.py
                                   │  data/session.csv  (raw EMG + clench label per sample)
                                   ▼
                          feature_extraction.py
                                   │  data/features.csv (200 ms windows, 50 ms hop)
                                   ▼
                           train_regression.py
                                   │  data/curl_model.joblib, data/metrics.json
                                   ▼
                            realtime_curl.py   (live prediction plot)
```

1. **Labeling.** `hand_tracker.py` computes a clench angle for each video
   frame: the mean 3D angle between the palm direction (wrist → middle-finger
   knuckle) and each of the four fingers (knuckle → fingertip).
   `data_collection.py` calibrates this angle to your hand (hold open for 3 s,
   then a fist for 3 s), maps it to 0–1, and writes it next to every EMG
   sample.
2. **Features.** `feature_extraction.py` cuts the recording into 200 ms
   windows with a 50 ms hop. For each window it computes MAV, RMS, variance,
   waveform length, zero crossings and slope-sign changes on channels 1–3.
   Windows where the hand was tracked in less than 90% of samples are dropped.
3. **Model.** `train_regression.py` trains a random forest regressor
   (300 trees, max depth 8). Adjacent windows overlap heavily, so they are
   grouped into 5 s blocks, and train/test splits always keep whole blocks
   together. This stops near-duplicate windows from appearing in both sets.

## Results

These numbers come from one ~62 s recording (1,234 windows, 13 blocks), one
person, and one electrode placement.

| Evaluation | R² | MAE (clench units, 0–1) |
|---|---|---|
| Leave-one-block-out CV (13 folds) | **0.70 ± 0.28** | **0.116 ± 0.045** |
| Single 75/25 block holdout (plot above) | 0.84 | 0.108 |

R² is averaged over the 12 blocks whose label actually varies. The
cross-validated figure is the more reliable one: the single holdout tests on
only about 3 blocks, which happened to be easier than average. The model is
accurate at the two ends of the range (open and fist) and noisiest in the
middle. Waveform length on channel 1 carries about 72% of the feature
importance.

**Not yet tested:** a second recording session, sensors removed and put back
on, or a second person. Expect lower numbers in those settings. The labels
also come from the webcam tracker, so these scores measure agreement with the
tracker, not with true joint angles.

### Motor-unit decomposition (exploratory)

`ica_decomposition.py` runs convolutive FastICA on the band-passed EMG
(Holobar & Zazula 2007; Negro et al. 2016), with a 10-sample extension,
cubic contrast and spike-triggered refinement. It accepts sources whose
spike/noise peak clusters reach a silhouette score of at least 0.6. On this
session it accepts 3 of 12 candidate sources (silhouette 0.70–0.76, firing at
4–5 Hz).

![ICA decomposition](data/ica_decomposition.png)

Treat these as a demo, not validated motor units. Decomposition methods are
normally used with high-density grids (64+ channels at ≥2 kHz). With 4
channels at ~970 Hz, the accepted "units" largely follow the timing of the
contraction bursts. Their firing rates also sit near the 4 Hz acceptance
floor, so they may be bursts of activity rather than single motor units.

## Hardware

- An Arduino (or any microcontroller) reading 4 analog EMG sensor channels
  and printing one line per sample over USB serial at 115200 baud, formatted
  as `ch1,ch2,ch3,ch4\n` (integer ADC values, 0–1023). The firmware is not
  included in this repo.
- A webcam, needed only for `data_collection.py`.

## Setup

Python 3.11:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use `source .venv/bin/activate` elsewhere
pip install -r requirements.txt
```

Set your serial port in [config.py](config.py), for example `COM5` or
`/dev/ttyACM0`. The MediaPipe hand model downloads to `models/` the first
time you run a script that tracks the hand.

## Usage

| Step | Command | What it does |
|---|---|---|
| Check stream | `python read_fs.py` | Measures the actual sample rate over 5 s |
| View raw EMG | `python main.py` | Live 4-channel plot. Set `ENABLE_CLICK_TRIGGER = True` to turn contractions into left mouse clicks |
| Record | `python data_collection.py` | Runs calibration, then records EMG and clench labels. Move your hand naturally; press `q` to stop. **Overwrites** `data/session.csv` |
| Featurize | `python feature_extraction.py` | `session.csv` → `features.csv` |
| Train | `python train_regression.py` | Prints CV and holdout metrics; saves the model, `metrics.json` and the plot |
| Live predict | `python realtime_curl.py` | Shows the live clench prediction from the trained model |
| Decompose | `python ica_decomposition.py` | Writes `spike_trains.csv` and `ica_decomposition.png` |

The repo includes the sample recording, features, trained model and outputs
in `data/`, so you can run the offline steps (featurize, train, decompose)
without hardware.

## Known limitations

- **Timestamps come from the host computer, not the Arduino.** Samples get
  their timestamp when the PC reads them, and they arrive in USB bursts:
  60,249 samples share only 35,258 distinct timestamps. Window boundaries are
  therefore approximate, and the ICA script estimates the sample rate from
  the recording's total duration. Timestamping on the device would fix this.
- No notch filter or band-pass is applied before computing regression
  features. The ICA path does band-pass at 20–450 Hz.
- There is one recording session and no handling for multiple sessions or
  per-session normalization yet.
- Channel 4 is recorded but left out of the regression (`USE_CHANNELS` in
  `feature_extraction.py`).

## License

No license has been chosen yet. Until one is added, all rights are reserved.
