"""
ica_decomposition.py

Decomposes the raw multi-channel EMG in data/session.csv (produced by
data_collection.py) into individual motor unit spike trains, using
convolutive ICA.

Surface EMG is a convolutive mixture: each channel is a sum of motor unit
action potentials (MUAPs) convolved with that unit's firing (spike) train,
plus noise. The standard trick (Holobar & Zazula 2007; Negro et al. 2016)
turns this into an *instantaneous* mixture that plain ICA can solve: extend
every channel with several delayed copies of itself, so each column of the
extended observation matrix already contains the recent history needed to
represent a convolution. After whitening, a deflationary fixed-point ICA
(cubic nonlinearity, tuned for the sparse, super-Gaussian statistics of a
spike train rather than the smoother statistics of a generic source) finds
one separation vector per motor unit. Each vector is then sharpened with a
few rounds of spike-triggered averaging -- refine the vector as the mean of
the extended observation at its own detected spike instants -- which is the
same source-improvement loop used in Convolutive Kernel Compensation.

Every candidate source's peaks are split into a "spike" and "noise" cluster
via k-means; the silhouette score between those two clusters is the
accept/reject criterion for whether a source is really a motor unit (a
clean spike train separates from baseline much more cleanly than a leftover
mixture of several units does).

Output: data/spike_trains.csv (one row per detected spike) and
data/ica_decomposition.png (source traces + firing raster).
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# --- Config ---
SESSION_CSV = "data/session.csv"
CHANNELS = ["ch1", "ch2", "ch3", "ch4"]
OUTPUT_SPIKES_CSV = "data/spike_trains.csv"
PLOT_OUT = "data/ica_decomposition.png"

BANDPASS_LOW_HZ = 20.0
BANDPASS_HIGH_HZ = 450.0
FILTER_ORDER = 4

EXTENSION_FACTOR = 10     # R: delayed copies per channel used to fake convolution
EIG_RATIO_KEEP = 1e-4     # drop whitened dimensions this much smaller than the top one

N_SOURCES = 12            # candidate separation vectors to extract via deflation
MAX_ITER = 200
TOL = 1e-6
REFINE_ITERS = 15         # spike-triggered-averaging rounds per source

MIN_ISI_SEC = 0.02        # refractory period: no two firings closer than this
MIN_FIRINGS = 10
MIN_FIRING_RATE_HZ = 4.0
MAX_FIRING_RATE_HZ = 35.0
SIL_THRESHOLD = 0.6       # silhouette between spike/noise peak clusters to accept a unit

DEDUPE_TOL_SEC = 0.005    # firings within this window count as "the same instant"
DEDUPE_OVERLAP_FRAC = 0.3

RANDOM_SEED = 0


def load_session(path, channels):
    df = pd.read_csv(path)
    ch_cols = [c for c in channels if c in df.columns]
    if not ch_cols:
        raise ValueError(f"None of {channels} found in {path}")

    t = df["timestamp"].values.astype(float)
    X = df[ch_cols].values.T.astype(float)  # (n_channels, n_samples)
    fs = (len(t) - 1) / (t[-1] - t[0])
    return t, X, fs, ch_cols


def bandpass_filter(X, fs, low_hz=BANDPASS_LOW_HZ, high_hz=BANDPASS_HIGH_HZ,
                     order=FILTER_ORDER):
    nyq = fs / 2
    high_hz = min(high_hz, 0.98 * nyq)
    b, a = butter(order, [low_hz / nyq, high_hz / nyq], btype="band")
    return filtfilt(b, a, X, axis=1)


def extend_signal(X, R):
    """Stack R delayed copies of every channel so each column carries the
    recent history a convolutive mixture needs. Returns (extended, offset)
    where offset is how many leading samples of the original signal were
    consumed to build the first extended column."""
    n_ch, n_samp = X.shape
    n_ext = n_samp - R + 1
    Xe = np.empty((n_ch * R, n_ext))
    for r in range(R):
        Xe[r * n_ch:(r + 1) * n_ch, :] = X[:, R - 1 - r: R - 1 - r + n_ext]
    return Xe, R - 1


def whiten(Xe, ratio_keep=EIG_RATIO_KEEP, min_components=N_SOURCES):
    """PCA-whiten the extended observations, dropping near-zero-variance
    directions (the extension factor over-completes the space)."""
    mean = Xe.mean(axis=1, keepdims=True)
    Xc = Xe - mean
    cov = (Xc @ Xc.T) / Xe.shape[1]

    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]

    keep = max(int(np.sum(eigvals > ratio_keep * eigvals[0])), min(min_components, len(eigvals)))
    eigvals, eigvecs = eigvals[:keep], eigvecs[:, :keep]

    W = eigvecs @ np.diag(1.0 / np.sqrt(eigvals))  # whitening matrix, (n_ext_dim, keep)
    Z = W.T @ Xc                                   # whitened data, (keep, n_samples)
    return Z, W, mean


def _cubic_fastica_step(w, Z):
    """One fixed-point update with the cubic nonlinearity g(u)=u^3, which
    suits the sparse, super-Gaussian statistics of a spike train better
    than the log-cosh/exp contrasts used for generic ICA."""
    u = w @ Z
    g = u ** 3
    g_prime = 3 * u ** 2
    w_new = (Z * g).mean(axis=1) - g_prime.mean() * w
    return w_new / np.linalg.norm(w_new)


def fastica_deflation(Z, n_sources=N_SOURCES, max_iter=MAX_ITER, tol=TOL,
                       seed=RANDOM_SEED):
    """Deflationary fixed-point ICA: extract separation vectors one at a
    time, each forced orthogonal (in the whitened space) to the ones
    already found, so distinct sources aren't re-extracted."""
    rng = np.random.default_rng(seed)
    n_components = Z.shape[0]
    n_sources = min(n_sources, n_components)

    W = np.zeros((n_sources, n_components))
    for k in range(n_sources):
        w = rng.standard_normal(n_components)
        w /= np.linalg.norm(w)

        for _ in range(max_iter):
            w_new = _cubic_fastica_step(w, Z)
            # Gram-Schmidt deflation against previously found vectors
            if k > 0:
                w_new -= W[:k].T @ (W[:k] @ w_new)
                w_new /= np.linalg.norm(w_new)

            if abs(abs(w_new @ w) - 1.0) < tol:
                w = w_new
                break
            w = w_new

        W[k] = w

    return W


def detect_spikes(power, fs, min_isi_sec=MIN_ISI_SEC):
    distance = max(int(min_isi_sec * fs), 1)
    peaks, _ = find_peaks(power, distance=distance)
    return peaks, power[peaks]


def refine_source(w, Z, fs, iters=REFINE_ITERS, min_isi_sec=MIN_ISI_SEC):
    """Spike-triggered averaging: repeatedly re-point the separation vector
    at the mean of the extended observation across its own current spike
    estimate, sharpening the source until the firing pattern stabilizes."""
    for _ in range(iters):
        s = w @ Z
        s = s / (np.std(s) + 1e-12)
        peaks, _ = detect_spikes(s ** 2, fs, min_isi_sec)
        if len(peaks) < MIN_FIRINGS:
            break

        w_new = Z[:, peaks].mean(axis=1)
        w_new /= np.linalg.norm(w_new)

        converged = abs(w_new @ w) > 0.9999
        w = w_new
        if converged:
            break

    return w


def classify_peaks(peak_heights):
    """Split detected peaks into spike vs. baseline clusters via k-means;
    the silhouette score is the accept/reject signal for the whole source."""
    if len(peak_heights) < 2 * MIN_FIRINGS:
        return None, None, -1.0

    X = peak_heights.reshape(-1, 1)
    labels = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_SEED).fit_predict(X)
    spike_label = np.argmax([X[labels == lbl].mean() for lbl in (0, 1)])
    sil = silhouette_score(X, labels)
    return labels, spike_label, sil


def spikes_overlap_fraction(times_a, times_b, tol_sec=DEDUPE_TOL_SEC):
    if len(times_a) == 0 or len(times_b) == 0:
        return 0.0
    matched = 0
    j = 0
    b = np.sort(times_b)
    for ta in np.sort(times_a):
        while j < len(b) - 1 and b[j] < ta - tol_sec:
            j += 1
        if abs(b[j] - ta) <= tol_sec or (j + 1 < len(b) and abs(b[j + 1] - ta) <= tol_sec):
            matched += 1
    return matched / len(times_a)


def dedupe_units(units):
    """Drop units that fire at (almost) the same instants as a higher-quality
    unit already kept -- deflation makes true duplicates rare, but a real
    motor unit occasionally gets split across two extended-delay taps."""
    kept = []
    for unit in sorted(units, key=lambda u: -u["silhouette"]):
        is_dup = any(
            spikes_overlap_fraction(unit["firing_times"], k["firing_times"]) > DEDUPE_OVERLAP_FRAC
            for k in kept
        )
        if not is_dup:
            kept.append(unit)
    return kept


def extract_motor_units(W, Z, fs, t0, offset_samples):
    units = []
    for k, w in enumerate(W):
        w = refine_source(w, Z, fs)
        s = w @ Z
        s = s / (np.std(s) + 1e-12)
        power = s ** 2

        peaks, heights = detect_spikes(power, fs)
        labels, spike_label, sil = classify_peaks(heights)
        if labels is None or sil < SIL_THRESHOLD:
            continue

        spike_peaks = peaks[labels == spike_label]
        firing_times = t0 + (spike_peaks + offset_samples) / fs
        firing_rate = len(firing_times) / (firing_times[-1] - firing_times[0] + 1e-12)

        if len(firing_times) < MIN_FIRINGS:
            continue
        if not (MIN_FIRING_RATE_HZ <= firing_rate <= MAX_FIRING_RATE_HZ):
            continue

        units.append({
            "source_id": k,
            "silhouette": float(sil),
            "firing_rate_hz": float(firing_rate),
            "firing_times": firing_times,
            "source_signal": s,
        })

    return dedupe_units(units)


def save_spike_trains(units, path):
    rows = []
    for unit_id, unit in enumerate(units):
        for ft in unit["firing_times"]:
            rows.append({
                "motor_unit": unit_id,
                "spike_time_sec": ft,
                "silhouette": unit["silhouette"],
                "firing_rate_hz": unit["firing_rate_hz"],
            })

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def plot_results(t, X, ch_cols, units, path):
    n_units = len(units)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                              gridspec_kw={"height_ratios": [1, 1.4]})

    ax_raw = axes[0]
    for i, ch in enumerate(ch_cols):
        ax_raw.plot(t, X[i] + i * 500, linewidth=0.5, label=ch)
    ax_raw.set_ylabel("raw EMG (offset per channel)")
    ax_raw.legend(loc="upper right", fontsize=8)
    ax_raw.set_title("Raw EMG")

    ax_raster = axes[1]
    for unit_id, unit in enumerate(units):
        ax_raster.vlines(unit["firing_times"], unit_id + 0.6, unit_id + 1.4)
    ax_raster.set_ylabel("motor unit")
    ax_raster.set_xlabel("time (s)")
    ax_raster.set_title(f"Decomposed spike trains ({n_units} motor units)")
    ax_raster.set_ylim(0.5, max(n_units, 1) + 0.5)

    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main():
    t, X, fs, ch_cols = load_session(SESSION_CSV, CHANNELS)
    print(f"Loaded {X.shape[1]} samples x {X.shape[0]} channels, fs~={fs:.1f} Hz")

    Xf = bandpass_filter(X, fs)

    Xe, offset = extend_signal(Xf, EXTENSION_FACTOR)
    Z, _, _ = whiten(Xe)
    print(f"Extended to {Xe.shape[0]} dims, whitened to {Z.shape[0]} components")

    W = fastica_deflation(Z, n_sources=N_SOURCES)
    units = extract_motor_units(W, Z, fs, t[0], offset)

    print(f"Accepted {len(units)} motor unit(s) out of {W.shape[0]} candidate sources")
    for unit_id, unit in enumerate(units):
        print(f"  MU {unit_id}: {len(unit['firing_times'])} spikes, "
              f"{unit['firing_rate_hz']:.1f} Hz, silhouette={unit['silhouette']:.2f}")

    save_spike_trains(units, OUTPUT_SPIKES_CSV)
    print(f"Saved spike trains to {OUTPUT_SPIKES_CSV}")

    plot_results(t, Xf, ch_cols, units, PLOT_OUT)
    print(f"Saved plot to {PLOT_OUT}")


if __name__ == "__main__":
    main()
