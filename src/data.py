"""Load PhysioNet EEGMMIDB left vs right fist motor imagery (runs 4, 8, 12)."""
from pathlib import Path

import mne
import numpy as np
from mne.datasets import eegbci

RUNS = [4, 8, 12]
BAD_SUBJECTS = {88, 92, 100, 104}  # commonly excluded: inconsistent timing or annotations
SFREQ = 160.0


def load_subject(subject, data_dir="data"):
    """Return X (trials, channels, samples) in volts, filtered 4-38 Hz, and y (0=left, 1=right)."""
    cache = Path(data_dir) / f"S{subject:03d}.npz"
    if cache.exists():
        f = np.load(cache)
        return f["X"], f["y"]

    Path(data_dir).mkdir(parents=True, exist_ok=True)
    paths = eegbci.load_data(subject, RUNS, path=data_dir, update_path=False)
    X, y = [], []
    for p in paths:
        raw = mne.io.read_raw_edf(p, preload=True, verbose="ERROR")
        eegbci.standardize(raw)
        if raw.info["sfreq"] != SFREQ:
            raise ValueError(f"S{subject:03d}: unexpected sampling rate {raw.info['sfreq']}")
        raw.filter(4.0, 38.0, verbose="ERROR")
        events, _ = mne.events_from_annotations(
            raw, event_id={"T1": 1, "T2": 2}, verbose="ERROR")
        epochs = mne.Epochs(raw, events, tmin=0.5, tmax=3.5, baseline=None,
                            preload=True, verbose="ERROR")
        X.append(epochs.get_data(copy=True).astype(np.float32))
        y.append(epochs.events[:, 2] - 1)
    X, y = np.concatenate(X), np.concatenate(y)
    np.savez_compressed(cache, X=X, y=y)
    return X, y


def load_dataset(subjects, data_dir="data"):
    Xs, ys, groups = [], [], []
    for s in subjects:
        if s in BAD_SUBJECTS:
            print(f"Skipping S{s:03d} (excluded)")
            continue
        X, y = load_subject(s, data_dir)
        Xs.append(X)
        ys.append(y)
        groups.append(np.full(len(y), s))
        print(f"S{s:03d}: {len(y)} trials")
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(groups)
