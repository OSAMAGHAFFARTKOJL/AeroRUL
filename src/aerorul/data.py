"""NASA C-MAPSS (FD001) loading, windowing, and piecewise-linear RUL labels.

Each row of the raw files is: engine_id, cycle, 3 operating settings, 21 sensors.
For FD001 the operating condition is single, so several sensors and all three
settings are (near) constant and carry no information; we drop them automatically
by variance. Sensors are min-max normalised with statistics taken from the training
engines only. Each sliding window of `win` consecutive cycles becomes one sample, and
its label is the Remaining Useful Life at the last cycle of the window, capped at
`rul_cap` (the standard piecewise-linear RUL target).
"""
import numpy as np

N_SETTINGS = 3
N_SENSORS = 21


def _read(path):
    rows = []
    with open(path, "r") as fh:
        for line in fh:
            parts = line.split()
            if parts:
                rows.append([float(x) for x in parts])
    arr = np.array(rows, dtype=np.float64)
    return arr  # (rows, 26)


def _select_sensors(train):
    """Return the indices of informative sensor columns (drop near-constant)."""
    sensor_cols = np.arange(2 + N_SETTINGS, 2 + N_SETTINGS + N_SENSORS)
    std = train[:, sensor_cols].std(axis=0)
    keep = sensor_cols[std > 1e-6]
    return keep


def _engine_slices(arr):
    ids = arr[:, 0].astype(int)
    for e in np.unique(ids):
        yield e, arr[ids == e]


def load_fd001(data_dir, win=30, rul_cap=125):
    train = _read("%s/train_FD001.txt" % data_dir)
    test = _read("%s/test_FD001.txt" % data_dir)
    true_rul = _read("%s/RUL_FD001.txt" % data_dir).reshape(-1)

    cols = _select_sensors(train)
    mn = train[:, cols].min(axis=0)
    mx = train[:, cols].max(axis=0)
    rng = np.where((mx - mn) > 1e-9, mx - mn, 1.0)

    def norm(a):
        return ((a[:, cols] - mn) / rng).astype(np.float32)

    # ---- training windows ----
    Xtr, Ytr = [], []
    for _, eng in _engine_slices(train):
        feat = norm(eng)
        n = len(eng)
        rul = (n - 1) - np.arange(n)          # RUL at each cycle
        rul = np.clip(rul, 0, rul_cap).astype(np.float32)
        if n < win:
            pad = np.repeat(feat[:1], win - n, axis=0)
            feat = np.concatenate([pad, feat], axis=0)
            Xtr.append(feat[-win:])
            Ytr.append(rul[-1])
        else:
            for end in range(win, n + 1):
                Xtr.append(feat[end - win:end])
                Ytr.append(rul[end - 1])
    Xtr = np.stack(Xtr).astype(np.float32)     # (S, win, C)
    Ytr = np.array(Ytr, dtype=np.float32)

    # ---- test: last window per engine ----
    Xte, raw_last = [], []
    for _, eng in _engine_slices(test):
        feat = norm(eng)
        n = len(eng)
        if n < win:
            pad = np.repeat(feat[:1], win - n, axis=0)
            feat = np.concatenate([pad, feat], axis=0)
        Xte.append(feat[-win:])
        raw_last.append(eng)
    Xte = np.stack(Xte).astype(np.float32)
    Yte = np.clip(true_rul, 0, rul_cap).astype(np.float32)

    meta = {"n_channels": len(cols), "win": win, "rul_cap": rul_cap,
            "sensor_cols": [int(c) for c in cols]}
    return (Xtr, Ytr), (Xte, Yte, true_rul.astype(np.float32)), raw_last, meta


def cmapss_score(pred, true):
    """Official C-MAPSS asymmetric score (late predictions penalised more)."""
    d = pred - true
    s = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(s))
