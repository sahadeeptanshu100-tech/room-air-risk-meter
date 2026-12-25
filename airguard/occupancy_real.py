"""Is the room occupied? Tested on real measurements, not simulated ones.

Uses the UCI Occupancy Detection data: minute-by-minute temperature, humidity,
light and CO2 from one office, with a ground-truth occupied/not-occupied label
from timestamped photographs.

Two rules of the house apply here:

* The light sensor is not used. The device being designed has no camera and no
  light sensor, and light is what makes this dataset easy. Using it would
  flatter the result and answer a different question.
* The training file and the two test files are different periods in the same
  office, so the test sets are genuinely held out in time, which is the way
  this kind of sensor model fails in practice.

The dataset labels occupied or not. It does not give a head count, so nothing
here can validate counting people.
"""

from __future__ import annotations

import csv
from datetime import datetime

import numpy as np


def load_uci(path: str):
    """Read one UCI occupancy file. Returns (datetimes, co2, temp, humidity, y)."""
    ts, co2, temp, hum, y = [], [], [], [], []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        header = [h.strip().strip('"') for h in header]
        # Published copies carry an unnamed leading row-number column, so the
        # rows have one more field than the header names.
        idx = {name: i for i, name in enumerate(header)}
        for row in reader:
            if not row:
                continue
            vals = [c.strip().strip('"') for c in row]
            if len(vals) == len(header) + 1:
                vals = vals[1:]
            try:
                ts.append(datetime.strptime(vals[idx["date"]], "%Y-%m-%d %H:%M:%S"))
                temp.append(float(vals[idx["Temperature"]]))
                hum.append(float(vals[idx["Humidity"]]))
                co2.append(float(vals[idx["CO2"]]))
                y.append(int(float(vals[idx["Occupancy"]])))
            except (KeyError, ValueError, IndexError):
                continue
    return ts, np.array(co2), np.array(temp), np.array(hum), np.array(y)


def co2_features(co2: np.ndarray, window: int = 10) -> np.ndarray:
    """CO2 now, and how fast it is changing.

    The slope is the informative part: a room filling up shows a rise long
    before the level itself crosses any threshold. Only past samples are used,
    so the features are causal and could run on the device.
    """
    n = len(co2)
    slope = np.zeros(n)
    accel = np.zeros(n)
    for i in range(n):
        lo = max(0, i - window + 1)
        seg = co2[lo:i + 1]
        if len(seg) >= 3:
            xs = np.arange(len(seg))
            slope[i] = np.polyfit(xs, seg, 1)[0]
        if i >= 2 * window:
            prev = co2[max(0, i - 2 * window + 1):i - window + 1]
            if len(prev) >= 3:
                xs = np.arange(len(prev))
                accel[i] = slope[i] - np.polyfit(xs, prev, 1)[0]
    # Level above a trailing low percentile, so sensor offset cancels.
    base = np.array([np.percentile(co2[max(0, i - 600):i + 1], 5) for i in range(n)])
    return np.column_stack([co2 - base, slope, accel])


def evaluate_occupancy(train_path: str, test_paths: list) -> dict:
    """Majority class and a single CO2 threshold, against CO2 level + trend."""
    from .cough import LogisticRegression, rates

    _, co2_tr, _, _, y_tr = load_uci(train_path)
    X_tr = co2_features(co2_tr)

    # Baseline 1: always guess the commonest answer.
    majority = int(y_tr.mean() > 0.5)

    # Baseline 2: one CO2 threshold, chosen on the training period only.
    best_t, best_acc = 0.0, -1.0
    for t in np.quantile(co2_tr, np.linspace(0.02, 0.98, 97)):
        acc = float(((co2_tr >= t).astype(int) == y_tr).mean())
        if acc > best_acc:
            best_t, best_acc = float(t), acc

    model = LogisticRegression(lr=0.5, epochs=1500).fit(X_tr, y_tr)

    results = {"train_rows": int(len(y_tr)), "threshold_ppm": best_t,
               "majority_class": majority, "test": []}
    for p in test_paths:
        _, co2_te, _, _, y_te = load_uci(p)
        X_te = co2_features(co2_te)
        r_maj = rates(y_te, np.full(len(y_te), majority, dtype=bool))
        r_thr = rates(y_te, co2_te >= best_t)
        r_mod = rates(y_te, model.predict(X_te))
        results["test"].append({
            "file": p.split("/")[-1],
            "rows": int(len(y_te)),
            "occupied_share": float(y_te.mean()),
            "majority": r_maj,
            "threshold": r_thr,
            "co2_level_and_trend": r_mod,
        })
    return results
