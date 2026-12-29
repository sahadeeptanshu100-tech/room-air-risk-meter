"""Does a cough counter work at room distance, and does the model beat loudness?

Data: ESC-50, 2,000 five-second environmental recordings in 50 classes
(CC BY-NC 3.0). Coughing and sneezing are two of the classes. The dataset's own
five folds are used as given, because they are built to keep clips from the
same source recording in the same fold; splitting at random would leak.

Task: is this clip a cough? Positives are the coughing class. Negatives are
everything else, which includes sneezing, laughing, breathing and snoring -
the sounds a naive detector confuses with a cough.

The test that matters is not clean accuracy. It is what happens at three
metres with air conditioning and chatter in the room, because that is the
condition a wall-mounted counter actually works in.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from airguard.cough import (clip_features, cough_at_distance,
                            LoudnessBaseline, LogisticRegression, rates)

# Clone ESC-50 (CC BY-NC 3.0) from https://github.com/karolpiczak/ESC-50
# and point this at it, or set the ESC50_DIR environment variable.
ESC50 = os.environ.get("ESC50_DIR", "./esc50")
SR = 16000
POSITIVE = "coughing"
# Classes used as room background for the noise test.
NOISE_CLASSES = ("vacuum_cleaner", "washing_machine", "engine", "crackling_fire")
# Classes a cough detector is most likely to confuse with a cough.
CONFUSABLE = ("sneezing", "breathing", "laughing", "snoring", "clapping",
              "footsteps", "door_wood_knock")


def load_meta():
    import csv
    rows = []
    with open(os.path.join(ESC50, "meta", "esc50.csv")) as fh:
        for r in csv.DictReader(fh):
            rows.append({"file": r["filename"], "fold": int(r["fold"]),
                         "category": r["category"]})
    return rows


_CACHE: dict = {}


def read_clip(name: str) -> np.ndarray:
    """Decode once and keep at 16 kHz; the conditions below reuse the same audio."""
    if name in _CACHE:
        return _CACHE[name]
    x = _decode(name)
    _CACHE[name] = x
    return x


def _decode(name: str) -> np.ndarray:
    sr, x = wavfile.read(os.path.join(ESC50, "audio", name))
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if np.max(np.abs(x)) > 0:
        x = x / 32768.0
    if sr != SR:
        from math import gcd
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def build(meta, rng, distance_m=1.0, snr_db=None, noise_bank=None):
    X, y, folds = [], [], []
    for row in meta:
        x = read_clip(row["file"])
        if snr_db is not None and noise_bank:
            n = noise_bank[rng.integers(len(noise_bank))]
            x = cough_at_distance(x, n, distance_m, snr_db, rng)
        X.append(clip_features(x, SR))
        y.append(1 if row["category"] == POSITIVE else 0)
        folds.append(row["fold"])
    return np.array(X, dtype=np.float64), np.array(y), np.array(folds)


def cross_validate(X, y, folds, model_cls, **kw):
    out = []
    for f in sorted(set(folds)):
        tr, te = folds != f, folds == f
        m = model_cls(**kw).fit(X[tr], y[tr])
        out.append(rates(y[te], m.predict(X[te])))
    return out


def agg(rs):
    keys = ("recall", "precision", "f1", "fp_rate")
    return {k: float(np.mean([r[k] for r in rs])) for k in keys} | {
        k + "_sd": float(np.std([r[k] for r in rs])) for k in keys}


def main():
    meta = load_meta()
    rng = np.random.default_rng(0)
    n_pos = sum(1 for r in meta if r["category"] == POSITIVE)
    print(f"ESC-50: {len(meta)} clips, {n_pos} coughing, "
          f"{len(set(r['fold'] for r in meta))} official folds")

    noise_bank = [read_clip(r["file"]) for r in meta
                  if r["category"] in NOISE_CLASSES][:40]

    results = {"n_clips": len(meta), "n_cough": n_pos, "conditions": []}

    conditions = [
        ("clean, 1 m", 1.0, None),
        # Background level is set at 1 m and stays put when the cough moves away.
        ("1 m, 10 dB background", 1.0, 10.0),
        ("3 m, same background", 3.0, 10.0),
        ("5 m, same background", 5.0, 10.0),
    ]

    for label, dist, snr in conditions:
        X, y, folds = build(meta, rng, dist, snr, noise_bank)
        base = agg(cross_validate(X, y, folds, LoudnessBaseline))
        mod = agg(cross_validate(X, y, folds, LogisticRegression))
        # Extrapolated from separate clips. It
        # ranks detectors; it is not the rate in a real room. For continuous
        # recordings see pretrained/count_continuous.py.
        fp_per_hour_base = base["fp_rate"] * 720   # 5 s clips -> 720 per hour
        fp_per_hour_mod = mod["fp_rate"] * 720
        print(f"\n{label}")
        print(f"  loudness spike : recall {base['recall']:.2f} "
              f"precision {base['precision']:.2f} F1 {base['f1']:.2f} "
              f"(+/-{base['f1_sd']:.2f})  ~{fp_per_hour_base:.0f} false alarms/hour")
        print(f"  log-mel model  : recall {mod['recall']:.2f} "
              f"precision {mod['precision']:.2f} F1 {mod['f1']:.2f} "
              f"(+/-{mod['f1_sd']:.2f})  ~{fp_per_hour_mod:.0f} false alarms/hour")
        results["conditions"].append({
            "label": label, "distance_m": dist, "snr_db": snr,
            "loudness": base, "model": mod,
            "fp_per_hour_loudness": fp_per_hour_base,
            "fp_per_hour_model": fp_per_hour_mod,
        })

    # Which sounds does it mistake for coughs, on the clean condition?
    X, y, folds = build(meta, np.random.default_rng(1), 1.0, None, None)
    confusion = {}
    for f in sorted(set(folds)):
        tr, te = folds != f, folds == f
        m = LogisticRegression().fit(X[tr], y[tr])
        pred = m.predict(X[te])
        idx = np.where(te)[0]
        for j, p in zip(idx, pred):
            cat = meta[j]["category"]
            if p and cat != POSITIVE:
                confusion[cat] = confusion.get(cat, 0) + 1
    top = sorted(confusion.items(), key=lambda kv: -kv[1])[:8]
    print("\nMost common false positives (clean, 1 m):")
    for cat, n in top:
        print(f"  {cat:22s} {n}")
    results["top_false_positives"] = top

    with open("results/cough_results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print("\nwrote results/cough_results.json")
    return results


if __name__ == "__main__":
    main()
