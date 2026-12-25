"""Privacy-first cough counting, and an honest test of whether it works.

What leaves the device is a count per ten minutes and nothing else. No audio is
stored, no audio is sent, and a count is withheld when so few people are
present that one cough could be traced to one person.

The detector here is deliberately plain: log-mel summary features and logistic
regression, tested against a loudness-spike detector on held-out folds of a
public sound dataset. The point of the test is not to win; it is to find out
whether the extra model earns its place, and how fast it falls apart with
distance and background noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------
# Privacy guard
# --------------------------------------------------------------------------

@dataclass
class PrivateCoughCounter:
    """Keeps counts in ten-minute bins, never audio.

    `min_occupancy` is the small-group floor: below it the bin is reported as
    withheld, because in a room of two a cough count is a fact about a person.
    """

    bin_minutes: int = 10
    min_occupancy: int = 5
    bins: dict = field(default_factory=dict)

    def add(self, minute: int, occupancy: int, n_coughs: int = 1):
        b = minute // self.bin_minutes
        rec = self.bins.setdefault(b, {"coughs": 0, "min_occ": occupancy})
        rec["coughs"] += n_coughs
        rec["min_occ"] = min(rec["min_occ"], occupancy)

    def export(self) -> list:
        out = []
        for b in sorted(self.bins):
            rec = self.bins[b]
            if rec["min_occ"] < self.min_occupancy:
                out.append({"bin": b, "coughs": None, "withheld": True})
            else:
                out.append({"bin": b, "coughs": rec["coughs"], "withheld": False})
        return out


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------

def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 32,
                    fmin: float = 40.0, fmax: float | None = None) -> np.ndarray:
    fmax = fmax or sr / 2
    def hz_to_mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel_to_hz(m): return 700.0 * (10 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        l, c, r = bins[i], bins[i + 1], bins[i + 2]
        if c == l:
            c = l + 1
        if r == c:
            r = c + 1
        if r >= fb.shape[1]:
            r = fb.shape[1] - 1
        if c >= r or l >= c:
            continue
        fb[i, l:c] = np.linspace(0, 1, c - l, endpoint=False)
        fb[i, c:r] = np.linspace(1, 0, r - c, endpoint=False)
    return fb


def log_mel_spectrogram(x: np.ndarray, sr: int, n_fft: int = 512,
                        hop: int = 256, n_mels: int = 32) -> np.ndarray:
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n_frames = 1 + (len(x) - n_fft) // hop
    window = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(n_frames, n_fft),
        strides=(x.strides[0] * hop, x.strides[0]), writeable=False)
    spec = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    fb = _mel_filterbank(sr, n_fft, n_mels)
    mel = spec @ fb.T
    return np.log(mel + 1e-10).astype(np.float32)


def clip_features(x: np.ndarray, sr: int) -> np.ndarray:
    """Summary features for one short clip.

    Means and standard deviations of log-mel bands, plus three shape features
    that describe how sudden the sound is. A cough is a burst: loud, brief and
    broadband. The loudness baseline below uses the burst features alone, so
    comparing the two says how much the spectral detail adds.
    """
    x = x.astype(np.float32)
    peak = np.max(np.abs(x)) or 1.0
    x = x / peak
    mel = log_mel_spectrogram(x, sr)
    env = np.exp(mel).sum(axis=1)
    env = env / (np.median(env) + 1e-10)
    burst = np.array([
        float(np.log1p(env.max())),
        float(np.log1p(np.percentile(env, 95) / (np.percentile(env, 50) + 1e-6))),
        float((env > 3.0).mean()),
    ], dtype=np.float32)
    return np.concatenate([mel.mean(axis=0), mel.std(axis=0), burst])


BURST_FEATURE_SLICE = slice(-3, None)


# --------------------------------------------------------------------------
# Augmentation: distance and background noise
# --------------------------------------------------------------------------

def attenuate(x: np.ndarray, metres: float, ref_m: float = 1.0) -> np.ndarray:
    """Inverse-square drop with distance from the microphone."""
    return x * (ref_m / max(metres, ref_m)) ** 1.0


def mix_noise(x: np.ndarray, noise: np.ndarray, snr_db: float,
              rng: np.random.Generator) -> np.ndarray:
    if len(noise) < len(x):
        reps = int(np.ceil(len(x) / len(noise)))
        noise = np.tile(noise, reps)
    start = rng.integers(0, max(1, len(noise) - len(x)))
    n = noise[start:start + len(x)].astype(np.float32)
    px = float(np.mean(x ** 2)) + 1e-12
    pn = float(np.mean(n ** 2)) + 1e-12
    scale = math.sqrt(px / (pn * (10 ** (snr_db / 10.0))))
    return x + scale * n


# --------------------------------------------------------------------------
# Classifiers
# --------------------------------------------------------------------------

class LoudnessBaseline:
    """Alert on a loudness spike. The rule a cough counter must beat."""

    name = "loudness spike"

    def __init__(self):
        self.threshold = 0.0

    def fit(self, X, y):
        score = X[:, -3]
        best, best_f1 = 0.0, -1.0
        for t in np.quantile(score, np.linspace(0.01, 0.99, 99)):
            pred = score >= t
            f1 = f1_score(y, pred)
            if f1 > best_f1:
                best, best_f1 = float(t), f1
        self.threshold = best
        return self

    def decision(self, X):
        return X[:, -3] - self.threshold

    def predict(self, X):
        return self.decision(X) >= 0


class LogisticRegression:
    """Plain logistic regression, gradient descent, no dependencies."""

    name = "log-mel + logistic regression"

    def __init__(self, lr: float = 0.3, epochs: int = 600, l2: float = 1e-3):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.w = None
        self.b = 0.0
        self.mu = None
        self.sd = None

    def fit(self, X, y):
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-8
        Z = (X - self.mu) / self.sd
        y = y.astype(np.float64)
        n, d = Z.shape
        self.w = np.zeros(d)
        self.b = 0.0
        pos_weight = (len(y) - y.sum()) / max(y.sum(), 1.0)
        w_i = np.where(y > 0.5, pos_weight, 1.0)
        for _ in range(self.epochs):
            p = 1.0 / (1.0 + np.exp(-(Z @ self.w + self.b)))
            g = (p - y) * w_i
            self.w -= self.lr * (Z.T @ g / n + self.l2 * self.w)
            self.b -= self.lr * g.mean()
        return self

    def decision(self, X):
        Z = (X - self.mu) / self.sd
        return Z @ self.w + self.b

    def predict(self, X):
        return self.decision(X) >= 0


def f1_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return 2 * prec * rec / (prec + rec)


def rates(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "recall": tp / max(tp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "f1": f1_score(y_true, y_pred),
        "fp_rate": fp / max(fp + tn, 1),
    }
