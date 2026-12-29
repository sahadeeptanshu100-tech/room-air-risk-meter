"""Test audio for the pretrained cough detectors.

ESC-50 clips, clean and in harder conditions, plus Coswara recordings for extra
coughs and for background speech. Everything is public; nobody was recorded for
this project. Folds are kept apart: a clip in fold f is only ever mixed with
noise, speech and simulated rooms that belong to fold f.
"""

from __future__ import annotations

import csv
import glob
import os
import pathlib
import sys
import zlib

import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve, resample_poly

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import run_cough as rc                                   # noqa: E402
from airguard.cough import mix_noise                     # noqa: E402

SR = 16000
FOLDS = range(1, 6)
WORK = pathlib.Path(os.environ.get("COUGH_WORK_DIR", ROOT / "datasets" / "work"))
COSWARA = pathlib.Path(os.environ.get("COSWARA_DIR", ROOT / "datasets" / "coswara"))
COSWARA_KINDS = ("cough-heavy", "cough-shallow", "counting-normal", "breathing-deep")


def _rng(name: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(name.encode()))


def load_esc():
    """[(audio, fold, category)] for all 2,000 clips."""
    return [(rc.read_clip(m["file"]), m["fold"], m["category"]) for m in rc.load_meta()]


def _bad_recordings(kind: str) -> set:
    path = COSWARA / "annotations" / f"{kind}_labels.csv"
    with open(path) as fh:
        return {r[0] for r in csv.reader(fh) if len(r) > 1 and r[1].strip() == "0"}


def _load_trimmed(path):
    """Mono 16 kHz audio with leading and trailing silence removed, or None."""
    try:
        sr, x = wavfile.read(path)
    except (OSError, ValueError):
        return None
    x = x.astype(np.float32) / (32768.0 if x.dtype == np.int16 else 1.0)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) < sr:
        return None
    g = int(np.gcd(sr, SR))
    x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    energy = np.convolve(x ** 2, np.ones(1600), "same")
    if energy.max() <= 1e-3:
        return None
    loud = np.where(energy > energy.max() * 0.01)[0]
    x = x[loud[0]:loud[-1] + 1]
    return x if len(x) >= SR else None


def load_coswara():
    """Up to 5 s per recording. The fold comes from the person, so nobody is in
    both training and test. Expects COSWARA_DIR/<date>/<person>/<kind>.wav."""
    rng = _rng("coswara")
    clips, speech = [], {f: [] for f in FOLDS}
    people = sorted(p for p in glob.glob(str(COSWARA / "2*" / "*")) if os.path.isdir(p))
    for kind in COSWARA_KINDS:
        bad = _bad_recordings(kind)
        for p in people:
            person = os.path.basename(p)
            if f"{person}_{kind}" in bad:
                continue
            x = _load_trimmed(os.path.join(p, kind + ".wav"))
            if x is None:
                continue
            fold = zlib.crc32(person.encode()) % 5 + 1
            if kind == "counting-normal":
                speech[fold].append(x)
            s = int(rng.integers(0, max(1, len(x) - 5 * SR)))
            clips.append((x[s:s + 5 * SR], fold, kind))
    return clips, speech


def simulate_rooms(per_fold: int = 12):
    """Impulse responses for shoebox rooms, 2-5 m from source to wall microphone.
    Scaled so that direct sound at 1 m has level 1."""
    import pyroomacoustics as pra
    rng = np.random.default_rng(7)
    rooms = {}
    for f in FOLDS:
        rooms[f] = []
        while len(rooms[f]) < per_fold:
            dim = np.array([rng.uniform(4, 10), rng.uniform(4, 10), rng.uniform(2.6, 3.6)])
            try:
                absorb, order = pra.inverse_sabine(rng.uniform(0.3, 0.9), dim)
            except ValueError:
                continue
            mic = np.array([0.3, dim[1] / 2, 2.2])
            for _ in range(100):
                src = np.array([rng.uniform(0.5, dim[0] - 0.5),
                                rng.uniform(0.5, dim[1] - 0.5), 1.2])
                if 2 <= np.linalg.norm(src - mic) <= 5:
                    break
            else:
                continue
            room = pra.ShoeBox(dim, fs=SR, materials=pra.Material(absorb),
                               max_order=min(order, 12))
            room.add_source(src)
            room.add_microphone(mic)
            room.compute_rir()
            rooms[f].append((room.rir[0][0] * 4 * np.pi).astype(np.float32))
    return rooms


class Conditions:
    """clean | noise (0 dB) | speech (5 dB) | room (echo, 2-5 m, 10 dB noise) | train"""

    def __init__(self, esc, speech, rooms, name: str):
        self.noise = {f: [x for x, g, c in esc if g == f and c in rc.NOISE_CLASSES]
                      for f in FOLDS}
        self.speech, self.rooms, self.name = speech, rooms, name.split("_")[-1]
        self.rng = _rng(name)

    def _echo(self, x, f):
        r = self.rooms[f][self.rng.integers(len(self.rooms[f]))]
        return fftconvolve(x, r)[:len(x)].astype(np.float32)

    def _add(self, x, bank, snr):
        return mix_noise(x, bank[self.rng.integers(len(bank))], snr, self.rng).astype(np.float32)

    def __call__(self, x, f):
        rng = self.rng
        if self.name == "noise":
            x = self._add(x, self.noise[f], 0.0)
        elif self.name == "speech":
            x = self._add(x, self.speech[f], 5.0)
        elif self.name == "room":
            x = self._add(self._echo(x, f), self.noise[f], 10.0)
        elif self.name == "train":
            if rng.random() < 0.7:
                x = self._echo(x, f)
            if rng.random() < 0.5:
                x = self._add(x, self.speech[f], rng.uniform(0, 15))
            if rng.random() < 0.5:
                x = self._add(x, self.noise[f], rng.uniform(0, 15))
            x = x * 10 ** (rng.uniform(-10, 6) / 20)
        x = x / max(1.0, float(np.abs(x).max()))
        return np.pad(x, (0, max(0, SR - len(x)))).astype(np.float32)


def build(name: str):
    """name is esc_<condition> or cos_<condition>. Returns clips, folds, categories."""
    esc = load_esc()
    cos, speech = load_coswara()
    data = esc if name.startswith("esc") else cos
    cond = Conditions(esc, speech, simulate_rooms(), name)
    return ([cond(x, f) for x, f, _ in data], np.array([d[1] for d in data]),
            np.array([d[2] for d in data]))
