"""Count coughs one by one, including coughs that run together.

    python3 pretrained/count_bouts.py features recorded   # and: features room
    python3 pretrained/count_bouts.py train FOLD          # 0 to 4
    python3 pretrained/count_bouts.py report

EfficientSED finds coughing, but joins quick coughs into one event. This trains
a small network to mark where each cough STARTS, using the published detector's
output and a spectrogram, then counts the starts.

Data: EPFL cough counting dataset (see count_continuous.py), 15 people. Each fold
holds out 3 people for the test. Of the other 12, 9 train the network and 3
choose when to stop and which threshold to use, so nothing is tuned on the people
it is scored on. The background with a second, unlabelled person coughing is left out.
"""

from __future__ import annotations

import glob
import json
import os
import pathlib
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from audio import ROOT, WORK, Conditions, load_esc, simulate_rooms    # noqa: E402

SR, HOP = 16000, 320                                     # one frame every 20 ms
STEP = HOP / SR
MELS = 40
TOLERANCE = 0.25                                         # s, as in the dataset authors' scoring
FOLDS = 5
CONDITIONS = ("recorded", "room")
SOUNDS = ("cough", "laugh", "throat_clearing", "deep_breathing")
SMOOTH = (1, 3, 5)                                       # frames, for the loudness-peak rule
RISE = (3, 6, 9, 12)                                     # dB, for the loudness-peak rule
CUTS = np.round(np.arange(0.1, 0.95, 0.05), 2)


def base():
    return os.environ.get("EPFL_DIR", str(ROOT / "datasets" / "public_dataset"))


def people():
    ids = sorted(p for p in os.listdir(base()) if p.isdigit())
    return [ids[i] for i in np.random.default_rng(1).permutation(len(ids))]


def fold_of(person):
    return people().index(person) % FOLDS


def make_features(condition):
    """Log-mel frames, detector output and labelled cough starts for each recording."""
    import librosa
    import torch
    from sed import SED
    torch.set_num_threads(1)
    sed, room, out, meta = SED(), None, {}, []
    if condition == "room":                              # echo at 2-5 m plus noise 10 dB quieter
        room = Conditions(load_esc(), {}, simulate_rooms(), "epfl_room")
        room.noise = {f: [np.tile(x, 8) for x in v] for f, v in room.noise.items()}
    for path in sorted(glob.glob(f"{base()}/**/outward_facing_mic.wav", recursive=True)):
        rel = path[len(base()):].strip("/").split("/")
        person, trial, move, noise, sound = rel[:5]
        if noise.endswith("someone_else_cough"):
            continue
        truth = pathlib.Path(path).with_name("ground_truth.json")
        starts = []
        if truth.exists():
            starts = sorted(json.loads(truth.read_text())["start_times"])
        elif sound == "cough":
            continue                                     # cough recording without labels
        x = wavfile.read(path)[1].astype(np.float64) / (1 << 29)
        x = np.clip(x - x.mean(), -1, 1).astype(np.float32)
        if room:
            x = room(x, fold_of(person) + 1)
        mel = librosa.feature.melspectrogram(y=x, sr=SR, n_fft=512, hop_length=HOP, n_mels=MELS, fmin=60)
        mel = np.log10(mel + 1e-6)
        p = np.repeat(sed.long(x), 2, axis=1)            # 40 ms -> 20 ms frames
        n = min(mel.shape[1], p.shape[1])
        loud = 10 * np.log10(librosa.feature.rms(y=x, frame_length=640, hop_length=HOP)[0, :n] ** 2 + 1e-8)
        key = str(len(meta))
        out["f" + key] = np.concatenate([mel[:, :n], p[:, :n], loud[None]]).astype(np.float16)
        out["s" + key] = np.array(starts, dtype=np.float32)
        meta.append(dict(person=person, move=move[4:], noise=noise[17:], sound=sound, seconds=len(x) / SR))
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(WORK / f"bouts_{condition}.npz", meta=json.dumps(meta), **out)
    print("done", condition, len(meta), "recordings")


def load(condition):
    d = np.load(WORK / f"bouts_{condition}.npz")
    rows = json.loads(str(d["meta"]))
    for i, r in enumerate(rows):
        r["x"], r["starts"] = d[f"f{i}"].astype(np.float32), d[f"s{i}"]
    return rows


def match(truth, found):
    """One-to-one: a detection can explain one labelled cough, not several."""
    i = j = hits = 0
    truth, found = np.sort(truth), np.sort(found)
    while i < len(truth) and j < len(found):
        d = found[j] - truth[i]
        if abs(d) <= TOLERANCE:
            hits, i, j = hits + 1, i + 1, j + 1
        elif d > 0:
            i += 1
        else:
            j += 1
    return hits


# Three ways to turn a recording into cough start times ------------------------

def by_event(r, cut):
    """Each unbroken stretch above the threshold is one cough."""
    on = np.concatenate([[0], (r["x"][MELS] > cut).astype(int), [0]])
    return np.where(np.diff(on) == 1)[0] * STEP


def by_loudness(r, cut, smooth, rise):
    """Inside coughing, each rise and fall in loudness is one cough."""
    level = np.convolve(np.pad(r["x"][-1], smooth // 2, mode="edge"), np.ones(smooth) / smooth, "valid")
    peaks = find_peaks(level, prominence=rise, distance=10)[0]
    return np.array([p for p in peaks if r["x"][MELS][max(0, p - 2):p + 3].max() > cut]) * STEP


def by_network(p, cut):
    """Each peak in the predicted chance of a cough starting is one cough."""
    return find_peaks(np.concatenate([[0], p, [0]]), height=cut, distance=8)[0] * STEP - STEP


def f1(rows, finder):
    hits = found = truth = 0
    for r in rows:
        t = finder(r)
        hits, found, truth = hits + match(r["starts"], t), found + len(t), truth + len(r["starts"])
    return 2 * hits / max(1, found + truth)


def network(channels=48):
    import torch.nn as nn
    layers, width = [], MELS + 3
    for dilation in (1, 1, 2, 4, 8):
        layers += [nn.Conv1d(width, channels, 5, padding=2 * dilation, dilation=dilation),
                   nn.BatchNorm1d(channels), nn.ReLU(), nn.Dropout(0.2)]
        width = channels
    return nn.Sequential(*layers, nn.Conv1d(channels, 1, 1))


def inputs(r):
    x = r["x"][:MELS + 3].copy()
    x[:MELS] = (x[:MELS] + 2) / 2
    x[MELS:] = np.log10(x[MELS:] + 1e-4) / 2 + 1
    return x


def target(r):
    t = np.arange(r["x"].shape[1]) * STEP
    y = np.zeros(len(t), dtype=np.float32)
    for s in r["starts"]:
        y = np.maximum(y, np.exp(-0.5 * ((t - s) / 0.03) ** 2))
    return y


def fit_network(fit_rows, stop_rows, seed, crop=400, epochs=30, patience=6):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net, X, Y = network(), [inputs(r) for r in fit_rows], [target(r) for r in fit_rows]
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    best, state, wait = -1, None, 0
    for _ in range(epochs):
        net.train()
        order = rng.permutation(len(X))
        for i in range(0, len(order), 16):
            xb, yb = [], []
            for k in order[i:i + 16]:
                a = int(rng.integers(0, max(1, X[k].shape[1] - crop)))
                x, y = X[k][:, a:a + crop].copy(), Y[k][a:a + crop]
                x[:MELS] += rng.uniform(-0.5, 0.25)      # louder or quieter, -10 to +5 dB
                pad = crop - x.shape[1]
                xb.append(np.pad(x, ((0, 0), (0, pad)), mode="edge"))
                yb.append(np.pad(y, (0, pad)))
            z = net(torch.from_numpy(np.stack(xb)))[:, 0]
            y = torch.from_numpy(np.stack(yb))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y, weight=1 + 4 * y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        P = predict(net, stop_rows)
        score = max(f1(P, lambda r, c=c: by_network(r["p"], c)) for c in CUTS[::2])
        if score > best:
            best, wait = score, 0
            state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait == patience:
                break
    net.load_state_dict(state)
    return net


def predict(net, rows):
    import torch
    net.eval()
    with torch.inference_mode():
        return [{**r, "p": torch.sigmoid(net(torch.from_numpy(inputs(r))[None]))[0, 0].numpy()} for r in rows]


def train(fold):
    import torch
    torch.set_num_threads(1)
    ids, data = people(), {c: load(c) for c in CONDITIONS}
    test = {p for p in ids if fold_of(p) == fold}
    stop = {p for p in ids if fold_of(p) == (fold + 1) % FOLDS}

    def part(names, group):
        return [r for c in names for r in data[c] if r["person"] in group]

    rest, out = set(ids) - test - stop, []
    tune = {c: part([c], (rest | stop)) for c in CONDITIONS}
    for c in CONDITIONS:                                 # simple rules: settings from the 12 others
        cut = max(CUTS, key=lambda q: f1(tune[c], lambda r: by_event(r, q)))
        rule = max(((q, s, h) for q in (0.05, 0.1, 0.2, 0.3) for s in SMOOTH for h in RISE),
                   key=lambda k: f1(tune[c], lambda r: by_loudness(r, *k)))
        for r in part([c], test):
            out.append((c, "one per event, 0.5", r, by_event(r, 0.5)))
            out.append((c, "one per event, tuned", r, by_event(r, cut)))
            out.append((c, "loudness peaks", r, by_loudness(r, *rule)))
        print(fold, c, "event cut", cut, "loudness", rule)
    for name, use in (("network, trained as recorded", ("recorded",)), ("network, trained with echo too", CONDITIONS)):
        net = fit_network(part(use, rest), part(use, stop), seed=fold)
        P = predict(net, part(use, stop))
        cut = max(CUTS, key=lambda q: f1(P, lambda r: by_network(r["p"], q)))
        for c in CONDITIONS:
            for r in predict(net, part([c], test)):
                out.append((c, name, r, by_network(r["p"], cut)))
        print(fold, name, "cut", cut, "parameters", sum(p.numel() for p in net.parameters()))
    rows = [dict(condition=c, method=m, person=r["person"], sound=r["sound"], noise=r["noise"], move=r["move"],
                 seconds=r["seconds"], starts=np.round(r["starts"], 3).astype(float).tolist(),
                 found=np.round(t, 3).astype(float).tolist()) for c, m, r, t in out]
    (WORK / f"bouts_{fold}.json").write_text(json.dumps(rows))


def summary(rows):
    cough = [r for r in rows if r["sound"] == "cough"]
    n = np.array([len(r["starts"]) for r in cough])
    k = np.array([len(r["found"]) for r in cough])
    h = np.array([match(r["starts"], r["found"]) for r in cough])
    who = np.array([r["person"] for r in cough])
    ids = np.unique(who)
    score = lambda m: 2 * h[m].sum() / (n[m].sum() + k[m].sum())             # noqa: E731
    rng, boot = np.random.default_rng(0), []
    for _ in range(1000):                                # resample people, not coughs
        boot.append(score(np.concatenate([np.where(who == p)[0] for p in rng.choice(ids, len(ids))])))
    ratio = [k[who == p].sum() / n[who == p].sum() for p in ids]
    # Coughs here are so close together that detections at the wrong times still
    # match some by luck. Moving every detection by half a recording shows how many.
    lucky = sum(match(r["starts"], (np.array(r["found"]) + r["seconds"] / 2) % r["seconds"]) for r in cough)
    out = {"coughs": int(n.sum()), "counted": int(k.sum()), "matched": int(h.sum()),
           "recall": round(h.sum() / n.sum(), 3), "precision": round(h.sum() / k.sum(), 3),
           "f1": round(score(np.ones(len(n), bool)), 3),
           "f1_95": np.round(np.percentile(boot, [2.5, 97.5]), 3).tolist(),
           "f1 with detections moved to wrong times": round(2 * lucky / (n.sum() + k.sum()), 3),
           "mean count error per recording": round(float(np.abs(n - k).mean()), 2),
           "count correlation": round(float(np.corrcoef(n, k)[0, 1]), 3),
           "counted / true, lowest and highest person": [round(min(ratio), 2), round(max(ratio), 2)]}
    for s in SOUNDS[1:]:
        o = [r for r in rows if r["sound"] == s]
        out[f"false counts per minute, {s}"] = round(sum(len(r["found"]) for r in o) * 60 / sum(r["seconds"] for r in o), 2)
    return out


def report():
    rows, res = [r for f in range(FOLDS) for r in json.loads((WORK / f"bouts_{f}.json").read_text())], {}
    for c in CONDITIONS:
        res[c] = {}
        for m in dict.fromkeys(r["method"] for r in rows):
            res[c][m] = summary([r for r in rows if r["condition"] == c and r["method"] == m])
            print(c, "|", m, "|", json.dumps(res[c][m]))
    n = np.mean([len(r["starts"]) for r in rows if r["sound"] == "cough"])
    res["average coughs per cough recording"] = round(float(n), 1)
    (ROOT / "results" / "cough_bout_results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    {"features": lambda: make_features(sys.argv[2]), "train": lambda: train(int(sys.argv[2])),
     "report": report}[sys.argv[1]]()
