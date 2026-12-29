"""Pretrained detectors on ESC-50 clips, clean and in harder conditions.

    python3 pretrained/run_clips.py features SET   # each SET in SETS; slow, run a few at once
    python3 pretrained/run_clips.py train FOLD     # 1 to 5
    python3 pretrained/run_clips.py report

VGGish stays frozen and a small classifier is trained on top. EfficientSED is
used as published, with no training here. Coughs are the positives; the other
49 classes, sneezing included, are negatives.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.optimize import minimize

from audio import FOLDS, ROOT, WORK, build

TESTS = ("clean", "noise", "speech", "room")
SETS = tuple(f"esc_{c}" for c in TESTS + ("train",)) + ("cos_clean", "cos_train", "cos_room")
# name: (ESC-50 training sets, Coswara training sets)
SETUPS = {"VGGish, noise only": (("clean", "noise"), ()),
          "VGGish, noise + speech + echo": (("clean", "noise", "train"), ()),
          "VGGish, all + Coswara coughs": (("clean", "noise", "train"), ("clean", "train"))}


def make_features(name):
    import torch
    torch.set_num_threads(1)
    from vggish import VGGish
    clips, fold, cat = build(name)
    net, t = VGGish(), time.time()
    out = {"vggish": np.array([net.clip(x) for x in clips], dtype=np.float32), "fold": fold, "cat": cat}
    if name in tuple(f"esc_{c}" for c in TESTS):
        from sed import SED, WINDOW
        sed, p = SED(), []
        for i in range(0, len(clips), 10):
            b = np.stack([np.pad(x[:WINDOW], (0, WINDOW - min(len(x), WINDOW))) for x in clips[i:i + 10]])
            p.append(sed.windows(b).max(axis=2))
        out["sed"] = np.concatenate(p)
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(WORK / f"{name}.npz", **out)
    print("done", name, round(time.time() - t), "s")


def fit(X, y, l2=0.1):
    """Class-weighted logistic regression, run to convergence."""
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    Z, y = ((X - mu) / sd).astype(np.float32), y.astype(np.float32)
    w_i = np.where(y > 0.5, 0.5 / y.mean(), 0.5 / (1 - y.mean())).astype(np.float32)

    def loss(w):
        s = Z @ w[:-1].astype(np.float32) + np.float32(w[-1])
        g = w_i * (1 / (1 + np.exp(-np.clip(s, -60, 60))) - y) / len(y)
        return (float((w_i * (np.logaddexp(0, s) - y * s)).mean() + l2 / 2 * w[:-1] @ w[:-1]),
                np.concatenate([Z.T @ g + l2 * w[:-1], [g.sum()]]).astype(np.float64))

    w = minimize(loss, np.zeros(Z.shape[1] + 1), jac=True, method="L-BFGS-B",
                 options={"maxiter": 100}).x
    return lambda Q: ((Q - mu) / sd) @ w[:-1] + w[-1]


def f1(y, p):
    return 2 * int((y & p).sum()) / max(1, int(y.sum()) + int(p.sum()))


def load():
    d = {n: dict(np.load(WORK / f"{n}.npz")) for n in SETS}
    for v in d.values():
        v["y"] = np.array([str(c).startswith("cough") for c in v["cat"]])
    return d


def train(test_fold):
    d, out = load(), {}
    rest = [f for f in FOLDS if f != test_fold]

    def pick(setup, folds):
        use = [d[f"esc_{c}"] for c in SETUPS[setup][0]] + [d[f"cos_{c}"] for c in SETUPS[setup][1]]
        m = [np.isin(u["fold"], folds) for u in use]
        return (np.concatenate([u["vggish"][i] for u, i in zip(use, m)]),
                np.concatenate([u["y"][i] for u, i in zip(use, m)]))

    for setup in SETUPS:
        s, y = [], []
        for inner in rest:                               # threshold never sees the test fold
            model = fit(*pick(setup, [f for f in rest if f != inner]))
            for c in SETUPS[setup][0]:
                u = d[f"esc_{c}"]
                s.append(model(u["vggish"][u["fold"] == inner]))
                y.append(u["y"][u["fold"] == inner])
        s, y = np.concatenate(s), np.concatenate(y)
        cut = max((f1(y, s >= q), q) for q in np.quantile(s[y], np.linspace(0, 0.95, 60)))[1]
        model = fit(*pick(setup, rest))
        for n in [f"esc_{c}" for c in TESTS] + ["cos_room"]:
            out[f"{setup}|{n}"] = model(d[n]["vggish"][d[n]["fold"] == test_fold]) >= cut
    np.savez(WORK / f"pred_{test_fold}.npz", **out)


def report():
    d, res = load(), {}
    pred = {t: np.load(WORK / f"pred_{t}.npz") for t in FOLDS}
    for n in [f"esc_{c}" for c in TESTS] + ["cos_room"]:
        y, fold, cat, res[n] = d[n]["y"], d[n]["fold"], d[n]["cat"], {}
        p = {}
        for s in SETUPS:
            p[s] = np.zeros(len(y), bool)
            for t in FOLDS:
                p[s][fold == t] = pred[t][f"{s}|{n}"]
        if "sed" in d[n]:
            p["EfficientSED, as published"] = d[n]["sed"][:, 0] > 0.5
        rng = np.random.default_rng(0)
        draws = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
        for s, q in p.items():
            wrong = q & ~y
            top = sorted(zip(*np.unique(cat[wrong], return_counts=True)), key=lambda z: -z[1])[:5]
            res[n][s] = {"f1": round(f1(y, q), 2),
                         "f1_95": np.round(np.percentile([f1(y[i], q[i]) for i in draws], [2.5, 97.5]), 2).tolist(),
                         "coughs": int(y.sum()), "found": int((q & y).sum()),
                         "others": int((~y).sum()), "false_alarms": int(wrong.sum()),
                         "mistaken_for_coughs": {str(a): int(b) for a, b in top}}
    (ROOT / "results" / "cough_pretrained_results.json").write_text(json.dumps(res, indent=2))
    for n in res:
        for s, v in res[n].items():
            print(n, "|", s, "|", v)


if __name__ == "__main__":
    {"features": lambda: make_features(sys.argv[2]), "train": lambda: train(int(sys.argv[2])),
     "report": report}[sys.argv[1]]()
