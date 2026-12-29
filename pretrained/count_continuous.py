"""Count coughs in continuous recordings, not in cut-up clips.

Data: EPFL edge-AI cough counting dataset (Orlandic et al., 2023, CC BY 4.0),
https://zenodo.org/records/7562332 - set EPFL_DIR to the unzipped folder.
Model: EfficientSED as published, nothing trained. The main result uses its usual
threshold of 0.5. A second result picks the threshold for each person using only
the other 14 people, so no one is scored with a threshold tuned on them.
Scoring: the event-based settings the dataset's authors recommend.
"""

from __future__ import annotations

import glob
import json
import os
import pathlib
import sys
from collections import defaultdict

import numpy as np
from scipy.io import wavfile
from timescoring import scoring
from timescoring.annotations import Annotation

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sed import SED, events                              # noqa: E402

FS = 100
THRESHOLDS = (0.5, 0.3, 0.2, 0.1, 0.05)
PARAM = scoring.EventScoring.Parameters(0.25, 0.25, 0.1, 0.6, 0)
ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    base = os.environ.get("EPFL_DIR", str(ROOT / "datasets" / "public_dataset"))
    mic = os.environ.get("EPFL_MIC", "outward_facing_mic.wav")
    part, parts = (int(a) for a in (sys.argv[1:3] or (0, 1)))
    files = sorted(glob.glob(f"{base}/**/{mic}", recursive=True))
    people = sorted({f[len(base):].strip("/").split("/")[0] for f in files})
    mine = set(people[part::parts])
    model, rows = SED(), []
    for f in files:
        rel = f[len(base):].strip("/").split("/")
        if rel[0] not in mine:
            continue
        sr, x = wavfile.read(f)
        assert sr == 16000
        x = x.astype(np.float64) / (1 << 29)             # scaling from the authors' loader
        x = np.clip(x - x.mean(), -1, 1)
        truth_path = os.path.join(os.path.dirname(f), "ground_truth.json")
        truth = []
        if os.path.exists(truth_path):
            g = json.load(open(truth_path))
            truth = list(zip(g["start_times"], g["end_times"]))
        elif rel[4] == "cough":
            continue                                     # cough recording without labels
        p, n = model.long(x)[0], round(len(x) * FS / sr)
        for cut in THRESHOLDS:
            found = events(p, cut)
            s = scoring.EventScoring(Annotation(truth, FS, n), Annotation(found, FS, n), PARAM)
            rows.append(dict(person=rel[0], move=rel[2][4:], noise=rel[3][17:], sound=rel[4],
                             threshold=cut, seconds=len(x) / sr, true=int(s.refTrue), tp=int(s.tp),
                             fp=int(s.fp), labelled=len(truth), counted=len(found)))
    out = pathlib.Path(os.environ.get("COUGH_WORK_DIR", ROOT / "datasets" / "work"))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"continuous_{part}.json").write_text(json.dumps(rows))
    print(part, len(rows) // len(THRESHOLDS), "recordings")


def score(rows):
    tp, fp, ref = (sum(r[k] for r in rows) for k in ("tp", "fp", "true"))
    hours = sum(r["seconds"] for r in rows) / 3600
    return dict(recordings=len(rows), hours=round(hours, 2), coughs=ref, found=tp, false_alarms=fp,
                recall=round(tp / ref, 3) if ref else None,
                precision=round(tp / (tp + fp), 3) if ref and tp + fp else None,
                f1=round(2 * tp / (ref + tp + fp), 3) if ref else None,
                false_alarms_per_hour=round(fp / hours, 1))


def correlation(rows):
    return round(float(np.corrcoef([r["labelled"] for r in rows], [r["counted"] for r in rows])[0, 1]), 3)


def summary(rows):
    """Cough recordings, look-alike sounds, and a 95% interval that resamples people."""
    cough = [r for r in rows if r["sound"] == "cough"]
    by = defaultdict(list)
    for r in cough:
        by[r["person"]].append(r)
    rng, ids = np.random.default_rng(0), sorted(by)
    boot = [score([r for i in rng.integers(0, len(ids), len(ids)) for r in by[ids[i]]])["f1"]
            for _ in range(1000)]
    recalls = [score(by[i])["recall"] for i in ids]
    out = {"cough recordings": score(cough),
           "f1 95% interval": np.round(np.percentile(boot, [2.5, 97.5]), 3).tolist(),
           "recall, worst and best person": [min(recalls), max(recalls)],
           "coughs labelled": sum(r["labelled"] for r in cough),
           "coughs counted": sum(r["counted"] for r in cough),
           "count correlation per recording": correlation(cough)}
    for k in ("laugh", "throat_clearing", "deep_breathing"):
        out[f"false alarms per hour, {k}"] = score([r for r in rows if r["sound"] == k])["false_alarms_per_hour"]
    return out


def report():
    work = pathlib.Path(os.environ.get("COUGH_WORK_DIR", ROOT / "datasets" / "work"))
    rows = [r for p in sorted(work.glob("continuous_*.json")) for r in json.loads(p.read_text())]
    # That background holds a second person's coughs with no labels, so an alarm
    # there may be right. It is kept out of the main numbers.
    main_rows = [r for r in rows if r["noise"] != "someone_else_cough"]
    at = {c: [r for r in main_rows if r["threshold"] == c] for c in THRESHOLDS}
    picked, cuts = [], {}
    for person in sorted({r["person"] for r in rows}):
        cuts[person] = max(THRESHOLDS, key=lambda c: score([r for r in at[c] if r["person"] != person])["f1"])
        picked += [r for r in at[cuts[person]] if r["person"] == person]
    res = {"people": len(cuts), "threshold 0.5": summary(at[0.5]),
           "threshold picked on the other people": summary(picked), "picked thresholds": cuts,
           "every threshold (picked on the same people, so optimistic)": {str(c): summary(at[c]) for c in THRESHOLDS},
           "background with someone else coughing, 0.5": summary(
               [r for r in rows if r["noise"] == "someone_else_cough" and r["threshold"] == 0.5])}
    groups = defaultdict(list)
    for r in at[0.5]:
        if r["sound"] == "cough":
            groups[f"background={r['noise']}"].append(r)
            groups[f"moving={r['move']}"].append(r)
    res["cough recordings by condition, 0.5"] = {k: score(v) for k, v in sorted(groups.items())}
    (ROOT / "results" / "cough_continuous_results.json").write_text(json.dumps(res, indent=2))
    for k in ("threshold 0.5", "threshold picked on the other people", "picked thresholds",
              "background with someone else coughing, 0.5"):
        print(k, json.dumps(res[k], indent=1))


if __name__ == "__main__":
    report() if sys.argv[1:] == ["report"] else main()
