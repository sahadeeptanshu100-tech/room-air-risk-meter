"""Virtual version of the CO2 prompt trial: no people, simulated classrooms only.

Each virtual classroom runs N days. A coin flip decides whether each day is a
"prompt" day (alert above 1000 ppm) or a "silent" day. The analysis sees one
condition per day, as a real trial would. It shows how long a trial needs to be.
It cannot show that prompts work on real people: how often they act is assumed.
"""
import json
import pathlib
import random
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
from scipy.stats import ttest_ind

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from airguard.experiment import sample_scenario, make_schedule, run_day
from airguard.baselines import NoSystem, FixedThreshold

ROOMS, DAYS = 300, 60

def room(r):
    base = sample_scenario("classroom", 50_000 + r)
    base.sensor.stuck = False            # a dead sensor would be replaced
    out = []
    for d in range(DAYS):
        seed = 1_000_000 + r * 1000 + d
        day = replace(base, seed=seed, schedule=make_schedule("classroom", random.Random(seed)))
        s = run_day(day, NoSystem())
        p = run_day(day, FixedThreshold(1000.0, cooldown_min=25, max_alerts_per_session=4))
        out.append((s["minutes_over_1000"], p["minutes_over_1000"], p["alerts"], p["acted"], s["occupied_minutes"]))
    return out

if __name__ == "__main__":
    with Pool(4) as pool:
        A = np.array(pool.map(room, range(ROOMS), chunksize=5), float)   # room, day, field
    rng = np.random.default_rng(1)
    res = {"rooms": ROOMS, "silent_min": A[..., 0].mean(), "prompt_min": A[..., 1].mean(),
           "occupied_min": A[..., 4].mean(), "alerts_per_day": A[..., 2].mean(),
           "acted_share": A[..., 3].sum() / A[..., 2].sum(), "trials": []}
    eff = (A[..., 0] - A[..., 1]).mean(1)
    res["room_effect_quartiles"] = np.percentile(eff, [25, 50, 75]).tolist()
    for avail in (1.0, 0.5, 0.0):                # share of days a window can be opened
        for n in (10, 30, 60):                   # total school days
            hit = tot = 0; est = []
            for rep in range(10):
                for r in range(ROOMS):
                    days = rng.permutation(DAYS)[:n]
                    ok = rng.random(n) < avail
                    prompt_val = np.where(ok, A[r, days, 1], A[r, days, 0])
                    a, b = A[r, days[: n // 2], 0], prompt_val[n // 2 :]
                    est.append(a.mean() - b.mean())
                    pv = ttest_ind(a, b, equal_var=False).pvalue if a.std() + b.std() > 0 else 1.0
                    hit += pv < 0.05; tot += 1
            res["trials"].append({"window_usable_share": avail, "days": n, "mean_effect_min": float(np.mean(est)),
                                  "detected_share": hit / tot})
    print(json.dumps(res, indent=1))
    (pathlib.Path(__file__).resolve().parent / "results" / "virtual_trial_results.json").write_text(json.dumps(res, indent=1))
