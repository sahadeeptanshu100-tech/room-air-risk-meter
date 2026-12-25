"""The simulated trial: tune on three kinds of space, test on three it never saw.

The comparison is made at matched interruption rates. An earlier version of
this script compared each policy at one operating point, and the fixed 1000 ppm
rule came out ahead simply because it fired twice as often; measured per alert
it was behind. Comparing curves instead of points removes that artefact.

Run order
---------
1. Choose the meter's thresholds, and the people x minutes threshold, using
   only the development space types.
2. Sweep the alert budget from 1 to 6 per session for every policy, on the
   held-out space types, giving an exposure-cut against alerts-per-day curve.
3. Compare the policies where their alert rates match.
4. Check the ventilation estimate against the true air change rate.
"""

from __future__ import annotations

import json
import statistics as st
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from airguard import experiment as ex
from airguard.baselines import FixedThreshold, PeopleMinutes


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def run_set(space_types, seeds, policies, seed_offset=0):
    rows = []
    for stype in space_types:
        for s in seeds:
            scn = ex.sample_scenario(stype, s + seed_offset)
            for p in policies:
                rows.append(ex.run_day(scn, p))
    return rows


def pick(rows, name, key):
    return [r[key] for r in rows if r["policy"] == name]


#: Interruptions a person will put up with in a day before ignoring the device.
#: Stated up front as a design constraint, not fitted to the results.
ALERT_BUDGET_PER_DAY = 4.0


def tune(dev_types, n_seeds=60):
    """Thresholds chosen on development rooms only.

    The rule is: of the settings that stay inside the stated interruption
    budget, take the one that cuts exposure most. Choosing by exposure cut per
    alert instead is degenerate, because alerting less always scores better on
    that measure; an earlier version of this script did exactly that and picked
    the edge of its own grid.
    """
    seeds = list(range(n_seeds))
    base = mean([r["dose"] for r in run_set(dev_types, seeds, [ex.NoSystem()])])

    def choose(candidates):
        inside = [c for c in candidates if c["alerts"] <= ALERT_BUDGET_PER_DAY]
        if inside:
            return max(inside, key=lambda c: c["cut_pct"])
        return min(candidates, key=lambda c: c["alerts"])   # none fit: least noisy

    trace = []
    for amber in (0.15, 0.25, 0.40, 0.60, 0.85, 1.20, 1.70):
        for red_mult in (1.5, 2.2):
            pol = ex.make_policies(amber, amber * red_mult, 1e18, cap=4)[-1]
            rows = run_set(dev_types, seeds, [pol])
            a, d = mean([r["alerts"] for r in rows]), mean([r["dose"] for r in rows])
            cut = 100 * (base - d) / base
            trace.append({"amber": amber, "red": amber * red_mult, "alerts": a,
                          "cut_pct": cut, "cut_per_alert": cut / a if a else 0.0})
    best = choose(trace)

    pm_trace = []
    for thr in (200, 400, 800, 1600, 3200, 6400):
        rows = run_set(dev_types, seeds, [PeopleMinutes(thr, max_alerts_per_session=4)])
        a, d = mean([r["alerts"] for r in rows]), mean([r["dose"] for r in rows])
        cut = 100 * (base - d) / base
        pm_trace.append({"threshold": thr, "alerts": a, "cut_pct": cut,
                         "cut_per_alert": cut / a if a else 0.0})
    best_pm = choose(pm_trace)

    return {"meter": best, "people_minutes": best_pm, "budget": ALERT_BUDGET_PER_DAY,
            "meter_trace": trace, "pm_trace": pm_trace}


def sweep_families(seeds, amber_chosen, red_chosen):
    """Trace each policy family's own sensitivity knob on the held-out rooms.

    Sweeping the alert cap does not work: the 25-minute cooldown binds first,
    so caps above 2 give identical results. Each family's own knob - the ppm
    threshold, the person-minutes threshold, the meter's amber level - does
    move the alert rate, and gives curves that overlap enough to compare.
    """
    from airguard.engine import RiskEngine, ActionAdviser
    from airguard.baselines import EnginePolicy

    families = {"fixed CO2 threshold": [], "people x minutes": [],
                "air-risk meter": [], "air-risk meter (no forecast)": []}
    configs = []
    for ppm in (600, 700, 800, 900, 1000, 1200, 1500, 2000):
        configs.append(("fixed CO2 threshold", f"{ppm:.0f} ppm",
                        FixedThreshold(ppm, max_alerts_per_session=4)))
    for thr in (100, 200, 300, 400, 600, 800, 1200, 1600):
        configs.append(("people x minutes", f"{thr} person-min",
                        PeopleMinutes(thr, max_alerts_per_session=4)))
    for amber in (0.10, 0.15, 0.25, 0.40, 0.60, 0.85, 1.20, 1.70, 2.40):
        configs.append(("air-risk meter", f"amber {amber}",
                        EnginePolicy(RiskEngine(dt_s=ex.DT_S, horizon_min=20,
                                                amber_dose=amber, red_dose=amber * 1.5),
                                     ActionAdviser(max_alerts_per_session=4),
                                     name="air-risk meter")))
        configs.append(("air-risk meter (no forecast)", f"amber {amber}",
                        EnginePolicy(RiskEngine(dt_s=ex.DT_S, horizon_min=0,
                                                amber_dose=amber, red_dose=amber * 1.5),
                                     ActionAdviser(max_alerts_per_session=4),
                                     name="air-risk meter (no forecast)")))

    # Paired baseline: the same days with no system at all.
    base_rows = run_set(ex.TEST_TYPES, seeds, [ex.NoSystem()])
    base = [r["dose"] for r in base_rows]

    per_config_doses = {}
    for family, label, pol in configs:
        rows = run_set(ex.TEST_TYPES, seeds, [pol])
        dose = [r["dose"] for r in rows]
        alerts = mean([r["alerts"] for r in rows])
        cut = [(b - d) / b if b > 0 else 0.0 for b, d in zip(base, dose)]
        lo, hi = ex.bootstrap_ci(cut, n_boot=1000, seed=7)
        families[family].append({"label": label, "alerts_per_day": alerts,
                                 "cut_pct": 100 * mean(cut),
                                 "ci": [100 * lo, 100 * hi]})
        per_config_doses[(family, label)] = dose
    return families, per_config_doses, base


def main(n_test_seeds=150, caps=(1, 2, 3, 4, 6)):
    tuning = tune(ex.DEV_TYPES)
    print("=== Thresholds chosen on development rooms "
          "(classroom, office, waiting room) ===")
    print(f"meter            : amber {tuning['meter']['amber']}, "
          f"red {tuning['meter']['red']:.2f}  "
          f"({tuning['meter']['cut_per_alert']:.2f}% exposure cut per alert)")
    print(f"people x minutes : {tuning['people_minutes']['threshold']} person-minutes "
          f"({tuning['people_minutes']['cut_per_alert']:.2f}% per alert)")

    amber = tuning["meter"]["amber"]
    red = tuning["meter"]["red"]
    pm_thr = tuning["people_minutes"]["threshold"]

    seeds = list(range(1000, 1000 + n_test_seeds))
    curves: dict = {}
    saturation = None

    print(f"\n=== Held-out rooms (metro carriage, school bus, prayer hall), "
          f"{n_test_seeds} days each, alert budget swept ===")
    for cap in caps:
        policies = ex.make_policies(amber, red, pm_thr, cap=cap)
        rows = run_set(ex.TEST_TYPES, seeds, policies)
        base = pick(rows, "no system", "dose")
        if saturation is None:
            over = mean(pick(rows, "no system", "minutes_over_1000"))
            occ = mean(pick(rows, "no system", "occupied_minutes"))
            saturation = 100 * over / max(occ, 1e-9)
        for p in policies:
            if p.name == "no system":
                continue
            dose = pick(rows, p.name, "dose")
            alerts = mean(pick(rows, p.name, "alerts"))
            red_frac = [(b - d) / b if b > 0 else 0.0 for b, d in zip(base, dose)]
            lo, hi = ex.bootstrap_ci(red_frac, n_boot=1000, seed=cap)
            curves.setdefault(p.name, []).append({
                "cap": cap, "alerts_per_day": alerts,
                "cut_pct": 100 * mean(red_frac),
                "ci": [100 * lo, 100 * hi],
            })

    print(f"(with no system at all, these rooms sit above 1000 ppm "
          f"{saturation:.0f}% of their occupied time)\n")
    print(f"{'policy':34s} " + "  ".join(f"cap {c}" for c in caps))
    for name, pts in curves.items():
        cells = "  ".join(f"{p['cut_pct']:4.1f}%@{p['alerts_per_day']:4.1f}"
                          for p in pts)
        print(f"{name:34s} {cells}")
    print("\n(each cell is exposure cut @ alerts per day)")

    # Compare where the alert rates actually match, by interpolating each
    # policy's curve onto the meter's alert rates.
    def interp(pts, target):
        pts = sorted(pts, key=lambda p: p["alerts_per_day"])
        xs = [p["alerts_per_day"] for p in pts]
        ys = [p["cut_pct"] for p in pts]
        if target <= xs[0] or target >= xs[-1]:
            return None
        for i in range(1, len(xs)):
            if xs[i] >= target:
                w = (target - xs[i - 1]) / (xs[i] - xs[i - 1])
                return ys[i - 1] + w * (ys[i] - ys[i - 1])
        return None

    print("\n=== Matched on interruptions: exposure cut at the meter's alert rate ===")
    matched = []
    for p in curves["air-risk meter"]:
        rate = p["alerts_per_day"]
        row = {"alerts_per_day": rate, "air-risk meter": p["cut_pct"]}
        line = f"at {rate:4.1f} alerts/day:  meter {p['cut_pct']:5.1f}%"
        for other in ("fixed 1000 ppm", "fixed 800 ppm",
                      f"people x minutes > {pm_thr}"):
            v = interp(curves[other], rate)
            row[other] = v
            line += f"   {other.split('>')[0].strip()} " + (
                f"{v:5.1f}%" if v is not None else "  n/a")
        matched.append(row)
        print(line)

    # Does the forecast earn its place, at one matched budget?
    policies = ex.make_policies(amber, red, pm_thr, cap=4)
    rows = run_set(ex.TEST_TYPES, seeds, policies)
    fc = pick(rows, "air-risk meter", "dose")
    nofc = pick(rows, "air-risk meter (no forecast)", "dose")
    diff = [(b - a) / b if b > 0 else 0.0 for b, a in zip(nofc, fc)]
    lo, hi = ex.bootstrap_ci(diff, n_boot=2000, seed=2)
    print(f"\nForecast vs no forecast (cap 4): {100 * mean(diff):+.2f}% further "
          f"exposure cut [{100 * lo:+.2f}, {100 * hi:+.2f}]")

    # Per space type at cap 4, so one average cannot hide a room where it fails.
    print("\n=== By space type (cap 4, exposure cut vs no system) ===")
    per_type = {}
    for stype in ex.TEST_TYPES:
        base = [r["dose"] for r in rows
                if r["policy"] == "no system" and r["space_type"] == stype]
        per_type[stype] = {}
        line = f"{stype:16s}"
        for name in ("fixed 1000 ppm", f"people x minutes > {pm_thr}",
                     "air-risk meter"):
            d = [r["dose"] for r in rows
                 if r["policy"] == name and r["space_type"] == stype]
            a = mean([r["alerts"] for r in rows
                      if r["policy"] == name and r["space_type"] == stype])
            cut = 100 * mean([(b - x) / b if b > 0 else 0.0 for b, x in zip(base, d)])
            per_type[stype][name] = {"cut_pct": cut, "alerts_per_day": a}
            line += f"   {name.split('>')[0].strip()[:14]}: {cut:5.1f}% @{a:4.1f}"
        print(line)

    # Ventilation estimate accuracy.
    vent = [v for v in (ex.ventilation_accuracy(ex.sample_scenario(t, s))
                        for t in ex.TEST_TYPES for s in seeds[:80]) if v]
    errs = [abs(v["rel_error"]) for v in vent]
    print(f"\n=== Ventilation estimate ({len(vent)} fittable empty-room stretches "
          f"out of {3 * 80} room-days) ===")
    vent_out = {"n": len(vent), "n_possible": 3 * 80}
    if errs:
        print(f"median absolute error {100 * st.median(errs):.1f}% of the true air "
              f"change rate; {100 * mean([e < 0.25 for e in errs]):.0f}% within 25%")
        vent_out |= {"median_abs_rel_error": st.median(errs),
                     "within_25pct": mean([e < 0.25 for e in errs])}

    out = {"tuning": tuning, "curves": curves, "matched": matched,
           "saturation_pct_over_1000_no_system": saturation,
           "forecast_gain_pct": 100 * mean(diff),
           "forecast_ci_pct": [100 * lo, 100 * hi],
           "per_type": per_type, "ventilation": vent_out,
           "pm_threshold": pm_thr, "amber": amber, "red": red}
    with open("simulation_results.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nwrote simulation_results.json")
    return out


if __name__ == "__main__":
    main()
