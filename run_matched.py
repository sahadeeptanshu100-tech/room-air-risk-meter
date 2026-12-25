"""The headline comparison: each policy family at matched interruption rates.

Produces the exposure-cut against alerts-per-day curve for every family on the
held-out rooms, then compares the meter with each baseline at the operating
point where their alert rates match most closely, paired day by day with a
bootstrap interval on the difference.
"""

from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from airguard import experiment as ex
from run_simulations import mean, run_set, sweep_families, tune


def main(n_test_seeds=150):
    tuning = tune(ex.DEV_TYPES)
    amber = tuning["meter"]["amber"]
    red = tuning["meter"]["red"]
    print("=== Operating point chosen on development rooms only ===")
    print(f"meter amber {amber}, red {red:.2f}; "
          f"{tuning['meter']['alerts']:.1f} alerts/day and "
          f"{tuning['meter']['cut_pct']:.1f}% exposure cut on those rooms")
    if tuning["meter"]["alerts"] <= tuning["budget"]:
        print(f"(the biggest exposure cut within {tuning['budget']:.0f} alerts/day)")
    else:
        print(f"(no setting met the {tuning['budget']:.0f} alerts/day budget on "
              f"these rooms, so the least talkative setting was taken; a room "
              f"that is badly ventilated and busy cannot be fixed quietly)")

    seeds = list(range(1000, 1000 + n_test_seeds))
    families, doses, base = sweep_families(seeds, amber, red)

    print(f"\n=== Held-out rooms (metro carriage, school bus, prayer hall), "
          f"{n_test_seeds} days each ===")
    for fam, pts in families.items():
        print(f"\n{fam}")
        for p in sorted(pts, key=lambda q: q["alerts_per_day"]):
            print(f"  {p['label']:16s} {p['alerts_per_day']:5.1f} alerts/day   "
                  f"{p['cut_pct']:5.1f}% exposure cut "
                  f"[{p['ci'][0]:4.1f}, {p['ci'][1]:4.1f}]")

    # The meter at the setting the development rooms chose.
    meter_pts = families["air-risk meter"]
    target_label = f"amber {amber}"
    meter = next((p for p in meter_pts if p["label"] == target_label), None)
    if meter is None:
        meter = min(meter_pts, key=lambda p: abs(p["alerts_per_day"] - 8))
        target_label = meter["label"]
    meter_dose = doses[("air-risk meter", target_label)]
    rate = meter["alerts_per_day"]

    print(f"\n=== Matched comparison at the meter's chosen setting "
          f"({target_label}, {rate:.1f} alerts/day) ===")
    print("positive means the meter avoided more exposure than the baseline\n")
    matched = []
    for fam in ("fixed CO2 threshold", "people x minutes",
                "air-risk meter (no forecast)"):
        # The configuration of that family whose alert rate is closest.
        best = min(families[fam], key=lambda p: abs(p["alerts_per_day"] - rate))
        other = doses[(fam, best["label"])]
        # Paired, per day: difference in exposure avoided, as a share of the
        # no-system exposure on that same day.
        diff = [(o - m) / b if b > 0 else 0.0
                for b, m, o in zip(base, meter_dose, other)]
        lo, hi = ex.bootstrap_ci(diff, n_boot=4000, seed=11)
        verdict = ("meter better" if lo > 0 else
                   "baseline better" if hi < 0 else "no clear difference")
        matched.append({"family": fam, "config": best["label"],
                        "alerts_per_day": best["alerts_per_day"],
                        "cut_pct": best["cut_pct"],
                        "diff_pct": 100 * mean(diff),
                        "ci": [100 * lo, 100 * hi], "verdict": verdict})
        print(f"{fam:30s} {best['label']:16s} at {best['alerts_per_day']:5.1f} "
              f"alerts/day: {best['cut_pct']:5.1f}% cut; "
              f"difference {100 * mean(diff):+5.2f} points "
              f"[{100 * lo:+5.2f}, {100 * hi:+5.2f}]  -> {verdict}")

    out = {"tuning": tuning, "families": families, "matched": matched,
           "meter_point": {"label": target_label, **meter}}
    with open("matched_results.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nwrote matched_results.json")
    return out


if __name__ == "__main__":
    main()
