"""The headline figure: exposure avoided against interruptions, held-out rooms."""

from __future__ import annotations

import json
import os
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/"
              "sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = \
        check_figure = render_check = panel_crops = lambda *a, **k: {}
    focal_palette = None


HERE = pathlib.Path(__file__).resolve().parent


def main(path=str(HERE / "results" / "matched_results.json"),
         out=str(HERE / "results" / "exposure_vs_interruptions.png")):
    with open(path) as fh:
        R = json.load(fh)
    fams = R["families"]

    order = ["people x minutes", "fixed CO2 threshold",
             "air-risk meter (no forecast)", "air-risk meter"]
    labels = {"people x minutes": "people \u00d7 minutes (no CO\u2082)",
              "fixed CO2 threshold": "fixed CO\u2082 threshold",
              "air-risk meter (no forecast)": "air-risk meter, no forecast",
              "air-risk meter": "air-risk meter"}
    if callable(focal_palette):
        colors = focal_palette(order, focal="air-risk meter",
                               focal_color="#1f6fb2", other="muted")
    else:
        colors = ["#8a8a8a", "#6f6f6f", "#9a9a9a", "#1f6fb2"]
    markers = {"people x minutes": "D", "fixed CO2 threshold": "s",
               "air-risk meter (no forecast)": "v", "air-risk meter": "o"}
    dashes = {"people x minutes": (0, (5, 2)),
              "fixed CO2 threshold": (0, (1, 1.8)),
              "air-risk meter (no forecast)": (0, (3, 1, 1, 1)),
              "air-risk meter": "-"}

    print("plotted points per family:")
    for name in order:
        pts = sorted(fams[name], key=lambda p: p["alerts_per_day"])
        print(f"  {name}: {len(pts)} points, "
              f"{pts[0]['alerts_per_day']:.1f}-{pts[-1]['alerts_per_day']:.1f} "
              f"alerts/day, cut {min(p['cut_pct'] for p in pts):.1f}"
              f"-{max(p['cut_pct'] for p in pts):.1f}%")

    apply_figure_style(sizes=(9, 8, 7))
    fig, ax = plt.subplots(figsize=(7.0, 4.3), layout="constrained")

    for name, color in zip(order, colors):
        pts = sorted(fams[name], key=lambda p: p["alerts_per_day"])
        xs = [p["alerts_per_day"] for p in pts]
        ys = [p["cut_pct"] for p in pts]
        lo = [p["cut_pct"] - p["ci"][0] for p in pts]
        hi = [p["ci"][1] - p["cut_pct"] for p in pts]
        focal = name == "air-risk meter"
        ax.errorbar(xs, ys, yerr=[lo, hi], color=color, marker=markers[name],
                    linestyle=dashes[name], markersize=5 if focal else 3.6,
                    linewidth=2.1 if focal else 1.2, capsize=2, elinewidth=0.7,
                    label=labels[name], zorder=4 if focal else 2)

    mp = R["meter_point"]
    ax.annotate("setting chosen\non other rooms",
                xy=(mp["alerts_per_day"], mp["cut_pct"]),
                xytext=(mp["alerts_per_day"] - 1.1, mp["cut_pct"] - 5.0),
                fontsize=7, color="#4a4a4a",
                arrowprops=dict(arrowstyle="-", lw=0.7, color="#9a9a9a"))

    ax.set_xlabel("Interruptions per day")
    ax.set_ylabel("Shared-air exposure avoided (%)")
    ax.set_title("Held-out rooms: metro carriage, school bus, prayer hall")
    ax.margins(0.07)
    goodness_arrow(ax, "higher = better", loc="upper left", axis="y")
    fig.legend(loc="outside lower center", ncols=2)

    # Shows: Exposure avoided against interruptions: line plot with 95% intervals,
    # alerts per day across, percent exposure avoided up, four alerting policies on
    # held-out rooms. People x minutes reaches 11.4% and the air-risk meter 10.4%;
    # at a matched 13 alerts/day the meter is 0.99 points behind it [-1.58, -0.40].
    # Methods:
    # 1. 150 simulated days each for three room types never used for tuning.
    # 2. Every policy saw the same rooms, people, sensor faults and compliance.
    # 3. Each family's own sensitivity knob was swept to trace its curve: the ppm
    #    threshold, the person-minutes threshold, the meter's amber level.
    # 4. Exposure is cumulative rebreathed-air dose; avoided is measured against
    #    the same day with no system, paired day by day.
    # 5. Bars are 95% percentile bootstrap intervals over days.
    fig.savefig(out)
    check_figure(fig, out, final_width_in=7.0, min_pt=7)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
