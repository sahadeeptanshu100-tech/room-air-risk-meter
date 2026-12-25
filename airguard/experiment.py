"""Scenario generator and the simulated trial that compares policies.

The comparison is deliberately set up so the meter can lose. Every policy sees
the same room, the same day, the same sensor faults and the same people. The
only difference is when it tells someone to open a window. What is measured is
the shared-air exposure that results and the number of interruptions it cost.

The outcome measured is exposure, not infections. The simulation cannot say
anything about infections, and neither can the device.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .physics import (Room, SensorModel, OccupancyReport, ExposureModel,
                      step_co2)
from .engine import RiskEngine, ActionAdviser, estimate_ach_from_decay
from .baselines import (NoSystem, FixedThreshold, PeopleMinutes, EnginePolicy)

DT_S = 60.0

# Six kinds of crowded space. The first three are used to choose thresholds,
# the last three are never seen until the final test.
#
# `ach_range` is the plausible span of baseline ventilation for that kind of
# space, and it is not the same everywhere: a sealed winter classroom can sit
# below 0.5 air changes an hour, while a metro carriage with mechanical
# ventilation and doors opening every few minutes runs an order of magnitude
# higher. Giving every space the same low range made the crowded ones saturate,
# which flattered any policy that simply alerted as often as it was allowed.
SPACE_TYPES = {
    "classroom":      dict(volume_m3=180.0, design_occupancy=26, activity="child_sitting",
                           action_ach_gain=2.2, action_minutes=20),
    "office":         dict(volume_m3=320.0, design_occupancy=16, activity="adult_sitting",
                           action_ach_gain=1.6, action_minutes=25),
    "waiting_room":   dict(volume_m3=130.0, design_occupancy=14, activity="adult_sitting",
                           action_ach_gain=2.0, action_minutes=20),
    "metro_carriage": dict(volume_m3=105.0, design_occupancy=85, activity="adult_standing",
                           action_ach_gain=6.0, action_minutes=8),
    "school_bus":     dict(volume_m3=42.0, design_occupancy=48, activity="child_sitting",
                           action_ach_gain=6.0, action_minutes=10),
    "prayer_hall":    dict(volume_m3=1400.0, design_occupancy=190, activity="adult_active",
                           action_ach_gain=1.8, action_minutes=25),
}

ACH_RANGE = {
    "classroom":      (0.3, 4.0),
    "office":         (0.5, 6.0),
    "waiting_room":   (0.3, 4.0),
    "metro_carriage": (3.0, 20.0),
    "school_bus":     (1.5, 12.0),
    "prayer_hall":    (0.4, 4.0),
}

DEV_TYPES = ["classroom", "office", "waiting_room"]
TEST_TYPES = ["metro_carriage", "school_bus", "prayer_hall"]


@dataclass
class Scenario:
    room: Room
    sensor: SensorModel
    occ_report: OccupancyReport
    exposure: ExposureModel
    schedule: list                      # occupancy per minute
    comply_p: float                     # chance a person acts on an alert
    fatigue: float                      # how fast repeated alerts are ignored
    space_type: str = ""
    seed: int = 0


def make_schedule(space_type: str, rng: random.Random, minutes: int = 600) -> list:
    """Occupancy minute by minute over a day, with empty gaps between sessions."""
    design = SPACE_TYPES[space_type]["design_occupancy"]
    sched = [0] * minutes
    t = rng.randint(0, 45)
    while t < minutes - 20:
        if space_type in ("metro_carriage", "school_bus"):
            length = rng.randint(12, 40)
            gap = rng.randint(5, 25)
        elif space_type == "prayer_hall":
            length = rng.randint(25, 50)
            gap = rng.randint(90, 180)
        else:
            length = rng.randint(35, 70)
            gap = rng.randint(8, 30)
        load = rng.uniform(0.45, 1.05)
        n = max(1, int(round(design * load)))
        for i in range(t, min(minutes, t + length)):
            # People trickle in and out rather than appearing all at once.
            ramp = min(1.0, (i - t + 1) / 4.0, (t + length - i) / 3.0)
            sched[i] = max(0, int(round(n * ramp)))
        t += length + gap
    return sched


def sample_scenario(space_type: str, seed: int) -> Scenario:
    rng = random.Random(seed)
    cfg = dict(SPACE_TYPES[space_type])
    # Baseline ventilation, drawn log-uniformly over the range that kind of
    # space actually spans.
    lo, hi = ACH_RANGE[space_type]
    base_ach = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    outdoor = rng.uniform(400.0, 520.0)
    room = Room(name=space_type, base_ach=base_ach, outdoor_co2=outdoor, **cfg)

    # Sensor faults, including the ones that matter most: imperfect mixing and
    # the occasional dead sensor.
    stuck = rng.random() < 0.04
    sensor = SensorModel(
        bias_ppm=rng.gauss(0.0, 25.0),
        gain_error=rng.gauss(0.0, 0.025),
        noise_ppm=rng.uniform(4.0, 14.0),
        drift_ppm_per_day=rng.gauss(0.0, 12.0),
        mixing=math.exp(rng.gauss(0.0, 0.18)),
        stuck=stuck,
    )

    mode = rng.choices(["counted", "manual", "none"], weights=[0.4, 0.3, 0.3])[0]
    occ_report = OccupancyReport(mode=mode, miscount_sd=rng.uniform(0.0, 3.0),
                                 manual_lag_min=rng.randint(0, 30))

    exposure = ExposureModel(prevalence=rng.uniform(0.002, 0.04),
                             quanta_per_hour=math.exp(rng.uniform(math.log(2.0),
                                                                  math.log(80.0))))

    return Scenario(room=room, sensor=sensor, occ_report=occ_report,
                    exposure=exposure, schedule=make_schedule(space_type, rng),
                    comply_p=rng.uniform(0.25, 0.95),
                    fatigue=rng.uniform(0.05, 0.4),
                    space_type=space_type, seed=seed)


def run_day(scn: Scenario, policy, collect_series: bool = False) -> dict:
    """One simulated day under one policy."""
    rng = random.Random(scn.seed * 7919 + 13)   # same physics noise for every policy
    room = scn.room
    co2 = room.outdoor_co2 + rng.uniform(0, 40)
    extra_ach_until = -1
    dose = 0.0
    person_dose = 0.0
    alerts = 0
    acted = 0
    minutes_over_1000 = 0
    occupied_minutes = 0
    recent_alerts = 0.0
    last_manual = 0
    stuck_value = None
    series = {"t": [], "co2": [], "measured": [], "occ": [], "ach": [], "alert": []}

    policy.reset_session()
    prev_occ = 0

    for minute, true_occ in enumerate(scn.schedule):
        t_s = minute * DT_S
        if true_occ == 0 and prev_occ > 0:
            policy.reset_session()          # new session, new alert budget
        prev_occ = true_occ

        ach = room.base_ach + (room.action_ach_gain if minute < extra_ach_until else 0.0)
        co2 = step_co2(co2, true_occ, ach, room, DT_S)

        if scn.sensor.stuck:
            if stuck_value is None:
                stuck_value = scn.sensor.read(co2, room.outdoor_co2, t_s, rng)
            measured = stuck_value
        else:
            measured = scn.sensor.read(co2, room.outdoor_co2, t_s, rng)

        if minute % 15 == 0:
            last_manual = max(0, int(round(true_occ + rng.gauss(0, 2))))
        reported = scn.occ_report.report(true_occ, last_manual, rng)

        f_true = max(0.0, co2 - room.outdoor_co2) / 38000.0
        if true_occ > 0:
            occupied_minutes += 1
            d = scn.exposure.dose_rate_per_hour(f_true) * (DT_S / 3600.0)
            dose += d
            person_dose += d * true_occ
            if co2 > 1000:
                minutes_over_1000 += 1

        fired = policy.decide(t_s, measured, reported, true_occ > 0)
        if fired:
            alerts += 1
            recent_alerts += 1.0
            p = scn.comply_p * math.exp(-scn.fatigue * (recent_alerts - 1))
            if rng.random() < p:
                acted += 1
                extra_ach_until = minute + room.action_minutes
        recent_alerts *= math.exp(-DT_S / (2 * 3600.0))   # fatigue fades over hours

        if collect_series:
            series["t"].append(minute)
            series["co2"].append(co2)
            series["measured"].append(measured)
            series["occ"].append(true_occ)
            series["ach"].append(ach)
            series["alert"].append(1 if fired else 0)

    out = {
        "policy": policy.name,
        "space_type": scn.space_type,
        "seed": scn.seed,
        "dose": dose,
        "person_dose": person_dose,
        "risk": ExposureModel.infection_risk(dose),
        "alerts": alerts,
        "acted": acted,
        "minutes_over_1000": minutes_over_1000,
        "occupied_minutes": occupied_minutes,
        "base_ach": scn.room.base_ach,
        "sensor_stuck": scn.sensor.stuck,
        "mixing": scn.sensor.mixing,
    }
    if collect_series:
        out["series"] = series
    return out


def make_policies(amber: float, red: float, pm_threshold: float,
                  horizon_min: int = 20, cap: int = 4,
                  cooldown_min: int = 25) -> list:
    """The systems being compared, all on the same interruption budget.

    `cap` and `cooldown_min` are applied identically to every policy. Sweeping
    the cap is what produces comparable operating points: a policy that is
    simply allowed to speak more often will cut more exposure, so the only
    meaningful question is which one cuts more at the *same* number of
    interruptions.
    """
    kw = dict(cooldown_min=cooldown_min, max_alerts_per_session=cap)
    engine = RiskEngine(dt_s=DT_S, horizon_min=horizon_min, amber_dose=amber,
                        red_dose=red)
    engine_nofc = RiskEngine(dt_s=DT_S, horizon_min=0, amber_dose=amber,
                             red_dose=red)
    return [
        NoSystem(),
        FixedThreshold(1000.0, **kw),
        FixedThreshold(800.0, **kw),
        PeopleMinutes(pm_threshold, **kw),
        EnginePolicy(engine_nofc, ActionAdviser(**kw),
                     name="air-risk meter (no forecast)"),
        EnginePolicy(engine, ActionAdviser(**kw), name="air-risk meter"),
    ]


def ventilation_accuracy(scn: Scenario, n_minutes: int = 600) -> dict | None:
    """How close the decay-fit ventilation estimate gets to the true ACH.

    Only the stretches where the room empties can be fitted, which is the
    honest limitation: a room that is never empty never gets an estimate.
    """
    rng = random.Random(scn.seed * 104729 + 7)
    room = scn.room
    co2 = room.outdoor_co2
    ts, cs, occ = [], [], []
    for minute, true_occ in enumerate(scn.schedule[:n_minutes]):
        co2 = step_co2(co2, true_occ, room.base_ach, room, DT_S)
        m = scn.sensor.read(co2, room.outdoor_co2, minute * DT_S, rng)
        ts.append(minute * DT_S)
        cs.append(m)
        occ.append(true_occ)

    # Find the longest empty stretch that follows an occupied one.
    best = None
    i = 0
    while i < len(occ):
        if occ[i] == 0 and i > 0 and occ[i - 1] > 0:
            j = i
            while j < len(occ) and occ[j] == 0:
                j += 1
            if best is None or (j - i) > (best[1] - best[0]):
                best = (i, j)
            i = j
        else:
            i += 1
    if best is None or best[1] - best[0] < 12:
        return None

    lo, hi = best
    from .engine import BaselineTracker
    bt = BaselineTracker()
    for c in cs:
        bt.update(c)
    est = estimate_ach_from_decay(ts[lo:hi], cs[lo:hi], bt.value)
    if est is None:
        return None
    return {"space_type": scn.space_type, "seed": scn.seed,
            "true_ach": room.base_ach, "est_ach": est,
            "rel_error": (est - room.base_ach) / room.base_ach,
            "mixing": scn.sensor.mixing}


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 0):
    """Percentile bootstrap interval for a mean."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot)])
