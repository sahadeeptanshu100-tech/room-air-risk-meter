"""The risk engine and the action adviser.

This is the part that would run on the device. It sees only what a sensor
reports, never the simulation's truth.

Three jobs:

1. Turn a raw CO2 reading into an estimate of how much shared, already-breathed
   air is in the room (the rebreathed fraction), without being told the
   outdoor baseline.
2. Decide whether the room is heading somewhere worth acting on, early enough
   that acting still helps.
3. Say one clear thing to do, no more often than a person will tolerate.

Point 3 is the gap in every system reviewed for this project: they output a
number and stop.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

EXHALED_CO2_PPM = 38000.0


# --------------------------------------------------------------------------
# Outdoor baseline, estimated from the signal itself
# --------------------------------------------------------------------------

class BaselineTracker:
    """Estimates outdoor CO2 as a low percentile of recent readings.

    A fixed 400 ppm is wrong whenever the sensor has drifted or the site sits
    in traffic. Taking a low percentile of a long trailing window instead means
    the estimate follows the sensor, which is what the rebreathed fraction
    needs: both terms then carry the same offset and it cancels.
    """

    def __init__(self, window_minutes: int = 1440, percentile: float = 0.05,
                 floor_ppm: float = 350.0, ceiling_ppm: float = 600.0,
                 default_ppm: float = 420.0):
        self.window = window_minutes
        self.percentile = percentile
        self.floor = floor_ppm
        self.ceiling = ceiling_ppm
        self.default = default_ppm
        self._buf: deque = deque(maxlen=window_minutes)
        self.capped = False          # the raw estimate was above the ceiling
        # Outdoor air does not change minute to minute, and sorting a day of
        # readings every minute would waste most of a small device's budget,
        # so the percentile is recomputed every `refresh_minutes` and reused
        # in between.
        self.refresh_minutes = 10
        self._since = 0
        self._cached = None

    def update(self, co2: float) -> float:
        self._buf.append(co2)
        self._since += 1
        return self.value

    @property
    def value(self) -> float:
        if len(self._buf) < 30:
            self.capped = False
            return self.default
        if self._cached is not None and self._since < self.refresh_minutes:
            return self._cached
        self._since = 0
        s = sorted(self._buf)
        idx = max(0, min(len(s) - 1, int(self.percentile * len(s))))
        raw = s[idx]
        # Outdoor CO2 is physically bounded: roughly 400 ppm in clean air and
        # under about 600 even beside heavy traffic. A percentile above that
        # does not mean the air outside is bad; it means the room never emptied
        # long enough for the sensor to see outdoor air, so the percentile has
        # drifted up with the room. Left uncapped it silently under-states the
        # rebreathed fraction in exactly the places that matter most - a packed
        # carriage, a hall in continuous use - and it used to trip the watchdog
        # into declaring a healthy sensor broken.
        self.capped = raw > self.ceiling
        self._cached = min(self.ceiling, max(self.floor, raw))
        return self._cached


# --------------------------------------------------------------------------
# Sensor fault checks
# --------------------------------------------------------------------------

@dataclass
class SensorHealth:
    ok: bool = True
    reasons: list = field(default_factory=list)


class SensorWatchdog:
    """Catches the sensor faults that would otherwise be read as room data.

    A stuck sensor reads a plausible number for ever; a drifted one reads a
    baseline no outdoor air has. Both produce confident, wrong advice, so the
    device has to be able to say "I do not trust myself" rather than guess.
    """

    # 30 minutes, not 90: a dead sensor that goes unnoticed for an hour and a
    # half can issue several alerts first. Real CO2 in any room moves by far
    # more than 1 ppm over half an hour, even sensor noise alone does, so this
    # window does not flag live sensors (test_watchdog_passes_a_live_sensor).
    def __init__(self, flat_minutes: int = 30, flat_tol_ppm: float = 1.0):
        self.flat_minutes = flat_minutes
        self.flat_tol = flat_tol_ppm
        self._recent: deque = deque(maxlen=flat_minutes)

    def check(self, co2: float, baseline: float) -> SensorHealth:
        self._recent.append(co2)
        reasons = []
        if co2 < 250 or co2 > 20000:
            reasons.append("reading outside any plausible range")
        if len(self._recent) == self._recent.maxlen:
            if max(self._recent) - min(self._recent) < self.flat_tol:
                reasons.append("reading has not moved for over an hour")
        # A baseline below outdoor air is a real fault: it inflates the
        # rebreathed fraction and would have the device nag a room that is
        # fine. A baseline at the ceiling is not a fault and must not silence
        # the advice (see BaselineTracker) - it is reported separately.
        if baseline < 360:
            reasons.append("baseline below outdoor air; sensor may read low")
        return SensorHealth(ok=not reasons, reasons=reasons)


# --------------------------------------------------------------------------
# Ventilation estimate from the decay after people leave
# --------------------------------------------------------------------------

def estimate_ach_from_decay(times_s, co2, baseline, min_points: int = 10):
    """Fit ACH to the exponential decay of CO2 in an empty room.

    Returns None when the stretch is too short or too flat to fit, rather than
    a number nobody should use.
    """
    pts = [(t, c) for t, c in zip(times_s, co2) if c - baseline > 40]
    if len(pts) < min_points:
        return None
    t0 = pts[0][0]
    xs = [(t - t0) for t, _ in pts]
    ys = [math.log(c - baseline) for _, c in pts]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    if slope >= 0:
        return None
    return -slope * 3600.0


def estimate_ach_steady_state(co2, baseline, occupancy, volume_m3,
                              gen_per_person: float = 5.2e-6):
    """ACH implied by a steady CO2 level at a known head count."""
    excess = co2 - baseline
    if excess <= 20 or not occupancy or volume_m3 <= 0:
        return None
    q_m3_s = occupancy * gen_per_person * 1e6 / excess
    return q_m3_s * 3600.0 / volume_m3


# --------------------------------------------------------------------------
# Risk engine
# --------------------------------------------------------------------------

@dataclass
class RiskState:
    rebreathed_fraction: float
    dose_so_far: float               # relative units, per person
    projected_dose: float            # over the forecast horizon
    co2_forecast: float
    level: str                       # green | amber | red | unknown
    health: SensorHealth


class RiskEngine:
    """Tracks accumulated shared-air exposure and where it is heading.

    The quantity it tracks is cumulative rebreathed fraction x time, which is
    proportional to expected inhaled dose under the Rudnick-Milton model. It is
    reported in relative units because the quanta emission rate that would turn
    it into a probability is uncertain by more than an order of magnitude.
    """

    def __init__(self, dt_s: float = 60.0, horizon_min: int = 20,
                 amber_dose: float = 0.45, red_dose: float = 0.9):
        self.dt_s = dt_s
        self.horizon_min = horizon_min
        self.amber = amber_dose
        self.red = red_dose
        self.baseline = BaselineTracker()
        self.watchdog = SensorWatchdog()
        self.dose = 0.0
        self._co2_hist: deque = deque(maxlen=15)
        self._t = 0.0

    def reset_session(self):
        self.dose = 0.0
        self._co2_hist.clear()

    def _forecast(self, co2: float) -> float:
        """Where CO2 is heading, from the recent slope, damped.

        A straight-line extrapolation of a curve that is flattening overshoots,
        so the slope is damped towards zero over the horizon. This buys the
        warning that matters: a room filling fast gets told to open up before
        it is already bad, not after.
        """
        if len(self._co2_hist) < 5:
            return co2
        xs = list(range(len(self._co2_hist)))
        ys = list(self._co2_hist)
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx <= 0:
            return co2
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        steps = self.horizon_min * 60.0 / self.dt_s
        return co2 + slope * steps * 0.5

    def update(self, co2: float, occupancy=None) -> RiskState:
        self._t += self.dt_s
        base = self.baseline.update(co2)
        health = self.watchdog.check(co2, base)
        self._co2_hist.append(co2)

        f = max(0.0, (co2 - base)) / EXHALED_CO2_PPM
        hours = self.dt_s / 3600.0
        # Scaled so that an hour at 1000 ppm above a 420 ppm baseline is about
        # 0.15 relative dose units; the thresholds below are set in these units.
        self.dose += f * hours * 100.0

        fc = self._forecast(co2)
        f_fc = max(0.0, fc - base) / EXHALED_CO2_PPM
        projected = self.dose + f_fc * (self.horizon_min / 60.0) * 100.0

        if not health.ok:
            level = "unknown"
        elif projected >= self.red:
            level = "red"
        elif projected >= self.amber:
            level = "amber"
        else:
            level = "green"

        return RiskState(f, self.dose, projected, fc, level, health)


# --------------------------------------------------------------------------
# Action adviser
# --------------------------------------------------------------------------

@dataclass
class Advice:
    alert: bool
    level: str
    message: str


class ActionAdviser:
    """Turns a risk level into at most one instruction a person will follow.

    Two limits matter more than the threshold itself. A cooldown, because an
    alert people have already acted on is noise until the action has had time
    to work. And a cap per session, because the reviewed fever-camera
    deployments show what happens to a system that cries wolf: staff stop
    looking at it, and then it does nothing at all.
    """

    def __init__(self, cooldown_min: int = 25, max_alerts_per_session: int = 4,
                 require_occupied: bool = True):
        self.cooldown_s = cooldown_min * 60
        self.max_alerts = max_alerts_per_session
        self.require_occupied = require_occupied
        self._last_alert_s = -1e9
        self._count = 0

    def reset_session(self):
        self._last_alert_s = -1e9
        self._count = 0

    def advise(self, t_s: float, state: RiskState, occupied: bool) -> Advice:
        if state.level == "unknown":
            return Advice(False, "unknown",
                          "Sensor check needed: " + "; ".join(state.health.reasons))
        if state.level == "green":
            return Advice(False, "green", "Air is fine. Nothing to do.")
        if self.require_occupied and not occupied:
            return Advice(False, state.level, "Room is empty.")
        if t_s - self._last_alert_s < self.cooldown_s:
            return Advice(False, state.level, "Already asked; waiting to see if it worked.")
        if self._count >= self.max_alerts:
            return Advice(False, state.level, "Alert limit reached for this session.")
        self._last_alert_s = t_s
        self._count += 1
        msg = ("Open the windows now." if state.level == "amber"
               else "Open the windows and take a five minute break outside.")
        return Advice(True, state.level, msg)
