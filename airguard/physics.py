"""Single-zone air physics for a shared room, plus a shared-air exposure model.

Everything here is the *ground truth* of the simulation. The risk engine in
engine.py never sees these values directly - it only sees what a sensor would
report. That separation is deliberate: it is the only way to find out whether
the engine's estimates are any good.

Units
-----
volume            m^3
ventilation (ACH) air changes per hour
CO2               ppm
time step         seconds
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# CO2 added to a litre of exhaled breath, above outdoor air, in ppm.
# Used by the Rudnick-Milton rebreathed-air formulation.
EXHALED_CO2_PPM = 38000.0

# CO2 generated per person, m^3/s. 0.0052 L/s is the usual figure for an adult
# at low activity (about 0.31 L/min); children generate less.
CO2_GEN_PER_PERSON = {
    "adult_sitting": 5.2e-6,
    "child_sitting": 4.0e-6,
    "adult_standing": 7.5e-6,
    "adult_active": 1.1e-5,
}


@dataclass
class Room:
    """A single well-defined air space."""

    name: str
    volume_m3: float
    design_occupancy: int
    base_ach: float                      # air changes per hour with everything shut
    activity: str = "adult_sitting"
    # How much extra ACH one realistic corrective action buys (open windows,
    # prop the door, turn the fan up), and how long it lasts before people
    # close it again.
    action_ach_gain: float = 2.0
    action_minutes: int = 20
    outdoor_co2: float = 420.0

    @property
    def gen_per_person(self) -> float:
        return CO2_GEN_PER_PERSON[self.activity]

    def steady_state_co2(self, occupancy: int, ach: float) -> float:
        """CO2 the room settles at, ppm. Useful as a sanity check."""
        if ach <= 0:
            return float("inf")
        q_m3_s = ach * self.volume_m3 / 3600.0
        return self.outdoor_co2 + occupancy * self.gen_per_person * 1e6 / q_m3_s


@dataclass
class SensorModel:
    """What a real CO2 sensor does to the truth.

    An NDIR sensor's datasheet accuracy is roughly +/-(30 ppm + 3% of reading),
    so `bias_ppm` and `gain_error` together stand for that. `mixing` is the
    larger problem: one sensor on one wall does not see the room average.
    """

    bias_ppm: float = 0.0
    gain_error: float = 0.0              # fractional, e.g. 0.03 = +3%
    noise_ppm: float = 8.0
    drift_ppm_per_day: float = 0.0
    mixing: float = 1.0                  # measured excess / true excess
    stuck: bool = False                   # sensor has frozen on one value

    def read(self, true_co2: float, outdoor: float, t_s: float, rng) -> float:
        excess = (true_co2 - outdoor) * self.mixing
        reading = outdoor + excess
        reading = reading * (1.0 + self.gain_error) + self.bias_ppm
        reading += self.drift_ppm_per_day * (t_s / 86400.0)
        reading += rng.gauss(0.0, self.noise_ppm)
        return max(reading, 0.0)


@dataclass
class OccupancyReport:
    """How the head count reaches the system, if at all."""

    mode: str = "counted"                # counted | manual | none
    miscount_sd: float = 0.0             # people
    manual_lag_min: int = 0              # stale manual entry

    def report(self, true_occ: int, last_manual: int, rng) -> int | None:
        if self.mode == "none":
            return None
        if self.mode == "manual":
            return last_manual
        n = true_occ + rng.gauss(0.0, self.miscount_sd)
        return max(0, int(round(n)))


@dataclass
class ExposureModel:
    """Expected shared-air infection exposure (Rudnick-Milton form).

    Quanta inhaled over a session:

        D = integral of  f(t) * (I/N) * q  dt

    where f is the rebreathed fraction, I/N the share of people who are
    infectious and q the quanta emitted per infectious person per hour. The
    breathing rate cancels out, which is why this form needs no assumption
    about how hard people are breathing.

    I/N is taken as the community prevalence, so the *expected* dose per
    person does not depend on how many people are in the room. The number of
    people decides how many get that dose, not how big it is. That turns out
    to matter for what the meter should measure - see REPORT.md.
    """

    prevalence: float = 0.01             # share of people infectious
    quanta_per_hour: float = 18.0        # very uncertain: 1-100+ in the literature

    def dose_rate_per_hour(self, rebreathed_fraction: float) -> float:
        return rebreathed_fraction * self.prevalence * self.quanta_per_hour

    @staticmethod
    def infection_risk(dose: float) -> float:
        return 1.0 - math.exp(-dose)


@dataclass
class StepLog:
    t_s: list = field(default_factory=list)
    true_co2: list = field(default_factory=list)
    measured_co2: list = field(default_factory=list)
    true_occupancy: list = field(default_factory=list)
    reported_occupancy: list = field(default_factory=list)
    ach: list = field(default_factory=list)
    dose: list = field(default_factory=list)          # cumulative, per person
    person_dose: list = field(default_factory=list)   # cumulative, summed over people
    alerts: list = field(default_factory=list)        # (t_s, acted)


def step_co2(co2: float, occupancy: int, ach: float, room: Room, dt_s: float) -> float:
    """One step of the mass balance, solved exactly over the step.

    dC/dt = S - k(C - C_out),  with k = ACH/3600 and
    S = occupancy * gen * 1e6 / volume  (ppm per second).
    """
    k = max(ach, 1e-6) / 3600.0
    source = occupancy * room.gen_per_person * 1e6 / room.volume_m3
    equilibrium = room.outdoor_co2 + source / k
    return equilibrium + (co2 - equilibrium) * math.exp(-k * dt_s)
