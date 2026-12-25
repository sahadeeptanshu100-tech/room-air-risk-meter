"""The simple rules the engine has to beat.

If a fixed CO2 threshold does as well, the extra machinery is not worth
building, and saying so is the honest result. These are written to the same
interface as the engine so the experiment can swap them in.
"""

from __future__ import annotations


class Policy:
    name = "policy"

    def reset_session(self):
        pass

    def decide(self, t_s: float, co2: float, occupancy, occupied: bool) -> bool:
        raise NotImplementedError


class NoSystem(Policy):
    """No meter at all. The floor everything else is measured against."""

    name = "no system"

    def decide(self, t_s, co2, occupancy, occupied):
        return False


class FixedThreshold(Policy):
    """Alert whenever CO2 is above a fixed level. The standard advice."""

    def __init__(self, ppm: float, cooldown_min: int = 25,
                 max_alerts_per_session: int = 4, **_ignored):
        self.ppm = ppm
        self.name = f"fixed {ppm:.0f} ppm"
        self.cooldown_s = cooldown_min * 60
        self.max_alerts = max_alerts_per_session
        self._last = -1e9
        self._count = 0

    def reset_session(self):
        self._last = -1e9
        self._count = 0

    def decide(self, t_s, co2, occupancy, occupied):
        if not occupied or co2 < self.ppm:
            return False
        if t_s - self._last < self.cooldown_s or self._count >= self.max_alerts:
            return False
        self._last = t_s
        self._count += 1
        return True


class PeopleMinutes(Policy):
    """Alert on crowding and time alone, with no CO2 at all.

    This is the competitor that matters most: if counting heads and minutes
    does the job, no sensor needs buying.
    """

    def __init__(self, threshold_person_minutes: float, cooldown_min: int = 25,
                 max_alerts_per_session: int = 4, assumed_occupancy: int = 25):
        self.threshold = threshold_person_minutes
        self.name = f"people x minutes > {threshold_person_minutes:.0f}"
        self.cooldown_s = cooldown_min * 60
        self.max_alerts = max_alerts_per_session
        self.assumed = assumed_occupancy
        self._acc = 0.0
        self._last = -1e9
        self._count = 0

    def reset_session(self):
        self._acc = 0.0
        self._last = -1e9
        self._count = 0

    def decide(self, t_s, co2, occupancy, occupied):
        n = occupancy if occupancy is not None else (self.assumed if occupied else 0)
        self._acc += n                      # person-minutes; the step is one minute
        if not occupied or self._acc < self.threshold:
            return False
        if t_s - self._last < self.cooldown_s or self._count >= self.max_alerts:
            return False
        self._last = t_s
        self._count += 1
        self._acc = 0.0
        return True


class EnginePolicy(Policy):
    """The risk engine and action adviser, wrapped for the same comparison."""

    def __init__(self, engine, adviser, name="air-risk meter"):
        self.engine = engine
        self.adviser = adviser
        self.name = name
        self.last_state = None

    def reset_session(self):
        self.engine.reset_session()
        self.adviser.reset_session()

    def decide(self, t_s, co2, occupancy, occupied):
        state = self.engine.update(co2, occupancy)
        self.last_state = state
        return self.adviser.advise(t_s, state, occupied).alert
