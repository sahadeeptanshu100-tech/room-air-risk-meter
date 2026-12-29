"""Checks that the parts do what they claim, before any result is believed."""

import math
import random
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from airguard.physics import Room, SensorModel, ExposureModel, step_co2
from airguard.engine import (BaselineTracker, SensorWatchdog, RiskEngine,
                             ActionAdviser, estimate_ach_from_decay,
                             estimate_ach_steady_state)
from airguard.cough import (PrivateCoughCounter, clip_features, cough_at_distance,
                            mix_noise,
                            LogisticRegression, f1_score, rates)
from airguard import experiment as ex


def test_steady_state_matches_closed_form():
    r = Room("c", 180, 26, 1.0)
    c = r.outdoor_co2
    for _ in range(20000):
        c = step_co2(c, 26, 1.0, r, 60.0)
    assert abs(c - r.steady_state_co2(26, 1.0)) < 1.0


def test_decay_matches_exponential():
    r = Room("c", 180, 26, 1.5)
    start = 2200.0
    got = step_co2(start, 0, 1.5, r, 3600.0)
    want = r.outdoor_co2 + (start - r.outdoor_co2) * math.exp(-1.5)
    assert abs(got - want) < 0.5


def test_ach_recovered_from_clean_decay():
    r = Room("c", 180, 26, 2.0)
    rng = random.Random(1)
    sensor = SensorModel(noise_ppm=5.0)
    c, ts, cs = 2000.0, [], []
    for i in range(60):
        c = step_co2(c, 0, 2.0, r, 60.0)
        ts.append(i * 60.0)
        cs.append(sensor.read(c, r.outdoor_co2, i * 60.0, rng))
    est = estimate_ach_from_decay(ts, cs, r.outdoor_co2)
    assert est is not None and abs(est - 2.0) / 2.0 < 0.10


def test_steady_state_ach_estimate():
    r = Room("c", 180, 26, 1.2)
    co2 = r.steady_state_co2(26, 1.2)
    est = estimate_ach_steady_state(co2, r.outdoor_co2, 26, 180.0, r.gen_per_person)
    assert abs(est - 1.2) / 1.2 < 0.02


def test_baseline_tracker_finds_outdoor_air():
    bt = BaselineTracker()
    rng = random.Random(0)
    for _ in range(200):          # empty room overnight
        bt.update(455 + rng.gauss(0, 8))
    for _ in range(300):          # then a busy day
        bt.update(rng.uniform(700, 2000))
    assert 420 < bt.value < 500


def test_baseline_cancels_sensor_offset():
    """A biased sensor must not change the rebreathed fraction much."""
    rng = random.Random(3)
    out = []
    for bias in (0.0, 200.0):
        bt = BaselineTracker()
        for _ in range(200):
            bt.update(450 + bias + rng.gauss(0, 5))
        co2 = 1200 + bias
        out.append((co2 - bt.value) / 38000.0)
    assert abs(out[0] - out[1]) / out[0] < 0.08


def test_room_never_empty_still_gets_advice():
    """A room in continuous use must not be mistaken for a broken sensor.

    The outdoor baseline is a low percentile of recent readings. With no empty
    stretch the percentile climbs with the room, which once both hid the risk
    and silenced the advice. The baseline is now capped at plausible outdoor
    air instead.
    """
    rng = random.Random(21)
    eng = RiskEngine()
    level = None
    for minute in range(600):                 # ten hours, never empty
        co2 = 1400 + 500 * math.sin(minute / 60) + rng.gauss(0, 10)
        s = eng.update(co2)
        level = s.level
    assert eng.baseline.value <= 600
    assert level != "unknown"
    assert s.rebreathed_fraction > 0.01       # risk is still being seen
    assert eng.baseline.capped                # and the device knows why


def test_watchdog_catches_stuck_sensor():
    w = SensorWatchdog()
    for _ in range(30):
        h = w.check(812.0, 450.0)
    assert not h.ok and any("not moved" in r for r in h.reasons)


def test_watchdog_passes_a_live_sensor():
    w = SensorWatchdog()
    rng = random.Random(4)
    for i in range(120):
        h = w.check(600 + 300 * math.sin(i / 20) + rng.gauss(0, 6), 450.0)
    assert h.ok


def test_engine_dose_rises_with_bad_air():
    rng = random.Random(5)
    doses = []
    for level in (600, 1600):
        eng = RiskEngine()
        for _ in range(200):          # warm up the baseline
            eng.update(440 + rng.gauss(0, 4))
        eng.reset_session()
        for _ in range(60):
            s = eng.update(level + rng.gauss(0, 8))
        doses.append(s.dose_so_far)
    assert doses[1] > 3 * doses[0]


def test_adviser_respects_cooldown_and_cap():
    """Six hours of genuinely bad air must still cost at most four alerts."""
    rng = random.Random(11)
    eng = RiskEngine(amber_dose=0.0, red_dose=1e9)   # always at least amber
    adv = ActionAdviser(cooldown_min=25, max_alerts_per_session=4)
    for _ in range(300):                              # overnight, empty room
        eng.update(440 + rng.gauss(0, 5))
    fired = 0
    for minute in range(360):
        s = eng.update(1500 + 120 * math.sin(minute / 17) + rng.gauss(0, 10))
        assert s.level != "unknown"                   # a live sensor is trusted
        if adv.advise(minute * 60.0, s, True).alert:
            fired += 1
    assert fired == 4


def test_adviser_silent_when_room_empty():
    rng = random.Random(12)
    eng = RiskEngine(amber_dose=0.0, red_dose=1e9)
    for _ in range(300):
        eng.update(440 + rng.gauss(0, 5))
    s = eng.update(1500.0)
    assert not adv_alert(eng, s)


def adv_alert(eng, state):
    return ActionAdviser().advise(0.0, state, occupied=False).alert


def test_watchdog_blocks_advice_from_a_dead_sensor():
    """A stuck sensor must produce no instruction at all, however bad it reads."""
    rng = random.Random(13)
    eng = RiskEngine(amber_dose=0.0, red_dose=1e9)
    for _ in range(300):
        eng.update(440 + rng.gauss(0, 5))
    adv = ActionAdviser()
    fired = 0
    for minute in range(300):
        s = eng.update(1500.0)                        # frozen reading
        if adv.advise(minute * 60.0, s, True).alert:
            fired += 1
    # Not zero: the fault takes half an hour to establish, and the adviser can
    # speak twice in that time. This is a known limit, reported as one.
    assert fired <= 2 and s.level == "unknown"


def test_exposure_dose_independent_of_group_size():
    """Expected dose per person depends on shared air, not head count."""
    m = ExposureModel(prevalence=0.02, quanta_per_hour=20)
    assert abs(m.dose_rate_per_hour(0.01) - 0.01 * 0.02 * 20) < 1e-12


def test_policies_see_identical_physics_until_they_act():
    scn = ex.sample_scenario("classroom", 42)
    a = ex.run_day(scn, ex.NoSystem())
    b = ex.run_day(scn, ex.NoSystem())
    assert a["dose"] == b["dose"]


def test_acting_lowers_exposure_when_people_comply():
    scn = ex.sample_scenario("classroom", 7)
    scn.room.base_ach = 0.3
    scn.comply_p = 1.0
    scn.fatigue = 0.0
    scn.sensor.stuck = False
    none = ex.run_day(scn, ex.NoSystem())
    fixed = ex.run_day(scn, ex.FixedThreshold(1000.0))
    assert fixed["dose"] < none["dose"]


def test_cough_counter_withholds_small_groups():
    c = PrivateCoughCounter(min_occupancy=5)
    c.add(0, occupancy=2)
    c.add(15, occupancy=20)
    c.add(16, occupancy=20)
    out = c.export()
    assert out[0]["withheld"] is True and out[0]["coughs"] is None
    assert out[1]["withheld"] is False and out[1]["coughs"] == 2


def test_cough_features_are_finite_and_burst_sensitive():
    sr = 16000
    rng = np.random.default_rng(0)
    quiet = rng.normal(0, 0.01, sr).astype(np.float32)
    burst = quiet.copy()
    burst[8000:8600] += rng.normal(0, 0.5, 600)
    fq = clip_features(quiet, sr)
    fb = clip_features(burst, sr)
    assert np.all(np.isfinite(fq)) and np.all(np.isfinite(fb))
    assert fb[-3] > fq[-3]


def test_mix_noise_hits_requested_snr():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 8000).astype(np.float32)
    n = rng.normal(0, 1, 8000).astype(np.float32)
    y = mix_noise(x, n, 0.0, rng)
    added = y - x
    snr = 10 * math.log10(np.mean(x ** 2) / np.mean(added ** 2))
    assert abs(snr) < 1.0


def test_logistic_regression_learns_a_separable_problem():
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal(-1, 0.5, (200, 4)), rng.normal(1, 0.5, (200, 4))])
    y = np.array([0] * 200 + [1] * 200)
    m = LogisticRegression().fit(X, y)
    assert f1_score(y, m.predict(X)) > 0.95


def test_logistic_regression_converges_on_unbalanced_data():
    # The old fixed-step version failed this: it never reached the minimum.
    rng = np.random.default_rng(3)
    y = (np.arange(1000) < 20).astype(float)
    X = rng.normal(0, 1, (1000, 30)) @ rng.normal(0, 1, (30, 30)) + 0.5 * y[:, None]
    m = LogisticRegression().fit(X, y)
    Z = (X - m.mu) / m.sd
    _, g = m.loss_and_gradient(np.append(m.w, m.b), Z, y)
    assert m.converged and np.abs(g).max() < 1e-3


def test_distance_changes_what_the_detector_sees():
    # The old 3 m test was the 1 m test again: peak scaling undid the distance.
    sr = 16000
    rng = np.random.default_rng(4)
    x = np.zeros(sr, dtype=np.float32)
    x[8000:9000] = rng.normal(0, 0.5, 1000)
    n = rng.normal(0, 0.1, sr).astype(np.float32)
    near = clip_features(cough_at_distance(x, n, 1.0, 10.0, np.random.default_rng(5)), sr)
    far = clip_features(cough_at_distance(x, n, 3.0, 10.0, np.random.default_rng(5)), sr)
    assert np.abs(near - far).max() > 0.5
    assert far[-3] < near[-3]                 # the burst stands out less from 3 m


def test_distance_costs_the_right_signal_to_noise():
    rng = np.random.default_rng(6)
    x = rng.normal(0, 1, 16000).astype(np.float32)
    n = rng.normal(0, 1, 16000).astype(np.float32)
    noise = cough_at_distance(x, n, 3.0, 10.0, rng) - x / 3.0
    snr = 10 * math.log10(np.mean((x / 3.0) ** 2) / np.mean(noise ** 2))
    assert abs(snr - (10.0 - 20 * math.log10(3.0))) < 0.2


def test_cough_matching_is_one_to_one():
    from pretrained.count_bouts import match
    assert match(np.array([1.0, 1.2, 1.4]), np.array([1.2])) == 1      # one event is not three coughs
    assert match(np.array([1.0]), np.array([0.9, 1.0, 1.1])) == 1
    assert match(np.array([1.0, 2.0]), np.array([1.1, 2.3])) == 1      # 0.3 s late is a miss
    assert match(np.array([]), np.array([1.0])) == 0


def test_cough_starts_land_on_the_right_time():
    from pretrained.count_bouts import by_network, target
    r = {"x": np.zeros((44, 200)), "starts": np.array([0.0, 1.0, 1.3])}
    assert np.allclose(by_network(target(r), 0.5), r["starts"], atol=0.021)


def test_rates_count_correctly():
    r = rates([1, 1, 0, 0], [1, 0, 1, 0])
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 1, 1, 1)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  pass  {fn.__name__}")
        except Exception as e:                          # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
