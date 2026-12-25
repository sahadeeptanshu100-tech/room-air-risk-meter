# Room Air-Risk Meter

A device and a simulation study for crowded rooms. It measures how much of the
air in a room has already been breathed by other people, and tells whoever is
there to do one specific thing about it.

It does **not** detect illness, and it is not meant to. That decision is the
whole design, and the reason for it is in the next section.

**What the study found, up front:** the meter works — it estimates ventilation
to within 7.5% and gives clear, rate-limited advice — but **it does not beat a
plain fixed CO₂ alarm, and a rule that just counts people and minutes beats
it.** The cough module does not work well enough to use. Details in section 4,
and every limitation in section 5.

---

## 1. Why it watches the room and not the people

The original idea was to point CCTV at people and spot who has a cold, a fever
or pneumonia. The evidence says that cannot be made to work:

* **Fever cameras miss most infectious people and alarm on healthy ones.** In
  airport use only 37.3–68.0% of alarms were real fevers. The US FDA says
  thermal imaging must not be used for mass screening.
* **A camera cannot tell a cold from flu from pneumonia.** Doctors need a test
  or a stethoscope. Video has neither.
* **Most spread comes from people with no symptoms to see.** A US CDC model put
  59% of COVID-19 transmission on people without symptoms at the time (35%
  pre-symptomatic, 24% never symptomatic). Any symptom detector misses them.
* **Pointing cameras at schoolchildren for health analysis is a separate legal
  question from security CCTV**, and in the UAE health and biometric data are
  sensitive data under the Personal Data Protection Law.

So the system measures the thing that genuinely carries airborne infection
between people in a room: shared, rebreathed air. That is cheap, it needs no
camera or microphone, and it works on people who have no symptoms at all.

**What it measures.** People breathe out CO₂. Ventilation removes it. So CO₂
above the outdoor level tells you what fraction of the air has already been
through someone's lungs:

```
rebreathed fraction  =  (indoor CO₂ − outdoor CO₂) / 38,000
```

Multiply that by time and you get cumulative shared-air exposure, which is what
the alerts are set against (Rudnick–Milton form of the Wells–Riley model). The
breathing rate cancels out of that formula, so it needs no assumption about how
hard anyone is breathing.

---

## 2. What is in here

```
airguard/physics.py        air mass balance, sensor faults, exposure model (the truth)
airguard/engine.py         the device: baseline, risk, sensor watchdog, action adviser
airguard/baselines.py      the simple rules it has to beat
airguard/experiment.py     scenario generator and the simulated trial
airguard/occupancy_real.py occupancy from CO₂, tested on real measurements
airguard/cough.py          privacy-first cough counting and its detectors
run_simulations.py         tuning and the alert-budget sweep
run_matched.py             the headline comparison at matched interruption rates
run_cough.py               the cough detection test on ESC-50
make_figures.py            the figure
tests/test_airguard.py     21 checks
web/index.html             the live dashboard
```

The dashboard runs the same air model in the browser, so you can change the
room, the number of people and the ventilation and watch the meter respond.

---

## 3. How the simulation is set up so it can fail

The temptation in a project like this is to build a simulation the method wins
by construction. Four things are done to stop that:

1. **Held-out rooms.** Thresholds are chosen on a classroom, an office and a
   waiting room. They are tested on a metro carriage, a school bus and a prayer
   hall, which the tuning never saw.
2. **Identical conditions.** Every policy gets the same rooms, the same people
   arriving and leaving, the same sensor faults and the same willingness to
   act. The only difference is when it speaks.
3. **Matched interruptions.** A policy that alerts more often cuts more
   exposure, so comparing at one operating point is meaningless. Each policy's
   own sensitivity knob is swept to give a curve of exposure cut against alerts
   per day, and the comparison is made where the alert rates match.
4. **Realistic failure.** Sensors have bias, gain error, noise, drift, imperfect
   mixing, and a 4% chance of being dead. Head counts may be wrong, stale, or
   missing entirely. People ignore alerts, and ignore them more the more often
   they come.

What is measured is **shared-air exposure**, not infections. The simulation
cannot say anything about infections, and neither can the device.

---

## 4. Results

### 4.1 The headline comparison

![Exposure avoided against interruptions, on held-out rooms](results/exposure_vs_interruptions.png)

150 simulated days for each of three room types the tuning never saw. With no
system at all these rooms sit above 1000 ppm for **91%** of their occupied time.

Each policy's own sensitivity knob is swept, giving a curve. Comparing at the
setting the development rooms chose for the meter (13.0 alerts/day), paired day
by day, with 95% bootstrap intervals on the difference:

| Compared with | At | Its exposure cut | Meter minus it | Verdict |
|---|---|---|---|---|
| fixed CO₂ threshold, 1200 ppm | 13.8 alerts/day | 9.7% | **+0.31** points [−0.13, +0.76] | no clear difference |
| people × minutes, 300 person-min | 13.7 alerts/day | 11.0% | **−0.99** points [−1.58, −0.40] | **the simple rule is better** |
| the same meter without its forecast | 13.3 alerts/day | 9.9% | **+0.11** points [−0.26, +0.49] | no clear difference |

**The main finding is negative, and it is the most useful thing here.**

1. **The air-risk meter does not beat a fixed CO₂ alarm.** Once both are allowed
   to interrupt people equally often, the difference is +0.31 points with an
   interval straddling zero. All the machinery — rebreathed fraction,
   accumulated dose, estimated outdoor baseline — buys nothing over "alert
   above 1200 ppm".
2. **The simplest rule of all wins.** Counting people and minutes, with no CO₂
   sensor at all, avoided about one percentage point *more* exposure, and the
   interval excludes zero. It acts earlier, before CO₂ has built up, and it is
   not affected by sensor noise, drift or poor mixing. It does need a head
   count, which the CO₂ methods do not.
3. **The forecast earns nothing.** This is worth spelling out, because measured
   carelessly it looked like a win. At a fixed alert cap the forecast appeared
   to add +1.98% [+1.44, +2.53] — but it was also firing 13.0 alerts a day
   against the no-forecast version's 8.1. Matched on interruptions the gain is
   +0.11 points [−0.26, +0.49]: nothing. The apparent gain was the forecast
   buying alerts, not accuracy.
4. **The CO₂ threshold hardly matters.** Anything from 600 to 1000 ppm gives
   about 10.1–10.2% at about 15 alerts a day. In rooms this saturated, the
   alarm is on almost all the time whatever number you pick.

The one thing the meter does better is use slightly fewer interruptions for the
same result in two of the three rooms (metro carriage 16.2 vs 19.0 alerts/day,
school bus 17.3 vs 19.4, for equal exposure cuts). That is a modest, real
benefit, and it is not what the extra complexity was supposed to buy.

### 4.2 Estimating ventilation from the CO₂ decay

When a room empties, CO₂ falls exponentially and the rate of that fall gives the
air change rate. Fitted on held-out rooms:

* **233 of 240 room-days** had an empty stretch long enough to fit.
* **Median error 7.5%** of the true air change rate; **79% within 25%**.

A constant mixing error cancels here, because scaling the whole curve does not
change how fast it decays. That makes the decay fit more trustworthy than the
steady-state method, which does depend on getting the head count right.

The limitation is in the first number: a room that never empties never gets an
estimate.

### 4.3 Occupancy from CO₂ alone — tested on real measurements

Using the UCI Occupancy Detection data (one office, ground truth from
timestamped photographs). The light sensor is deliberately **not** used, because
the device has none and light is what makes this dataset easy.

| Test period | Majority class | Single CO₂ threshold | CO₂ level + trend |
|---|---|---|---|
| `datatest` (2,665 rows, 36% occupied) | F1 0.00, acc 0.635 | F1 0.827, acc 0.872 | **F1 0.910, acc 0.936** |
| `datatest2` (9,752 rows, 21% occupied) | F1 0.00, acc 0.790 | **F1 0.525**, acc 0.748 | F1 0.450, acc 0.778 |

**This is a negative result and it matters.** Adding the CO₂ trend beats a fixed
threshold on the first held-out period and *loses to it* on the second. A model
tuned on one period of one office does not transfer to another period of the
same office. Nothing here supports putting a learned occupancy model on a
device, and the system does not depend on one.

### 4.4 Cough counting — it does not work well enough to ship

Tested on ESC-50 (2,000 clips, 40 of them coughing, the dataset's own five folds
so clips from one source recording stay together). Positives are coughs;
negatives include sneezing, breathing, laughing and snoring.

| Condition | Loudness spike (F1) | Log-mel model (F1) | False alarms/hour (model) |
|---|---|---|---|
| clean, 1 m | **0.21** | 0.14 | ~125 |
| 3 m away | **0.21** | 0.09 | ~125 |
| 1 m, 10 dB background | 0.09 | **0.18** | ~80 |
| 1 m, 0 dB background | 0.09 | **0.12** | ~126 |
| 3 m, 10 dB background | 0.13 | **0.15** | ~115 |

Most common false positives: a wooden door knock (34), sneezing (29), a dog
(20), breaking glass (19), sipping a drink (17).

**Neither detector is usable.** Best F1 is 0.21, and at roughly 40–125 false
alarms an hour a counter would report noise. The model gets better recall than
the loudness rule but worse precision, and the loudness rule is better in clean
conditions while the model is better in noise — the two trade places depending
on the room, which is its own warning.

The honest reading: 40 positive examples is far too few, and the published
systems that do work used far more data and were tuned on the rooms they ran in.
The cough module is therefore **built but not recommended**, and the privacy
design around it is kept because it is the part worth reusing: counts only, in
ten-minute bins, withheld entirely when fewer than five people are present, so a
cough can never be traced to a person.

---

## 5. Problems with this system

Listed plainly, because a project that only reports what worked is not worth
reading.

**The clever part does not earn its place.**
Matched on interruptions, the risk engine ties with a fixed CO₂ threshold and
loses to counting people and minutes. On this evidence the honest
recommendation is a CO₂ alarm at a fixed threshold with a cooldown and an alert
cap — or, where a head count is available, people × minutes — not this.

**It measures risk, not disease.**
It cannot detect flu, a cold, COVID-19 or pneumonia. It cannot find who is ill.
A green light does not mean nobody in the room is infectious.

**There is no evidence it reduces infections.**
Everything in section 4.1 is simulated. No one has been protected by this. The
one large real-world study linking ventilation to fewer infections (10,441
classrooms in the Marche region) is observational, and randomised trials of air
purifiers have mostly found no effect.

**The simulation's assumptions decide its answer.**
A single well-mixed zone, an invented compliance model, an invented alert-fatigue
curve, and a quanta emission rate uncertain by more than a factor of ten. The
numbers are a comparison between policies under one set of assumptions, not a
prediction of what any real room would do.

**One sensor does not represent a room.**
Air is not perfectly mixed. The simulation models this and the decay-based
ventilation estimate survives it, but a single wall sensor in a large hall can
still misjudge what people near the far wall are breathing.

**A dead sensor can still speak twice.**
The watchdog needs 30 minutes of a motionless reading to be sure the sensor has
frozen. In that window the adviser can issue up to two alerts from a dead
sensor. Tested, measured, and not yet fixed.

**The outdoor baseline is capped, not measured.**
In a room that never empties the device cannot see outdoor air, so it assumes
600 ppm. If the true outdoor level is 420 ppm, it under-states the rebreathed
fraction slightly. This was a bug found during testing: before the cap, a room
in continuous use silently hid its own risk *and* then declared the sensor
broken.

**It needs someone to act.**
Every result in section 4.1 depends on a person opening a window. The device
changes nothing on its own. In a room with sealed windows and no mechanical
ventilation it can only tell you that you have a problem you cannot fix.

**Crowded, badly ventilated rooms cannot be fixed quietly.**
On the held-out rooms, no setting met a budget of four alerts a day. Keeping a
packed metro carriage below the thresholds means talking to people constantly,
which is exactly how a system gets ignored.

**Claims not supported by any of this work:** that it detects illness, that it
finds sick people, that it reduces infections or absences, that it is accurate
in all rooms, or that any CO₂ level is "safe".

---

## 6. If this were built in hardware

Roughly USD 80–150: an NDIR CO₂ sensor (about USD 50–60; the cheap "eCO2"
metal-oxide chips correlate poorly with real CO₂ and should not be used), a
microcontroller or small computer, and a screen or LED.

Test plan that needs no one's permission but your own: check the sensor reads
about 400–450 ppm outdoors; sit a known number of consenting people in a room
for set times and record the CO₂ rise; open the windows and fit the decay to get
the air change rate; then compare days with the prompts switched on against days
with the meter hidden, measuring minutes above 1000 ppm. That last test is the
one nobody in the reviewed literature has done, and it is the one worth doing.

---

## 7. Data and licences

* **UCI Occupancy Detection** (Candanedo & Feldheim) — CC BY 4.0.
* **ESC-50** (Piczak) — CC BY-NC 3.0, non-commercial.

Both are downloaded at run time and are not redistributed here.

## 8. Running it

```bash
python3 tests/test_airguard.py     # 21 checks
python3 run_matched.py             # the headline comparison
python3 run_simulations.py         # tuning and the budget sweep
python3 run_cough.py               # needs ESC-50
python3 make_figures.py            # needs simulation_results.json
```
