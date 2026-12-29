# Room Air-Risk Meter

A device and a simulation study for crowded rooms. It measures how much of the
air in a room has already been breathed by other people, and tells whoever is
there to do one specific thing about it.

It does **not** detect illness, and it is not meant to. That decision is the
whole design, and the reason for it is in the next section.

**What the study found, up front:** the meter works — it estimates ventilation
to within 7.5% and gives clear, rate-limited advice — but **it does not beat a
plain fixed CO₂ alarm, and a rule that just counts people and minutes beats
it.** The cough detectors built from scratch do not work well enough to use. A
published pretrained detector finds coughs far better but joins quick coughs
together. A small network added after it counts most of them one by one, but it
still mistakes throat clearing for coughing. Details in section 4, and every
limitation in section 5.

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
run_cough.py               the from-scratch cough detectors on ESC-50
run_virtual_trial.py       how long a CO₂ prompt trial would need to be
pretrained/                pretrained cough detectors: clips and continuous audio
make_figures.py            the figure
tests/test_airguard.py     26 checks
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

### 4.4 Cough detectors built from scratch: not usable

Tested on ESC-50 (2,000 clips, 40 of them coughing, the dataset's own five folds
so clips from one source recording stay together). Positives are coughs;
negatives include sneezing, breathing, laughing and snoring.

| Condition | Loudness spike (F1) | Log-mel model (F1) | False alarms/hour (model) |
|---|---|---|---|
| clean, 1 m | **0.21** | 0.15 | ~105 |
| 1 m, 10 dB background | 0.09 | **0.18** | ~74 |
| 3 m, same background | 0.09 | **0.16** | ~90 |
| 5 m, same background | 0.08 | **0.09** | ~120 |

False alarms per hour are extrapolated from five-second clips, so treat them as
a rough guide. Most common false positives: sneezing (34), a door knock (30),
breaking glass (27), sipping a drink (17).

**Neither detector is usable.** 40 positive examples, 32 in each training split,
is far too few to learn from.

**Two mistakes in the first version of this test are now fixed:**

* **The "3 m away" test did nothing.** The clip was made quieter, then scaled
  back to full volume before the features were computed, so the model saw the
  same input. Now the background noise stays at a fixed level while the cough
  gets quieter with distance.
* **The classifier had not finished training.** Its step size was too large to
  settle, so scores depended on when it stopped. It now trains until it
  converges. The conclusion did not change.

### 4.5 Pretrained cough detectors on the same clips

Two models that had already learned from large audio collections:

* **VGGish**, kept frozen, with a small classifier trained on top (the approach
  in the FluSense group's later work).
* **EfficientSED** (`fmn10_strong`), used exactly as published with its usual
  threshold of 0.5 and no training here.

F1 on all 2,000 clips, with 95% bootstrap intervals:

| Condition | VGGish, trained with noise | VGGish, also with speech and echo | EfficientSED |
|---|---|---|---|
| clean | 0.69 [0.58, 0.79] | 0.72 [0.61, 0.82] | **0.93** [0.86, 0.98] |
| noise as loud as the clip (0 dB) | 0.49 [0.32, 0.62] | 0.42 [0.25, 0.58] | **0.58** [0.40, 0.71] |
| background speech, 5 dB quieter | 0.32 [0.21, 0.42] | 0.49 [0.35, 0.62] | **0.81** [0.69, 0.91] |
| simulated room, 2–5 m, 10 dB noise | 0.43 [0.29, 0.56] | 0.51 [0.36, 0.65] | **0.74** [0.61, 0.85] |

On clean clips EfficientSED found 39 of 40 coughs, with 5 false alarms in 1,960
other clips, all of them sneezes. In loud noise it found only 17 of 40. Adding
real coughs from Coswara to the VGGish training gave no gain on ESC-50.

There are only 40 coughs, so the intervals are wide. Whether any ESC-50 clips
were in the pretrained models' own training data was not checked.

### 4.6 Continuous recordings: the detector finds coughs but does not count them

Clips cut around one sound are easier than real listening. The EPFL cough
counting dataset has 15 people coughing, laughing, clearing their throat and
breathing deeply while sitting or walking, with silence, music or traffic behind
them. The microphone is worn on the body, so this is not a test of a wall sensor.

| EfficientSED on 3,205 labelled coughs | Threshold 0.5 | Threshold 0.1 |
|---|---|---|
| coughs found | 47% | 91% |
| precision | 88% | 91% |
| F1, 95% interval over people | 0.62 [0.49, 0.72] | 0.91 [0.88, 0.94] |
| worst and best person, coughs found | 2% to 83% | 60% to 100% |
| throat-clearing recordings, false alarms/hour | 80 | 567 |
| separate coughs counted, of 3,226 labelled | 1,232 | 1,650 |

For each person, the lower threshold was picked using only the other 14 people.
It came out as 0.1 every time.

* **The usual threshold misses half the coughs**, and nearly all of one
  person's.
* **A lower threshold finds them but mistakes throat clearing for coughing.**
* **Neither one counts.** Coughs in a quick run merge into one event, so the
  count is about half the true number at best, and it barely follows the true
  count from one recording to the next (correlation 0.11 and 0.31).

Recordings with a second person coughing in the background are kept out of the
table, because those coughs are not labelled.

### 4.7 Counting coughs that run together

Half the coughs in these recordings start within about an eighth of a second of
the previous one ending. EfficientSED joins them. A small network (57,169 parameters) was
trained to mark where each cough **starts**, using the detector's output and a
spectrogram. Each start is one count.

The test is stricter than in 4.6: one detection can match only one labelled
cough, within 0.25 s. Each group of 3 people was scored by a network that never
saw them. Of the other 12, 9 trained it and 3 set the threshold.

| Method, 3,226 coughs from 15 people | Counted | F1, as recorded | F1, simulated room |
|---|---|---|---|
| one count per event, threshold 0.5 | 1,229 | 0.48 [0.38, 0.56] | 0.21 [0.16, 0.26] |
| one count per event, tuned threshold | 1,413 | 0.57 [0.52, 0.62] | 0.50 [0.45, 0.55] |
| one count per loudness peak | 3,295 | 0.83 [0.80, 0.86] | 0.73 [0.69, 0.76] |
| network, trained on the recordings | 2,883 | 0.92 [0.86, 0.96] | 0.67 [0.58, 0.76] |
| **network, also trained with echo** | 2,953 | **0.93** [0.88, 0.96] | **0.85** [0.80, 0.90] |

"Counted" is for the recordings as they are. The simulated room adds echo from
2–5 m away and noise 10 dB quieter. Intervals resample people.

* **The network beats the loudness rule** by 0.10 [0.07, 0.13] as recorded and
  0.13 [0.09, 0.16] in simulated rooms.
* **Training with echo is what makes it work at a distance.** It adds 0.18
  [0.12, 0.25] in simulated rooms and costs nothing on the original recordings.
* **Read F1 against luck, not against zero.** Coughs here are so close together
  that the same detections moved to the wrong times still score 0.55 as recorded
  and 0.51 in simulated rooms.

**It is not ready for a device:**

* **Throat clearing still fools it:** about 10 false counts per minute of
  constant throat clearing. Laughing gives about 1.5.
* **It fails for some people.** For the worst person it counted 47% of coughs, or
  55% in simulated rooms.
* **The number for one recording is rough.** It is off by 1.7 coughs on average
  out of about 13, and by 3.1 in simulated rooms.
* **Every recording has one person coughing on purpose.** Real rooms have several
  people, sick coughs and long quiet stretches. None of that was tested.

Others have counted coughs on this dataset. [Cough-E](https://arxiv.org/abs/2410.24066)
(2024) reports F1 0.78 on five people kept private, using a different scoring
rule and a chest-worn device, so the numbers cannot be compared directly.

The cough module on the device stays **built but not recommended**. The privacy
design around it is kept because it is the part worth reusing: counts only, in
ten-minute bins, withheld entirely when fewer than five people are present, to
make it hard to trace a cough to a person.

### 4.8 How long would a trial of the prompts need to be?

300 simulated classrooms, each day randomly a prompt day (alert above 1000 ppm)
or a silent day. Prompts cut time above 1000 ppm from 299 to 258 minutes a day.
Share of simulated trials that would detect that:

| Windows can be opened on | 10 days | 30 days | 60 days |
|---|---|---|---|
| every day | 29% | 59% | 72% |
| half the days | 9% | 26% | 45% |
| no days (check: should be about 5%) | 5% | 6% | 5% |

A trial in one classroom would need more than 60 school days to be reliable. How
often people act on a prompt is assumed here, not measured, so this cannot show
that prompts work.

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

**No cough result here comes from a real room.**
Echo and distance are simulated, and the continuous recordings use a microphone
worn by the person coughing. A wall microphone in a busy room will do worse.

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
* **Coswara** (Indian Institute of Science) — CC BY 4.0.
* **EPFL edge-AI cough counting dataset** (Orlandic et al.,
  [Zenodo 7562332](https://zenodo.org/records/7562332)) — CC BY 4.0.
* **EfficientSED** (Schmid et al.,
  [code and weights](https://github.com/theMoro/EfficientSED)) — MIT.
* **VGGish** weights from the
  [torchvggish](https://github.com/harritaylor/torchvggish) v0.1 release.

None of the audio or model weights are redistributed here. All recordings were
public already; nobody was recorded for this project.

## 8. Running it

```bash
python3 tests/test_airguard.py     # 26 checks
python3 run_matched.py             # the headline comparison
python3 run_simulations.py         # tuning and the budget sweep
python3 run_cough.py               # needs ESC-50
python3 run_virtual_trial.py       # simulated prompt trial, about 2 minutes
python3 make_figures.py            # needs simulation_results.json
```

The pretrained detectors need more packages and downloads. The docstring in each
file says where its data goes.

```bash
pip install -r pretrained/requirements.txt
for s in esc_clean esc_noise esc_speech esc_room esc_train cos_clean cos_train cos_room; do
  python3 pretrained/run_clips.py features $s     # up to 6 minutes each
done
for f in 1 2 3 4 5; do python3 pretrained/run_clips.py train $f; done
python3 pretrained/run_clips.py report
python3 pretrained/count_continuous.py            # about 2 minutes
python3 pretrained/count_continuous.py report
for c in recorded room; do python3 pretrained/count_bouts.py features $c; done
for f in 0 1 2 3 4; do python3 pretrained/count_bouts.py train $f; done  # about 4 minutes each
python3 pretrained/count_bouts.py report
```
