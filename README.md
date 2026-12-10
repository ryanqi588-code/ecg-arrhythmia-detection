# An interpretable 12-lead ECG model for atrial fibrillation: where it falls short of neural networks

[![tests](https://github.com/ryanqi588-code/ecg-arrhythmia-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/ryanqi588-code/ecg-arrhythmia-detection/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24238489.svg)](https://doi.org/10.5281/zenodo.24238489)

**Question.** Atrial fibrillation (AF) is the most common serious heart
rhythm problem, and deep neural networks now detect it on ECGs about as
well as cardiologists (Hannun et al. 2019; Ribeiro et al. 2020). But a network can't say *why* it called AF. How
close can a model whose every input has a clinical name get, and where
does it fall short?

**Contributions.**

1. **A transparent AF detector for 10 s 12-lead ECGs, whose design is the
   core of the paper** ([section 1](#1-methods-measuring-the-rhythm-and-the-atria)):
   beats found on three leads at once, P-wave consistency over the
   regular beats across all 12 leads, fibrillatory waves measured after
   removing each recording's median beat, and an explicit "needs review"
   when P waves can't be measured.
2. **Where it falls short, and why** ([sections 4](#4-test-11-against-two-neural-networks)
   and [5](#5-features-or-linearity-after-the-tests)): it ranks AF against
   atrial premature beats worse than two neural networks, and a GAM and
   boosted trees on the same 11 inputs do no better. The limit is how
   atrial activity is measured, not the classifier, which says where to
   work next.
3. **Error analysis as a design method** ([section 6](#6-error-analysis-as-a-design-method-tests-11-12-and-17)):
   a failure found in test 11 was traced through the inputs to one rule,
   fixed on used data, and the fix confirmed on new data (test 12).
4. **Reproducibility tools** ([section 7](#7-reproducibility-tools)):
   pre-specification checked against GitHub's push log, a checksum
   manifest checked against the publishers' own checksums, and a
   duplicate detector across public ECG datasets.

**Primary claim.** This interpretable model falls short of neural
networks in one place: telling AF from atrial premature beats (PACs). It
ranks AF against PACs worse than two networks, one published and one
trained on the same data. This was seen first on doctor-labelled
Chinese hospital ECGs (SPH, after test 11: about three times the ranking
errors for the earlier model, about twice for the released one) and then pre-specified and confirmed on new US patients against
the ECG machine's labels (test 18, 1.4 times the ranking errors; not
confirmed on the subset whose AF another ECG supports). The shortfall
lies in the features, not in the model being linear or interpretable:
after the tests, an interpretable non-linear model (a GAM) and a black
box (boosted trees) on the same 11 inputs did no better
([section 5](#5-features-or-linearity-after-the-tests)). So
this measures the cost of these features, not of interpretability in
general. Three limits apply:

- **Test 18's labels are the ECG machine's, not a doctor's.** Computer
  ECG interpretation is known to misread rhythm, and to over-call AF in
  particular: in one hospital 35% of patients whose ECG the computer
  read as AF had been misread (Bogun et al. 2004), and computer rhythm
  statements on non-sinus rhythms were right only about half the time
  in another (Shah and Rubin 2007). On the 159
  AF recordings that another AF ECG of the same patient confirms, the
  gap shrinks and its intervals include 0. The doctor-labelled SPH
  evidence is larger but was found after its test, not pre-specified.
- **The SPH and doctor comparisons used an earlier version** of the
  model (commit `d8c5ce2`), not the one this repository releases.
  Re-scored after the fact (not fresh data), the released model's SPH
  AF-vs-PAC AUC is 0.9908 against 0.9955 (CNN) and 0.9960 (Ribeiro):
  about twice the ranking errors, and both differences' intervals
  include 0.
- **The released model's false-alarm rate on PACs hasn't been measured
  on fresh doctor-labelled data** (see *Which model these numbers
  describe*, below).

The comparison with doctors (one test set, 13 AF cases, the earlier
model) is in the [supplement](SUPPLEMENT.md#s12-test-11-against-doctors).

**Approach.** A logistic regression on 11 named features of a 10 s
12-lead ECG: how irregular the heartbeat is, whether a consistent P wave
comes before each beat, and how much fibrillatory activity is left
between beats. Every test was pre-specified in a timestamped public
commit before its data were opened, checked against GitHub's push log,
and run once. For some tests, including paper tests 1–3, part of the
data had already been downloaded before the commit was pushed
([file times](#when-the-data-arrived)). This is not formal preregistration (nothing was lodged
with OSF or a trial registry; [details](#open-science-and-ethics)).

**Test numbers.** The paper numbers its five tests 1–5; this repository,
its scripts and the supplement keep the project's own numbers, which
also count the earlier tests in the [supplement](SUPPLEMENT.md#s1-full-test-log):

| Paper test | Project test | What it tests | Script |
|---|---|---|---|
| 1 | 9 | AF detection on 15,113 hospital ECGs (SPH) | [`afib_sph_test.py`](afib_sph_test.py) |
| 2 | 11 | against two neural networks (and doctors, in the supplement) | [`afib_comparison_test.py`](afib_comparison_test.py) |
| 3 | 12 | the fix for unmeasurable P waves | [`afib_unmeasured_test.py`](afib_unmeasured_test.py) |
| 4 | 17 | "needs review" when P waves can't be measured | [`afib_abstain_test.py`](afib_abstain_test.py) |
| 5 | 18 | AF vs atrial premature beats against both networks, on new patients | [`afib_afpac_test.py`](afib_afpac_test.py) |

Below, "test N" means the project's number.

**Results.** Test 18 is the confirmatory test of the primary claim.
Test 11's own pre-specified primary (overall AUC within 0.01 of each
network) was hard to fail and says little (see the test 11 row).

| Test | Data (never used in development) | Result |
|---|---|---|
| **18: AF vs PAC, the confirmatory test**² | 2950 new US patients, MIMIC-IV-ECG (979 AF, 1971 PAC; machine labels) | **confirmed on machine labels: worse than both networks at telling AF from PACs**, AUC 0.9070 against 0.9340 (CNN) and 0.9348 (Ribeiro), differences −0.0270 (95% CI −0.0379 to −0.0162) and −0.0279 (−0.0386 to −0.0174); 1.4 times the ranking errors here, against about 3 times at SPH (after the test); PAC called AF 13.7% against 8.9% and 11.5% (the adopted model's output; 1.0% more get "needs review") |
| 9: AF detection¹ | 15,113 ECGs, Shandong Provincial Hospital (China) | sensitivity **98.4%** (95% CI 97.1–99.1%); false alarms **9.5%** on atrial premature beats, **0.1%** on normal ECGs; AUC 0.9958. Optimistic (spectrum bias): the only non-AF recordings were PACs and ECGs read as entirely normal, so other abnormal ECGs, common in practice, weren't tested |
| 11: against deep learning¹ | the same ECGs, plus Ningbo (China) and CODE-15% (Brazil) | **worse at telling AF from atrial premature beats**: AF-vs-PAC AUC 0.9876 against 0.9960 for a published deep network and 0.9955 for a CNN trained on the same data, so **about three times as many AF–PAC pairs ranked the wrong way round** (1.2% vs 0.4%; calculated after the test), and 1.4–2.6 times as many false alarms on atrial premature beats. Pre-specified primary: overall AUC within the pre-set 0.01 of both networks (0.9958 vs 0.9984 and 0.9998), but with the networks near 1 and 13,905 of the 15,113 recordings normal ECGs, that margin was hard to miss |
| 12: fixing a failure test 11 exposed² | 18,875 ECGs, CODE-15% part 1 (Brazil) | false alarms 3.8% → **3.3%**, sensitivity unchanged (91.7%), AUC 0.9596 → 0.9707; adopted |
| 17: follow-up to 12² | 18,883 ECGs, CODE-15% part 3 (Brazil) | when P waves can't be measured, "needs review" instead of a call: 215 false AF calls became "needs review", at the cost of 65 new flags and 16 AF calls; recordings needing a human look 1040 → 1105; adopted as an honest "can't tell" |

¹ The model version before the fix (commit `d8c5ce2`, cutoff 0.4736).

² Test 12 compares that version with the adopted model, which adds the fix for unmeasurable P waves (cutoff 0.4309; [specification](#final-model-specification)). Test 17 adds the "needs review" output to the adopted model. Test 18 ran the adopted model with "needs review".

**Which model these numbers describe.** The headline SPH, Ningbo and
doctor results (tests 9 and 11) are for the earlier version, commit
`d8c5ce2` (cutoff 0.4736). The model this repository releases and
recommends is the adopted one: the fix for unmeasurable P waves (cutoff
0.4309) plus "needs review". It has never had a fresh test on SPH, Ningbo
or the CODE test set, so there is no fresh comparison of it with the
doctors. Its only fresh tests with PAC recordings are at one US hospital,
MIMIC-IV-ECG (test 18, and tests 14–16 in the supplement, which ran it
without "needs review"), whose labels are the ECG machine's statements,
not a doctor's; and 447 Holter crops from 14 patients in INCART (test 13,
9.2% of crops called AF, but 22.9% with each patient weighted equally,
because two patients supply 410 of the 447 crops). Its other fresh tests
(12, 17, and test 13's CODE-15% part) have no PAC label. So its PAC false-alarm rate
on doctor-labelled 10 s ECGs has not been measured on fresh data.
Re-scored on the already-used sets during later development (a
re-analysis, not a test; without "needs review";
[`results/afib_hybrid_preview.csv`](results/afib_hybrid_preview.csv)),
it caught 98.8% of SPH AF and called 8.9% of SPH and 25.2% of Ningbo PAC
recordings AF, close to the tested version's 98.4%, 9.5% and 24.5%.
Its SPH AF-vs-PAC AUC, re-scored the same way, is 0.9908 against the
networks' 0.9955 (CNN) and 0.9960 (Ribeiro), differences −0.0047 (95% CI
−0.0111 to +0.0015) and −0.0051 (−0.0110 to +0.0005): about twice the
ranking errors, against about three times for the earlier model
([`afib_nonlinear_posthoc.py`](afib_nonlinear_posthoc.py)).

**Conclusion.** The interpretable model's real weakness is atrial
premature beats (PACs): it ranks AF against PACs worse than either
network and makes more PAC false alarms. First seen after test 11 (about
three times the ranking errors at SPH for the earlier model, about twice
for the released one), this was then pre-specified and confirmed on
2950 new patients at a US hospital (test 18), where the gap was smaller
(1.4 times the ranking errors). That confirmation rests on the ECG
machine's labels: on the 159 AF recordings that another ECG of the same
patient supports, the gap shrinks and its intervals include 0. A GAM
and boosted trees on the same inputs did no better (after the tests), so
the weakness is in the features, not the linear form. Its overall
AUC is close to theirs only because normal ECGs, which every model gets
right, make up most of the data. The gap is clearest on recordings with
atrial premature complexes alone (8.1% called AF against 2.6% and 1.3%).
Mixed atrial and ventricular ectopy is the worst case for every model,
and this model's worst of all: it called 14 of 26 such recordings AF,
against 5 for each network (a split after the test). Each of its errors
can be traced to a named feature.

This paper reports tests 9, 11 and 12, test 17 (a follow-up to 12) and test 18 (test 11's AF-vs-PAC finding, pre-specified and confirmed on machine labels). The project ran eighteen tests in
all, several of which failed; the beat detector, the earlier Holter,
handheld and clinical models, atrial flutter, and a hybrid with a CNN
are in the [supplement](SUPPLEMENT.md), with the
[full test log](SUPPLEMENT.md#s1-full-test-log).

## 1. Methods: measuring the rhythm and the atria

The classifier is a plain logistic regression; the work is in its inputs.
Each is computed by a short, documented function in [`ecg.py`](ecg.py)
or [`af.py`](af.py). This section says how each is built and why, and
which alternatives were tried and dropped. Every design choice was made
on development data or on data already used by an earlier test, never
on a test's own data.

### Beats from three leads

Every feature depends on where the beats are, and a 10 s ECG holds only
roughly 8 to 20 of them, so one missed or extra beat visibly changes the
rhythm features. [`ecg.detect_peaks_multilead`](ecg.py) finds beats on
leads I, II and V1 together:

1. Each lead is band-passed (0.5–40 Hz, zero-phase Butterworth) and
   divided by its own size (99th percentile of |signal|), so no lead
   dominates.
2. The absolute slopes of the three leads are summed and smoothed over
   80 ms. A QRS complex is steep in most leads at once; P and T waves
   aren't.
3. A beat is a peak of this envelope above 40% of its largest value in
   the surrounding 2 s, at least 250 ms after the previous beat. A floor
   (30% of the median local maximum) keeps the threshold from dropping
   onto noise during pauses.
4. A candidate within 360 ms of the previous beat and less than half as
   steep is a T wave, and is dropped (after Pan and Tompkins 1985). So
   are peaks within 100 ms of either end, where the filter is still
   settling.

*Why three leads.* The first 12-lead models found beats on lead II alone,
with the adaptive-threshold detector of the project's Holter work
(held-out MIT-BIH sensitivity and precision 99.57%;
[supplement S2](SUPPLEMENT.md#s2-beat-detection)). Plots of PAC
recordings wrongly called AF showed it picking up small wiggles when
lead II was low-voltage, and jumping between the R and S waves of
biphasic beats, which makes a regular rhythm look irregular. The
summed-slope envelope peaks at the same point of every beat, whatever
its polarity in any one lead. In development it cut false alarms on
sinus and other rhythms (to 0.9% and 6.4%), though not on PACs
([supplement](SUPPLEMENT.md#test-9-development-telling-af-from-atrial-premature-beats)).

*Ventricular ectopic beats* are flagged on lead II
([`ecg.flag_ectopic`](ecg.py)): a beat whose QRS (±80 ms) correlates
below 0.9 with the median of the 15 beats either side, or that comes
early (RR under 0.8 × the local median) and is followed by a pause (over
1.15 ×). On MIT-BIH, the data its thresholds were chosen on, this flags
97.6% of ventricular ectopic beats and 3.5% of normal beats. RR intervals that start or end at a flagged beat
are left out of the rhythm features. The shape test is what makes this
safe for AF: AF beats are conducted normally, keep their QRS shape, and
so keep their irregularity. Atrial ectopic beats look normal and are
rarely flagged (5%); the P-wave features deal with them instead.

### The rhythm

From the remaining RR intervals (plausible ones only, 0.25–2.5 s; at
least 6, or the recording is left unscored; if removing ectopic beats
leaves fewer, all plausible intervals are used), five standard measures
of irregularity ([`af.window_features`](af.py)):

- **CV** (spread relative to the mean) and **nRMSSD** (successive
  differences relative to the mean), both log-transformed because they
  span more than a decade;
- **pNN50**, the share of successive differences over 50 ms, and
  **TPR**, the turning-point ratio;
- **`entropy_norm`**: the Shannon entropy of the RR histogram (16 bins
  over the 5th–95th percentile range, so one missed or extra beat can't
  stretch the range and squash the rest into a few bins), divided by
  the mean entropy of the same number of random intervals. Plain entropy
  falls when there are fewer beats, whatever the rhythm; dividing by
  the random baseline keeps AF near 1 in a 10 s recording as in a long
  one.

These are the established rhythm features of the AF detection literature
(Tateno and Glass 2001; Dash et al. 2009; Lake and Moorman 2011). On
their own they can't tell AF from other irregular rhythms that keep their
P waves, above all frequent atrial premature beats: in the first clinical
development (CPSC crops), adding lead II P waves to them cut false alarms
from 11.5% to 5.1% at the same sensitivity
([supplement](SUPPLEMENT.md#test-6-georgia-with-lead-ii-p-waves-and-v1-f-waves)).

### P waves: do the regular beats share one?

AF is irregular RR intervals with no discernible, repeating P waves (Van
Gelder et al. 2024). The P-wave features ask whether the beats *share* a
P wave, not whether one can be seen, so no P-wave detector is needed:

- For each beat, take the stretch from 300 to 60 ms before the R peak,
  where a P wave sits ([`ecg.pr_segments`](ecg.py)), band-passed, mean
  removed.
- `p_match` is the share of beats whose stretch correlates above 0.5
  with the median stretch ([`af.p_wave_features`](af.py)). In sinus
  rhythm every stretch holds the same P wave, so most match. In AF it
  holds fibrillatory waves that differ from beat to beat and average out
  in the median, so few do.
- **Only regular beats count**: not early (the RR before them at least
  0.9 × the median of the 16 around them, [`af.regular_beats`](af.py))
  and not flagged as ventricular. Premature beats carry their own
  abnormal P waves, or none that can be seen, so counting them made
  frequent ectopy look like AF. The regular beats between them still
  share the sinus P wave; in AF none do. On Holter development data this
  version alone separated AF from everything else with AUC 0.962
  ([supplement](SUPPLEMENT.md#the-p-wave-override)).
- `p_match_regular` is this in lead II, where P waves are usually
  clearest; **`p_match_mean` averages it over all 12 leads**
  ([`af.atrial_features`](af.py)). A 10 s recording has few beats, and a
  P wave flat in one lead is clear in another, so the 12-lead mean is the
  steadier sign; it is the model's strongest feature. Giving the model
  the 12 per-lead values instead did only slightly better in development
  (PAC false alarms 10.5% against 11.6%) at the cost of 9 more inputs, so
  the mean was kept.
- At least 3 regular beats are needed. A minimum of 5 left too many
  normal 10 s recordings with too few.

What didn't help, on development data: comparing each beat with a median
that leaves it out, and subtracting the median QRS-T complex first so
that at fast rates the previous T wave can't pass for a P wave (test 8
development); and, after test 18, giving the model the shape of the
P-wave stretch itself in four leads (96 inputs), which didn't cut PAC
false alarms
([supplement](SUPPLEMENT.md#the-p-wave-windows-shape-as-inputs-after-test-18-not-adopted)).
The regular beats of a PAC recording have normal P waves, so whatever
separates PACs from AF lies elsewhere ([section 5](#5-features-or-linearity-after-the-tests)).

### Fibrillatory waves: what's left after removing the beat

In AF the baseline between beats carries fibrillatory (f) waves at about
4–9 Hz, clearest in V1. [`ecg.f_wave_activity`](ecg.py) subtracts the
recording's median beat (from 250 ms before to 550 ms after each R peak:
P, QRS and T) from the band-passed signal, filters what is left to
4–9 Hz, and divides its RMS by the median beat's peak-to-peak size, so
electrode gain and body size cancel (`log_f_wave`, V1, logged).
Subtracting the median beat removes everything locked to the beats,
including a sinus P wave, so what remains is atrial activity that isn't.

That residual also holds slow baseline wander and the odd P waves of
premature beats, which can be as large as f waves. So `f_ratio`
([`ecg.f_wave_ratio`](ecg.py)) uses *where* the residual's power lies
rather than how much there is: the share of its 1–30 Hz power (Welch
spectrum) that falls in 4–9 Hz, in leads II and V1. Fibrillatory waves
put most of it there; baseline wander and isolated P waves don't. Both
measures need 3 complete beats; with fewer they're missing and are
filled with the development median.

In development, the 12-lead P-wave mean and the two f-wave ratios
together cut PAC false alarms from 20.1% to 11.6%, with every source
kept at about 95% sensitivity by the same cutoff rule
([supplement](SUPPLEMENT.md#test-9-development-telling-af-from-atrial-premature-beats)).

### When P waves can't be measured, and "needs review"

With fewer than 3 regular, non-ventricular beats there is nothing to
compare. That happens with noise, very fast rates and bundle branch
block (whose wide beats the shape test flags as ventricular). The model
of tests 9–11 scored it as `p_match` = 0, "no P waves", which reads as
strong evidence of AF, and test 11 showed this to be its main source of
confident false alarms ([section 6](#6-error-analysis-as-a-design-method-tests-11-12-and-17)).
The released model instead:

- sets **`p_unmeasured`** = 1 and fills `p_match_regular` and
  `p_match_mean` with the medians of measured development recordings, so
  missing evidence counts neither for nor against AF (test 12); and
- **makes no call**: such a recording gets "needs review" (test 17),
  because within this group no available feature tells AF from non-AF
  (AUC 0.64). A model that can't tell should say so rather than guess.

`p_unmeasured` is set from the number of usable beats (`n_p_beats` < 3,
[`af.p_unmeasured`](af.py)).

### The model, its cutoff and its outputs

A logistic regression with balanced class weights on the 11 standardized
inputs below (10 named features and `p_unmeasured`). Its cutoff is the
strictest of the per-source 95%-sensitivity cutoffs on 10-fold
out-of-fold development probabilities (section 2). It returns "AF", "not
AF", "needs review", or "unscored" with a reason (too few beats, or a
failed input check; [usability](#usability)), and with each call the
contribution of every feature.

| Feature | What it measures | Points towards AF when |
|---|---|---|
| CV | spread of the times between beats (RR intervals), relative to their mean | high |
| nRMSSD | size of the changes from one RR interval to the next | (shares "variability" with CV) |
| `entropy_norm` | how disordered the RR intervals are, scaled for the recording's length | high |
| TPR | how often the RR series turns from rising to falling | (small weight) |
| pNN50 | share of successive RR changes over 50 ms | high |
| `p_match_regular` | lead II: share of regular beats whose pre-QRS stretch matches the typical P wave | low |
| `p_match_mean` | the same, averaged over all 12 leads | low (the strongest feature) |
| `log_f_wave` | lead V1: 4–9 Hz activity left after subtracting the typical beat | high |
| `f_ratio_II`, `f_ratio_V1` | share of beat-free activity at AF's 4–9 Hz, which tells fibrillatory waves from slow baseline and P waves | high |
| `p_unmeasured` | fewer than 3 regular beats, so P waves can't be measured (added after test 12) | slightly |

How this model was arrived at, including the versions that failed, is
in the
[supplement](SUPPLEMENT.md#s5-the-road-to-the-12-lead-model-tests-68-test-9-development).
Its full specification, with every coefficient, fill value and the
cutoff, is in [section 9](#final-model-specification).

![Two SPH ECGs with each feature's contribution](figures/afib_examples.png)

*Each call can be read off its features. Two SPH recordings scored by
the adopted model ([`predict.py`](predict.py)); leads II and V1 shown,
all 12 used. Markers show the beats the model found (on leads I, II and
V1); open markers are beats flagged as ventricular ectopic, whose RR
intervals are left out of the rhythm features. Each bar is a feature's
contribution to the log-odds of AF (its
coefficient times its standardized value); the bars plus the intercept
give the score. Red pushes towards AF, blue away. **Top:** AF, correctly
called (probability 0.997), mainly because P waves don't match across
the 12 leads and the RR intervals vary. **Bottom:** atrial premature
beats wrongly called AF (0.686). The P-wave match correctly pushes
against AF, but V1's fibrillatory-wave measures (the low-amplitude
activity between beats in V1) and the RR variability of the counted
beats outweigh it. The beats are small in lead II but clear in V1; the
smaller wiggles between them were not counted. This recording is
labelled occasional atrial premature complexes *and* frequent
ventricular premature complexes: the four large complexes about every
2 s are ventricular ectopics, and the detector flags them as such (6 of
its 15 beats are flagged, including two narrow ones). The PAC group
allows other findings, including ventricular ectopy (test 9 methods).
The examples were chosen by a rule,
not by eye: the median-probability recording among SPH AF called AF
(667 of 675) and among SPH PAC called AF (50 of 539)
([`afib_example_figure.py`](afib_example_figure.py)).*

### Development data

10,628 ten-second units (3416 AF, 1177 PAC) from three sources, all used
up as test sets of earlier model versions (tests 4–8, in the
[supplement](SUPPLEMENT.md#s5-the-road-to-the-12-lead-model-tests-68-test-9-development)):
CPSC 2018 (China, cut into 10 s crops), PTB-XL (Germany) and
Chapman-Shaoxing (China).

## 2. How the tests were run

- **Development and test data are kept apart.** Every design decision is
  made on data that has already been used (by cross-validation grouped by
  record or patient). Each test uses data that was never used before.
- **Each test is pre-specified and run once.** The test script, including
  how recordings are chosen (from labels or headers only), the models,
  their cutoffs and the primary result, is committed and pushed to the
  public GitHub repository before the test data were opened, then run
  once. For tests 14–18 (paper tests 4–5) the signals were also downloaded
  only after the push; for earlier tests some or all of the data were
  already on the computer ([when the data arrived](#when-the-data-arrived)). The order is checked against GitHub's server-side push
  log, not git's own timestamps ([details](#open-science-and-ethics)).
  This is not formal preregistration: nothing was lodged with OSF or a
  trial registry. Each test's results are reported whatever they are.
  Analyses after a run only describe the errors; nothing is changed in
  response. A new idea needs new data.
- **Cutoffs aim at 95% sensitivity.** A missed AF episode matters more than
  a false alarm, which a clinician can dismiss by looking at the strip.
  Every model, including the neural networks, gets its cutoff by the same
  rule: the strictest of the per-source 95%-sensitivity cutoffs on
  out-of-fold development probabilities, with records weighted equally
  ([`af.fit_with_cutoff`](af.py); why is explained in the
  [supplement](SUPPLEMENT.md#how-the-holter-model-got-here)).
- **Confidence intervals** are 95% Wilson intervals for rates (Wilson
  1927; Newcombe 1998) and paired bootstrap intervals, resampling
  patients, for differences between models. The Wilson intervals treat
  each recording as independent, although some patients contribute more
  than one (6.3% of SPH recordings, 15,113 from 14,636 patients, and
  5.4–5.5% in the CODE-15% tests; none in
  the CODE test set or MIMIC-IV-ECG, which have one recording per
  patient; unknown for Ningbo, which gives no patient IDs), so those
  intervals are slightly too narrow.

### How to read five tests out of eighteen

The project ran eighteen fresh-data tests, and the model changed between
them: several failed, and each failure's data became development data
for the next version (tests 1–8, in the
[supplement](SUPPLEMENT.md#s1-full-test-log)). So the model of tests 9
onwards is the end of a development process that had already seen eight
test sets, not a model fixed at the start. Each test still answers its
own question on data no earlier version had used, with its pass mark set
before the data were opened (for some tests, after they were downloaded;
[when the data arrived](#when-the-data-arrived)), so a pass can't have been tuned to that
test. But the intervals are per test, with no correction for the number
of tests, and with eighteen tests some passes and failures will come
from chance alone; a single pass shouldn't be read as decisive. The
main paper's five tests are the ones on the final 12-lead model's line
(tests 9, 11, 12, 17 and 18); tests of earlier models and of add-ons,
including one that failed (16), are in the supplement's full log, which
lists every test with its result. The primary claim rests on two
consistent results rather than one: the AF-vs-PAC gap seen after test 11
on doctor-labelled data, and its pre-specified confirmation in test 18.

## 3. Test 9: AF detection on 15,113 hospital ECGs

**The test** ([`afib_sph_test.py`](afib_sph_test.py)): the Shandong
Provincial Hospital database, 12-lead ECGs at 500 Hz labelled per ECG with
AHA statements, first 10 s of each. Every qualifying recording: AF without
flutter (675), atrial premature complexes without AF or flutter (539),
"Normal ECG" as the only statement (13,905). In the AF and PAC groups
other findings, including ventricular ectopy, are allowed: 235 of the
PAC recordings have no other statement, and 28 also have ventricular
premature complexes (AF: 252 with no other statement, 54 with
ventricular premature complexes). The archive's MD5 matched
figshare's. (Ningbo, the other Challenge 2021 set, was considered first,
but it has 7607 recordings coded atrial flutter and none coded AF in both
of its releases, so its AF labels couldn't be trusted.)

| SPH (15,113 scored: 671 AF, 537 PAC, 13,905 normal; 14,636 patients) | Catches AF (95% CI) | False alarms, PAC (95% CI) | False alarms, normal | ROC AUC |
|---|---|---|---|---|
| **12-lead model (pre-specified primary)** | **98.4%** (97.1–99.1%) | **9.5%** (7.3–12.3%) | **0.1%** | **0.9958** |
| Previous version (beats and P waves from lead II only; test 8) | 96.9% (95.3–97.9%) | 21.0% (17.8–24.7%) | 1.0% | 0.9931 |

![SPH ROC](figures/afib_sph_test_roc.png)

- **PAC false alarms more than halved**, with confidence intervals that
  don't overlap, as development predicted.
- **Mixed ectopy causes a large share of them** (split after the test;
  it describes the same results, not a new test). Recordings with
  atrial premature complexes only were called AF 8.1% of the time (19 of
  235), and those with other findings but no ventricular ectopy 6.5% (18
  of 276). But when ventricular premature complexes were also present the
  rate was 53.8% (14 of 26 scored, 95% CI 35.5–71.2%). Those 26 recordings
  are 5% of the PAC group but gave 14 of its 51 false alarms.
- **Sensitivity didn't pay for it:** 11 missed AF against 21, and false
  alarms on normal ECGs fell from 139 to 12 of 13,905.
- **The model itself got better** (AUC 0.9958 vs 0.9931), rather than the
  cutoff moving.
- **These numbers are optimistic (spectrum bias).** Apart from PACs, the
  only non-AF recordings were those whose only statement was "Normal
  ECG". Practice includes many other abnormal ECGs (other arrhythmias,
  conduction blocks, pacing, noise), and test 11's Ningbo and CODE results
  show more false alarms where those are present. So the 0.1% false-alarm
  rate on normal ECGs won't carry over, and the AUC is dominated by 13,905
  easy normal recordings. The PAC false-alarm rate is the more useful
  number from this test.

## 4. Test 11: against two neural networks

Every earlier comparison was against this project's own earlier versions.
Test 11 compares the 12-lead model with two neural networks:

- **Ribeiro et al.'s deep neural network** (Nature Communications 2020),
  published with its weights and trained on 2.3 million Brazilian
  12-lead ECGs ([`afib_compare_dnn.py`](afib_compare_dnn.py)).
- **A 1D residual CNN trained on exactly this model's development data**
  ([`afib_cnn.py`](afib_cnn.py)), with the same class weighting and
  cutoff rule. Its architecture and training settings were fixed before
  it was trained and not tuned; the trained network is in
  [`models/`](models/). Since the data and the cutoff rule are the
  same, it isolates the model more closely than a published network
  can. (Its cutoff came from 5-fold out-of-fold probabilities, this
  model's from 10 folds, with the same grouping.) But it is one untuned
  architecture, so it shows what one reasonable black box gains on this
  data, not the most a black box could gain. The tests used one training
  run (seed 0); retrained after the tests with seeds 1–5
  ([`afib_cnn_seeds.py`](afib_cnn_seeds.py); AUC only, no cutoffs), it
  gave test 18 AF-vs-PAC AUCs of 0.9329–0.9368 against seed 0's 0.9340,
  so this model's gap there was −0.0260 to −0.0299, with every interval
  below 0. On CODE-15% (test 11) the gap varied more, −0.0079 to
  −0.0134, and two of the five intervals excluded 0.
Every model got its cutoff from the same development data by the same
rule, and all were scored on the same recordings: those this model could
score. The plan ([`afib_comparison_test.py`](afib_comparison_test.py))
was committed and pushed before any test set was opened (though all
three were already downloaded, and the two CODE archives unpacked 31–34
minutes before the push;
[when the data arrived](#when-the-data-arrived)), with the primary
question fixed: is this model within 0.01 ROC AUC of each black box on
SPH (lower bound of the paired bootstrap 95% interval of the difference
above −0.01)? The test sets:

| Set | Recordings scored | Fresh for |
|---|---|---|
| SPH (test 9's recordings) | 15,113: 671 AF, 537 PAC, 13,905 normal | both networks (this model's numbers there are test 9's) |
| Ningbo (Challenge 2021) | 2540: 1040 PAC, 1500 sinus (1 unscorable) | all three; false alarms only, since Ningbo's AF codes can't be trusted |
| CODE-15%, part 0 (Brazil, mostly primary care, 2010–2016) | 18,851: 424 AF (1149 unscorable by this model) | this model and the CNN; Ribeiro's network was trained on CODE, so it's left out |
| CODE test set | 793: 13 AF (34 unscorable) | this model and the CNN; it's Ribeiro's own test set |

*A download fault found after the test* (by the checksum manifest, [section 7](#data-checksum-manifest)):
35 Ningbo headers had failed to download, and PhysioNet's 404 page was
saved in their place. 34 are a folder quirk: each folder's `RECORDS` file
lists the first recording of the next folder, and those were fetched from
the wrong folder. The 35th, JS23074, is a gap in the public release: it's
listed in its folder's `RECORDS` and its signal (`.mat`) is published,
but its header isn't, so no one can label it. Selection reads the
headers, so these 35 recordings were never candidates. By their real headers, one (JS20646) had atrial premature
complexes without AF or flutter and would have joined the 1041 PAC
recordings, and about six sinus-rhythm recordings were missing from the
pool the 1500 were drawn from. The data are left as tested.

**Results at each model's cutoff** (95% intervals):

| | This model | Same-data CNN | Ribeiro's network |
|---|---|---|---|
| SPH AF-vs-PAC AUC (after the test) | **0.9876** | 0.9955 | 0.9960 |
| SPH AF–PAC pairs ranked wrong (after the test) | **1.24%** | 0.45% | 0.40% |
| SPH ROC AUC (pre-specified primary) | 0.9958 | 0.9998 | 0.9984 |
| SPH AF caught | 98.4% (97.1–99.1) | 99.7% (98.9–99.9) | 99.0% (97.9–99.5) |
| SPH PAC called AF | 9.5% (7.3–12.3) | **3.7%** (2.4–5.7) | 6.0% (4.3–8.3) |
| SPH normal called AF | 0.1% | 0.0% | 0.0% |
| Ningbo PAC called AF | 24.5% (22.0–27.2) | **10.1%** (8.4–12.1) | 17.1% (14.9–19.5) |
| Ningbo sinus called AF | 1.9% | 1.3% | 0.4% |
| CODE-15% ROC AUC | 0.9642 | 0.9734 | – |
| CODE-15% AF caught | 92.0% (89.0–94.2) | 92.5% (89.5–94.6) | – |
| CODE-15% non-AF called AF | 4.2% | 4.6% | – |

![Comparison](figures/afib_comparison.png)

- **The networks tell AF from atrial premature beats better**
  (calculated after the test, so not pre-specified here; test 18 below pre-specified it and confirmed it on new patients;
  [`afib_comparison_afpac.py`](afib_comparison_afpac.py)). On SPH's 671
  AF and 537 PAC recordings this model's AF-vs-PAC AUC is 0.9876, against
  0.9960 for Ribeiro's network and 0.9955 for the CNN (difference 0.0084,
  95% CI 0.0019 to 0.0156, and 0.0079, 0.0009 to 0.0156). It ranks 1.24%
  of AF–PAC pairs the wrong way round against 0.40% and 0.45%, which is
  3.1 and 2.8 times as many errors (95% CI 1.3 to 8.9 and 1.2 to 8.7).
  The overall AUC below hides this because 13,905 of SPH's 15,113
  recordings are normal ECGs that every model ranks correctly.
- **Pre-specified primary result: close, but it says little.** On SPH this model's AUC is
  0.0040 below the CNN's (95% CI −0.0086 to −0.0005) and 0.0026 below
  Ribeiro's (−0.0077 to +0.0022). Both intervals stay above −0.01, so it
  meets the pre-set closeness margin against both. But against the CNN
  the gap is statistically real: the black box does rank better. And the
  margin was hard to fail: the CNN's AUC is 0.9998, and 13,905 of the
  15,113 recordings are normal ECGs that every model ranks correctly, so
  a 0.01 margin at this ceiling says little. The informative comparison
  is AF against PACs, above, which test 18 then pre-specified.
- **The gap is in atrial premature beats.** At their own cutoffs both
  networks catch at least as much AF and call far fewer PAC recordings
  AF: on SPH 3.7% and 6.0% against 9.5%, and on Ningbo, a hospital none
  of the models had seen, 10.1% and 17.1% against 24.5%. At the same
  sensitivity as this model (98.4%) on SPH, the networks call 1.7–1.9%
  of PAC recordings AF against its 7.6% (worked out after the run).
- **The gap holds on plain PACs, and mixed ectopy is everyone's worst
  case** (split by the other statements on each SPH PAC recording, after
  the test; [`afib_comparison_ectopy.py`](afib_comparison_ectopy.py)):

  | SPH PAC recordings | This model | Ribeiro's network | Same-data CNN |
  |---|---|---|---|
  | PAC only (235): called AF | **8.1%** | 2.6% | 1.3% |
  | PAC only: AF-vs-PAC AUC | 0.9865 | 0.9973 | 0.9999 |
  | Other findings, no ventricular ectopy (276): called AF | 6.5% | 7.6% | 4.3% |
  | Ventricular premature complexes too (26): called AF | **53.8%** | 19.2% | 19.2% |
  | Ventricular premature complexes too: AF-vs-PAC AUC | 0.9644 | 0.9887 | 0.9621 |

  On PAC-only recordings both networks are clearly better: this model has
  5.5 and 6.8 more false alarms per 100 (95% CI +2.3 to +8.9 and +3.6 to
  +10.4), and both AUC differences exclude 0. With other findings but no
  ventricular ectopy there is no clear difference. Mixed atrial and
  ventricular ectopy is the hardest group for all three models. This
  model's false-alarm rate there is far higher (difference +34.6 points
  against each network, CI +9.5 to +57.7 against Ribeiro's), but the CNN
  ranks this group no better (AUC 0.9621). It has only 26 recordings.
- **Test 18 pre-specified the AF-vs-PAC finding and confirmed it on new
  patients, against the ECG machine's labels.** The AF-vs-PAC comparison above was calculated after the
  test, so it was pre-specified as a prediction ([`afib_afpac_test.py`](afib_afpac_test.py),
  `9d6edc8`, with the list of recordings, before any signal was
  downloaded): on new MIMIC-IV-ECG patients (Boston, USA; one recording
  each, chosen from the machine reports by test 16's rules, leaving out
  every patient of tests 14–16 and development), the interpretable
  model's AF-vs-PAC AUC is lower than both networks', with the interval's
  upper bound below 0 against both. All three models ran unchanged.

  | MIMIC-IV-ECG, new patients (979 AF, 1971 PAC) | This model | Same-data CNN | Ribeiro's network |
  |---|---|---|---|
  | AF-vs-PAC AUC | **0.9070** | 0.9340 | 0.9348 |
  | This model minus network (95% CI) | | −0.0270 (−0.0379 to −0.0162) ✓ | −0.0279 (−0.0386 to −0.0174) ✓ |
  | Pairs ranked wrong | 9.3% | 6.6% | 6.5% |
  | PAC called AF (model's output) | 13.7% | 8.9% | 11.5% |
  | AF called AF (model's output) | 83.0% | 86.9% | 84.6% |
  | Needs review, no call (AF / PAC) | 3.2% / 1.0% | – | – |
  | As pre-specified, probability ≥ cutoff (PAC called AF / AF caught) | 14.7% / 86.1% | 8.9% / 86.9% | 11.5% / 84.6% |

  The adopted model makes no call when it can't measure P waves ("needs
  review", added in test 17): 51 recordings here, 31 AF and 20 PAC. The
  pre-specified secondary rates counted every recording by its probability
  alone, so those 51 were counted as AF or not AF (30 of the AF and 18
  of the PAC were over the cutoff). The first three rows, added after the
  test, count what the model actually returns; the pre-specified row is kept
  for the record. The networks always make a call. The primary AUC
  comparison ranks probabilities and is unaffected.

  **Confirmed against both networks, on machine labels.** The gap is
  smaller than SPH's: 1.4 times the ranking errors, not about 3 times
  (the earlier model's SPH figure; the released model's is about 2). MIMIC's labels
  are the ECG machine's, and on the 159 AF recordings confirmed by
  another AF ECG of the patient within 24 hours the differences shrink
  and their intervals include 0 (−0.0043, −0.0168 to +0.0102 against the
  CNN; −0.0075, −0.0191 to +0.0035 against Ribeiro's), so part of the gap
  may come from doubtful machine labels. SPH's labels came from
  physicians and showed a larger gap, which argues against doubtful
  labels explaining all of it, but that was the earlier model: re-scored,
  the released model's SPH gap is about twice the ranking errors and its
  intervals include 0, so this argument is weaker than it looks; and the confirmed-AF group (159) is small, so its
  interval is wide. Used MIMIC data (tests 14 and 15, shown in the plan)
  had already pointed the same way.
- **PAC false alarms depend heavily on the hospital** for every model:
  this model's 9.5% at SPH is 24.5% at Ningbo, so the SPH figure
  shouldn't be quoted as general.
- **In Brazilian primary care the gap looks small, but the labels may
  flatter this model.** On CODE-15% this model's AUC is 0.0092 below the
  CNN's (−0.0190 to +0.0010; the CNN retrained with seeds 1–5 after the
  tests gives −0.0079 to −0.0134, two of the five intervals excluding 0),
  with the same sensitivity and slightly fewer
  false alarms (4.2% vs 4.6%). But CODE's AF label wasn't simply the
  cardiologist's: when the cardiologist reported AF and the automatic
  analysis didn't, it was kept only if the RR intervals varied enough;
  otherwise the exam went to review by medical students, and a rejected AF
  counts as not-AF (Ribeiro et al. 2020, Methods). So AF on a regular
  rhythm, which this model misses, can be counted as not-AF here. Checks
  after the test ([`afib_code15_labels.py`](afib_code15_labels.py)) point
  the same way:
  - **Regular AF is the difference between the models.** On regular AF
    (RR CV < 0.05) this model catches 3 of 11 at SPH and 3 of 21 in
    CODE-15%; the CNN catches 11 of 11 and 10 of 21. On irregular AF they
    are level (CODE-15%: 96.0% vs 94.8%).
  - **The CNN's extra false alarms are on regular recordings**: it calls
    430 regular CODE-15% not-AF recordings AF (2.9%) against this
    model's 107 (0.7%), mostly abnormal ECGs (11% labelled normal
    against 41% of regular not-AF). Some of these may be
    cardiologist-reported AF that the label rule turned into not-AF; without the reports there's
    no way to tell how many.

  So the CODE-15% comparison can't show the gap is small, only that the
  two models are level on irregular AF. All models do worse there
  (AUC 0.96–0.97) than at SPH. 5.7% of its recordings (many 7 s long) had
  too few beats for this model.

**Against doctors** (secondary; details in
[supplement S12](SUPPLEMENT.md#s12-test-11-against-doctors)): on the 793
CODE test-set ECGs this model could score, only 13 of them AF, it caught
as much AF as the best readers (12 of 13), at lower specificity (96.4% vs
98.8–99.7%) than the residents and students. With 13 AF cases this says
little, and it is for the earlier model.

## 5. Features or linearity? (after the tests)

This is the paper's main engineering result: it locates the shortfall.
Is the AF-vs-PAC gap the price of an interpretable model, or of these
particular features? A logistic model is both linear and limited to its
inputs, so two models were fitted on the released model's 11 inputs
and development data, after all the tests
([`afib_nonlinear_posthoc.py`](afib_nonlinear_posthoc.py)): a GAM (one
spline curve per feature, added up, so still interpretable) and
gradient-boosted trees (a black box). Their settings were fixed before
scoring and not tuned. SPH and test 18's MIMIC recordings were already
used, so this describes; it doesn't test.

| AF-vs-PAC AUC | Logistic (released) | GAM | Boosted trees | Same-data CNN | Ribeiro's network |
|---|---|---|---|---|---|
| Development (10-fold CV) | 0.9800 | 0.9809 | 0.9804 | | |
| SPH, test 9 (671 AF, 537 PAC) | 0.9908 | 0.9903 | 0.9911 | 0.9955 | 0.9960 |
| MIMIC-IV-ECG, test 18 (979 AF, 1971 PAC) | 0.9070 | 0.9064 | 0.9077 | 0.9340 | 0.9348 |
| MIMIC, confirmed AF only (159 AF) | 0.9565 | 0.9495 | 0.9502 | 0.9608 | 0.9640 |

Neither closes the gap. On test 18's recordings boosted trees are 0.0007
above the logistic model (95% CI −0.0049 to +0.0063) and still 0.0263
below the CNN (−0.0367 to −0.0158); the GAM is 0.0006 below the logistic
model. On SPH all three are within 0.0006 of each other. So a more
flexible model gets nothing more out of these 11 numbers: what separates
AF from PACs better is in the waveform the networks see and the features
don't capture. The cost measured here is of these features, not of
interpretability itself, which is the distinction Rudin (2019) draws;
a richer interpretable model would need better features, not a more
flexible form. The refitted logistic model reproduces the released
model's probabilities exactly on both sets.

**Where to work next.** The bottleneck is how atrial activity is
measured, so a better classifier on these features won't help, and
better atrial features might. This project's own results point to three
places:

- **The premature beats' own P waves.** The P-wave features look only at
  the regular beats, and in a PAC recording those have normal P waves:
  giving the model their full shape changed nothing
  ([supplement](SUPPLEMENT.md#the-p-wave-windows-shape-as-inputs-after-test-18-not-adopted)).
  A PAC is defined by its own early, abnormal P wave, which often sits on
  the preceding T wave. A feature that looks for it there, for example
  after subtracting the median T wave, hasn't been tried.
- **The early beats' timing together with their atrial evidence.**
  Features for "regular apart from early beats" separated AF from PACs
  on their own (AUC up to 0.88) but added nothing once the 12-lead
  P-wave mean was in
  ([supplement](SUPPLEMENT.md#test-9-development-telling-af-from-atrial-premature-beats)),
  so timing alone is already used up.
- **AF on a regular rhythm.** The model catches 3 of 11 regular AF
  recordings at SPH and the CNN 11 of 11 ([section 4](#4-test-11-against-two-neural-networks)).
  Rhythm features can't see it, so it rests on the fibrillatory-wave
  measures alone.

Any new feature should be judged as test 18 judged this one: on AF-vs-PAC
ranking, on new data, against the same networks.

## 6. Error analysis as a design method: tests 11, 12 and 17

An interpretable model's error can be traced to an input and the rule
that produced it, fixed on data already used, and the fix tested on new
data. Tests 11, 12 and 17 did this once, end to end: a failure in test 11,
its cause found in the inputs, a fix developed on used data, a
pre-specified test of the fix on new data (test 12), and a second rule
for what the fix couldn't solve (test 17).

### Step 1: the failure and its cause, read off the inputs (test 11)

Test 11's most confident false alarms (on the CODE test set, at least 8
non-AF ECGs scored above every AF case) were analysed after the run;
nothing was changed in response. Most of them have `p_match_mean` of
exactly 0.
That isn't measured absence of P waves: a recording with fewer than 3
regular, non-ectopic beats is *scored* as P-wave-free, which reads as
AF-like. Noisy, very fast and bundle-branch-block recordings (whose wide
beats are flagged as ectopic) fall into that rule and are pushed to AF.
The networks don't have this failure mode. Because the model is
interpretable, this cause could be found by reading its inputs, and it
led directly to test 12.

### Step 2: the fix, designed on used data

**The fix.** A recording with fewer than 3 regular, non-ectopic beats
used to get `p_match` = 0, "no P waves", which reads as AF. The fix adds
an indicator, `p_unmeasured`, and fills `p_match_regular` and
`p_match_mean` with the median of measured recordings instead of 0, so
the model learns what "unmeasured" really predicts.

**Development** ([`afib_fa_dev.py`](afib_fa_dev.py)) on all seven sources
used so far (CPSC crops, PTB-XL, Chapman, SPH, Ningbo, CODE-15% part 0,
CODE test set; 47,925 units), by 5-fold cross-validation grouped by
patient, every model with the same cutoff rule (cutoffs set on CPSC,
PTB-XL and Chapman only):

| Development (CV) | AUC | AF vs PAC AUC | PAC called AF | CODE-15% non-AF called AF | CODE test non-AF |
|---|---|---|---|---|---|
| Model of tests 9–11 | 0.985 | 0.966 | 16.1% | 4.2% | 3.7% |
| **+ unmeasured-P fix** | **0.993** | 0.974 | 16.2% | **3.6%** | **3.1%** |
| Trained on all 7 sources | 0.986 | 0.965 | 18.7% | 4.5% | 3.6% |
| All 7 sources + fix + RR-pattern features | 0.994 | 0.975 | 17.8% | 3.4% | 2.7% |

### Step 3: the fix tested on new data (test 12)

**The test** ([`afib_unmeasured_test.py`](afib_unmeasured_test.py)): the
fix against the model of tests 9–11 on CODE-15% part 1 (Brazil; never
used before; its download began 16 minutes before the plan was pushed, and
it was unpacked 27 minutes after; 20,000 exams, 18,875 scored, 351 AF). The
fix was to be adopted only if false alarms fell (95% interval of the
paired difference entirely below 0) and sensitivity didn't drop by more
than 2 points.

| CODE-15% part 1 | Model of tests 9–11 | With the fix |
|---|---|---|
| ROC AUC | 0.9596 | **0.9707** |
| AF caught | 91.7% (88.4–94.2) | 91.7% (88.4–94.2) |
| Non-AF called AF | 3.8% (695 of 18,524) | **3.3%** (614) |
| Non-AF with unmeasurable P waves called AF | 100% (266 of 266) | **75.9%** (202) |
| AF with unmeasurable P waves caught | 13 of 13 | 13 of 13 |

- **Both conditions met; the fix is adopted.** False alarms fell by 0.44
  points (95% CI −0.57 to −0.31) with sensitivity unchanged (difference
  0.00, CI −0.86 to +0.83); AUC rose by 0.0111 (CI 0.0095 to 0.0129).
- **It doesn't touch PAC false alarms**, which CODE-15% can't measure (it
  has no PAC label), and three in four unmeasurable non-AF recordings are
  still called AF.

### Step 4: what the fix couldn't solve: "needs review" (test 17)

Development on the used data showed why the fix stops short. Within
recordings whose P waves can't be measured, no available feature tells
AF from non-AF well (AUC 0.64), and the `p_unmeasured` flag itself pushes
towards AF (+2.29 log-odds), because in the original training sources
such recordings were mostly AF (66 of 100); in Brazilian primary care
they're mostly not (12 of 337). No model change helped. Dropping the flag
lost a quarter of these AF and raised PAC false alarms from 16.2% to
20.1%, and retraining on all seven used sources removed only 35 of 286
such false alarms. So the rule tested was to make no call: such a
recording gets **"needs review"**, with the model otherwise unchanged
([`afib_abstain_test.py`](afib_abstain_test.py), pre-specified in `8884656`
before CODE-15% part 3 was downloaded; previews on parts 0–2 are in the
script). Two limits were fixed in advance: false AF calls must fall by
more than half a point (interval below −0.5), and fewer than 3% of
recordings may go to review (Wilson upper bound). The first was nearly
guaranteed: abstaining can only remove calls, and the previews had
already shown drops of 1.1–1.3 points.

| CODE-15% part 3 (18,883 scored: 397 AF, 18,486 non-AF) | Adopted model | With "needs review" |
|---|---|---|
| Non-AF called AF | 671 (3.6%) | 456 (2.5%); change −1.16 points (−1.32 to −1.00) ✓ |
| Non-AF sent to review | – | 280: 215 had been called AF, 65 correctly not AF |
| **Non-AF needing a human look** (called AF or review) | **671 (3.6%)** | **736 (4.0%)** |
| All recordings needing a look (AF calls and review) | 1040 | 1105 |
| Sent to review | – | 296 (1.57%; upper bound 1.75%) ✓ |
| AF caught | 369 (92.9%) | 353 (88.9%) if review counts as a miss; 16 AF sent to review |

- **This mostly relabels false alarms; it doesn't remove them.** 215
  false AF calls became "needs review", at the cost of 65 new flags on
  recordings the model had correctly called not AF, and 16 AF
  recordings that lost their AF call. Where every positive call is
  checked by a clinician anyway (the setting the 95%-sensitivity cutoff
  assumes), "needs review" still needs a person, so the workload goes up
  slightly: 1105 recordings to look at instead of 1040.
- **What it buys is honesty, not fewer looks.** For these recordings the
  model can't tell AF from non-AF (AUC 0.64 within the group), so "I
  can't tell" is more accurate than a confident call that's wrong three
  times in four. Both pre-set limits were met, so "needs review" is part
  of the recommended model's output ([`predict.py`](predict.py)); tests
  9–16 keep their numbers.
- **The 16 AF recordings sent to review aren't missed** if someone reads
  the review group (1.6% of recordings); counted as misses, sensitivity
  falls from 92.9% to 88.9%.
- The adopted model's specification is in [section 9](#final-model-specification).
  Tests 9–11 used the earlier version (commit `d8c5ce2`); its numbers
  there stand.

### What made this possible

Each false alarm decomposes into named contributions (the figure in
[section 1](#the-model-its-cutoff-and-its-outputs)), so the confident
false alarms could be grouped by the input that drove them, and one
input, `p_match_mean` = 0, explained most of them. The rule behind it was
a design decision (score "too few beats to measure" as "no P waves"),
which could be changed and tested. The networks made fewer such errors,
but when they do err, the cause doesn't point to a line of code in the
same way. The same route also shows the method's limit: the fix cut
false alarms only where the cause was a rule; the PAC gap, whose cause
is in what the features capture, wasn't closed by any of the seven
feature changes tried
([supplement S8](SUPPLEMENT.md#s8-reducing-pac-false-alarms-hand-made-features-then-a-hybrid-tests-1315)).

## 7. Reproducibility tools

Four problems face anyone publishing results on public ECG data: showing
that an analysis was fixed before the data were seen, showing the data
are the publishers' releases, finding the same recording in two
datasets, and keeping the paper's numbers in step with the code. This
project built a tool for each. They were written for this project, but
each rests on a general method and needs only its inputs changed to be
reused.

### Pre-specification checked against GitHub's push log

Git commit times are set by the
author's computer, so on their own they prove nothing.
[`check_registrations.py`](check_registrations.py) checks the claims
against GitHub's server-side log of pushes, which the author can't
edit; CI runs it on every push, and anyone can run it in a full clone
(`python check_registrations.py`, standard library only). It also maps
the paper's test numbers to the project's (paper tests 1–5 are project
tests 9, 11, 12, 17 and 18, as in the [table at the top](#an-interpretable-12-lead-ecg-model-for-atrial-fibrillation-where-it-falls-short-of-neural-networks);
script names keep the project's numbers).
It shows
([table](SUPPLEMENT.md#checking-the-pre-specification-commits)):
- for tests 8–18 and the label check, the pre-specification commit was
  public on GitHub in an earlier push than the results (98 seconds to 2.3 hours
  earlier); for tests 2–7 both arrived in the same push, so only the
  commit times record the order;
- the repository's only force push was on 9 October 2026, before the
  first pre-specification commit, so none has been rewritten since;
- no pre-specified test logic changed between that commit and the
  results.
  The code changes in that window (two error analyses appended after
  the run and marked as such, a unit test, a figure script, one
  constant moved in test 14's selection script, and, for test 17, the
  "needs review" output added to `predict.py` after the test passed,
  and test 18's download helper)
  are listed in the supplement, and so are the later edits made after
  the results: the scripts now read the committed recording lists and
  write re-runs to `rerun/`, and test 18 calls `predict` as tested
  (`checks=False`) and reports the model's actual output beside the
  pre-specified rates.
- For tests 14–16 the pre-specification commit also holds the list of test
  recordings, chosen by seeded code from the public machine reports, and
  re-running the selection (`python afib_mimic_select.py`, `... test15`,
  `python afib_slowaf_test.py select`) reproduces each list exactly.
  Test 13's INCART list is in its pre-specification commit too, but the code
  that made it is not in the repository.

What it can't show is when the data were downloaded or opened: the
data sources keep no public download log.

### When the data arrived

The only record of when each test's data reached my computer is the
local file creation time of the downloaded files
([`data_arrival_times.py`](data_arrival_times.py),
[`results/data_arrival_times.csv`](results/data_arrival_times.csv)).
The table gives these times in minutes relative to GitHub's first push
of each pre-specification commit (negative means before the push). For a
single archive the time is when its download began; "unpacked" is the
archive's extraction time.

| Test (paper) | Data | Labels or headers | Signals |
|---|---|---|---|
| 3 | Challenge 2017 | | archive −30 |
| 4 | CPSC 2018 | | −31 to −5 |
| 5 | CPSC-extra | | −40 to −5 |
| 6 | Georgia | | −107 to −7 |
| 7 | PTB-XL | −149 | −147 to +322 |
| 8 | Chapman | −13 to −5 | +0.5 to +232 |
| 9 (1) | SPH | −10.5 | archive −10, unpacked +3 |
| 10 | SPH (same download) | | unpacked −104 (for test 9) |
| 11 (2) | Ningbo | | −57 to −48 |
| | CODE-15% part 0 | −54 | archive −53, unpacked −31 |
| | CODE test set | | archive −36, unpacked −34 |
| 12 (3) | CODE-15% part 1 | (part 0's) | archive −16, unpacked +27 |
| 13 | INCART, 20 recordings | −55 (beat annotations) | −1.5 |
| | CODE-15% part 2 | (part 0's) | archive −1.3, unpacked +17 |
| 14 | MIMIC-IV-ECG | −9.5 (machine reports) | +0.1 to +10 |
| 15 | MIMIC-IV-ECG | (test 14's) | +0.1 to +6 |
| 16 | MIMIC-IV-ECG | (test 14's) | +0.1 to +10 |
| 17 (4) | CODE-15% part 3 | (part 0's) | archive +0.1, unpacked +21 |
| 18 (5) | MIMIC-IV-ECG | (test 14's) | +0.4 to +11 |

Tests 1–2 streamed their Holter records from PhysioNet, so there are no
file times. Labels or headers before the push are by design for tests 8,
9, 13 and 14, whose scripts choose recordings from them.

So for tests 3–7, 9 (paper test 1), 11 (paper test 2), 12 (paper test 3)
and 13, some or all of the test data were downloaded before the plan was
pushed. For tests 3–7 and 11 all of it was; for tests 9, 12 and 13 the
archives were unpacked only after the push. Whether any of it was opened
before the push can't be shown either way: a file's creation time says
nothing about whether it was read. Only for tests 14–18 (paper tests 4–5)
do the times show the signals arriving after the push. They also explain
why those runs were quick: each download began within a minute of the
push (the MIMIC downloads took 6–11 minutes; CODE-15% part 3 was
unpacked 21 minutes after the push), and the results were pushed 9–30
minutes after the plan. File times are weak evidence in any case: they are local
to one computer, they could be changed, and no one else can check them.
They are reported here because they are the only record there is.

### Archived outside GitHub

[`registration_evidence/`](registration_evidence/)
holds a copy of GitHub's push log, the full commit log and a git
bundle of the history, with checksums
([`export_registration_evidence.py`](export_registration_evidence.py)).
Releases of this repository are archived on Zenodo
([doi:10.5281/zenodo.24238489](https://doi.org/10.5281/zenodo.24238489), all versions). **Cite
v1.3, [doi:10.5281/zenodo.25027576](https://doi.org/10.5281/zenodo.25027576)**
(archived 2026-12-09 23:43 UTC), with the current title, the analyses
after the tests and the pre-specified cardiologist re-read. Its push log
is v1.1's, which runs to 2026-12-04 and covers every test. v1.2
([doi:10.5281/zenodo.24816738](https://doi.org/10.5281/zenodo.24816738))
added the data download times above; v1.1 ([doi:10.5281/zenodo.24816013](https://doi.org/10.5281/zenodo.24816013))
has the same push log without the download times; v1.0 is
[doi:10.5281/zenodo.24238490](https://doi.org/10.5281/zenodo.24238490) (archived 2026-11-15 03:58 UTC),
so the evidence survives even if GitHub's record changes. `git clone repo.bundle`
rebuilds the history, and every commit hash above can be checked
against it; `python check_registrations.py --archived` runs the
timing check against the archived push log instead of GitHub's (CI
runs both). v1.0 was archived before tests 17 and 18, so its push log
can't confirm their timing: checked against it, those two tests are
"not found". Against v1.1's or any later release's, every test passes.

*To reuse it:* [`check_registrations.py`](check_registrations.py) needs
only the standard library, network access to GitHub's API and a full
clone; another project replaces its table of (test, pre-specification
commit, results commit, script) and runs it.

### Data checksum manifest

[`data_manifest.py`](data_manifest.py)
records the SHA-256 of every downloaded file
([`results/data_sha256sums.txt.gz`](results/data_sha256sums.txt.gz);
check a copy with `gunzip -c results/data_sha256sums.txt.gz | shasum -a 256 -c`).
It compares each file with the checksums the publisher posts: PhysioNet's
SHA-256 lists, and Zenodo's and figshare's MD5s. Files unpacked from an
archive are compared with that archive's member. 168,008 of 168,045 files
match ([summary](results/data_manifest_summary.csv),
[exceptions](results/data_manifest_problems.csv)), with no file differing
from its release. The exceptions:
- 35 Ningbo headers that had failed to download ([section 4](#4-test-11-against-two-neural-networks)): 34
  fetched from the wrong folder, and one (JS23074) that the release
  itself doesn't include;
- Challenge 2017's zip and label file, for which PhysioNet posts no
  checksums (the 17,059 files unpacked from the zip match it).

The Holter databases (AFDB, LTAFDB, SVDB) were streamed and only cached,
so they can't be checked.

*To reuse it:* [`data_manifest.py`](data_manifest.py) maps each local
file to its publisher's checksum list (PhysioNet's SHA256SUMS.txt,
Zenodo's and figshare's APIs) and follows unpacked files back to their
archive; another project lists its own sources.

### Duplicate detector

Checked after all the tests: [`check_duplicates.py`](check_duplicates.py)
compares the 141,494 12-lead recordings any test or development set used
(CPSC 2018 and CPSC-extra, PTB-XL, Chapman, Ningbo, Georgia, all of SPH,
CODE-15% parts 0–3, the CODE test set, MIMIC-IV-ECG's selected
recordings). First by an exact hash of each signal; then, to find the same
ECG resampled, re-filtered or stored another way (as a release in another
format would be), by matching beat times and comparing the aligned
signals lead by lead (correlation and amplitude). 60 altered copies of
real recordings (resampled, cropped, re-filtered, stored as float16),
planted as controls, were all found. Every pair is in
[`results/duplicate_check.csv`](results/duplicate_check.csv).

| Overlap | Duplicate pairs | Effect |
|---|---|---|
| Chapman (development) and Ningbo (test 11) | 4 sinus recordings, exact copies | none: no model called any of them AF, and Ningbo's sinus false-alarm rates are unchanged without them (this model 1.93% → 1.94%) |
| CPSC 2018 and CPSC-extra (supplement test 5) | 40 exact copies | test 5's cutoff was set on CPSC 2018, and 36 copies were scored in test 5, 16 of its 45 AF; on the 881 new recordings it caught 86.2% of AF (25/29), not 88.9% ([supplement](SUPPLEMENT.md#test-5-cpsc-2018-extra-clinical-cutoff)) |
| CPSC 2018 or Chapman with SPH; CODE-15% with the CODE test set; any other two datasets | none | – |
| CODE-15% parts (tests 11, 12, 13, 17) | 478 between parts, 170 within | the tests share some recordings; no model was trained on CODE-15% |
| Within a dataset | SPH 168 (88 within test 9), Georgia 33, CPSC-extra 26, Chapman 11, CPSC 6, MIMIC-IV 2 | a few recordings counted twice |

CODE-15%'s copies are of three kinds: the same exam sent twice; one
tracing filed under up to 16 different patients (with different ages and
sexes); and tracings stored at two gains (1.28×). Nine of its duplicate
pairs carry opposite AF labels. In the development data, 83 pairs within
and between CPSC, CPSC-extra and Chapman (under 1% of the 10,628 units)
count a recording twice; the model was left as fitted.

*To reuse it:* the method in [`check_duplicates.py`](check_duplicates.py)
(an exact hash, then matching beat times and comparing the aligned
signals lead by lead, with altered copies planted as controls) works for
any set of ECG recordings; the loaders are this project's.

### Numbers that can't drift

The paper's headline numbers (the summary, the results tables, the
conclusion and discussion, and the main figures in each test's section)
are computed from `results/` by [`paper_numbers.py`](paper_numbers.py):
`python paper_numbers.py --check` (also run as a test in CI) fails if the
text differs from any of its 52 headline numbers. The detailed tables in
each test's section and in the supplement are typed by hand from the
`results/` files and are not checked automatically.
Scripts never overwrite a committed result: a re-run writes to `rerun/`
unless given `--force` ([`outputs.py`](outputs.py)), so a re-run can be
compared with the published file. The analysis and network environments
are pinned by lock files checked against the published results
([section 11](#11-running-it)).

## 8. Discussion

**Prior feature-based and interpretable AF detection.** Most automatic
AF detectors outside deep learning use the rhythm alone: Markov models
of RR intervals (Moody and Mark 1983), the coefficient of variation and
density histograms of RR and ΔRR intervals (Tateno and Glass 2001),
Lorenz-plot analysis in implantable monitors (Sarkar et al. 2008),
entropy of very short RR series (Lake and Moorman 2011), and
low-complexity detectors over a few beats (Petrėnas et al. 2015). This
model's RR features are of that family; RMSSD, turning-point ratio and
Shannon entropy were combined by Dash et al. (2009). Rhythm alone can't
tell AF from other irregular rhythms that keep their P waves, such as
frequent atrial premature beats, which is why atrial activity has been
added: a statistical model of P-wave absence (Ladavich and Ghoraani
2015), and P-wave evidence that cut inappropriate AF detections in
insertable monitors (Pürerfellner et al. 2014). Most of these were
developed on Holter or implanted-device recordings. On short single-lead
ECGs, the 2017 PhysioNet/CinC Challenge (Clifford et al. 2017) drew many
feature-based entries alongside neural networks: for example, a cascade
of binary classifiers over a pool of more than 150 features (Datta et
al. 2017), and a classifier built on clinically meaningful features from
an abductive interpretation of each record (Teijeiro et al. 2017), which
tied for first place. Rizwan et al. (2021) review the machine-learning
methods. The case for an interpretable model when one performs about as
well as a black box is made by Rudin (2019). This study adds 12-lead
P-wave and fibrillatory-wave features to the rhythm features, and
compares the model with two networks on the same recordings, with the
same cutoff rule, pre-specified before the test data were opened (for
some tests, after they were downloaded; [when the data arrived](#when-the-data-arrived)): one
published network trained on far more data, and one CNN trained on the
same development data (a single untuned architecture; one training run
in the tests, five more after them).

**What this model's transparency costs, measured instead of assumed.**
The cost is in telling AF from atrial premature beats: the transparent
model ranks AF–PAC pairs wrong 1.4–3 times as often as either network
(3 for the earlier model at SPH, about 2 for the released one),
depending on the hospital (pre-specified and confirmed in test 18 on the
ECG machine's labels, but not on the 159 AF recordings another ECG
supports), and the
networks make 40–70% as many PAC
false alarms. It is a cost of the features rather than of
interpretability as such: a GAM and boosted trees on the same 11 inputs
rank no better ([section 5](#5-features-or-linearity-after-the-tests)).
It does meet the pre-specified criterion (overall AUC within
0.01 of both black boxes, a margin that was hard to fail), and its errors
can be traced to a named feature and a specific rule, as test 11's false
alarms were ([section 6](#6-error-analysis-as-a-design-method-tests-11-12-and-17)).

**What it buys.** Each call comes with reasons a clinician can check on
the strip (irregular RR intervals, missing P waves, fibrillatory
activity). When it fails, the cause can be read off its inputs and
fixed, as test 11's false alarms led to test 12's fix; a network's
errors don't point to their cause this directly.

**Closing the PAC gap.** Seven further attempts with hand-made features
didn't move PAC false alarms beyond about 2 points. A hybrid, in which
the CNN may veto the interpretable model's less confident AF calls, cut
them by about a third on 1977 new US patients while catching slightly
more AF (tests 13–15), but at the price of letting the black box make
most decisions. Both are in the
[supplement](SUPPLEMENT.md#s8-reducing-pac-false-alarms-hand-made-features-then-a-hybrid-tests-1315).

## 9. Reporting details (TRIPOD+AI)

This section collects items of the TRIPOD+AI reporting guideline (Collins
et al. 2024) that the
sections above don't cover. Subgroup and demographic numbers come from
[`afib_subgroups.py`](afib_subgroups.py), an analysis after the fact of
the saved test outputs; nothing was refitted. It covers the main paper's
tests 9, 11, 12, 17 and 18 (paper tests 1–5). The matching details for
the supplementary tests are in
[supplement S9](SUPPLEMENT.md#s9-reporting-details-for-the-supplementary-tests).

### Data sources, participants and timing

| Data | Where | When | Labels | Used for |
|---|---|---|---|---|
| CPSC 2018 + extra | 11 hospitals, China | released 2018 | diagnosis codes per recording | development |
| PTB-XL | Physikalisch-Technische Bundesanstalt, Germany | 1984–2001 (recording dates in the database) | cardiologist reports, validated by a second cardiologist | development |
| Chapman-Shaoxing | Shaoxing People's Hospital, Zhejiang (China) | not given in the release | rhythm per ECG by physicians | development |
| SPH | Shandong Provincial Hospital, Jinan (China) | August 2019 – August 2020 | AHA statements standardized from physicians' reports | tests 9 and 11 |
| Ningbo | Ningbo First Hospital (China), via Challenge 2021 | not given in the release | diagnosis codes (AF/flutter codes unreliable) | test 11 (PAC and sinus only) |
| CODE-15% | Telehealth Network of Minas Gerais, Brazil, mostly primary care | 2010–2016 | cardiologist reports (text-mined) combined with automatic analysis; AF reported only by the cardiologist was kept only if the RR intervals varied enough, otherwise it was reviewed by medical students, and rejected AF counts as not-AF | tests 11 (part 0), 12 (part 1) and 17 (part 3) |
| CODE test set | as CODE-15% | as CODE-15% | two cardiologists, a third deciding disagreements | test 11 |
| MIMIC-IV-ECG | Beth Israel Deaconess Medical Center, Boston (USA), hospital ECGs | 2008–2019 | the ECG machine's report statements (not reviewed by a cardiologist) | test 18 (AF and PAC only) |

**Eligibility.** Recordings were chosen from labels or headers alone,
before any signal was looked at, by the rules in each test's section:
AF without atrial flutter; PAC without AF or flutter; and a normal or
sinus-rhythm group with no AF, flutter, ectopy or pacing. All recordings
in each test that met the rules were used, except in test 18: one
recording per patient, 1000 AF and 2000 PAC patients drawn at random
(seed 4) from the machine reports, after leaving out the patients of
supplement tests 14–16 and test 16's development set. Test 17 used all
of CODE-15% part 3. The tests use the first 10 s of each recording.

**Flow of recordings in each test.**

| Test | Selected | Too few beats (unscored) | Scored |
|---|---|---|---|
| 9 SPH | 15,119 | 6 (4 AF, 2 PAC) | 15,113 |
| 11 Ningbo | 2541 | 1 | 2540 |
| 11 CODE-15% part 0 | 20,000 | 1149 (22 AF) | 18,851 |
| 11 CODE test set | 827 | 34 (0 AF) | 793 |
| 12 CODE-15% part 1 | 20,000 | 1125 (17 AF) | 18,875 |
| 17 CODE-15% part 3 | 20,000 | 1117 (18 AF) | 18,883 |
| 18 MIMIC-IV-ECG | 3000 (one per patient) | 50 (21 AF, 29 PAC) | 2950 |

In test 18, 51 more scored recordings were marked "needs review"; they
stay in the AUC comparison.

### Duplicate recordings

Checked after all the tests, with the duplicate detector of
[section 7](#duplicate-detector): 4 Ningbo test recordings were also in
the development data (no effect), and 16 of supplement test 5's 45 AF
recordings were copies of recordings its cutoff was set on.

### Recordings that can't be scored

A 10 s ECG is left unscored, with no AF call, if fewer than 6 usable RR
intervals are detected. The tests treat these as missing and leave them
out of every rate, and their counts are reported above. For test 9,
counting the unscored as wrong (4 missed AF, 2 PAC false alarms) gives
sensitivity 97.8% instead of 98.4%, and PAC false alarms 9.8% instead of
9.5%. In use, an unscored recording should be read by a person.

### Sample size

No sample size was calculated before the tests; every qualifying recording
was used. The confidence intervals show the precision achieved. Test 9's
sensitivity (671 AF) is known to within about ±1 percentage point (95% CI
97.1–99.1%), and its PAC false alarm rate (537 PAC) to within about ±2.5
points (7.3–12.3%), enough to separate it clearly from the previous
model's 21.0% (17.8–24.7%). The comparison with doctors rests on only 13
AF cases, and the subgroup estimates below (as few as 56 recordings in
some cells) are only rough.

### Development and test populations

| Data | Recordings | Age, median (IQR) | Female |
|---|---|---|---|
| CPSC 2018 + extra (development) | 2167 | 63 (48–74) | 53% |
| PTB-XL (development) | 3249 | 70 (56–79)* | 54% |
| Chapman-Shaoxing (development) | 5568 | 66 (52–77) | 48% |
| SPH test 9 | 15,113 | 48 (37–59) | 45% |
| Ningbo test 11 | 2540 | 63 (48–75) | 49% |
| CODE-15% part 0, test 11 | 18,851 | 53 (36–70) | 61% |
| CODE test set, test 11 | 793 | 55 (43–68) | 61% |
| CODE-15% part 1, test 12 | 18,875 | 54 (37–70) | 60% |
| CODE-15% part 3, test 17 | 18,883 | 54 (36–70) | 60% |
| MIMIC-IV-ECG, test 18 | 2950 | not recorded† | not recorded† |

\* 102 PTB-XL ages are missing or recorded only as "over 89".
† MIMIC-IV-ECG holds no age or sex. They are in the separate,
credentialed MIMIC-IV clinical database, which this study didn't use, so
test 18's age and sex mix is unknown.

How SPH differs from the development data:

- **Place and time.** One tertiary hospital in northern China (Jinan),
  2019–2020; development came from several hospitals in China (CPSC,
  Shaoxing) and one German institute (PTB-XL, 1984–2001).
- **Labels.** SPH's AHA statements come from physicians' reports for each
  ECG; development labels were diagnosis codes (CPSC), cardiologist-
  validated reports (PTB-XL) and physicians' rhythm labels (Chapman).
- **Case mix.** AF is 4.4% of test 9 against 32% of the development units,
  and SPH's comparison group is mostly normal ECGs from younger patients
  (median age 46, against 67 for its AF patients).
- **Recordings.** All at 500 Hz, but from different machines; SPH records
  run 10–56 s and only the first 10 s were used.

### Subgroups

| SPH subgroup (test 9) | AF caught | PAC called AF | Normal called AF | AUC |
|---|---|---|---|---|
| All | 98.4% (97–99%), n=671 | 9.5% (7–12%), n=537 | 0.1%, n=13,905 | 0.9958 |
| Female | 97.6% (95–99%), n=251 | 11.6% (8–17%), n=216 | 0.1%, n=6284 | 0.9977 |
| Male | 98.8% (97–99%), n=420 | 8.1% (6–12%), n=321 | 0.1%, n=7621 | 0.9946 |
| Age 18–49 | 100% (94–100%), n=56 | 10.6% (6–18%), n=94 | 0.1%, n=8091 | 0.99998* |
| Age 50–64 | 98.7% (96–100%), n=228 | 9.9% (6–16%), n=131 | 0.0%, n=4115 | 0.9982 |
| Age 65–79 | 97.6% (95–99%), n=289 | 7.1% (4–11%), n=212 | 0.2%, n=1478 | 0.9927 |
| Age 80+ | 99.0% (94–100%), n=98 | 13.0% (8–21%), n=100 | 0.5% (0–3%), n=221 | 0.9917 |

\* 7 of 458,360 AF–non-AF pairs ranked the wrong way round; shown to 5
decimals because it rounds to 1.0000. Every subgroup's AUC is
inflated by the same normal-only comparison group as test 9's.

- **AF detection holds across sex and age**: sensitivity is 97.6–100% in
  every group, with overlapping intervals.
- **Possible gaps, too small to confirm:** PAC false alarms are a little
  higher in women (11.6% vs 8.1%) and in patients over 80 (13.0%). None
  of these differences is outside its interval.
- **Who is underrepresented.** The model was tested on adults at two
  hospitals in China (SPH, Ningbo) and in Brazilian public primary care
  (CODE-15% and the CODE test set). Its development data adds other
  Chinese hospitals and one German institute; earlier versions were also
  tested on US data (supplement). No dataset records ethnicity, so
  performance in African, South Asian, Indigenous and many other
  populations is unknown, as it is in children, ambulance or wearable
  settings, and on most ECG machines. The subgroup results above are for
  SPH only.

### Final model specification

**AF model**, as adopted after test 12 (`CLINICAL_FEATURES_12` plus
`p_unmeasured`, fitted by [`afib_fa_dev.fit`](afib_fa_dev.py) on 10,628
development units, 3416 AF, from CPSC crops, PTB-XL and Chapman). Beats
are found by [`ecg.detect_peaks_multilead`](ecg.py) on leads I, II and
V1; features are computed by [`af.clinical_features`](af.py) with all 12
leads. Logistic regression on standardized inputs, with balanced class
weights:

| Feature | Model input | Training mean | Training SD | Coefficient per SD | Coefficient on the input |
|---|---|---|---|---|---|
| CV | log(CV) | −3.1059 | 1.2442 | +1.6341 | +1.3134 |
| nRMSSD | log(nRMSSD) | −2.8872 | 1.3514 | −0.4307 | −0.3187 |
| `entropy_norm` | as is | 0.9614 | 0.1312 | +0.3327 | +2.5365 |
| TPR | as is | 0.5512 | 0.1872 | +0.0040 | +0.0214 |
| pNN50 | as is | 0.3192 | 0.3554 | +0.3005 | +0.8456 |
| `p_match_regular` (lead II) | as is | 0.8171 | 0.2788 | −0.6384 | −2.2895 |
| `log_f_wave` (V1) | as is | −4.0769 | 0.9584 | +0.5823 | +0.6075 |
| `p_match_mean` (12 leads) | as is | 0.8083 | 0.2296 | −2.3527 | −10.2455 |
| `f_ratio_II` | as is | 0.2247 | 0.1139 | +0.2086 | +1.8323 |
| `f_ratio_V1` | as is | 0.2305 | 0.1377 | +0.7451 | +5.4097 |
| `p_unmeasured` | 1 if fewer than 3 regular, non-ectopic beats, else 0 | 0.0094 | 0.0965 | +0.2234 | +2.3139 |
| Intercept | | | | −1.4702 | +9.9167 |

Probability of AF = 1 / (1 + e^−z), with z = intercept + Σ coefficient ×
input (last column). **AF is called when the probability is at least
0.4309**, the strictest of the per-source 95%-sensitivity cutoffs on
CPSC, PTB-XL and Chapman (from 10-fold out-of-fold probabilities grouped
by recording for CPSC and Chapman, and by patient for PTB-XL). When `p_unmeasured` is 1, `p_match_regular` and
`p_match_mean` are set to 1.0 and 0.9375 (the medians of measured
development recordings) instead of 0. Missing `log_f_wave`, `f_ratio_II`
or `f_ratio_V1` (fewer than 3 complete beats) are filled with the
development medians −4.2321, 0.2049 and 0.1983. The table is also saved
as [`results/final_af_model.csv`](results/final_af_model.csv), with the
fill values and the cutoff, so it works on its own
([`export_final_model.py`](export_final_model.py) refits the model and
checks it against the published coefficients).
[`predict.py`](predict.py) scores one 12-lead ECG from that table alone
(AF, not AF, or unscored) and lists each feature's contribution, its
coefficient times its standardized input in log-odds; on 42 test 16
recordings it reproduced the saved probabilities exactly. The
version tested in tests 9–11 had no `p_unmeasured` and a cutoff of
0.4736; its coefficients are in that file at commit `d8c5ce2`. Since
test 17, a recording with `p_unmeasured` = 1 gets "needs review" instead
of a call. `p_unmeasured` is now set from the count of usable beats
(`n_p_beats` < 3, from [`af.p_unmeasured`](af.py)), not from
`p_match_mean` = 0. The two differ only if P waves are measured on 3 or
more beats and match in no lead, meaning truly absent, not unmeasurable.
Tests 12 and 17 used the old definition; on CODE-15% parts 2 and 3 all
593 recordings it flagged had fewer than 3 usable beats (at most 2;
[`check_unmeasured_definition.py`](check_unmeasured_definition.py), counts
per recording in
[`results/unmeasured_definition_check.csv`](results/unmeasured_definition_check.csv)),
so their results are the same either way. The published model is now
exported with the same rule as `predict.py`:
[`export_final_model.py`](export_final_model.py) recomputes the
development features from the signals to get each unit's usable-beat
count, flags units with `af.p_unmeasured`, and asserts that the
coefficients, means, SDs, fills and cutoff come out as published. On the
10,628 development units both rules flag the same 100 (each with at most
2 usable beats), so the exported table is identical either way. The
development script (`afib_fa_dev.py`) and the pre-specified test scripts of
tests 12 and 17 keep the old rule, to reproduce past results. The probabilities are not calibrated risks
([supplement S6](SUPPLEMENT.md#s6-calibration)).

### Usability

- **Input:** a 10 s, 12-lead ECG with leads in the standard order (I, II,
  III, aVR, aVL, aVF, V1–V6). All 12 leads are needed: the loaders reject
  recordings without them, and the P-wave features use leads across the
  ECG. Recordings at 400 and 500 Hz were tested; `predict.py` leaves
  other sampling rates, and recordings under 7 s, unscored. With
  `--resample` it scores 250–2000 Hz recordings by resampling them to
  500 Hz: 1500 SPH test recordings taken to 250, 300, 360, 1000 and
  2000 Hz and scored that way kept 99.7–99.9% of their calls, with AF
  caught and PAC false alarms within half a point
  ([`check_resampling.py`](check_resampling.py),
  [results](results/resampling_check.csv)). These are simulations from
  500 Hz recordings: a real device's own filtering at another rate
  wasn't tested. Amplitudes
  must be in millivolts: `predict.py` converts WFDB records from the
  units in their header and a CSV given `--units` (uV or V), and leaves a
  signal whose amplitudes can't be millivolts unscored (median lead range
  under 0.05 or over 100; on 2,000 real ECGs it was 0.28–36 mV), so a
  signal in volts isn't misread as flat leads, nor one in microvolts as
  free of them.
- **Output:** "AF", "not AF", "needs review" (P waves can't be measured,
  so no call; test 17), or "unscored" (with the reason: too few beats,
  or one of the input checks below). Both of the last
  two should be read by a person. The probabilities shouldn't be read as
  risks.
- **Poor-quality input:** `predict.py` leaves a recording unscored if a
  lead is flat or disconnected (amplitude under 0.05 mV), off for part of
  the recording (constant for over 1 s), or clipped (peaks cut flat at
  one level on 3 or more beats, with nothing beyond it but a brief
  artifact), or if it has too few detected beats. The checks run on the
  signal as recorded, before any resampling. They were set after the
  tests, on 2,000 recordings from seven sources: they flagged none in SPH,
  PTB-XL, CPSC or Georgia, and in CODE-15%, Chapman and MIMIC-IV only
  leads that were flat, noise-only or connected late. Every lead of 100
  of those recordings per source clipped at 70% of its peak height was
  caught in 99–100% of recordings, with or without a 10 mV artifact
  spike added (an earlier rule, which only looked at each lead's
  extreme, caught 0–3% with the spike). They don't catch clipping of
  slow waves or of very small leads, lead-off stretches under 1 s, noise
  that adds false beats, and lead swaps, which can still produce a wrong
  call. The test
  results above didn't use these checks. Development showed that a small
  or biphasic lead II used to cause false irregularity, which the
  three-lead beat detector reduced.

### Open science and ethics

- **Use of AI tools:** Code and documentation were written with assistance
  from Claude Code (Anthropic). I designed the testing protocol, chose the
  datasets and evaluation criteria, and reviewed and interpreted all
  results.
- **Funding:** none.
- **Competing interests:** none.
- **Protocol:** for each fresh-data test, the test script, which fixes
  the recordings, models, cutoffs and primary results, was committed
  before the test data were opened, and the test was run once. For tests
  3–7, 9 and 11–13 some or all of the data had already been downloaded
  ([when the data arrived](#when-the-data-arrived)).
  Pre-specification commits: test 2 `efc7dfa`, 3 `d52e2f5`, 4 `5f92136`,
  5 `23da508`, 6 `e1b24b9`, 7 `dba1e05`, 8 `fa9efa8`, 9 `759d00c`,
  10 `85c65d2`, 11 `d8c5ce2`, 12 `6da6e6b`, 13 `007f6ab`, 14 `9d82cbf`,
  15 `041a560`, 16 `ba3839e`, MIMIC label check `e14302f`, 17 `8884656`, 18 `9d6edc8`, each followed
  by its results commit. Test 1 (LTAFDB) has no separate
  pre-specification commit. The exceptions to the protocol in the earlier tests are
  disclosed in the supplement where they happen.
- **Checking the pre-specification commits:** see
  [section 7](#pre-specification-checked-against-githubs-push-log),
  including [when the data arrived](#when-the-data-arrived) and the
  archived copies.
- **Formal registration:** none. The study was not preregistered on
  OSF, a trial registry or similar. The pre-specification commits above,
  checked against GitHub's push log, are the only protocol record. (The
  file names `check_registrations.py` and `registration_evidence/`
  predate this wording and are kept so that archived copies still
  match.)
- **Patient and public involvement:** none. No patients or members of the
  public were involved in the design, conduct or reporting of this work.
- **Ethics:** this study used only de-identified, publicly available ECG
  databases (PhysioNet, figshare and Zenodo), used under their licences;
  no new data were collected and no individual could be identified.
  Ethics approvals for the original data collection are described in
  each source's publication.

## 10. Limitations

- Test 9's and test 11's SPH comparison group was PACs and ECGs read as
  entirely normal, with no other abnormal ECGs, so the 0.1% false-alarm
  rate on normal ECGs and every model's SPH AUC are optimistic (spectrum
  bias). For the same reason test 11's pre-specified primary (overall
  AUC within 0.01 of each network) was easy to meet; test 18's AF-vs-PAC
  comparison is the informative one.
- The released model (the fix of test 12 plus "needs review") has had
  fresh tests on PAC recordings only at one US hospital with machine
  labels (MIMIC-IV-ECG, tests 14–16 and 18) and on 447 INCART Holter
  crops from 14 patients (test 13). The SPH, Ningbo and doctor results
  are for the earlier version.
- Atrial premature beats are the model's weak point: about 1 in 10 PAC
  recordings at SPH and 1 in 4 at Ningbo is called AF, and both neural
  networks do clearly better (test 11).
- PAC false alarms vary by hospital (9.5% at SPH, 24.5% at Ningbo), and
  PTB-XL was the hardest development source (94.9% sensitivity), so
  results may be worse at other sites.
- The comparison with doctors ([supplement S12](SUPPLEMENT.md#s12-test-11-against-doctors)) rests on 13 AF cases.
- That the gap lies in the features rests on an analysis after the tests,
  on data already used: one GAM and one boosted-tree model, with fixed
  untuned settings. A tuned black box on the same 11 inputs might do a
  little better, though on development data neither model gained more
  than 0.001 in AUC.
- The same-data CNN is one architecture, fixed in advance and not tuned,
  so its results don't show how much a black box could gain at best. The
  tests used one training run (seed 0). Five more runs after the tests
  (seeds 1–5, AUC only) left test 18's result unchanged (every gap
  between −0.0260 and −0.0299, every interval below 0), but on CODE-15%
  seed 0 was at the small end of the gap (seeds 1–5: −0.0079 to
  −0.0134).
- Recordings whose P waves can't be measured (fewer than 3 usable
  regular beats) can't be called reliably: after the test 12 fix, 76% of
  such non-AF recordings were still called AF. Since test 17 they get
  "needs review" (1.6% of recordings in primary care, including 4% of
  AF). That makes the uncertainty honest but doesn't remove the work: a
  person still has to read them, and slightly more recordings need a
  look than before (test 17). And 5.6–5.7%
  of CODE-15% recordings (many 7 s long) couldn't be scored at all.
- AF on a regular rhythm is mostly missed (3 of 11 at SPH, 3 of 21 in
  CODE-15%), where the CNN catches most of it. CODE-15%'s label rule can
  count such AF as not-AF, so the CODE-15% comparison may understate the
  gap between this model and the CNN.
- At a US hospital (MIMIC-IV-ECG, supplement tests 14–16) the model
  caught only about 84% of AF, missing slow AF most (28% under 60 beats a
  minute, 7% above 100). But MIMIC's AF labels are the ECG machine's,
  not a doctor's
  ([supplement](SUPPLEMENT.md#why-the-model-misses-af-at-the-us-hospital-mimic-iv-ecg)).
  In a pre-specified label check, when another ECG within 24 hours also
  showed AF, the model caught **94.3%** of AF (545 recordings; 92.5% under
  80 a minute), against 75.8% when only sinus rhythm was recorded nearby
  ([supplement](SUPPLEMENT.md#better-labels-is-the-machines-af-confirmed-by-the-patients-other-ecgs)).
  So much of the gap is probably label error, though confirmed AF is
  also likely easier AF; only cardiologist labels, which need
  credentialed access, can settle it. A blinded cardiologist re-read of
  300 of test 18's recordings (150 per machine label, drawn at random),
  with a second cardiologist independently reading 100 of them so the
  readers' agreement can be reported, is planned. Its sample and analysis
  are fixed in [`afib_reread.py`](afib_reread.py) and
  [`results/reread_sample.csv`](results/reread_sample.csv), committed
  before any recording is read. It was planned after test 18's results
  were known (results 19 November 2026, plan 9 December), so it is
  pre-specified for the readings, not for test 18 itself. The readers see
  ECG images rendered from MIMIC-IV-ECG, which is open access under the
  Open Database License. A fix adding per-beat P-wave
  presence caught more AF (82.5% → 84.6%) but raised PAC false alarms by
  more than its pre-set limit allowed, so it wasn't adopted (supplement,
  test 16).
- Public ECG releases repeat recordings: 4 of Ningbo's test recordings
  were also in the development data (Chapman), harmlessly, but 16 of
  supplement test 5's 45 AF recordings were copies of CPSC 2018
  recordings its cutoff was set on (see *Duplicate recordings*). The
  check was run after the tests.
- The model needs all 12 leads, and leaves out atrial flutter (handled
  by a separate model in the supplement).
- The probabilities are not calibrated risks: on SPH they're too cautious
  in the middle range (a predicted 15% is AF 62% of the time), and
  calibration varies by hospital.
- It is a research prototype, tested only on recordings collected in
  the past, and it isn't cleared for clinical diagnosis. It hasn't been
  tested prospectively.

## 11. Running it

Which script produces each test, figure and result file, and which early
scripts are archived: [`SCRIPTS.md`](SCRIPTS.md).
How the paper's numbers are kept in step with `results/`: [section 7](#numbers-that-cant-drift).

**Exact versions.** Two isolated environments, each pinned by a lock file
(Python 3.12.2 from python.org, macOS arm64). The networks need their own
because TensorFlow 2.16 requires numpy below 2:

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt              # analysis
python3.12 -m venv .venv-dnn && .venv-dnn/bin/pip install -r requirements-dnn-lock.txt  # the two networks
```

`requirements.txt` and `requirements-dnn.txt` list the same packages
unpinned. The lock files were made on 19 November 2026, after the original
environment was partly lost, and were checked against the published
results:
- the published model refits to within a relative 3 × 10⁻¹³;
- test 17's results and test 18's interpretable-model results come out
  identical, as do test 17's features recomputed from the raw signals
  (1456 recordings);
- `predict.py` matches test 16's saved probabilities to within
  1.5 × 10⁻⁹;
- the networks match their saved SPH and test 18 outputs to within
  about 10⁻⁷ (float32 rounding);
- all unit tests pass.

The original environment for tests 1–16 is known only in part. Its
cached features need numpy 2 and pyarrow, as the lock has, but its
scikit-learn version wasn't recorded. Test 17 ran with numpy 2.2.6 and
test 18 with numpy 1.26.4, both otherwise as locked.

```bash
pip install -r requirements.txt
python predict.py path/to/record   # score one 12-lead ECG (WFDB, or CSV with --fs)
python afib_pac_dev.py        # development of the 12-lead model (CPSC + PTB-XL + Chapman)
python afib_sph_test.py       # test 9
python afib_subgroups.py      # demographics and subgroup results
python afib_comparison_test.py   # test 11, after the two TensorFlow steps below
python afib_comparison_figure.py # test 11 figure
python afib_fa_dev.py         # false-alarm fixes, development on all seven used sources
python afib_unmeasured_test.py   # test 12; needs CODE-15% exams_part1 (as part 0)
```

Test 11's neural networks need a separate TensorFlow environment
(`.venv-dnn` above, or unpinned `pip install -r requirements-dnn.txt`;
tested with Python 3.12 on an Apple M3):

```bash
python afib_cnn.py            # retrains the same-data CNN into rerun/models/ (models/cnn_model.keras is the tested one)
python afib_compare_dnn.py    # both networks' probabilities on every comparison set
```

Results are written to [`results/`](results/) (the `*_recordings.csv`
files list every recording scored) and plots to [`figures/`](figures/).
These, the tested network in `models/` and the golden test data are
committed, so re-running a script never overwrites them: a file that
already exists is written to `rerun/` under the same path instead (e.g.
`rerun/results/afib_cpsc_test.csv`), ready to compare with the committed
one. Add `--force` to replace the committed file
([`outputs.py`](outputs.py)).
The data need downloading first; "chosen as above" means by the
definitions in that test's section, from headers or label tables only.
The chosen recordings are committed as `results/<source>_selected.txt`
(one `record label` pair per line; CPSC's have record names only), and
the scripts read them from there, so the data folders need only the
downloaded files. These lists were kept at first only in the
uncommitted `data/` folder and no committed code writes them; they were
committed later, unchanged, and checked against the saved results (every
recording each test scored or each network was run on is in its list,
with the same label; the only listed recordings missing from the results
are the ones reported as unscorable). For Ningbo the list is the only
record of the draw: the code that drew the 1500 sinus recordings at
random (seed 0) wasn't kept. The
supplementary analyses and their data are in
[supplement S10](SUPPLEMENT.md#s10-running-the-supplementary-analyses).

| Data | Download | Into | Notes |
|---|---|---|---|
| CPSC 2018 | [`training/cpsc_2018/g1`–`g7`](https://physionet.org/content/challenge-2020/1.0.2/training/cpsc_2018/) `.hea`, then the chosen `.mat` (~280 MB) | `data/cpsc2018/` | list: [`results/cpsc2018_selected.txt`](results/cpsc2018_selected.txt), record names only (labels come from the headers) |
| CPSC 2018 extra | [`training/cpsc_2018_extra/g1`–`g4`](https://physionet.org/content/challenge-2020/1.0.2/training/cpsc_2018_extra/) (1236 recordings, ~370 MB) | `data/cpsc2018_extra/` | list: [`results/cpsc2018_extra_selected.txt`](results/cpsc2018_extra_selected.txt), record names only |
| PTB-XL | [`ptbxl_database.csv`](https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv), then the chosen `records500/` `.hea` and `.dat` (2875, ~350 MB) | `data/ptbxl/` | list: [`results/ptbxl_selected.txt`](results/ptbxl_selected.txt); records named `records500/xxxxx/yyyyy_hr` |
| Chapman-Shaoxing | Challenge 2021 [`training/chapman_shaoxing/g1`–`g11`](https://physionet.org/content/challenge-2021/1.0.3/training/chapman_shaoxing/) `.hea`, then the chosen `.mat` (3815, ~460 MB) | `data/chapman/` | list: [`results/chapman_selected.txt`](results/chapman_selected.txt); named `gN/JSxxxxx`; each folder's `RECORDS` also lists the first recording of the next folder, which lives there |
| SPH | `metadata.csv` and `records.tar.gz` (2.3 GB, a plain tar despite the name) from [figshare](https://doi.org/10.6084/m9.figshare.c.5779802) | `data/sph/` | `tar -xf records.tar.gz`; the test chooses from `metadata.csv` itself; needs `h5py` |
| Ningbo | Challenge 2021 [`training/ningbo/g1`–`g35`](https://physionet.org/content/challenge-2021/1.0.3/training/ningbo/) `.hea`, then the chosen `.mat` (2541, ~300 MB) | `data/ningbo/rec/` | list: [`results/ningbo_selected.txt`](results/ningbo_selected.txt), `gN/JSxxxxx label` |
| CODE-15% | `exams.csv`, `exams_part0.zip` and `exams_part1.zip` (2.7 GB each) from [Zenodo](https://doi.org/10.5281/zenodo.4916206) | `data/code15/` | unzip to `exams_part0.hdf5` (test 11) and `exams_part1.hdf5` (test 12) |
| CODE test set and Ribeiro's network | `data.zip` (218 MB, [Zenodo](https://doi.org/10.5281/zenodo.3625006)) and `model.zip` (336 MB, [Zenodo](https://doi.org/10.5281/zenodo.3625017)) | `data/ribeiro/` | unzip both there |

### Tests

```bash
pip install pytest
pytest
```

The tests in [`tests/`](tests/) run offline in a few seconds:
- **Synthetic ECG and RR series** check the detectors (upside-down beats,
  T waves, one tall spike, a small biphasic lead), each feature on series
  where the answer is known (e.g. TPR = 1 for alternating intervals,
  ≈ 2/3 for random ones), the ectopic and atrial-premature beat rules,
  the P-wave, f-wave and flutter-wave measures, per-source cutoffs, and
  `predict.py`'s scoring.
- **Golden tests** ([`tests/golden/`](tests/golden/)) run four real SPH
  ECGs (AF, a PAC false alarm, "needs review" and normal sinus rhythm)
  and 11 CODE-15% feature rows through the model and must reproduce the
  published probabilities, calls and beat counts.
- **Statistics:** the Wilson interval against published values (Newcombe
  1998), and the patient-level bootstrap (same seed, same interval;
  whole patients resampled). Every interval in the paper comes from
  these two, now in [`stats.py`](stats.py) for new code; the copies in
  the pre-specified test scripts are left as they were, and a test checks
  they're still identical.

GitHub Actions runs them on every push: on Python 3.11 and 3.12 with the
latest packages, and with the exact versions in `requirements-lock.txt`.

## References

Main paper:

- Liu H, Chen D, Chen D, et al. *A large-scale multi-label 12-lead
  electrocardiogram database with standardized diagnostic statements.*
  Sci Data 9:272 (2022). (Shandong Provincial Hospital, SPH)
- Ribeiro AH, Ribeiro MH, Paixão GMM, et al. *Automatic diagnosis of the
  12-lead ECG using a deep neural network.* Nat Commun 11:1760 (2020).
  (The deep network, the CODE test set and its doctor annotations)
- Lima EM, Ribeiro AH, Paixão GMM, et al. *Deep neural network-estimated
  electrocardiographic age as a mortality predictor.* Nat Commun 12:5117
  (2021). (CODE-15%)
- Reyna MA, Sadr N, Perez Alday EA, et al. *Will two do? Varying
  dimensions in electrocardiography: the PhysioNet/Computing in
  Cardiology Challenge 2021.* Computing in Cardiology 48 (2021).
  (Chapman-Shaoxing and Ningbo releases)
- Zheng J, Zhang J, Danioko S, et al. *A 12-lead electrocardiogram
  database for arrhythmia research covering more than 10,000 patients.*
  Sci Data 7:48 (2020). (Chapman-Shaoxing)
- Wagner P, Strodthoff N, Bousseljot RD, et al. *PTB-XL, a large
  publicly available electrocardiography dataset.* Sci Data 7:154 (2020).
- Liu F, Liu C, Zhao L, et al. *An open access database for evaluating
  the algorithms of electrocardiogram rhythm and morphology abnormality
  detection.* J Med Imaging Health Inform 8(7):1368-1373 (2018). (CPSC
  2018)
- Perez Alday EA, Gu A, Shah AJ, et al. *Classification of 12-lead ECGs:
  the PhysioNet/Computing in Cardiology Challenge 2020.* Physiol Meas
  41(12):124003 (2020).
- Goldberger AL et al. *PhysioBank, PhysioToolkit, and PhysioNet.*
  Circulation 101(23):e215-e220 (2000).
- Hannun AY, Rajpurkar P, Haghpanahi M, et al. *Cardiologist-level
  arrhythmia detection and classification in ambulatory
  electrocardiograms using a deep neural network.* Nat Med 25:65-69
  (2019). doi:10.1038/s41591-018-0268-3
- Bogun F, Anh D, Kalahasty G, et al. *Misdiagnosis of atrial
  fibrillation and its clinical consequences.* Am J Med 117(9):636-642
  (2004). doi:10.1016/j.amjmed.2004.06.024
- Shah AP, Rubin SA. *Errors in the computerized electrocardiogram
  interpretation of cardiac rhythm.* J Electrocardiol 40(5):385-390
  (2007). doi:10.1016/j.jelectrocard.2007.03.008
- Van Gelder IC, Rienstra M, Bunting KV, et al. *2024 ESC Guidelines for
  the management of atrial fibrillation developed in collaboration with
  the European Association for Cardio-Thoracic Surgery (EACTS).* Eur
  Heart J 45(36):3314-3414 (2024). doi:10.1093/eurheartj/ehae176
- Pan J, Tompkins WJ. *A real-time QRS detection algorithm.*
  IEEE Trans Biomed Eng 32(3):230-236 (1985).
- Dash S, Chon KH, Lu S, Raeder EA. *Automatic real time detection of
  atrial fibrillation.* Ann Biomed Eng 37(9):1701-1709 (2009).
- Collins GS, Moons KGM, Dhiman P, et al. *TRIPOD+AI statement: updated
  guidance for reporting clinical prediction models that use regression
  or machine learning methods.* BMJ 385:e078378 (2024).
  doi:10.1136/bmj-2023-078378
- Wilson EB. *Probable inference, the law of succession, and statistical
  inference.* J Am Stat Assoc 22(158):209-212 (1927).
- Newcombe RG. *Two-sided confidence intervals for the single proportion:
  comparison of seven methods.* Stat Med 17(8):857-872 (1998).
- Moody GB, Mark RG. *A new method for detecting atrial fibrillation
  using R-R intervals.* Computers in Cardiology 10:227-230 (1983).
- Tateno K, Glass L. *Automatic detection of atrial fibrillation using
  the coefficient of variation and density histograms of RR and ΔRR
  intervals.* Med Biol Eng Comput 39(6):664-671 (2001).
  doi:10.1007/BF02345439
- Sarkar S, Ritscher D, Mehra R. *A detector for a chronic implantable
  atrial tachyarrhythmia monitor.* IEEE Trans Biomed Eng
  55(3):1219-1224 (2008).
- Lake DE, Moorman JR. *Accurate estimation of entropy in very short
  physiological time series: the problem of atrial fibrillation
  detection in implanted ventricular devices.* Am J Physiol Heart Circ
  Physiol 300(1):H319-H325 (2011). doi:10.1152/ajpheart.00561.2010
- Petrėnas A, Marozas V, Sörnmo L. *Low-complexity detection of atrial
  fibrillation in continuous long-term monitoring.* Comput Biol Med
  65:184-191 (2015). doi:10.1016/j.compbiomed.2015.01.019
- Ladavich S, Ghoraani B. *Rate-independent detection of atrial
  fibrillation by statistical modeling of atrial activity.* Biomed
  Signal Process Control 18:274-281 (2015). doi:10.1016/j.bspc.2015.01.007
- Pürerfellner H, Pokushalov E, Sarkar S, et al. *P-wave evidence as a
  method for improving algorithm to detect atrial fibrillation in
  insertable cardiac monitors.* Heart Rhythm 11(9):1575-1583 (2014).
- Clifford GD, Liu C, Moody B, et al. *AF classification from a short
  single lead ECG recording: the PhysioNet/Computing in Cardiology
  Challenge 2017.* Computing in Cardiology 44 (2017).
- Datta S, Puri C, Mukherjee A, et al. *Identifying normal, AF and other
  abnormal ECG rhythms using a cascaded binary classifier.* Computing in
  Cardiology 44 (2017).
- Teijeiro T, García CA, Castro D, Félix P. *Arrhythmia classification
  from the abductive interpretation of short single-lead ECG records.*
  Computing in Cardiology 44 (2017). doi:10.22489/CinC.2017.166-054
- Rizwan A, Zoha A, Ben Mabrouk I, et al. *A review on the state of the
  art in atrial fibrillation detection enabled by machine learning.*
  IEEE Rev Biomed Eng 14:219-239 (2021).
- Rudin C. *Stop explaining black box machine learning models for high
  stakes decisions and use interpretable models instead.* Nat Mach
  Intell 1(5):206-215 (2019). doi:10.1038/s42256-019-0048-x

Supplement only:

- Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.*
  IEEE Eng Med Biol 20(3):45-50 (2001).
- Petrutiu S, Sahakian AV, Swiryn S. *Abrupt changes in fibrillatory
  wave characteristics at the termination of paroxysmal atrial
  fibrillation in humans.* Europace 9(7):466-470 (2007). (Long-Term AF
  Database)
- Greenwald SD, Patil RS, Mark RG. *Improved detection and
  classification of arrhythmias in noise-corrupted electrocardiograms
  using contextual information.* Computers in Cardiology 461-464 (1990).
  (Supraventricular Arrhythmia Database)
- Tihonenko V, Khaustov A, Ivanov S, Rivin A, Yakushenko E. *St
  Petersburg INCART 12-lead Arrhythmia Database.* PhysioBank,
  PhysioToolkit, and PhysioNet (2008). doi:10.13026/C2V88N
- Gow B, Pollard T, Nathanson LA, et al. *MIMIC-IV-ECG: Diagnostic
  Electrocardiogram Matched Subset* (version 1.0). PhysioNet (2023).
  doi:10.13026/4nqg-sb35
