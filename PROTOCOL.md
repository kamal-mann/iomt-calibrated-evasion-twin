# Paper 2 protocol

Fixes the hypotheses, decision rules and run settings of paper 2 **before** the runs they govern, so no verdict
can be tuned after the results are seen. Plan and background: `plan.md`.

| Part | Status |
|---|---|
| §2 Attack calibration (N0) | **FROZEN 2026-11-20**, before N0 runs; ran 2026-11-20, did not converge |
| §5 A1 Extended calibration (N0b) | **FROZEN 2026-11-20**, after N0 results were seen, before N0b runs |
| §5 A3 H5 on the per-device data, and the H5 gate | **FROZEN 2026-11-25**, after the N1/N5 verdicts were seen, before any twin run |
| §5 A4 H6, H7 and ESA3 on the per-device data | **FROZEN 2026-11-25**, after the H5 gate (seed 42) was seen, before any H6/H7 run |
| §5 A5 ESA1 details and ESA5 scope | **FROZEN 2026-11-25**, before any ESA1 or ESA5 run |
| §5 A6 ESA5 extended to seeds 45–46 | **FROZEN 2026-11-27**, after ESA5 seeds 42–44 were seen, before the extension runs |
| §5 A7 Exploratory H7 check at larger λ | **FROZEN 2026-11-27**, after the H7 verdict was seen, before the check runs |
| §5 A8 ESA6: all-features stress test of the twin-aware attack | **FROZEN 2026-11-28**, after the H7 and A7 results were seen, before any ESA6 run |
| §5 A9 ESA6 at larger λ | **FROZEN 2026-11-29**, after the ESA6 results were seen, before the check runs |
| §5 A10 Threshold sensitivity and inference cost | **FROZEN 2026-11-30**, in response to a review, before either runs |
| §5 A11 ESA7: attacks under raw benign budgets | **FROZEN 2026-12-01**, in response to a review, before any ESA7 run |
| §3 Hypotheses and decision rules (H1–H8, ESA1–ESA5) | **FROZEN 2026-11-20**, before any N1–N7 run (statements as drafted in `plan.md` on 2026-11-19, before N0) |
| §4 Run settings for N1–N7 | **FROZEN 2026-11-20**; the evaluation attack follows amendment A2 |

Changes after freezing are allowed only as dated amendments in §5, which say why and whether any result had been
seen.

## Plain-language glossary

- **PGD** (projected gradient descent, a white-box evasion attack): nudges the 18 attacker-controlled timing and size features of an attack window step by step to make the detector call it benign, within a budget ε per feature. Step size here: 0.1·ε.
- **Setting "s×r"**: PGD with s steps from each of r random starting points. In N0 the start with the highest attack loss (the quantity the attacker maximises) was kept per window; from N0b on, a start that evades is kept first (amendment A1). "20×1" is the attack used in the pilot study.
- **APGD** (auto-PGD, Croce and Hein 2020): a PGD variant that adapts its step size during the attack and uses momentum (it carries part of the previous step forward); the field's standard check against attacks that are too weak. "apgd100×5" = 100 steps from each of 5 starts.
- **ASR** (attack success rate): share of attack windows the detector's binary (attack vs benign) output calls benign after the attack. Same definition as the pilot (1 − attack detection rate).
- **Union attack**: a window counts as evaded if *any* setting in the grid evades it. It's the strongest attack the grid can express, so it's the reference for "strong enough".
- **Clean-trained / fine-tuned**: the detector as trained normally (step 04), and after adversarial fine-tuning (step 06). Fine-tuned models are where weak attacks most often overstate robustness.
- **Seed**: the random-number setting of a run; seed 42 is the first of the five.

## 1. Background for §2

The pilot (3 seeds, 4,905 test windows) and Prof. Sudhir's restart study both used one start of 20-step PGD. His
5-restart study used 5-step attacks, which can move a feature at most 0.5·ε from its random start, so it couldn't
show whether a stronger attack lowers the robustness of three of the four models. BiLSTM-DNN's robustness did drop,
so single-start results may be optimistic. Until a stronger attack is tested, the pilot's robustness numbers are
upper bounds. N0 picks an evaluation attack strong enough that this caveat no longer applies.

## 2. Attack calibration (N0) — FROZEN 2026-11-20

**Code.** Repository `2ndPaper/code/` (commit 3900d7d): `scripts/20_attack_calibration.py`, functions `attack_grid`
and `select_attack` in `src/trace_iomt/attacks.py`, settings `robustness.calibration` in `configs/default.yaml` and
`configs/paper2.yaml` (fine-tuned models read from `results/robustness_pilot/`); tests `tests/test_attacks.py`.

**Data.** Seed 42; the same class-balanced sample of official-split test windows as step 06
(`robustness.max_eval_windows` = 5,000 requested, 4,905 drawn); benign windows are never perturbed.

**Models.** TRACE-MoE, BiLSTM-DNN, Transformer, TF-SAGE-lite; each clean-trained (step 04) and fine-tuned
(step 06), i.e. 8 model variants.

**Budgets.** ε ∈ {0.25, 0.5}.

**Grid.** 20×1, 50×1, 100×1 (one start; the 20- and 50-step results are the first steps of the 100-step run), and
20×5, 20×10 (best of 5 and 10 starts). Cost per window in gradient steps: 20, 50, 100, 100, 200.

**Selection rule.** For each of the 16 (variant × ε) cases, compute the gap = union ASR − setting ASR. The evaluation
attack is the **cheapest setting whose largest gap over all 16 cases is ≤ 0.5 percentage points** (ties on cost: the
smaller gap). If no setting qualifies, the setting with the smallest largest gap is reported as not converged, and
the grid is extended (more steps and restarts combined, e.g. 100×5) under an amendment in §5 before N1 runs.

**What N0 reports** (in the paper's setup section or supplement): ASR and 19-class macro-F1 per setting, variant
and ε; the union ASR; the chosen setting and its largest gap. N0 decides the attack only; it tests no hypothesis.

## 3. Hypotheses and decision rules — FROZEN 2026-11-20

The statements are those drafted in `plan.md` §2 on 2026-11-19, before N0 ran, kept word for word. N0 and N0b
(seed 42) suggest that under a strong attack TRACE-MoE is not more robust than the baselines; the hypotheses are
**not** changed in response, so negative verdicts are reported as they come out. What this section adds is the
measurement detail: every attack below is the evaluation attack of §4, and each rule is fixed here.

**Verdict scheme v1.1** (for a quantity d with margin m, higher = better for the hypothesis, paired bootstrap 95% CI
[lo, hi]): SUPPORTED (strong) if lo > m; SUPPORTED (preliminary) if d > m ≥ lo; INCONCLUSIVE if d ≤ m < hi;
NOT SUPPORTED if hi ≤ m. Where a hypothesis compares TRACE-MoE with each baseline, its overall verdict is the
weakest of the per-baseline verdicts.

**Bootstrap.** 10,000 resamples of the evaluation windows, stratified by class and drawn jointly for the models
compared (same windows), within each seed; the statistic is the mean over seeds 42–46 of the per-seed values.

| Label | Statement (plan.md §2) | Quantity and rule |
|---|---|---|
| H1 | adv-FT costs ≤ 1 point of clean 19-class macro-F1, for each neural architecture | d = −(before − after) on the full clean test set, m = −1 point; per architecture; overall = weakest |
| H2 | After adv-FT, TRACE-MoE's AUC-robustness exceeds each baseline's by > 0.02 | AUC-robustness = trapezoidal area under 19-class macro-F1 over ε ∈ {0, 0.05, 0.1, 0.25, 0.5}, divided by 0.5 (range 0–1). d = TRACE-MoE − baseline, m = 0.02 |
| H3 | After adv-FT, TRACE-MoE's worst-case macro-F1 (ε = 0.5) exceeds each baseline's by > 0.03 | d = TRACE-MoE − baseline 19-class macro-F1 at ε = 0.5, m = 0.03 |
| H4 | At ε = 0.25, fine-tuned TRACE-MoE has lower ASR than each equally fine-tuned baseline | Per-class ASR (18 attack classes, mean over seeds), Wilcoxon signed-rank paired by class, Holm over the 3 baselines. Strong: lower than all 3 at Holm p < 0.05; preliminary: lower mean ASR than all 3, not all significant; not supported: significantly higher than at least one; otherwise inconclusive |
| H5 | Evasion that fools the detector still raises ‖Δ‖: AUROC of evaded attack windows vs benign stays within 0.05 of clean attack windows | On the twinned devices, per ε ∈ {0.25, 0.5}. d = AUROC(evaded) − AUROC(clean attack windows), m = −0.05 (a higher AUROC for evaded windows also satisfies the hypothesis, so the test is one-sided) |
| H6 | Twin-gated alerting keeps attack detection at ε = 0.25 within 5 points of clean detection | Alert = detector says attack, or ‖Δ‖ above the per-device threshold that 1% of benign validation windows exceed. d = −(clean detection − twin-gated detection under attack), m = −5 points |
| H7 | A twin-aware attacker reaches a lower ASR against twin-gated alerting than a twin-unaware attacker reaches against the detector alone, at ε = 0.25 | Twin-aware attack: the evaluation attack on (attack loss − λ·‖Δ‖), λ ∈ {0.01, 0.03, 0.1, 0.3, 1}; the λ giving the attacker the highest ASR is used. d = ASR(twin-unaware vs detector) − ASR(twin-aware vs twin-gated), m = 0. **SUPPORTED means the attacker gains nothing from targeting the twin** (good for the defence); NOT SUPPORTED means the twin-aware attacker evades the combined alerting more easily than the plain attacker evades the detector |
| H8 | Routing causes the ε = 0.25 weakness: the dense expert closes ≥ 50% of TRACE-MoE's ASR gap to the best baseline | After adv-FT, per seed: gap = ASR(TRACE-MoE) − ASR(best baseline), closed = (ASR(TRACE-MoE) − ASR(dense expert)) / gap. SUPPORTED if closed ≥ 0.5 on ≥ 3 of 5 seeds; NOT SUPPORTED otherwise; NOT APPLICABLE if gap ≤ 0 on ≥ 3 seeds (TRACE-MoE is not the weaker model) |
| ESA1 | Transfer ASR below white-box ASR | Descriptive; surrogates: each neural model with the evaluation attack and with MI-FGSM (20 steps); targets: all models incl. RF |
| ESA2 | Attack strength | Superseded by N0b (APGD is far stronger than PGD-20); now the convergence check of amendment A2, reported as such |
| ESA3 | Perturbations stay physically plausible | Descriptive: per feature, the change in raw units (ms, bytes) for both attackers |
| ESA4 | Successful evasions change the router's top expert more often than failed ones | Descriptive, TRACE-MoE only |
| ESA5 | *Added 2026-11-20 after N0b, exploratory:* does fine-tuning against a strong attack help? | adv-FT as in §4 but with APGD (20 steps, 1 start) inside training, seeds 42–44, evaluated like H1–H4; descriptive only, labelled as added after N0b |

Charter H4 ("ranks first at ε = 0.25 on 5/5 seeds") is reported only as a descriptive ranking.

## 4. Run settings for N1–N7 — FROZEN 2026-11-20

- **Evaluation attack:** APGD 200×10 (amendment A2 result, 2026-11-21). Same
  feature constraints as N0. Benign windows are never perturbed.
- **Adversarial fine-tuning (H1–H4, H8):** as in the pilot: 3 epochs at lr × 0.3, half of the attack windows of
  each batch replaced by 5-step PGD (step 0.2·ε) at ε drawn uniformly from [0, 0.25]. ESA5 is the only exception.
- **Data:** official split; class-balanced evaluation sample of about 20,000 test windows per seed
  (`robustness.max_eval_windows: 20000`); per-window predictions saved for the bootstrap.
- **Seeds:** 42–46 (ESA5: 42–44). **ε:** {0.05, 0.1, 0.25, 0.5}, plus 0.
- **Models:** TRACE-MoE, BiLSTM-DNN, Transformer, TF-SAGE-lite; RF as a transfer target; dense expert for H8
  (seeds 45–46 trained by step 05 like 42–44).
- **Devices:** BiLSTM-DNN on CPU for every seed and analysis (two MPS out-of-memory stops in N0b; CPU and MPS
  agreed within 0.3 points ASR per setting on the one row run on both); all other models on MPS.

## 5. Amendments

### A1 (2026-11-20): extended calibration N0b. Written after the N0 results were seen, before N0b runs

**N0 result** (seed 42, 4,905 windows, `results/attack_calibration/seed42/` on the M1, commit 3900d7d, 11 min). No
setting converged; the rule fell back to 20×10 with a largest gap of 9.9 points (Transformer, clean, ε = 0.5). At
ε = 0.25 stronger settings add ≤ 0.6 points ASR to 20×1 for TRACE-MoE, Transformer and TF-SAGE-lite (BiLSTM-DNN: up
to 0.8, union up to 3.2 points higher). At ε = 0.5 the best single setting adds 0.4–7.6 points to 20×1 (most for
TRACE-MoE: +7.6 clean, +5.9 fine-tuned; TF-SAGE-lite fine-tuned +7.1), and the union is another 3–10 points above
the best single setting. Fine-tuned 19-class macro-F1 at ε = 0.5 falls from 58.6 (20×1) to 43.3 (20×10) for
TRACE-MoE. So the pilot's ε = 0.5 robustness numbers are upper bounds.

**Why the rule changes.** Two problems, both found in the N0 output:
1. *Restart selection.* N0 kept, per window, the start with the highest attack loss. That loss combines the 19-class
   objective with pushing the binary head towards Benign, so the highest-loss start is not always one that evades.
   Evidence: more restarts sometimes lowered ASR (BiLSTM-DNN fine-tuned, ε = 0.25: 9.1% at 20×1, 8.6% at 20×5),
   which a correct best-of selection cannot do. Fix: a start that evades is kept first, then the higher loss
   (test `test_restart_selection_prefers_evasion_over_higher_loss`, which fails with the N0 code).
2. *Moving reference.* The union of a grid is above each of its members whenever different starts evade different
   windows, and a larger grid has a larger union, so "within 0.5 points of the union" can't be met by extending
   the grid, contrary to §2's fallback.

**N0b grid.** Same seed, windows, models, variants and ε as N0. PGD 100×1, 100×5, 100×10, 200×1, 200×5, 200×10,
500×1, 500×5 (step 0.1·ε, success-aware restarts) and APGD 100×5. Config `configs/paper2_n0b.yaml`; results in
`results/attack_calibration_n0b/seed42/`.

**N0b selection rule** (replaces §2's rule; `attacks.select_attack`). The evaluation attack is the cheapest setting
(gradient steps per window) that, in each of the 16 (model × variant × ε) cases,
- (a) reaches at least N0's union ASR minus 0.5 points (a fixed reference: N0 is finished), and
- (b) is within 0.5 points of the strongest setting of the N0b grid (the attack has stopped gaining).

Ties on cost go to the smaller shortfall. If no setting meets both, the closest is reported as not converged and
the choice is made with the co-authors and recorded as amendment A2 before N1. N0b, like N0, tests no hypothesis.

### A2 (2026-11-20): evaluation attack and convergence check. Written after N0b's 12 MPS rows were seen, before the check runs

**N0b result so far** (seed 42; TRACE-MoE, Transformer, TF-SAGE-lite; BiLSTM-DNN running on CPU). APGD 100×5 is the
strongest setting in all 12 rows and meets the A1 rule with zero shortfall. Its ASR is far above every PGD setting at
ε = 0.5 (e.g. fine-tuned TRACE-MoE 51.2% vs 32.4% for the best PGD and 22.4% for the N0 union), and the union of all
N0b settings is at most 3.9 points above APGD (clean TRACE-MoE, ε = 0.5: 62.2 vs 58.3).

**Check.** APGD 200×10 on the same seed, windows, models, variants and ε (`configs/paper2_n0c.yaml`, results in
`results/attack_calibration_n0c/seed42/`). **Rule:** if APGD 200×10 raises ASR by more than 2 points over APGD 100×5
(from N0b) in any of the 16 cases, N1–N7 use APGD 200×10; otherwise APGD 100×5. Either way the residual gain is
reported (ESA2).

**Devices.** BiLSTM-DNN rows of N0b, the check and all later runs on CPU; the one N0b BiLSTM-DNN row first run on MPS
was replaced by its CPU run (kept in `calibration_before_bilstm_cpu.json`).

**A2 result (2026-11-21).** All 16 rows of N0b (selection: APGD 100×5, zero shortfall) and of the check are complete
(`results/attack_calibration_n0b/` and `_n0c/seed42/` on the M1). APGD 200×10 raises ASR over APGD 100×5 by 0.02–1.49
points in 14 cases and by 2.46 and 2.50 points for TRACE-MoE at ε = 0.5 (fine-tuned 51.18 → 53.64, clean 58.25 →
60.75). Since 2.50 > 2, **N1–N7 use APGD 200×10** as the evaluation attack, by the rule above. Residual gains are
reported under ESA2. Timings (4,905 windows, MPS for three models with a CPU job running in parallel): TRACE-MoE about
15 min per (variant, ε) row; BiLSTM-DNN on CPU about 38 min per row.

### A3 (2026-11-25): H5 on the per-device data, and the H5 gate. Written after the N1/N5 verdicts were seen, before any twin run

**Why.** §3 fixes H5's statement and margin but not the detector, features or windows on the per-device data, which
the twin needs (the official CSVs do not say which device sent a flow). The N1/N5 verdicts (H1–H3 not supported,
H4 preliminary, H8 not applicable) make the twin the paper's main remaining question, so a one-seed gate decides
whether H6–H7 are built.

**Data and twin** (reused code and extraction). Per-device rows rebuilt from the CICIoMT2024 packet captures; label
rule "file"; at most 50,000 consecutive rows per (capture, device), a seed-dependent block; windows of T = 16
consecutive rows of one device, official split. The twin is fitted per seed from benign training rows only (profiling
captures and Benign training rows outside the validation tail): per-device, per-state profiles (min support 200 rows,
shrinkage 50 rows toward the fleet profile), states estimated causally from the previous 16 rows.

**Detector.** TRACE-MoE trained on these per-device windows without twin input (reused models, seeds 42–46), as
trained, without adversarial fine-tuning.

**Attack.** APGD 200×10 (A2) with the same loss, at ε ∈ {0.25, 0.5} in the per-device scaler's units, on the
attacker-controlled features that the per-device extraction has: Header_Length, Rate, Tot sum, Min, Max, AVG, Std,
Tot size, IAT, Number, Variance (11 of the 18; Duration, Srate, Drate, Magnitue, Radius, Covariance and Weight are not
extracted). Raw values stay non-negative. *Evaded* = the detector's binary head calls the attacked window Benign.

**Windows.** A class-balanced sample of up to 20,000 test windows whose last row is on a twinned host (the devices
and extra endpoints of `configs/twin_devices.json`), drawn by the same sampler as N1.

**‖Δ‖ of an attacked window.** Each row's raw features move by the perturbation × the scaler's scale (mutable
features only, clipped at 0); then log1p, |x − μ| / (σ + 10⁻⁶) against the row's profile, mean over the window's rows
and over features, as for the clean window. The profile of each row stays the one chosen for the clean row (the state
estimate is not recomputed after the attack); stated as a limitation. Check: ‖Δ‖ of the clean windows computed this
way equals the twin's own window deviation within 10⁻⁴.

**H5 quantity** (paired, pooled over attack classes, twinned hosts): d = AUROC(‖Δ‖ of the evaded windows after the
attack, against benign windows) − AUROC(‖Δ‖ of the same windows before the attack, against benign windows); m = −0.05;
four-tier verdict with the class-stratified bootstrap of §3 over seeds 42–46. Fewer than 100 evaded windows in a seed:
that seed's d is reported as "too few evasions" and left out of the mean.

**Gate** (seed 42 only, before H6–H7 are built). **Pass if d ≥ −0.05 at ε = 0.25.** ε = 0.5 and the evasion rate
are reported alongside. Pass: build H6–H7 and run H5 on all seeds. Fail: stop the twin work and write the paper
from N0–N5. The gate is not the H5 verdict; seed 42 is part of the full H5 run.

**A3 gate result (2026-11-25, seed 42).** Detector check: clean test macro-F1 0.6437, equal to its training run;
clean ‖Δ‖ check: max relative difference 3.6 × 10⁻⁷; 19,516 windows on twinned hosts (1,111 benign). ε = 0.25: the
attack evaded the detector on 8,815 of 18,405 attack windows (ASR 47.9%); AUROC of ‖Δ‖ against benign windows on those
windows 0.817 before and 0.885 after the attack, **d = +0.068 [+0.065, +0.071]**. ε = 0.5: ASR 78.8%, d = +0.073
[+0.071, +0.074]. **Gate passed**; H6–H7 are built and H5 runs on seeds 43–46.

### A4 (2026-11-25): H6, H7 and ESA3 on the per-device data. Written after the H5 gate was seen, before any H6/H7 run

Everything not stated here is as in A3 (data, twin, detector, windows, evaluation attack, ‖Δ‖ of an attacked window).

**Per-device threshold.** τ(device) = the 99th percentile of the clean ‖Δ‖ of benign *validation* windows whose last
row is on that twinned device (so 1% of them alarm). A device with fewer than 100 such windows uses the 99th
percentile of all twinned devices' benign validation windows. A window's threshold is that of its last row's device.

**H6.** Twin-gated alert = the detector's binary head says Attack, or ‖Δ‖ > τ. *Detection* = the share of attack
windows that raise an alert. Clean detection = the same rule on the unattacked windows (detector on clean windows,
clean ‖Δ‖); detection under attack = the rule after the twin-unaware evaluation attack of A3 at ε = 0.25 (detector on
attacked windows, ‖Δ‖ of attacked windows). d = −(clean detection − detection under attack), m = −0.05 (5 points),
same bootstrap and verdict scheme. Reported alongside: detection of the detector alone (clean and attacked) and the
false-alarm rate of the twin-gated rule on benign test windows.

**H7.** Twin-aware attack: the evaluation attack (APGD 200×10, same constraints, ε = 0.25) on the per-window loss
(attack loss − λ·‖Δ‖), with ‖Δ‖ computed differentiably as in A3. A start *succeeds* when the window evades both the
detector and the twin (binary head says Benign and ‖Δ‖ ≤ τ); restarts keep a successful start first, then the higher
loss. λ ∈ {0.01, 0.03, 0.1, 0.3, 1}, each run separately; the λ with the highest ASR against the twin-gated rule is
used (chosen on the same test windows, i.e. the attacker's best case). ASR(twin-aware) = the share of attack windows
that evade the twin-gated rule; ASR(twin-unaware) = the A3 attack's ASR against the detector alone on the same windows
and seed. d = ASR(twin-unaware) − ASR(twin-aware), m = 0; same bootstrap (λ fixed) and verdict scheme. SUPPORTED means
the attacker evades the detector-plus-twin rule less often by targeting the twin than it evades the detector alone.

**ESA3.** For every attacked attack window, the mean over its rows of |raw change| per attacker-controlled feature
(raw units of the per-device extraction: bytes, packets, seconds, packets per second), for the A3 attack (seeds 43–46;
seed 42 ran before this was recorded) and for the twin-aware attack at the chosen λ (all seeds). Reported as medians
and 95th percentiles per feature, next to the benign windows' interquartile range. Descriptive.

### A5 (2026-11-25): ESA1 details and the scope of ESA5. Written before any ESA1 or ESA5 run

Both analyses are exploratory and descriptive (§3); this fixes how they run.

**ESA1 (transfer).** On N1's data, windows and seeds 42–46, at ε = 0.25. Surrogates and targets are N1's fine-tuned
neural models (results/robustness/), plus the random forest (fitted as in step 06) as a target. Two surrogate attacks:
(a) the evaluation attack (APGD 200×10), seeded exactly as in N1, so the white-box windows are N1's (agreement with N1's
predictions recorded as a check); (b) MI-FGSM, 20 steps, step 0.1·ε, momentum 1.0. For every (surrogate, attack,
target): ASR = share of attack windows the target's binary head calls Benign. Reported against the white-box ASR.
BiLSTM-DNN runs on the CPU (as in N1), the other models on MPS; adversarial windows are moved to each target's device.

**ESA5 (fine-tuning against a strong attack), reduced scope.** The §3 wording (all four models, seeds 42–44, evaluated
like H1–H4) would take about 3–4 days, mostly BiLSTM-DNN on the CPU. ESA5 is reduced to **TRACE-MoE and the
Transformer**, seeds 42–44: adversarial fine-tuning as in §4 except that the attack inside training is APGD (20 steps,
1 start) instead of 5-step PGD; then the evaluation attack at ε ∈ {0.25, 0.5} (plus ε = 0) on N1's windows, and the
clean test macro-F1. Compared with N1's fine-tuned models of the same seeds. The reduction is decided before any ESA5
run, for compute only.

### A6 (2026-11-27): ESA5 extended to seeds 45–46. Written after the ESA5 results for seeds 42–44 were seen, before the extension runs

**What was seen.** On seeds 42–44, fine-tuning with APGD inside training raised fine-tuned macro-F1 at ε = 0.25 from
51.8% to 76.7% (TRACE-MoE) and from 59.6% to 73.1% (Transformer), and cut ASR at ε = 0.5 from 43.0% to 22.0% and from
47.2% to 26.9%, at a clean cost below 1 point. A5 reduced ESA5 to three seeds for compute only.

**Change.** ESA5 runs on seeds 45 and 46 as well, with exactly the A5 settings (same models, fine-tuning attack, ε,
windows and evaluation attack); nothing else changes. ESA5 is reported on all five seeds, and the three-seed values
above stay on record here. ESA5 remains exploratory and is labelled as such, including that its extension was
decided after its first results.

### A7 (2026-11-27): exploratory check of the twin-aware attack at larger λ. Written after the H7 verdict was seen, before the check runs

**Why.** H7 is SUPPORTED (strong) on the frozen grid λ ∈ {0.01, 0.03, 0.1, 0.3, 1}, but the attacker's best λ was 1,
the largest in the grid, on every seed (its ASR against twin-gated alerting rose slightly with λ, e.g. 32.4% → 33.0% on
seed 42). Whether a larger λ helps the attacker is therefore open.

**Check.** The A4 twin-aware attack with λ ∈ {3, 10, 30}, seed 42, otherwise identical (detector, windows, thresholds,
APGD 200×10, ε = 0.25). Results are written separately (`h7x_lam<λ>.*`, `h7x.json`) and **do not change the H7
verdict**, which stays on the frozen grid. Reported as exploratory: the twin-aware ASR against twin-gated alerting for
every λ of both grids on seed 42. If an exploratory λ gives the attacker a clearly higher ASR than λ = 1 (more than 2
points), the discussion states it as a limitation of H7.

### A8 (2026-11-28): ESA6, a stress test of the twin-aware attack with every feature mutable. Written after the H7 and A7 results were seen, before any ESA6 run

**Why.** Under the A4 threat model the attacker controls 11 of the 39 per-device features, each by at most ε, so a
reviewer can argue that H7 (the twin-aware attacker does worse against twin-gated alerting than the plain attacker
does against the detector alone) follows from the feature constraint rather than from the twin. ESA6 removes that
constraint to see how far the H7 direction holds.

**Check.** Seeds 42 to 46, ε = 0.25, same detector, windows, thresholds and APGD 200×10 as A4, but **all 39
features are mutable** (still bounded by ε in scaler units, raw values ≥ 0 and the scaler's clip). This is a stress
test, not a realistic threat model: it lets the attacker change protocol flags and counts it cannot change in practice.
Two attacks per seed: (a) the plain evaluation attack on the detector; (b) the twin-aware attack for λ ∈ {0.1, 1, 10},
keeping the λ with the highest ASR against twin-gated alerting, as in A4. Results go to separate files
(`stress_plain.*`, `stress_lam<λ>.*`, `stress.json`) and **do not change H5, H6 or H7**.

**Quantity and rule.** d = ASR of (a) against the detector alone − ASR of (b) at its best λ against twin-gated alerting,
per seed, with the paired class-stratified bootstrap of A4; the statistic is the mean over seeds and its 95% interval
from 10,000 resamples. Reported as exploratory, with the per-λ ASR and the median ‖Δ‖ of attack windows before and
after (b).
- If the lower end of the interval is above 0, the paper states that the H7 direction also holds when the attacker
  controls every feature.
- Otherwise (interval includes 0, or d ≤ 0), the abstract, contributions and discussion state that the H7 result
  depends on the attacker's feature constraint.
Both outcomes are reported; the rule is not changed after the runs.

### A9 (2026-11-29): ESA6 at larger λ. Written after the ESA6 results were seen, before the check runs

**Why.** ESA6 (A8) gave d = +0.990 [+0.990, +0.991], so by its rule the H7 direction holds with every feature
mutable. But on seeds 42, 44 and 46 the twin-aware attacker's success against twin-gated alerting was still rising at
λ = 10, the largest weight in the grid (seeds 43 and 45: 0 at every λ). With a much larger λ the attacker might keep
the near-constant protocol and flag features unchanged and do better, so ESA6 may understate the attacker.

**Check.** The A8 twin-aware attack with λ ∈ {100, 1000}, seeds 42 to 46, otherwise identical (all 39 features
mutable, ε = 0.25, same detector, windows, thresholds and APGD 200×10). The A8 plain attack (`stress_plain.*`) is
reused. Results are written separately (`stressx_lam<λ>.*`, `stressx.json`) and **do not change the A8 result**, which
stays on its grid {0.1, 1, 10}.

**Quantity and rule.** For each seed, the best ASR against twin-gated alerting over the union of both grids
{0.1, 1, 10, 100, 1000}; the statistic is its mean over seeds. Reported as exploratory, with the per-λ ASR, the
detector-alone evasion and the median ‖Δ‖ of attack windows after the attack.
- If the union-grid mean exceeds the A8 mean (0.11%) by **at most 2 points**, the paper drops the "still rising"
  caveat and states the twin-aware attacker's best success over λ from 0.1 to 1000.
- If it exceeds it by **more than 2 points**, the paper states that the attacker's success against the twin grows
  with λ when every feature is mutable, gives the value, and limits the stress-test claim accordingly (contributions,
  results and discussion).
Both outcomes are reported; the rule is not changed after the runs.

### A10 (2026-11-30): threshold sensitivity of twin-gated alerting, and inference cost. Written in response to a review, before either runs

**Why.** Only one device has the 100 benign validation windows that the A4 rule needs for its own τ, so the H6
results rest mostly on the pooled τ; and the paper motivates edge deployment without measuring cost.

**Threshold sensitivity (step 26).** Seeds 42 to 46. The saved H6 per-window results are re-scored, with no new
attack, under minimum counts {100 (A4), 50, 20, 1} and the pooled τ for every device; and the frozen rule is
bootstrapped (1,000 resamples of each device's benign validation windows). Reported: devices with their own τ,
twin false-alarm rate (overall and per host), twin-gated detection clean and under attack, and the bootstrap 95%
ranges. Descriptive only: **H6 keeps its A4 verdict**, and H7 is not re-scored because its attack optimised against
the A4 τ.

**Inference cost (step 27).** Seed 42, CPU of the workstation: detector latency per window (batch 1; one thread and
the default count) and throughput (batch 256); the twin's state estimate per record and ‖Δ‖ per window; memory of
detector weights, profiles and state estimator. Descriptive only; the paper reports the hardware and that a gateway
CPU may be slower.

### A11 (2026-12-01): ESA7, attacks under per-feature budgets in raw benign units. Written in response to a review, before any ESA7 run

**Why.** The A4 budget is ε in units of the detector's robust scaler, fitted on attack-dominated training traffic,
so the packet rate may move by about 4.5 times its benign interquartile range. A reviewer asks whether the results
hold under budgets that fit benign traffic.

**Check.** Seeds 42 to 46, ε = 0.25, same detector, windows, thresholds and APGD 200×10 as A4. Each mutable feature
f may move by at most ε · min(1, IQR_benign(f) / scale(f)) in scaled units: ε times the smaller of its benign and its
scaler IQR in raw units (benign IQR from benign training rows, 200,000 sampled training windows). Mutable features
without benign spread become immutable. Two attacks per seed: (a) the plain evaluation attack on the detector;
(b) the twin-aware attack at λ = 1 (the best λ on every seed in H7; A7 showed larger λ does not help). Results go to
`raw_plain.*`, `raw_lam1.*`, `raw.json` and **do not change any earlier result**.

**Reported (exploratory).** Plain ASR under raw budgets against the A4 plain ASR; H5's d; twin-gated detection clean
and under attack (A4 τ); the H7 quantity d (plain vs twin-aware ASR) with its paired class-stratified bootstrap.
- If the raw-budget plain ASR is more than 2 points below the A4 one, the paper states that the A4 budget
  overstates the attacker and that the A4 results are an upper bound; otherwise that benign-scaled budgets do not
  weaken the attack.
- If the lower end of d's interval is above 0, the paper states that the H7 direction also holds under raw benign
  budgets; otherwise that it is not shown.
Both outcomes are reported; the rules are not changed after the runs.

