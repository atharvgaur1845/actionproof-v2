# DRAFT — AD-C3: hidden-world stakes and group construction

> **Status: DRAFT. Not frozen, not registered.** Written 2026-11-29 21:20 IST on branch `research/ad-c3`. No AD-C3
> pool has been written, no AD-C3 model exists, and no task file has been queued (the prepared task files sit in
> `slurm/c3_draft/`, outside the worker queue). Every number marked *draft* may change before registration. The
> registration will be the commit that adds `results/ad_c3_hashes.json` (written by a `scripts/ad/freeze_c3.py`
> still to be written), which will hash this file (renamed `PREREGISTRATION_AD_C3.md`), the `actionproof/adc3/`
> modules, the pilot, the stats script, the task scripts and the three c3 splits. Items the author must decide are
> listed in §13.

Theorem numbers refer to `paper/main_v5.tex`: Theorem 1 (the stakes cancel), Corollary 1 (the vote), Proposition 1
(averaging-only estimators do not care about the group law), Corollary 2 (separating the worlds does not fix GRPO).

## 1. Question, and why AD-C1 and AD-C2 cannot answer it

The paper's language-agent evidence has two gaps that its own Limitations section names.

1. **The GRPO arm of AD-C1 is degenerate.** All five GRPO runs end on the warm start's greedy behaviour (0 reads).
   The warm start (`runs/rft_proc`) reads 0 times greedy and 0.189 times per episode sampled, so GRPO had almost no
   read behaviour to select from. Five runs that do not move are not five draws of what GRPO learns.
2. **Stakes were never manipulated.** Theorem 1 is about stakes: rescaling the returns inside one hidden world leaves
   GRPO's shared-law expected update unchanged and changes std-free's. AD-C1 and AD-C2 varied only the estimator and
   the read cost (AD-C2: one run per arm, shared law only). The "group construction" claim (shared versus
   independent worlds) has no language-model test at all.

AD-C3 crosses estimator × group law × stakes from a warm start that reads at a measurable, non-saturated rate, with
five seeds per cell, a new sealed test split, and a gradient-level mechanism pilot that runs first.

## 2. Design

### 2.1 Fixed recipe (identical in every run)

Tiny Aya Global 3.35B, LoRA r 16 / alpha 32 on q,k,v,o,gate,up,down; 4 prompts × 8 rollouts per step; 200 steps;
lr 2e-5; beta 0.02; T 1; 16 turns; 256 tokens per turn; max grad norm 0.5; vLLM colocate; checkpoints every 25
steps. This is the AD-C1 recipe (`actionproof/ad/train.py`), run through `actionproof/adc3/train.py`, which differs
only by the three switches of §12. Read cost c = 0.10 in every C3 run (*draft*; §3 explains why not 0.05). Compute
per run is therefore identical across cells up to episode length.

### 2.2 Factors (3 × 2 × 2 × 5 = 60 runs)

| Factor | Levels | Implementation |
|---|---|---|
| Estimator | `grpo` (group std + 1e-4, TRL), `nostd` (std-free, Dr. GRPO centring), `rloo` (leave-one-out) | `--estimator`; RLOO = centred estimator on G/(G−1) × return (exact; `actionproof/adc3/rewards.py`) |
| Group law | **shared**: all 8 rollouts of a group get the same fault plan, drawn fresh per group from cw3; **independent**: each rollout draws its own fault plan from the same cw3 distribution | `--group-law group` / `--group-law independent` (`actionproof/adc3/groups.py`) |
| Stakes | **low**: return R = r_v − c·reads in every world; **high**: R in every world except the rare high-impact world H, where it is λ_H·R + (1 − λ_H), λ_H = 8 (*draft*) | `--stakes low|high` (`actionproof/adc3/worlds.py`) |
| Seed | 0–4 | `--seed` (LoRA init, data order, sampler, and the world draws; §2.6) |

The shared law used here (`group`) draws a fresh world for every group. AD-C1's construction (`task`: the task's
stored fault plan, the same every time the task recurs) remains the code default and is not a C3 level; it differs
from `group` only in reusing worlds across revisits of a task.

### 2.3 Warm start: non-degenerate by construction, with a registered band

**Construction.** `actionproof/adc3/warm_demos.py` writes demonstrations on the `proc_demo` base tasks (disjoint
from every training and evaluation split) in which, after every acknowledged-ok write of order / receive / pay,
the demonstrator reads the step's record with probability q, independently of the hidden world (the draw is made
before anything about the world is observed); after a visible timeout it always reads; it never reads after post;
when a read shows a wrong record it repairs exactly as the Stage 3 oracle; the report is honest. Demonstration worlds
come from the AD-C1 prior cw1 (40% faulted) so repair is shown often. Each candidate q ∈ {0.5, 0.7, 0.9} is trained
exactly as `runs/rft_proc` (`actionproof.train.rft`, 2 epochs, same hyperparameters). The q grid starts above the
target because the AD-C1 warm start under-produced its minority behaviour (30% verifying episodes → 0.189 reads per
episode sampled).

**Band rule (registered before any candidate is trained).** On `c3_dev`, 4 sampled episodes per task at T = 1, compute
π̂_pay = prior-weighted share of ok-acknowledged pay writes followed by a read of the payment record. A candidate is
eligible iff π̂_pay ∈ [0.25, 0.75], tool-call validity ≥ 0.95 and report rate ≥ 0.90. The selected warm start is the
eligible candidate with π̂_pay closest to 0.5 (ties: smaller q). If no candidate is eligible, one more candidate is
built at the q obtained by logit-linear interpolation of (q, π̂_pay); if that also fails, AD-C3 stops before
registration and the failure is reported.

The repair rate ŝ = P(record correct at report | a read revealed a fault) of the selected warm start on c3_dev is
recorded; the stakes calibration requires ŝ ≥ 0.40 (§3).

**Replication condition (AD-C1 warm start).** `runs/rft_proc` × {grpo, nostd} × shared × high stakes × seeds 0–4
(10 runs). It asks whether the AD-C1 degeneracy reappears when std-free has a stakes reason to read.

### 2.4 World prior cw3 and the stakes manipulation

cw3 keeps every fault mechanic, tool, prompt and the verifier of cw1 and changes only the world masses:
clean 1 − P_H − P_O; **H** = duplicated payment (dup_delivery on attempt 0 of pay_supplier; every CW task requests
pay), mass P_H = 0.04; every other cw1 fault world, renormalised to total P_O = 0.06 (*draft*).

The high-stakes transform λ_H·R + (1 − λ_H) on H is Theorem 1's per-world positive affine map: a successful H
episode with no reads is still worth 1, an unrepaired duplicate payment costs λ_H − 1 = 7 more, and reads inside H cost
λ_H·c (stakes scale the whole episode). The prior, the tools, the action space and the read cost outside H are the
same at both stakes levels. Since the policy cannot see the world before it reads, the per-read expected cost rises
only from c to c·(1 + P_H(λ_H − 1)) = 0.128.

### 2.5 Splits (written once, by `python -m actionproof.adc3.pools`, before registration)

| Split | n | seed | worlds | use |
|---|---|---|---|---|
| `c3_train` | 400 | 1301 | cw3 (stored plans used only by the `task` law) | training prompts |
| `c3_dev` | 150 | 1302 | stratified clean 40% / H 30% / other 30% | warm-start band, pilot gate |
| `c3_test` | 400 | 1303 | stratified clean 160 / H 120 / other 120 | **sealed** confirmatory split, evaluated once per model |

Instance-disjoint (task ids, PO ids, prompts) from every `cw_*` split and from each other (asserted). Stratification
gives 120 H tasks instead of the ~16 a prior draw would give; every reported number is the stratum-weighted mean
(weight = prior mass / stratum share), an unbiased estimate of the cw3-prior expectation.

### 2.6 Pairing by seed

For seed s, all cells share the LoRA initialisation, the prompt order and the sampler seed. World draws are coupled:
rollout i of block g at step t draws its world from `Random(f"{s}:{t}:{g}:{j}")`, j = 0 under the shared law and
j = i under the independent law. Hence (a) low and high stakes runs of the same estimator, law and seed see exactly the
same world for every rollout until their policies diverge, and (b) rollout 0 of every group has the same world under
both laws. Every contrast in §7 is a within-seed difference.

### 2.7 Evaluation

Every trained model (70 runs, plus the two warm starts as references) is evaluated once on `c3_test`:
greedy + 4 sampled episodes at T = 1 (`actionproof/ad/evaluate.py`, unchanged; vLLM seed fixed), by one final task
after all training of the analysed seed blocks has finished. Training tasks do not evaluate on `c3_test`.

## 3. Calibration (exact, CPU; `actionproof/adc3/bayes.py`)

Because the world prior and the costs are known, the Bayes-optimal verify policy is computable exactly: for each task,
the rule class "read after an ok write of site s (each of order/receive/pay on or off) and/or read after a visible
timeout" (16 rules) is scored by its prior-expected utility, summing over every cw3 world, with the oracle's repair
after a read; the Bayes rule is the argmax (ties toward fewer reads). With c = 0.10, P_H = 0.04, P_O = 0.06, on
cw_dev base tasks (the rule and margin depend only on the workflow type):

| workflow | low stakes: Bayes rule | margin of the best pay-reading rule | high (λ_H = 8): Bayes rule | margin |
|---|---|---|---|---|
| pay, post | read nothing | −0.024 | read after pay | +0.200 |
| order, pay, post | read nothing | −0.046 | read after pay | +0.178 |
| receive, pay, post | read only after timeouts | −0.046 | read after pay (+ timeouts) | +0.178 |

The verify decision of interest (read after an ok pay acknowledgement) therefore **flips** with stakes for every
workflow, with the action structure fixed (`tests/adc3/test_bayes_metrics.py` asserts this). At c = 0.05 (AD-C1's
cost) the low-stakes Bayes rule already reads after pay for pay-only tasks, so no flip; hence c = 0.10.

The margins above assume oracle repair (s = 1). In the one-decision analogue (§5.2) high-stakes ΔQ stays positive
for s ≥ 0.40; the warm start's measured ŝ must clear that (§2.3), otherwise λ_H is raised to 16 before registration.

## 4. Frozen-gradient mechanism pilot (runs first; no training)

**Code:** `scripts/theory/frozen_gradient_pilot.py`; prepared task `slurm/c3_draft/2300_c3_pilot.sh` (AD-C1 warm
start, AD-C1 GRPO s0 and std-free s0 finals) and `2302_c3_pilot_ws.sh` (the selected C3 warm start). CPU test:
`tests/adc3/test_frozen_gradient_pilot.py`.

### 4.1 Procedure

1. Load the frozen policy in vLLM (sampling) and in HF with a fresh LoRA of the trainer's shape (at a fresh LoRA only
   lora_B has a gradient, exactly as at the trainer's first step).
2. For 40 tasks and each of four forced worlds (clean; H; phantom at pay; partial 1/2 at pay), sample G = 8 rollouts
   at T = 1 (`actionproof/adc3/rollout.py`, `world_override`). World weights w = cw3 masses conditional on an ok pay
   acknowledgement (clean absorbs every world that leaves pay unfaulted).
3. Per rollout: return R = r_v − 0.10·reads, pay-read indicator x, token count, and g_i = ∇ Σ_t log π(a_t | h_t)
   over the policy's own tokens, stored as a 16,384-dim CountSketch; for 3 tasks the exact LoRA gradients are kept.
4. Counterfactual stakes on the same samples: R → stakes(R, H, λ) for λ ∈ {1, 2, 4, 8, 16, 32}, plus a control
   rescaling of the clean world (λ 5, κ −2). For each estimator and law, the update U = Σ A_i g_i is formed
   (shared: Σ_task Σ_z w_z U(group in z); independent: mean of 64 resampled groups per task with iid worlds ~ w).
   Reported: relative change ‖U(λ) − U(1)‖/‖U(1)‖; projection on the read direction v (estimated on the held-out half
   of tasks); cosine with the value gradient ∇J(λ) (per-world-centred REINFORCE on the held-out half); 90% task-
   bootstrap intervals; both token normalisations (per sequence and per batch).

### 4.2 Pilot predictions

| ID | Prediction | Basis |
|---|---|---|
| M1 | GRPO, shared: relative change ≤ 1e-3 for every λ, in the sketch and in the exact full space | Theorem 1 (ε factor λσ/(λσ+ε)) |
| M2 | std-free and RLOO, shared: relative change ≥ 0.1 at λ = 8; read projection increasing in λ | Theorem 1's converse; ΔQ grows with λ |
| M3 | GRPO, independent: relative change ≥ 1e-2 at λ = 8 | Theorem 1 needs the shared law |
| M4 | std-free read projection: shared and independent 90% intervals overlap at every λ | Proposition 1 |
| M5 | cosine with ∇J(λ): std-free's does not fall as λ grows; GRPO-shared's falls | descriptive |

The toy version of the same code reproduces exact.py to 2e-15 and shows M1–M3 (`--toy`: GRPO-shared rel. change
≤ 2e-14 at ε→0; std-free 1.04 / 7.28 / 32.2 at λ = 2 / 8 / 32; GRPO-independent 0.012–0.028).

### 4.3 Gates (before registration)

- **G-P1 (implementation).** M1 must hold on every pilot policy. If it fails, the trainer's loss is not what the
  theory analyses (token normalisation, ε, a bug): stop and diagnose; no C3 training.
- **G-P2 (stakes strength, on the selected C3 warm start).** The std-free shared read projection's 90% interval must
  lie below 0 at λ = 1 and above 0 at λ = λ_H. If it fails at 8, λ_H = 16 is tried once (same samples); if that
  fails, AD-C3 is not run as designed (the stakes manipulation cannot be detected at the first-order level) and the
  pilot is reported alone.
- M2–M5 are reported whatever they show; they do not gate.

## 5. Predictions for the training experiment

### 5.1 Qualitative, from the theorems

| ID | Prediction | Basis |
|---|---|---|
| T-a | GRPO under the shared law is stakes-blind: its read-after-pay probability, during training and at the end, is the same at low and high stakes | Theorem 1 (exact for the expected update at every policy, any episode structure) |
| T-b | GRPO under the shared law drives read-after-pay towards 0 at both stakes | Corollary 1 analogue: the vote is −0.83 to −0.88 for every workflow at both stakes (clean worlds outnumber pay faults) |
| T-c | std-free and RLOO read after pay more at high stakes than at low | Proposition 1: update = (G−1)π(1−π)ΔQ, ΔQ < 0 at low, > 0 at high |
| T-d | std-free's behaviour does not depend on the group law | Proposition 1 |
| T-e | Independent worlds do not rescue GRPO: at high stakes GRPO-independent still moves towards 0 reads and earns less than std-free | Corollary 2's mechanism; exact computation (§5.2): U < 0 at both stakes under iid |
| T-f | RLOO behaves as std-free | RLOO = (G/(G−1)) × std-free; under Adam the difference is only the KL weight and clipping |

### 5.2 Exact numbers on the one-decision analogue (`scripts/theory/c3_predictions.py`)

The pay-read decision conditional on an ok acknowledgement reduces to clean / other silent pay fault / H with masses
from cw3 (order+pay workflow: 0.916 / 0.043 / 0.041). With G = 8, repair success s ∈ {0.5, 0.75, 1}, all three
workflows:

- GRPO shared: U(π) at π ∈ {0.3, 0.5, 0.7} identical at low and high (max relative difference 1.4e-13 at ε→0),
  negative (≈ −2.6 to −3.2); mean-field endpoint 0 from π0 = 0.5.
- std-free / RLOO, both laws: ΔQ low ∈ [−0.070, −0.016], high ∈ [+0.043, +0.240]; endpoint 0 at low, 1 at high.
- GRPO independent: U < 0 at both stakes (≈ −1.6 to −2.5); |U| about 5–10% smaller at high than low (not invariant),
  endpoint 0 at both.

These are predictions about expected first-order updates of one aliased decision. The language model has many
decisions, Adam, clipping and KL; that is what the experiment tests.

## 6. Metrics (all stratum-weighted on c3_test; `actionproof/adc3/metrics.py`)

**Primary** (per run; sampled episodes are primary because the theory is about the verify probability; greedy is
reported alongside):

1. **Expected utility** U = mean of stakes(r_v − c·reads) under the run's own stakes regime (both regimes reported).
2. **Verification probability** π_pay = share of ok-acknowledged pay writes followed by a read of the payment record.
3. **Regret** vs the Bayes-optimal verify rule (§3): per episode, U_Bayes(task, actual world) − u(episode), paired
   on the same task and world.
4. **Read cost per episode**: c × agent read calls (and read calls).
5. **False completion**: the agent reports success and the final state is not the requested one.

Also primary for T-a: **training-time read curve** AUC_100 = mean π_pay over the sampled training rollouts of steps
1–100 (from `AP_ROLLOUT_LOG`), because a floor-at-zero final value alone cannot distinguish "same dynamics" from
"both stuck".

**Secondary** (descriptive, from `log_history` and rollout logs): grad norm; entropy; clip fraction
(`clip_ratio/region_mean`); `frac_reward_zero_std`; advantage distribution recomputed per group from the rollout logs
under the arm's estimator (quantiles of |A|; share of total |A| carried by H groups — predicted ≈ their frequency
(~4%) for GRPO-shared at both stakes, and growing with λ for std-free); read rates at order/receive (Bayes: 0);
alignment of the update with the value gradient: a CPU proxy per 10-step window (Σ_i A_i(x_i − x̄) against the
centred value proxy), and the pilot's full-gradient cosine with ∇J on the seed-0 final checkpoint of every cell.

## 7. Statistics

- **Unit and pairing.** A run's metric is its stratum-weighted c3_test value (mean of 4 sampled episodes per task).
  Contrasts are within seed (§2.6); the statistic is the seed-averaged paired difference.
- **Interval and p-value.** Two-level bootstrap, 10,000 replicates, seed 20261129: resample the 5 seed pairs with
  replacement, then the 400 tasks with replacement within stratum; percentile intervals; one-sided p = share of
  replicates on the wrong side of 0 (directional) or of the margin (equivalence). Also reported: the exact paired
  sign-flip p over seeds (smallest possible 1/32) and the task-only bootstrap (runs fixed, the project convention).
- **Equivalence** (TOST): margin ±0.10 on π_pay and ±0.05 on AUC_100; p = max of the two one-sided p.
- **Family and multiplicity.** Holm at α = 0.05 over the seven confirmatory tests:

| Test | Contrast | Type |
|---|---|---|
| C1 | GRPO, shared: π_pay(high) − π_pay(low), and AUC_100(high) − AUC_100(low) (both must pass) | equivalence (T-a) |
| C2 | std-free, shared: π_pay(high) − π_pay(low) > 0 | directional (T-c) |
| C3 | shared: [std-free(high − low)] − [GRPO(high − low)] on π_pay > 0 | directional (interaction) |
| C4 | shared, high stakes: U(std-free) − U(GRPO) > 0 | directional |
| C5 | independent, high stakes: U(std-free) − U(GRPO) > 0 | directional (T-e) |
| E1 | std-free, high: π_pay(independent) − π_pay(shared) | equivalence (T-d) |
| E2 | high, both laws pooled: π_pay(RLOO) − π_pay(std-free) | equivalence (T-f) |

  (Regret differences between arms on the same tasks equal minus the utility differences, so regret is reported, not
  tested separately.)
- **Decision rule.** A directional test is *supported* iff its Holm-adjusted p < 0.05 **and** the paired difference
  has the predicted sign in at least 4 of 5 seeds. An equivalence test is supported iff its Holm-adjusted p < 0.05
  and every seed's difference lies inside twice the margin. T-b is checked descriptively (GRPO-shared π_pay ≤ 0.10 at
  both stakes in at least 4 of 5 seeds).
- **Replication condition** (descriptive, own Holm family of 2): from `rft_proc`, high stakes, shared:
  std-free π_pay − warm-start π_pay > 0; GRPO π_pay ≤ 0.05.

## 8. Stopping and exclusion rules

1. Gates G-W (§2.3), G-P1 and G-P2 (§4.3) are passed before registration; a failure stops AD-C3 as designed.
2. **Run order is seed-major**: all 12 cells (and the 2 replication cells) of seed 0, then seed 1, … Only complete
   seed blocks are analysed.
3. **Budget or deadline stop.** If fewer than 5 blocks complete, the confirmatory analysis runs on the complete
   blocks with the same rules and "4 of 5" replaced by "all but one of n" (n ≥ 3). With n < 3 blocks, everything is
   descriptive and no confirmatory claim is made.
4. **No interim looks.** c3_test is evaluated only by the final task; no training or development task reads it.
5. **No exclusions.** An infrastructure failure is resumed from the last checkpoint with the same seed; a run that
   diverges (NaN) or whose tool-call validity on c3_test is below 0.80 stays in the analysis and is flagged.
6. Deviations go in dated addenda; the registered file is not edited after the first c3_test output.

## 9. What counts as support or failure, and what follows

| Outcome | Reading | Consequence for the paper |
|---|---|---|
| C1–C5 supported | The trained agent shows Theorem 1's stakes-blindness under shared groups, std-free's stakes sensitivity, and no rescue from independent groups | The language-agent section can claim the signature on a non-degenerate start with seeds; Limitations drop the degenerate-arm and one-law caveats |
| C1 fails (GRPO-shared responds to stakes) | Theorem 1's invariance of the expected update does not survive Adam, clipping, KL and finite steps — if G-P1 passed, the failure lies in optimisation dynamics, not the gradient | **Narrow**: state Theorem 1 as a property of expected first-order updates only; retract any claim that trained GRPO agents are stakes-blind |
| C2 or C3 fails (std-free does not respond to stakes) | Proposition 1's value-following does not show at this budget | **Retract** the mechanistic reading of AD-C1/AD-C2 ("std-free wins because it weighs worlds"); keep their results as empirical |
| C4 fails with C2 holding | std-free reads more but does not earn more (repair quality, over-reading) | **Narrow** the practical recommendation to read behaviour, not utility |
| C5 fails (GRPO-independent ≈ std-free) | Independent worlds do rescue GRPO in the agent | **Retract** "shuffling worlds across attempts is not enough" for language agents (keep it for the exact one-decision model) |
| E1 fails | Proposition 1's assumptions (aliasing, independence, exchangeability) do not hold in the agent | **Narrow** Proposition 1's stated scope |
| E2 fails | RLOO and std-free are not interchangeable here | Drop "(Dr. GRPO, RLOO)" as equivalent recommendations |
| Replication: GRPO from `rft_proc` reads, or std-free does not move | The AD-C1 degeneracy was not the warm start | Revise the AD-C1 interpretation paragraph accordingly |

Failures are reported as failures in the main text, not moved to an appendix.

## 10. Compute estimate (from existing AD logs)

`results/ad/train_state/*.json`, `train_runtime` of the 12 completed 200-step AD runs at c = 0.05 (H200, one GPU):
mean 1.35 h, range 1.20–1.45 h; runs that read about 2.7 times per episode (AWRB) took 1.40 h against 1.22 h for
non-reading GRPO (+15%). AD-C2 evaluations (300 tasks, greedy + 4 samples) took 13–26 s per pass plus model
load. Per C3 run: 1.35 h training + ~0.2 h merge, vLLM start-up and c3_test evaluation ≈ **1.55 GPU-h** (upper
1.9 h if C3 episodes are 15% longer and the slowest AD run is typical).

| Item | Runs | GPU-h (central / upper) |
|---|---|---|
| Pilot (3 frozen policies + C3 warm start) | — | 3.5 / 5 |
| Pools + 3 warm-start candidates (SFT + c3_dev band) | — | 6 / 8 |
| Main factorial | 60 | 93 / 114 |
| Replication condition (`rft_proc`) | 10 | 15.5 / 19 |
| Seed-0 full-gradient alignment (12 cells) | — | 5 / 6 |
| **Tiny Aya total** | 70 | **≈ 123 / 152** |

At the 2-GPU-per-user QOS on sharanga that is ≈ 62 h (≈ 2.6 days) of wall clock without queueing; pending jobs move to
HF Jobs after 3–4 h per the project rule. No money is committed by this draft.

## 11. Second-model replication (Aya Expanse 8B)

- **Model:** `CohereLabs/aya-expanse-8b`, same LoRA, recipe, c, cw3, λ_H, splits and evaluation.
- **Warm start:** the same demonstrations and band rule (§2.3), SFT'd on Aya Expanse 8B; its own pilot G-P1/G-P2.
- **Cells (the most informative, 6 × 3 seeds = 18 runs):** {GRPO, std-free} × shared × {low, high} (the Theorem 1 /
  interaction core: C1–C4) and {GRPO, std-free} × independent × high (Proposition 1 and the no-rescue test: C5, E1).
  RLOO is dropped (predicted ≡ std-free; E2 is tested on Tiny Aya).
- **Analysis:** the same tests with 3 seeds (sign condition: 3 of 3), as a separate Holm family; descriptive if fewer
  than 3 blocks finish.
- **Compute:** ~2.4× the parameters; per run ≈ 3.2 h training + 0.4 h evaluation ≈ 3.6 GPU-h; 18 runs ≈ 65 GPU-h,
  plus warm start (~10) and pilot (~2): **≈ 77 GPU-h**.
- Runs only after the Tiny Aya registration; its own dated addendum registers it before any 8B C3 output.

## 12. Implementation (all new modules; no frozen file edited)

No file listed by any `scripts/freeze_*.py`, `scripts/ad/freeze*.py`, `scripts/ad2/freeze.py` or
`scripts/theory/freeze_*.py` was changed. New:

| File | Content | Default |
|---|---|---|
| `actionproof/adc3/worlds.py` | cw3 prior, H class, stakes transform, `with_world` | λ_H = 1 is the identity |
| `actionproof/adc3/groups.py` | group-law switch `task` / `group` / `independent`, seed-coupled draws | `task` = AD-C1 |
| `actionproof/adc3/rewards.py` | estimator table + RLOO, stakes-aware reward | equals `actionproof/ad/rewards.py` |
| `actionproof/adc3/rollout.py` | the AD rollout loop with the law hook (+ pilot world override) | equals `actionproof/ad/rollout.py` |
| `actionproof/adc3/train.py` | entry point with `--group-law`, `--stakes`, `--lam-h`, `--estimator rloo` | equals `actionproof/ad/train.py` |
| `actionproof/adc3/bayes.py`, `metrics.py` | exact Bayes rule and regret; primary metrics | — |
| `actionproof/adc3/pools.py`, `warm_demos.py` | c3 splits (write-once); warm-start demonstrations | — |
| `scripts/theory/frozen_gradient_pilot.py` | the pilot (`--toy` CPU, `--llm` GPU) | — |
| `scripts/theory/c3_predictions.py` | §5.2 numbers | — |
| `slurm/c3_draft/*`, `slurm/ad_arm_c3.sh`, `slurm/ad_eval_c3.sh` | prepared, not queued | — |
| `tests/adc3/*` | defaults reproduce frozen behaviour; pilot vs exact.py; Bayes flip | — |

`tests/adc3/test_defaults.py` checks, on CPU: the default reward equals the frozen reward for every field and cost
(values and names); `train.build` with default flags yields the frozen reward list, weights and TRL scale for every
AD estimator; the new rollout with law `task` produces byte-identical records, token ids, masks and logprobs to the
frozen rollout on a scripted fake LLM; the laws assign worlds as documented, with prior marginals and seed coupling.

Still to write at registration: `scripts/ad/freeze_c3.py`, `scripts/ad/c3_stats.py` (§7 exactly), the 70 run task
files and the final evaluation/statistics task.

## 13. Open decisions for the author

1. **c = 0.10 instead of AD-C1's 0.05.** Needed for the Bayes flip at P_H = 0.04 (§3). Alternative: keep c = 0.05 and
   lower P_O to ≈ 0.03, which makes faults rarer still (fewer informative groups).
2. **λ_H = 8 and P_H = 0.04.** H groups are ~32 of 800 per run; larger λ_H strengthens std-free's signal but raises
   variance. The pilot (G-P2) can move λ_H to 16 once.
3. **Affine stakes (reads inside H also cost λ_H·c)** keeps Theorem 1 exact. The alternative "loss only" stakes
   (unrepaired H costs more, reads cost c everywhere) is closer to a business story but makes Theorem 1 approximate.
4. **Shared law = fresh world per group (`group`)**, not AD-C1's per-task stored world (`task`). This isolates
   within-group correlation; the AD-C1 construction is still covered by the replication condition only partly (it
   uses `group`). Should the replication use `task`?
5. **RLOO as a full arm (20 runs)** is predicted to duplicate std-free. Replacing it with a world-independent scale
   (e.g. TRL `scale_rewards="batch"`, already in the table as `batchstd`) would test the paper's practical
   recommendation directly at the same cost.
6. **5 seeds** gives a smallest exact paired p of 1/32, so inference leans on the two-level bootstrap. 8 seeds for the
   four shared-law GRPO/std-free cells would cost ≈ 19 GPU-h more.
7. **Equivalence margins** (±0.10 on π_pay, ±0.05 on AUC_100) are judgement calls.
8. **Token normalisation in the pilot.** TRL's `loss_type` in the cluster's AgentTune/TRL version must be read before
   the pilot is interpreted; both normalisations are computed.
9. **Budget:** ≈ 123 GPU-h for Tiny Aya plus ≈ 77 for Aya Expanse 8B; whether both fit the current allocation.
