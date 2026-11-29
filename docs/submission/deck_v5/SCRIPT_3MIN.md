# Three-minute script (deck v5)

About 430 words. Slide numbers in brackets; numbers as on the slides (sources in EVIDENCE_MAP.md).

**[1] The question (15 s).** In a text task, rollouts in a GRPO group differ only by sampling. In a tool environment they share much more: every rollout of a task meets the same database and the same silent fault. Two tasks can return the identical "ok" while one payment was written and the other was not. So what does GRPO learn when the group shares a hidden world?

**[2] The decision (25 s).** After a write says ok, the agent can verify at a cost of 0.05. Three worlds: clean, 68 percent; a mild fault that cannot be repaired, 30 percent; a rare fault where checking prevents a loss, 2 percent. Weigh the worlds by their stakes and you get the value: minus 0.010. Count them by sign and you get the vote: minus 0.96. Now make the rare fault a thousand times costlier. The value becomes plus 38.95. The vote does not change.

**[3] The mechanism (35 s).** GRPO subtracts the group mean and divides by the group standard deviation. In a shared-world group that deviation is the world's own scale. After the division, the clean group and the fault group look like mirror images, minus 1.29 and plus 1.29, whatever the stakes. Only signs, weighted by frequency, survive. The std-free estimator, Dr. GRPO, skips the division and keeps the size.

**[4] The theorem (25 s).** Theorem 1: under the shared law and as epsilon goes to zero, GRPO's expected update is unchanged by rescaling or shifting any one world's rewards. Corollary 1: with deterministic rewards per world, the update has the sign of the vote. In the exact worked case, GRPO's update stays at minus 2.961, while std-free's moves from minus 0.015 to plus 57.3.

**[5] Registered analytical test (20 s).** 731 held-out problems. GRPO's decision predicted in 721 of 721 decided cells; it followed the vote in all 77 cells where vote and value disagree. Five of seven predictions held; H6 failed, 53 of 75; H7 was untestable, 3 eligible pairs.

**[6] Trained agent (25 s).** Tiny Aya Global, 3.35B, five runs per estimator, 300 unseen tasks. Std-free: 0.687 to 0.807, plus 0.120, interval 0.088 to 0.153. All five GRPO runs equal the warm start, so the arm is degenerate and p equals 0.016 is the test's floor.

**[7] Cost intervention (20 s).** One run per arm. GRPO read nothing at costs 0.05 and 0.01 and 2.72 times at cost zero; std-free read 1.81, then 2.63. At 0.01 std-free led by 0.113.

**[8] The system (10 s).** Tool says ok, the write may not have happened, the agent decides whether to verify, a verifier reads the final database. Simulator only.

**[9] Limits (15 s).** A scripted reconciliation still beats the learned agent, 0.864 to 0.724; the benchmark has validity limits; one simulator, one model family; not a new optimiser. P6's first evaluation was invalid because of a merge bug, which we disclosed; the corrected re-evaluation, done after seeing the invalid outputs, shows GRPO from the randomised warm start keeping its transfer, with no gain from surface randomisation. After training, IFEval and BFCL scores do not move, and a layer-18 probe decodes the payment state but patching does not show causal use.

**[10] Takeaway (10 s).** The grouping structure of an RL objective can decide which parts of the reward an agent learns to care about. If your groups share a hidden world and checking costs, do not divide by the group's standard deviation.
