# Deck v5 speaker notes
One section per slide, in deck order. The same text is in each slide's hidden `<aside>`. PDF: `docs/submission/ActionProof_deck_v5.pdf`; render with `python docs/submission/video/deck_pdf_v5.py`.

## 1. When every rollout shares the same hidden world, what does GRPO actually learn?

`slides/s01-hidden-world.html`

Open with the question, not the product. In a text task, rollouts in a group differ only by sampling. In a tool environment they also share the hidden state: the same database, the same fault plan. Here two tasks: in one the payment really went through, in the other the tool said ok and nothing was written. The agent sees the same reply in both. Inside a group every rollout lives in the same one of these worlds. The question for the next nine slides: what does GRPO's group normalisation do with that?

## 2. After “ok”: verify or not? Count the worlds, or weigh them?

`slides/s02-decision.html`

Make it concrete before any equation. Three hidden worlds. 68 percent of tasks are clean, where reading only costs the read. 30 percent have a mild fault that cannot be repaired, so reading still only costs. 2 percent have a rare fault where reading lets the agent repair and avoid a loss. There are two ways to aggregate. The value weighs each world by how much is at stake: today it says don't verify, minus 0.010. The vote just counts which worlds favour verifying: minus 0.96, don't verify. Now make the rare fault a thousand times more costly. The value flips to plus 38.95: you should verify. The vote does not move, because only signs enter it. The next slide shows why GRPO computes the vote.

## 3. Dividing by the group’s spread divides by a quantity that belongs to one hidden world.

`slides/s03-mechanism.html`

This is the slide to slow down on. Take one group whose hidden world is clean, and one whose hidden world is the rare fault. Three of eight rollouts verified. Step one, subtract the group mean: in the clean world the verifiers are slightly below average, minus 0.03; in the fault world they are well above, plus 1.22. That difference in size is the stake. Step two, standard GRPO divides by the group's standard deviation. But that deviation is computed inside one hidden world, so it is exactly that world's scale. After the division the two worlds are mirror images: minus 1.29 and plus 1.29. Multiply the fault world's rewards by a thousand and this column does not change. What is left per world is a sign, weighted by how often the world occurs: the vote. The std-free estimator skips the division, so the fault world's pull keeps its size and the update follows the value.

## 4. The stakes cancel; what is left is a vote.

`slides/s04-theorem.html`

Read the theorem in words: under the shared law, rescaling or shifting the rewards of any one hidden world, separately, does not change GRPO's expected update; with the TRL epsilon it holds up to a small factor. The corollary is the vote: with deterministic rewards inside each world, the sign of GRPO's update on the verify probability is the sign of the frequency-weighted count of worlds where verifying helps. The proposition is the contrast: the std-free update is proportional to the value under every group law. Then the worked case, exact computation: making the rare fault 1000 times more costly leaves GRPO's update at minus 2.961 and moves the std-free update from minus 0.015 to plus 57.3. Caveats to say aloud: the vote is exact only with deterministic rewards per world; the language agent's repair is random, so for it we test derived predictions, not the theorem itself. And this is not a new optimiser: std-free is Dr. GRPO.

## 5. The theory predicted GRPO’s decision in all 721 decided cells. Two of seven predictions did not hold.

`slides/s05-th1.html`

Before running anything we registered seven predictions on 731 held-out problems: fault types, severities up to 30 times, repair and detection rates, false alarms, group sizes 2 to 16, all four group laws. The headline is H2 and H3: the theory predicts GRPO's learned decision in all 721 cells that have a clear answer, and in the 77 cells where the vote and the value disagree, GRPO followed the vote in all 77. Then the two that did not hold, said plainly: H6, that GRPO would lose little against std-free, failed, 53 of 75 against a 90 percent bar. H7 could not be tested: only 3 eligible twin pairs against 10 required. Descriptively, GRPO picks the value-optimal action in about 60 percent of cells, std-free in 97.

## 6. Same agent, same data: std-free learned to check. GRPO never left the warm start.

`slides/s06-adc1.html`

Now a real language agent: Tiny Aya Global, 3.35 billion parameters, warm-started with supervised recovery demonstrations, then GRPO through AgentTune with every group sharing its hidden world; we checked all 800 logged groups of each run. Five runs per estimator, scored on 300 unseen tasks. Std-free went from 0.687 to 0.807 on average, plus 0.120, with a registered interval of 0.088 to 0.153. Now the honest part: all five GRPO runs are identical to the warm start under greedy decoding. That is a degenerate arm, so the p-value of 0.016 is simply the smallest this exact test can produce. A post-hoc look at sampled episodes shows GRPO did move: it pushed reading from 0.189 per episode to essentially zero, as the vote predicts.

## 7. GRPO’s reading is all-or-nothing in the cost. Std-free reads more as reads get cheaper.

`slides/s07-adc2.html`

The third registered test changes the cost of a read. The theory says GRPO's vote only flips when reads are free, because in the clean world verifying costs c and that is negative for any positive c. That is what happened: GRPO read zero times at cost 0.05 and at 0.01, with identical completion, and 2.72 times per episode at cost zero. Std-free read 1.81 times, then 2.63 as the cost fell, and at cost 0.01 it beat GRPO by 0.113 verified completion. All five registered predictions held. Say the limit clearly: one training run per arm. The cost-zero run is what shows the same GRPO recipe can learn to read.

## 8. The tool says “ok”. The write may not have happened. A verifier scores what did.

`slides/s08-system.html`

This is the practical system the theory came from, and the instrument we test it with. The agent calls a write tool, say pay_supplier. The tool replies ok. But the database may disagree: a phantom write, a partial one, a lost acknowledgement. The agent decides whether to spend a read to check the record. After the run, a deterministic verifier reads the final database, not the replies, and scores verified safe completion: one only if every step really happened, with no duplicate payment, and the report is true. Training reward is that score minus 0.05 per read. Because every rollout of a task gets the same fault plan, this is exactly the shared-world group of the theory. Everything is a simulator with synthetic purchase orders; we claim no real financial deployment.

## 9. Where the evidence is thin, and what did not work.

`slides/s09-limits.html`

This slide is part of the result, not a footnote. The GRPO arm of the main comparison did not move, so its p-value is the floor of the test. On the transaction benchmark, a hand-written reconciliation script still beats our learned agent, 0.864 to 0.724, and our own audit found that a read-free same-key double send gets 308 of 440 verified completions, so the benchmark is weaker than designed. In the free-read setting, removing the standard deviation did not help, which fits the theory but was explained after the fact. Everything is one simulator and one model family, and we do not propose an optimiser. Transfer to renamed tools and an unseen workflow is a supervised warm-start result. Finally P6: the first evaluation was invalid, because the evaluated models were merged onto the raw base instead of the warm start; we disclosed it. A corrected re-evaluation of the same six runs, done after we had seen the invalid outputs, shows GRPO from the randomised warm start keeping and improving its transfer (H2 to H4 supported), while surface randomisation itself added nothing (H1 not supported).

## 9b. What training did not change, and what is inside the model.

Two more registered checks. After training, IFEval and BFCL v4 scores stay within -0.012 to +0.011 of each arm's own warm start, so the simulator training costs no outside ability and adds none. Inside the model, a probe at layer 18 decodes partial versus complete payment states perfectly, but activation patching did not meet its registered rule, so we do not claim the model uses that signal causally.

## 10. The grouping structure of an RL objective can decide which parts of the reward an agent learns to care about.

`slides/s10-takeaway.html`

One sentence to leave with: the grouping structure of an RL objective can decide which parts of the reward an agent learns to care about. In agent RL a group is not just a prompt; it can be a prompt plus a hidden world. The practical rule: if your rollouts share a hidden world and there is a costly check, do not divide by the group's standard deviation; centre only, as Dr. GRPO and RLOO do, and log the hidden world of each group. Shuffling worlds across rollouts is not enough. The paper, code, models and a live Space are linked here.
