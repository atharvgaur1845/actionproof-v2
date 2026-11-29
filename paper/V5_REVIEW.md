# V5 internal hostile review (INTERNAL; not a real review; written by the editor-author's own pass, 2026-11-29)

Scores (1-10): Soundness 6, Clarity 8, Novelty 5, Empirical support 5, Reproducibility 8, Overall 6 (weak accept at a
workshop; borderline at a main venue).

## Strengths
- One crisp, checkable insight (vote over signs vs value) with an exact invariance theorem whose scope is stated.
- Registered predictions throughout; a failed (H6) and an untestable (H7) hypothesis are reported in the main table.
- The degenerate GRPO arm and the p-value floor are disclosed where the numbers appear, not in a footnote.

## Main objections
1. **The language-agent evidence is thin.** AD-C1's GRPO arm never left its warm start, so the "five runs" are one
   outcome; AD-C2 has one run per arm. The paper says this, but a reviewer will still read the LM part as an
   illustration, not a test. Fix: multi-seed AD-C2 and the independent group law (the planned factorial).
2. **Novelty is incremental.** Scale invariance of z-scored rewards is known; the contribution is the per-world
   reading and its consequence for an information action. The related-work section now says this; some reviewers will
   still call it a corollary of known facts.
3. **Single decision.** The exact results cover one aliased decision; multi-step agents get only the invariance.
4. **H6 diagnosis is post hoc**, as is the free-read (P3) explanation. Both are labelled, but they carry interpretive
   weight in the discussion.
5. **Warm-start dependence.** A warm start that rarely reads (0 greedy, 0.189 sampled) may make GRPO's no-read corner easy to stay in; the c = 0
   run argues against pure inertia, but only with one run.
6. **External validity.** One model family, one synthetic simulator, no human-labelled evaluation, no real tool logs.

## Minor
- Table 1 is resized to fit the column; readable but small.
- The submission appendix repeats some main-text facts (required by the hackathon template).
- "Std-free" with DAPO-style token aggregation differs from Dr. GRPO's constant normaliser by a positive scalar per
  step (Appendix B); a reviewer may want this in the main text.

## Integrity check (pass 4)
Every theorem statement is verbatim from v4; every number is registered in claims/claims.yaml and scanned by
scripts/s2_numcheck.py; P6 appears only as "\PSixStatus" (corrected evaluation pending) with the erratum; P4 is
labelled a supervised warm-start result.
