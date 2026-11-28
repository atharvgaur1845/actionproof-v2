# P6 addendum 3: seed 2 moves to HF Jobs H200

Written 2026-11-29 (the commit time is authoritative), after addendum 2 (commit `3ab39ce`). The seed-0 and seed-1 HF
jobs have finished and uploaded their outputs, but no P6 result file has been opened or analysed; only file names and
exit codes were read. Seed 2 has not started.

Seed 2 (both arms) was queued on one cluster A100 as job 474791 at 01:31 IST and is still pending on priority more than
two hours later, so it is not expected to finish before the 17:29 IST cutoff. That job is cancelled. Seed 2 runs instead
exactly as seeds 0 and 1 did under addendum 1: one HF Jobs H200 per arm, 150-minute timeout, the unchanged launcher
`scripts/p6_hf_launch_a1.sh can_s2 surf_s2`, and the unchanged task files `2300_p6_{can,surf}_s2` and
`2310_p6_eval_{can,surf}_s2`. Added cost: two H200 jobs, at most $25.

Consequences: all three seeds now run on the same platform and GPU type (HF H200), which removes the platform split of
addendum 2. Hypotheses, splits, recipe, statistics and the cutoff rule are unchanged. No seed-0/1 result is quoted
before the registered analysis (`2320_p6_stats`) has run on all three seeds.
