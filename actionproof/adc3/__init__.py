"""AD-C3 (PREREGISTRATION_AD_C3_DRAFT.md): hidden-world stakes and group construction.

New modules only: nothing under actionproof/ad or actionproof/theory is edited (those files are hashed by the AD-D1,
AD-C1, AD-C2, D2, D3 and TH1 freeze scripts). Every switch defaults to the AD-C1/AD-C2 behaviour.

  worlds.py   cw3 world prior (rare high-impact fault class H), stakes transform, per-rollout world sampling
  groups.py   group law switch: task (default; AD-C1), group (fresh shared world per group), independent
  rewards.py  estimator table with RLOO, stakes-aware reward (defaults reproduce actionproof.ad.rewards)
  rollout.py  the AD rollout loop with a group-law hook (default reproduces actionproof.ad.rollout)
  train.py    training entry point with --group-law / --stakes / --estimator rloo
  bayes.py    exact Bayes-optimal verify rule under a known world prior and stakes; regret
  metrics.py  primary C3 metrics from evaluation records (prior-reweighted for the stratified test split)
  pools.py    c3 pools (train, dev, stratified test); written only at registration
  warm_demos.py  per-write Bernoulli(q) verification demonstrations for the non-degenerate warm start
"""
