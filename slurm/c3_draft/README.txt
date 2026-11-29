AD-C3 task files: PREPARED, NOT SUBMITTED (PREREGISTRATION_AD_C3_DRAFT.md is a draft; nothing here is frozen).
They live outside slurm/tasks/ on purpose so no worker can claim them. To run one, copy it into slurm/tasks/ on the
cluster after the author approves (the pilot needs no registration; every training task needs the AD-C3 freeze).

  2300_c3_pilot.sh        frozen-gradient mechanism pilot on existing frozen policies (runs first; ~2.5 GPU-h)
  2301_c3_pools_ws.sh     writes c3_train/c3_dev/c3_test, builds the three warm-start candidates, dev band (~6 GPU-h)
  2302_c3_pilot_ws.sh     the pilot on the selected C3 warm start (lam_H calibration gate; ~1 GPU-h)
  ../ad_arm_c3.sh         one training run (used by the 70 run tasks, generated at freeze)
  ../ad_eval_c3.sh        sealed c3_test evaluation of one run (final task only, after all training)
