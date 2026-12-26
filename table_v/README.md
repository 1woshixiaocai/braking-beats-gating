# Table V and follow-up checks

Use Python 3.12 for offline checks with the dependencies in ../reproduction/requirements.txt. Run from table_v.

    python -B supplement.py verify
    python -B audit_independent.py .
    python -B sensitivity.py . sensitivity

The first two commands recompute frozen choices and paired comparisons, including six Holm-adjusted p values. The third reproduces the exploratory selection frequencies and secondary endpoints. It overwrites the two expected CSVs in sensitivity/. Use a fresh output directory to preserve originals.

runs_extra/summary.csv lists FRONT and NOW in that order. Threshold identifiers are in tenths of a metre. The first three rows minimize collisions. The other three target brake shares. No target pair met the test criterion. An upper_hit flag describes the collision-first arm even when repeated on the target rows. Percentile intervals are pointwise and condition on the chosen settings. Sign flips assume symmetric seed-level differences.

Calibration uses 10 intact seeds (360-369), nine cells each, 5,400 reused episodes and 4,500 new episodes. The selection audit uses 10,000 resamples of the shared coarse grid, excluding 720 PPO refinements. The final test uses 30 other seeds (510-539), 3,240 drives. Secondary intervals use 20,000 paired resamples of intact test seeds. Event frequencies use percentages, step and onset counts are per drive. Smoke runs are excluded.

For simulation only, copy this folder without runs_extra/ to a fresh Linux directory. See README_CN.md and launch.sh for Python 3.10, assets and dependencies. Check model hashes before deserializing trusted checkpoints. The supplied PPO policy is a fixed actor, with no training pipeline. Only the original 2-10 m experiment is run by launch.sh.
