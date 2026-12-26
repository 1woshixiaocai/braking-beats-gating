# Table VI and diagnostic follow-ups

Use Python 3.12 and ../reproduction/requirements.txt for the offline checks. From table_vi run

    python -B same.py verify
    python -B independent.py .
    python -B geometry.py
    python -B ARD_slices.py . analysis
    python -B ARD_burden.py . analysis

The last three commands regenerate analysis/ using NumPy and pandas. No external service or simulator is needed. The first two independently check the post hoc comparison. paired_run/summary.csv contains rates and differences in percentage points. F65/N65 and F100/N100 refer to the search ceilings, not necessarily the selected thresholds. To archive results preserve file bytes. For a new simulator run see README_CN.md and omit paired_run/ from the working copy.

- 510-539: use planner, frozen rule (including threshold), seed, map and density. The lower grid choices are in expanded.json. The wider choices are the collision-first entries in frozen.json. The held.csv file is the Table V test file. We take 1,620 rows from it, reusing IDM Now at 4.5 m across both grids. Combine with paired_run/new.csv (1,350 rows). Hold scenario parameters fixed, not trajectories. Count the same configuration only once. Each contrast uses NOW minus FRONT, then subtract the 6.5 m contrast from the 10 m contrast. Paired seed bootstrap intervals and a separate three-test Holm family are defined in same.py.
- ARD_burden.csv and ARD_grid_change.csv report counts, driving exposure and changes. Timeouts use max_step. ARD_slices.csv and ARD_omit_map.csv report contributions and leave-one-map-out checks. The latter resample 30 whole seeds with the other six cells intact, 20,000 draws, seed 20261226. These are descriptive post hoc checks, not independent confirmation.
- 330-359: geometry.py reads ../reproduction/data/fresh/episodes.csv from the same branch. Match the first logged braking eligibility disagreement with an equality check on the two log prefixes. F is frontal, L lateral. FL reads current then projected. endpoint means the original minimum was at sample 12. For a straight constant-speed ego, keep the logged target and its measured velocity, recalculate the nearest of all 12 future samples, and check whether distance is below 3.5 m and projected absolute bearing is in [45,135) degrees. This cannot reselect among other targets or identify the struck vehicle. Collision indicators are for the original complete drives. The two planners share seeds. Do not treat the pooled counts as independent evidence.
