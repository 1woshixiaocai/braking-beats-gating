# Heading at the first disagreement

## Offline check

From the repository root, use Python 3.12 with NumPy 1.26.4 and pandas 2.2.2. No simulator, model loading, GPU or network access is needed after installing dependencies.

```sh
python -B target_audit/heading/analyze.py
```

The command checks all 165 archived prefixes against [pairs.csv](../pairs.csv), independently integrates the ego rollout in the initial heading frame and checks both gate commands. It writes audit165.csv, groups.csv and shares.csv under output/. It compares all group counts and bootstrap estimates to expected_groups.csv and expected_shares.csv, and exits with an error on mismatch. Run without Python optimization.

## What is counted

Use the planner, map, density and seed to join one record from recover/ to each frontal-to-lateral replay. Step is the zero-based disagreement decision, index is the selected vehicle's position in the simulator array, and hash is the SHA-256 of the simulator inputs through that decision. Vehicle IDs are meaningful only within a drive. Contact class and time to first contact come from the paired logs. Of the 165 replay pairs, 159 also qualified in the original rebuild. The original rebuild had 164 eligible pairs.

Each alert stores the minimizing step, separation (m), current and predicted bearing (degrees), current and predicted sector, initial forward and lateral offsets (m), target forward and lateral velocities and ego speed (m/s). Theta is the predicted change in heading in degrees. Fixed is the predicted line of sight relative to the initial heading. Steer and tau are clipped planner commands. Front and now give the passed command and the computed half-steering/full-brake command.

Within 1.2 seconds of disagreement, the selected vehicle was the first vehicle struck in 45 FRONT drives and 4 NOW drives. Four pairs had this outcome under both gates, 41 under FRONT alone and 120 under neither. In the 41 discordant pairs:

|Check|All eligible pairs passing the check|Discordant pairs passing|
|---|---:|---:|
|Hold reference heading fixed, preserve predicted positions and step|146|34|
|Straight constant-speed ego, retain target velocity, reselect step|69|11|
|Longitudinal surrogate, either sufficient condition|48|9|

These rows overlap. They classify observed contacts and do not estimate the effect of independent changes to braking or steering. All 41 discordant pairs changed both controls. The 34/41 share describes coverage, not predictive enrichment. The 1.1 and 1.3 second windows are sensitivity checks. Differences in groups.csv are NOW minus FRONT in percentage points. The bootstrap resamples 30 seeds jointly over planners and cells in 20,000 draws with NumPy seed 2027. Each subgroup uses its own resampled denominator. Empty draws are excluded and the valid count is recorded.

## Optional simulation replay

For the simulator use a separate Python 3.11 environment, [pinned dependencies](../../reproduction/server/study-requirements.txt) and matching MetaDrive 0.4.3 assets. In a clean clone set PYTHONHASHSEED=0 before starting Python. From the repository root run:

```sh
python -B target_audit/heading/recover.py 0 1
```

Arguments are the zero-based shard index and total number of shards. Use a fresh clone for a new run because existing regenerated records are skipped. The hook stops at the first disagreement, checks the prefix digest and writes to regenerated/. A different platform or simulator can produce different prefixes. Do not substitute unmatched records. This exercise recovers commands, not new episode outcomes. For the underlying contact replay see [the parent audit](../README.md).

In the offline analysis environment check these regenerated inputs with:

```sh
python -B target_audit/heading/analyze.py target_audit/heading/regenerated
```
