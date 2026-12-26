# Contact identity and matched braking
Use Python with NumPy and pandas from this folder. No simulation is needed to check the numbers.
1. Run python check.py to rebuild the contact comparison from pairs.csv.
2. Run python brakes/standardize.py and then python brakes/audit.py to reconstruct and independently check mixture estimates. See brakes/estimates.csv for standardized fractions 0.5 and 1.0 (overlap midpoint and upper end) and brakes/parameters.csv for targets and transfer tests.

The 540 Windows replay pairs use the original seeds and settings. Vehicle collision status changed in 28 of 1080 drives. The original runs did not store object IDs. During replay, the first disagreement target was compared with the first contact vehicle by object and ID within each drive. IDs have no meaning across drives. Delay uses 0.1 s decision intervals. One ambiguous multi-contact in the reverse-shift group was left unresolved. All 165 frontal-to-lateral pairs had matching pre-decision inputs and classified vehicle contacts. The paired bootstrap resamples 30 seed clusters with both planners and all maps and densities together, then recomputes the subgroup denominator. This is exploratory. The other-vehicle totals coincide but only nine pairs overlap.

To generate a separate replay use a clean clone, install reproduction/server/study-requirements.txt and the matching MetaDrive assets, set PYTHONHASHSEED=0, and run python run.py 6 fullrun here. Run python audit_pairs.py in that separate clone to generate its pairs.csv. Platform differences may change trajectories.

Mixture probabilities select a threshold once per drive. Compute the ratio of expected brake counts to expected steps. The calibrated comparison fixes probabilities from seeds 360-369 and evaluates on 510-539. The descriptive standardized comparison fits the common share again in each of 20000 paired draws. These comparisons reuse existing runs. No equivalence claim follows from refitting.

## Timing and paired outcomes
Run python sensitivity.py from this folder for the exploratory timing and outcome breakdown. Both time windows use all 165 eligible replay pairs. Delay runs from the first gate disagreement to the end of the first vehicle-contact step (0.1 s resolution). Early means at most 1.2 s. Later events are not conditional hazards. The paired intervals use 20000 whole-seed draws, retaining both planners. See brakes/estimates.csv, standardized fraction 0.5, metric brake_steps for per-drive braking.
