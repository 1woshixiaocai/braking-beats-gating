# When a Vehicle Ahead Looks Lateral at Closest Approach

Reproducibility branch for Jiawei Li and Gang He. The original project remains in the repository root. See [the original README](README.original.md) for historical context. The earlier PPO training script mentioned there was not included in revision 6193717. This release evaluates fixed weights. It does not retrain PPO.

## Heading and first contact

[Reproduce the heading analysis](target_audit/heading/) from 165 paired prefixes. The offline check uses the archived contact table and recomputes the seed bootstrap.

## Contact identity and braking

See [target_audit](target_audit/) for replay pairs, object matching, paired uncertainty and brake-share sensitivity.

## Table VI and geometry diagnostics

See [table_vi](table_vi/README.md) for paired grid comparisons, the fresh-environment geometry check, mobility and map sensitivity.

## Table V and calibration sensitivity

See [table_v](table_v/README.md) for the independent follow-up data, scripts, verification commands and exploratory checks. The earlier pipeline below covers Tables I-IV and Figures 1-3.

## Offline analysis

From the branch root, use Python 3.12 in a clean environment. The dependencies are needed only once. Running the analysis requires no network, GPU, simulator, pickle loading or user account.

```sh
cd reproduction
python -m pip install -r requirements.txt
python -B reproduce.py
```

The runner verifies the frozen files, regenerates tables from episode flags, compares all five numeric fragments with the submission and renders three plots in paper/. The stored fragments are regression checks only. All reported confidence intervals are pointwise. Plot appearance may vary with fonts.

| Manuscript item | Output under reproduction/ | Source |
|---|---|---|
| Table I | paper/controlled.tex | data/core |
| Table II | paper/paired_tests.tex and effects.tex | core, validation and fair |
| Table III | paper/tuned.tex | fair/tune.csv and test.csv |
| Table IV | paper/extension.tex | extension/extra.csv and held.csv |
| Figs. 1–3 | paper/geometry.pdf, angles.pdf and calibration.pdf | analytic example, bearing logs and seven-point calibration |

## Reading the evidence

The 46,170 executions include repeated conditions. Each comparison uses complete seed clusters, never the nominal execution count as independent sample size. The archive also includes 4,050 older records and separate smoke checks excluded from the new estimates.

- Original study (17,820 runs). Seeds 300–329 cover the controlled experiment and exploratory checks. Seeds 330–359 cover the follow-up and paired environment rebuild. The two readings in Fig. 2 come from the same vehicle in one Front frame. Some reused environments diverged before the first alert. The fresh runs investigate this issue.
- Seven-point study (17,280). Calibration used seeds 360–369 and test used 400–429. The collision-first rule minimizes vehicle crashes, then the crash/departure union, then maximizes arrivals, minimizes brake share and minimizes distance threshold. Budget selection first minimizes excess over 1%. The target may be infeasible. The code name mpc denotes Search, a three-action rollout comparator.
- Expansion (11,070). The ten-point grid reuses the initial seven thresholds and adds 5.5, 6.0 and 6.5 m. Both parameter sets are evaluated on 450–479. Lag uses the last supervisor state and current planner action, with the current state on the first step. Identical settings share observations. Selection frequencies are descriptive, conditional on the ten calibration seeds.
- analysis/results, fair/contrasts.csv, extension/paired.csv and extension/stability.csv contain the diagnostics. V is a vehicle collision flag, U is the union of any crash and road departure. B counts supervisor brake commands per 100 steps. Multiplicity adjustment applies separately within each defined family. Conditions beyond the specified primary tests are exploratory.
- Scope is MetaDrive 0.4.3 with fixed checkpoints. The supplied weights and code follow the [original licence](LICENSE). Never deserialize untrusted model files.

## Optional simulation on Linux

Use a separate working copy with Python 3.10. These commands can take substantial time and may download assets. Run sequentially in reproduction/server. No rerun is required for the offline checks.

```sh
export PYTHON=python3.10 WORKERS=16 PYTHONHASHSEED=0
bash launch.sh smoke
bash launch.sh core
bash launch.sh junction
bash launch.sh burden
.venv/bin/python bearing.py
.venv/bin/python validate_gate.py
WORKERS=6 .venv/bin/python fresh.py
cp ../fair/fair.py ../extension/extension.py .
.venv/bin/python fair.py
.venv/bin/python extension.py
```

The last two scripts use 18 workers. Output goes to runs/. Use fresh stage directories. Keep new runs separate from the frozen checksums. Earlier software and asset versions may affect reproducibility. The PPO actor in server/actor.npz was derived from models/ppo_planner.zip in the repository root. To inspect conversion, copy fair/export.py and that zip to a separate directory and run export.py using PyTorch 2.7.1. The conversion checks 500 synthetic inputs. No original PPO training pipeline is claimed.

