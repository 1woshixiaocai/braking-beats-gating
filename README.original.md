# Braking Beats Gating — Code and Data

Code, configurations and per-seed result files for the paper

> **Braking Beats Gating: A Multi-Seed Empirical Study of Training-Free Rollout
> Safety Supervisors for Autonomous Driving** (submitted to IEEE SMC 2027)

The repository compares a conflict-type-aware rollout supervisor (RASS) with
plain brake-only supervision on five base planners (IDM, constant throttle, two
MLP behaviour clones, and a PPO reinforcement-learning planner) in MetaDrive
0.4.3, with paired multi-seed statistics.

## Layout

| Path | Content |
|---|---|
| `rass/supervisor.py` | Pure-NumPy supervisor: `none`, `brake_only`, `rass`, `gate_pass`, `aeb` |
| `rass/config.py` | Method matrix, seeds (tuning 0-19, test 20-49, replication 70-99) |
| `rass/policies.py`, `rass/env_utils.py` | MetaDrive policy wrappers and logging |
| `rass/bc.py`, `train_bc.py` | Behaviour-clone training (BC-20, BC-200) |
| `train_rl.py` | PPO RL planner training (Stable-Baselines3) |
| `models/` | Trained weights used in the paper: `bc_mlp.pkl` (BC-20), `bc_large.pkl` (BC-200), `ppo_planner.zip` (PPO, 2.5e5-step checkpoint) |
| `run_experiments.py` | Stages E1/E3/E4/E5/E6 (multi-process, resumable) |
| `run_supplement.py` | Supplementary stages s1-s3 (other planners, brake-only sweeps) |
| `run_planner_eval.py` | Generic evaluator for one planner with chosen supervisors |
| `paper_numbers.py`, `analyze_round3.py` | Recompute every number/CI in the paper |
| `make_figures.py` | Regenerate Figs. 1-3 |
| `results/` | Per-seed CSVs for every reported configuration |
| `tests/test_supervisor.py` | Eleven unit tests for the supervisor logic (no MetaDrive needed) |

## Environment

MetaDrive 0.4.3 requires Python < 3.12.

```bash
conda create -y -n rass python=3.9
conda activate rass
pip install -r requirements.txt
# Optional conservative Python 3.9 lock: pip install -r requirements-lock.txt
# MetaDrive assets (128 MB, not on PyPI):
# download https://github.com/metadriverse/metadrive/releases/download/MetaDrive-0.4.3/assets.zip
# and extract it into <site-packages>/metadrive/ so that metadrive/assets/version.txt reads 0.4.3
```

Headless runs need `xvfb-run -a -s "-screen 0 1280x720x24" python ...`.

## Reproducing the tables

The per-seed CSVs in `results/` are the raw outputs; the numbers in the paper are
recomputed from them with paired bootstrap (10,000 resamples):

```bash
python paper_numbers.py        # tables / CIs -> paper_numbers.json and .md
python analyze_round3.py       # AEB, replication, unseen-topology contrasts
```

The pass-through gate contrasts are printed in a separate section of
`paper_numbers.md` and written under `gate_contrasts` in the JSON; they use a
separate bootstrap stream so the primary numbers stay identical.

Key result folders: `e1` (IDM, CT, BC-20 test), `e4` (BC-20), `s1`/`s2`/`s3`
(brake-only sweeps), `bclarge_test` and `bclarge_val` (BC-200), `ppo_test`
(PPO with all supervisor variants), `ppoval250_val` (PPO checkpoint selection on
validation seeds 50-69), `aeb*_test` (AEB/TTC baseline),
`gateidm_test`/`gatebclarge_test` (pass-through gate variant, 3.5 m and 4.0 m),
`idmx_extra`/`bclargex_extra` (fresh seeds 70-99), `idmnew_test`/`bclargew_test`
(roundabout SOS, T-junction SUS).

To re-run one configuration from scratch, e.g. IDM with brake-only at 3.5 m on
the held-out seeds:

```bash
xvfb-run -a python run_planner_eval.py --base idm --tag idm --split test \
    --supervisors none,brake35,brake40,rass35,rass40,gate35,gate40 --workers 8
```

For a learned planner, pass the bundled weights, e.g. BC-200:

```bash
xvfb-run -a python run_planner_eval.py --base bc --model models/bc_large.pkl \
    --tag bclarge --split test --workers 8
```

PPO planner (54 parallel environments, seeds 100-149; the released weight is the
2.5e5-step checkpoint, selected on validation seeds 50-69 by lowest collision
sum; training ran to 1e6 steps):

```bash
xvfb-run -a python train_rl.py --timesteps 1000000 --envs-per-cell 6 --n-steps 512 \
    --batch-size 512 --save-every 250000 --out models/ppo_ckpt_run.zip --ckpt-dir models/ppo_ckpt
xvfb-run -a python run_planner_eval.py --base ppo --model models/ppo_planner.zip \
    --tag ppo --split test \
    --supervisors none,brake35,brake40,rass35,rass40,aeb,gate35,gate40 --workers 8
```

PPO contrasts are reported separately (`ppo_test_methods`, `ppo_contrasts` in
`paper_numbers.json`) with their own bootstrap stream; they do not enter the
pre-specified four-planner Holm family.

The paper is indexed by tag `smc2027-submission`.

## Licence

MIT (see `LICENSE`). Third-party components keep their own licences; MetaDrive is
distributed under the Apache-2.0 licence.
