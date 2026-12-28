# Scripts

These are the working analysis scripts behind the revised manuscript, with absolute local paths
replaced by environment-controlled paths. `HIDA_ROOT` defaults to the repository root. The
directory layout is documented in the root `README.md`.

| File | Purpose |
|---|---|
| `train.py` | Latent diffusion trainer (fixed encoder, retrained NonConvUNet, configurable LR schedule, condition dropout, EMA). |
| `sample.py` | DDPM sampling with CFG (`w`) and constrained SMILES decoding. |
| `evaluate.py` | Validity, in-domain fraction, nearest-neighbour Tanimoto, novelty and scaffold metrics. |
| `stats_mmd.py` | Latent MMD, permutation null, threshold sensitivity, bootstrap and tests. |
| `mmd_arms.py` | MMD for the five sampling arms under the convention used in the manuscript. |
| `1620_check_arms.py` | Sample-count and scaffold-composition audit. |
| `1621_dataset_audit.py` | Dataset integrity/statistics audit (`results/dataset_audit.json`). |
| `1622_new_analyses.py` | Fingerprint–scaffold discordance, random-subset null and unique-scaffold tests. |
| `1623_basis_check.py` | All-valid versus unique-molecule evaluation bases. |
| `1624_sample_singleprop.py` | Samples the cLogP-only or TPSA-only model. |
| `1625_sample_cg_seed.py` | Classifier-guidance sampling at a chosen seed. |
| `1370_sample_qedonly_cd.py` | QED-only conditioning with condition dropout; used for extra-seed sampling. |
| `1629_eval_composition.py` | Unique-molecule evaluation of QED/cLogP/TPSA-only and three-property arms. |
| `1644_extra_seed_eval.py` | CG and QED-only extra-seed stability. |
| `1652_eval_singleprop_seed102.py` | Second-seed evaluation of cLogP-only and TPSA-only at a = 3.0. |
| `1653_l2_unique_trend.py` | Second-library amplitude sweep on the unique-molecule basis and trend test. |

## Implementation notes

- **Algorithm 1** (corrected schedule) corresponds to `train.py` with `--gamma 0.999`, `--epochs 300`, `--batch_size 128`.
- **Algorithm 2** (CFG) corresponds to `sample_cfg` in `sample.py`.
- **Classifier guidance** follows the step used in the CG sampling scripts: gradient of
  `log_softmax(clf(x0))[:, target]` with unit-norm normalisation, added after the DDPM update.
- **MMD** in Section 3.4 corresponds to `mmd_rbf` in `stats_mmd.py` and `mmd_arms.py`.
- The `README.md` at the repository root explains which paths are expected and which external
  COATI-LDM components are not redistributed.
