# Analysis outputs (HIDA 2027 revision)

All values here come from real runs on the released data and checkpoints. Paths are relative to the
repository root. The compiled manuscript's main results are in `data/` and `results/`; the raw
working outputs are in `artifacts/`.

## 0. Dataset audit

`scripts/1621_dataset_audit.py` → `dataset_audit.json`.

Recovers the 2,827-compound library statistics (2,827 unique parseable single-fragment SMILES;
733 non-empty Murcko scaffolds; 433 singletons; 2,386 cyclic; ring composition 17.5/17.9/64.7;
median MW 342.3, TPSA 69.7, QED 0.451, cLogP 2.71; 57.1% Lipinski, 69.8% Veber; median nearest-
neighbour Tanimoto 0.793; 61.5% with a neighbour ≥0.7). OB/DL annotations exist for 1,325
TCMSP compounds (231 high-activity). The old high-activity comparison against all other compounds
was not used because OB/DL are TCMSP-only.

## 1. Fingerprint–scaffold discordance, random-subset null, scaffold-level sensitivity

`scripts/1622_new_analyses.py` → `new_analyses.json`.

| Arm | n | in-domain | in-domain without library scaffold | library scaffolds | 20,000 random subsets (mean, 95% interval) |
|---|---:|---:|---:|---:|---:|
| PRE | 275 | 3.6% | 9/10 (90.0%) | 5/733 | 151.7 (138–165) |
| U2 | 275 | 63.3% | 125/174 (71.8%) | 28/733 | 151.7 (138–165) |
| C2 | 291 | 1.7% | 2/5 (40.0%) | 18/733 | 158.4 (145–172) |
| CG | 196 | 54.6% | 64/107 (59.8%) | 28/733 | 116.5 (105–128) |
| QED-only a=3.0 | 174 | 60.9% | 84/106 (79.2%) | 10/733 | 105.8 (95–117) |

Unique-scaffold Mann–Whitney tests vs the 733 library scaffolds: U2 median 17 (library 17;
p = 1.4 × 10⁻⁴, r = 0.18); C2 median 12 (p = 1.0 × 10⁻³⁹, r = 0.59); CG median 14
(p = 1.2 × 10⁻¹⁴, r = 0.41).

## 2. Evaluation-basis check

`scripts/1623_basis_check.py`. The three-property dose files contain no duplicate decodes. The
QED-only files contain duplicates; the manuscript uses unique filtered molecules for QED-only
(n = 278/244/174 at a = 0.5/1.0/3.0), giving tri-cyclic+ 53.7/71.4/85.4% and in-domain
60.4/69.7/60.9%. The previous all-valid values (53.4/70.2/83.7%; 61.3/72.6/64.8%) are superseded.
The projection and second-library controls were also recomputed on the unique basis
(`composition_unique.json`; `l2_unique_trend.json`).

## 3. New single-property models (seed 101)

Training: 300 epochs, batch 128, γ = 0.999, condition dropout 0.1, time_dim 16, seed 0,
`dataset_aug.pkl`, CPU. Final losses 0.07219 (cLogP-only) and 0.07224 (TPSA-only); wall times
3802 s and 3805 s. Model cards are available at `data/models/model_cards.json`.

Sampling: a = 3.0, q = 0.5, seed 101, 300 latents each; evaluation
`scripts/1629_eval_composition.py` → `composition_unique.json`.

| Arm | n | in-domain | tri-cyclic+ | median scaffold | library scaffolds |
|---|---:|---:|---:|---:|---:|
| QED-only | 174 | 60.9% | 85.4% | 17 | 10/733 (1.4%) |
| cLogP-only | 218 | 83.0% | 41.0% | 16 | 18/733 (2.5%) |
| TPSA-only | 270 | 64.4% | 65.6% | 16 | 20/733 (2.7%) |
| three-property dose | 192 | 3.1% | 6.3% | 11 | 12/733 (1.6%) |

## 4. Extra seeds

`scripts/1644_extra_seed_eval.py` → `seed_stability.json`;
`scripts/1652_eval_singleprop_seed102.py` → `singleprop_seed102.json`.

| Arm | seed | n | tri-cyclic+ | in-domain | library scaffolds |
|---|---:|---:|---:|---:|---:|
| QED-only a=3.0 | 102 | 173 | 73.3% | 54.3% | 13/733 |
| CG s=0.5 | 1 | 192 | 57.1% | 54.2% | 25/733 |
| cLogP-only a=3.0 | 102 | 214 | 42.5% | 89.7% | 16/733 |
| TPSA-only a=3.0 | 102 | 272 | 57.4% | 69.1% | 19/733 |

Together with seed 101 (QED-only n = 174, tri 85.4%; cLogP-only n = 218, tri 41.0%; TPSA-only
n = 270, tri 65.6%) and seed 0 for CG (n = 196, tri 52.0%), these replicate the direction of the
single-property and CG results. The paper reports the extra QED-only/CG and cLogP-only/TPSA-only
checks in Section 4.4 and the limitations.

## 5. Second-library unique-basis amplitude sweep

`scripts/1653_l2_unique_trend.py` → `l2_unique_trend.json`. Files are the a = 1.0–5.0 sweep on the
second library (3,575 compounds); all values are on unique filtered molecules.

| Amplitude a | n unique | cyclic | tri-cyclic+ | tri-cyclic+ % |
|---:|---:|---:|---:|---:|
| 1.0 | 283 | 283 | 70 | 24.7 |
| 1.5 | 292 | 292 | 52 | 17.8 |
| 2.0 | 284 | 284 | 27 | 9.5 |
| 3.0 | 277 | 275 | 8 | 2.9 |
| 5.0 | 283 | 283 | 1 | 0.4 |

Cochran–Armitage trend z = −10.75, p < 10⁻¹⁶. The projection controls on the unique basis are in
`composition_unique.json` (projection files are in `artifacts/`): unprojected CFG 4.2%,
property-subspace 61.2%, random-subspace 58.9%, QED-direction 56.3% tri-cyclic+; in-domain
1.7/45.5/50.4/48.7%; median scaffolds 10/15/14/15.

## 6. Baseline summary

`Table 3` in the manuscript; values from `artifacts/metrics_all.csv` and `new_analyses.json`.

| Arm | n | validity | uniqueness | novelty | mean NN | in-domain | library scaffolds |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRU | 600 | 55.5% | 92.5% | 37.0% | 0.791 | 95.1% | 79/733 |
| VAE-LDM | 300 | 22.0% | 100% | 83.3% | 0.460 | 57.6% | 2/733 |
| U2 | 300 | 92.3% | 99.3% | 87.3% | 0.457 | 63.3% | 28/733 |

These are two from-scratch controls plus U2 for reference, not a complete benchmark.

## 7. Compute environment

Analysis runs used an AMD 16-core CPU, Python 3, PyTorch, NumPy, Pandas, SciPy and RDKit.
Training models took 25–110 min per 300-epoch run; sampling and decoding took longer for the
single-property models. The fine-tuned checkpoints and COATI-LDM weights are not redistributed here;
see the root `README.md`, `models/README.md` and `DATA_LICENSE.md`.
