# New experiments for the HIDA 2027 revision

All files here are derived from real runs on the released data/checkpoints. Nothing in this folder is a plan presented as a result.

## 0. Dataset audit

Script: `scripts/1621_dataset_audit.py`  
Output: `dataset_audit.json`

Recovers the released 2,827-compound library statistics (2,827 unique parseable single-fragment SMILES; 318/738/1,771 source split; 733 non-empty Murcko scaffolds; 433 singletons; 2,386 cyclic; ring composition 17.5/17.9/64.7; median MW 342.3, TPSA 69.7, QED 0.451, cLogP 2.71; 57.1% Lipinski, 69.8% Veber; median NN 0.793; 61.5% with a neighbour ≥0.7). It also records that OB/DL exist for only 1,325 TCMSP-annotated compounds (231 high-activity). The old high-activity comparison against all 2,596 non-high compounds was not used because OB/DL are TCMSP-only.

Full curation notes: `data_package/DATASET.md`.

## 1. Fingerprint–scaffold discordance, random-subset null, scaffold-level sensitivity

Script: `scripts/1622_new_analyses.py`  
Output: `new_analyses.json`

Key results (unique filtered molecules; in-domain = max Morgan Tanimoto ≥ 0.35):

| Arm | n | in-domain | in-domain w/o library scaffold | scaffolds covered | 20,000 random subsets of same n (mean, 95% interval) |
|---|---:|---:|---:|---:|---:|
| PRE | 275 | 3.6% | 9/10 (90.0%) | 5/733 (0.7%) | 151.7 (138–165) |
| U2 | 275 | 63.3% | 125/174 (71.8%) | 28/733 (3.8%) | 151.7 (138–165) |
| C2 | 291 | 1.7% | 2/5 (40.0%) | 18/733 (2.5%) | 158.4 (145–172) |
| CG | 196 | 54.6% | 64/107 (59.8%) | 28/733 (3.8%) | 116.5 (105–128) |
| QED-only a=3.0 | 174 | 60.9% | 84/106 (79.2%) | 10/733 (1.4%) | 105.8 (95–117) |

Random subsets were drawn without replacement from the 2,827 library compounds; counts are unique non-empty library scaffolds represented. All observed coverages were below every one of the 20,000 random draws.

Unique-scaffold (not molecule-level) Mann–Whitney tests vs the 733 library scaffolds:
- U2 median 17 (library 17): p = 1.4 × 10⁻⁴, rank-biserial r = 0.18.
- C2 median 12: p = 1.0 × 10⁻³⁹, r = 0.59.
- CG median 14: p = 1.2 × 10⁻¹⁴, r = 0.41.
Thus the molecule-level U2 median of 15.5 partly reflects scaffold recurrence; the U2 scaffold-level median is equal to the library, while CFG/CG remain lower.

## 2. Evaluation-basis check

Script: `scripts/1623_basis_check.py`  
The three-property dose files contain no duplicate decodes, so all-valid = unique there. The QED-only files contain many duplicate decodes; the manuscript now uses unique molecules consistently for QED-only (n = 278/244/174 at a = 0.5/1.0/3.0), giving tri-cyclic+ 53.7/71.4/85.4% and in-domain 60.4/69.7/60.9%. The previous all-valid values (53.4/70.2/83.7%; 61.3/72.6/64.8%) are superseded. Fig. 3 was regenerated.

## 3. New single-property models

Started 2026-12-27 21:12 (Asia/Shanghai), two concurrent CPU jobs, seed 0, 300 epochs, batch 128, gamma 0.999, condition dropout 0.1, time_dim 16, data `dataset_aug.pkl`:

```powershell
python scripts\03_train.py --mode C --epochs 300 --batch_size 128 --gamma 0.999 `
  --cond_dropout 0.1 --data dataset_aug.pkl --tag clogponly --seed 0 --time_dim 16 `
  --fields cdfd_logp --ckpt_every 100
python scripts\03_train.py --mode C --epochs 300 --batch_size 128 --gamma 0.999 `
  --cond_dropout 0.1 --data dataset_aug.pkl --tag tpsaonly --seed 0 --time_dim 16 `
  --fields cdfd_tpsa --ckpt_every 100
```

Logs: `logs/train_clogponly.log`, `logs/train_tpsaonly.log`.  
Final models: `models/ddpm_C_clogponly_final.pkl`, `models/ddpm_C_tpsaonly_final.pkl`. Both completed 2026-12-27 22:16; wall time 3802 s and 3805 s; final epoch losses 0.07219 and 0.07224; checkpoints at epochs 100 and 200 are retained.

Sampling (run): `scripts/1624_sample_singleprop.py` at a = 3.0, q = 0.5, seed 101, 300 latents; evaluation: `scripts/1629_eval_composition.py` → `composition_unique.json`.

Result (unique molecules; a = 3.0, seed 101):

| Arm | n | in-domain | tri-cyclic+ | median scaffold | library scaffolds covered |
|---|---:|---:|---:|---:|---:|
| QED-only | 174 | 60.9% | 85.4% | 17 | 10/733 (1.4%) |
| cLogP-only | 218 | 83.0% | 41.0% | 16 | 18/733 (2.5%) |
| TPSA-only | 270 | 64.4% | 65.6% | 16 | 20/733 (2.7%) |
| three-property dose | 192 | 3.1% | 6.3% | 11 | 12/733 (1.6%) |

`1629_eval_composition.py` now strips stereo on a copy before Murcko-scaffold generation; this avoids an RDKit bad-bond-stereo edge case found in the TPSA-only generated set and does not change the QED/three-property values.

## 4. Extra seeds (CG and QED-only)

Scripts and outputs: `scripts/1370_sample_qedonly_cd.py` seed 102; `scripts/1625_sample_cg_seed.py` seed 1; evaluation `scripts/1644_extra_seed_eval.py` → `seed_stability.json`.

| Arm | seeds | n | tri-cyclic+ | in-domain | library scaffolds covered |
|---|---|---:|---:|---:|---:|
| QED-only a=3.0 | 101 | 174 | 85.4% | 60.9% | 10/733 |
| QED-only a=3.0 | 102 | 173 | 73.3% | 54.3% | 13/733 |
| CG s=0.5 | 0 | 196 | 52.0% | 54.6% | 28/733 |
| CG s=0.5 | 1 | 192 | 57.1% | 54.2% | 25/733 |

The paper's Section 4.4 includes a short stability sentence; the Limitations now state two sampling seeds for QED-only/CG, three for U2/C2, and one for the other arms.

## 5. Baseline summary

The revised Section 3.2 summarises the two from-scratch baselines: character-level GRU (55.5% decode validity, 37.0% novelty, mean nearest-neighbour Tanimoto 0.791) and VAE-LDM (22.0% validity). These are not a full benchmark; they are used only to motivate freezing the encoder/decoder. `new_analyses.json` additionally records their fingerprint in-domain fractions (GRU 95.1%, VAE-LDM 57.6%) and scaffold coverage (GRU 79/733, VAE-LDM 2/733).

## 6. Manuscript page constraint

Adding the new results overflowed to 9 pages. To return to 8 pages we removed (i) the optional docking/candidate-screening subsection and its three references, (ii) the robustness-control figure (Figure 4), and (iii) the second code listing (Listing A2). The projection and second-library results remain in Section 4.4 text; the training-step code remains in Appendix A; Algorithms 1–2 carry the guidance updates.
