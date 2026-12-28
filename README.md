# HIDA 2027 — COATI-LDM TCM adaptation

Code, curated data and reproducibility artifacts for the manuscript:

**“Adapting a latent diffusion model to a small traditional Chinese medicine compound library: a two-level data-analysis study of fingerprint fidelity and scaffold diversity”**

Jiayi Yang (ORCID 0009-0008-3964-0255) and Weiwei Han\* (ORCID 0009-0001-6845-6691)  
School of Medical Information Engineering, Gansu University of Chinese Medicine  
HIDA 2027 submission (paper ID RZ63QVDWID)

- Repository: <https://github.com/yjy0510creator/hida2027-coati-ldm-tcm>
- Contact: Jiayi Yang; corresponding author Weiwei Han (hww@gsszy.edu.cn)

## What this repository contains

| Path | Content |
|---|---|
| `data/library/longyao_tierA_2827.csv` | Curated 2,827-compound Gansu herbal library (structures, descriptors, source annotations) |
| `data/library/longyao_tierA_2827.smi` | Canonical SMILES, one per line |
| `data/generated/` | Sampled molecules for the main arms and single-property models |
| `data/DATASET.md` | Data sheet: source records, exclusions, neutralisation, deduplication, missingness, licences and split policy |
| `data/models/model_cards.json` | Training configuration and metrics for the denoisers |
| `artifacts/` | Processed datasets, generated CSVs and analysis JSONs from the working study |
| `scripts/` | Training, sampling, evaluation and statistical-analysis scripts |
| `results/` | Analysis outputs used in the manuscript |
| `figures/` | Publication figures; see the mapping note below |

The working study used COATI-LDM (COATI encoder/decoder, DDPM, CFG and CG) as published. This repository **does not redistribute the COATI-LDM package or its pretrained checkpoint**, because the upstream release did not contain a separate licence file. Obtain COATI-LDM from its original authors, then set `COATI_ROOT`, `COATI_WEIGHTS` and `COATI_DIFFUSER` if needed. Fine-tuned denoiser checkpoints are available from the corresponding author on reasonable request.

**Figure mapping:** the revised manuscript’s Figures 1–3 are `figures/fig2_scaffold.png` → Figure 1, `figures/fig3_composition.png` → Figure 2, and `figures/fig4_robustness.png` → Figure 3. `figures/fig1_loss.png` is retained from an earlier manuscript version and is not a final-version figure.

## Data and licences

- **Source data:** TCMSP (ODbL-1.0; Ru et al., *J. Cheminform.* 2014), LOTUS (CC-BY-4.0; Rutz et al., *eLife* 2022) and HERB (academic use; Fang et al., *Nucleic Acids Res.* 2021).
- **Generated molecules and derived tables:** CC-BY-4.0.
- The curated library is a derivative of those sources and remains subject to the source terms; it is provided for non-commercial academic research with attribution. See [`data/DATASET.md`](data/DATASET.md) and [`DATA_LICENSE.md`](DATA_LICENSE.md). If you reuse the library, cite the three source papers and the HIDA manuscript.
- No patient-level or personal data are included.

This is a research data/code release, not medical advice.

## Code and environment

Python 3, PyTorch, NumPy, Pandas, SciPy, RDKit, and COATI-LDM (external). See `requirements.txt`. The scripts were developed on a 16-core CPU; no GPU is required.

All scripts resolve paths from `HIDA_ROOT` (default: the repository root) and expect this layout:

```
artifacts/      # processed datasets, generated CSVs, analysis JSONs
data/           # curated library + generated CSVs + DATASET.md
models/         # model_cards.json (checkpoints not included)
results/        # analysis outputs
scripts/
```

Set `HIDA_ROOT` if you run from another directory. For COATI-dependent scripts, set `COATI_ROOT` (path to the COATI-LDM checkout), `COATI_WEIGHTS` (general_doc.pt) and, if needed, `COATI_DIFFUSER` (general_coati_diffuser.pt).

Example entry points for the analyses that need no COATI package:

```bash
python scripts/1621_dataset_audit.py
python scripts/1622_new_analyses.py
python scripts/1623_basis_check.py
python scripts/1629_eval_composition.py
python scripts/1644_extra_seed_eval.py
python scripts/1652_eval_singleprop_seed102.py
python scripts/1653_l2_unique_trend.py
```

Training and sampling require COATI-LDM and a checkpoint:

```bash
python scripts/train.py --mode C --epochs 300 --batch_size 128 --gamma 0.999 \
  --cond_dropout 0.1 --time_dim 16 --seed 0 --tag my_model
python scripts/sample.py --model C2 --ckpt models/ddpm_C_v2_final.pkl \
  --n 300 --w 2.0 --out my_sample --seed 101
python scripts/1624_sample_singleprop.py --prop clogp --n 300 --scales 3.0 --seed 101
```

The scripts were working study code and use some fixed filenames produced during the analysis; adapt `ART_DIR`, `MODELS_DIR`, `--ckpt`, `--data` and file names as necessary. The paper's exact headline values are in `results/` and `data/`; `results/README.md` records the analysis steps, sample sizes and final metrics.

## Reproducibility status

- Data curation, source counts, missingness and deduplication are documented in `data/DATASET.md`.
- Evaluation is on unique filtered molecules for the main tables and the composition analyses; the projection/second-library robustness controls were recomputed on the same unique basis (see `results/composition_unique.json`, `results/l2_unique_trend.json`, `results/composition_unique.json`).
- Limitations: no held-out compound/scaffold split; no pretraining-overlap audit; single encoder; no wet-laboratory validation; some arms have one sampling seed (QED-only and CG have two; U2/C2 have three; cLogP-only and TPSA-only have two after the revision). The manuscript states these limitations.

## Citation

If you use this repository, please cite:

> Yang J, Han W. Adapting a latent diffusion model to a small traditional Chinese medicine compound library: a two-level data-analysis study of fingerprint fidelity and scaffold diversity. HIDA 2027 submission (paper ID RZ63QVDWID).

A machine-readable citation file is in [`CITATION.cff`](CITATION.cff). The manuscript is under review; a DOI/preprint record will be added when available. To archive a version of this repository with a DOI, follow `PUBLISHING.md` (Zenodo–GitHub integration).

## Licence

- Code: MIT (`LICENSE`).
- Generated molecules, derived tables and documentation: CC-BY-4.0, subject to the source-data terms in `DATA_LICENSE.md` / `data/DATASET.md`.
