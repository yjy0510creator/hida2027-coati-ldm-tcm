# Data for the HIDA 2027 COATI-LDM study

This folder is the data accompaniment to the manuscript and repository. It contains:

| Path | Content |
|---|---|
| `library/longyao_tierA_2827.csv` | 2,827 curated compounds (SMILES, descriptors, source annotations) |
| `library/longyao_tierA_2827.smi` | canonical SMILES, one per line |
| `generated/` | generated molecules by model, amplitude/scale and seed |
| `models/model_cards.json` | model configurations and training metrics |
| `DATASET.md` | full data sheet: provenance, exclusions, neutralisation, deduplication, missingness, licences, no-split policy |

The processed datasets used by the scripts are in `../artifacts/` (`dataset.pkl`, `dataset_aug.pkl`, `dataset_space2.pkl`), and the numeric outputs are in `../results/`.

## Licences and attribution

- **TCMSP:** ODbL-1.0 (Ru et al., *J. Cheminform.* 2014;6:13).
- **LOTUS:** CC-BY-4.0, credited (Rutz et al., *eLife* 2022;11:e70780).
- **HERB:** academic use (Fang et al., *Nucleic Acids Res.* 2021;49:D1197–D1206).
- **Generated molecules and derived tables:** CC-BY-4.0.
- The 2,827-compound library is a curated derivative of these sources and remains subject to the source terms; it is released for non-commercial academic research with attribution. See `../DATA_LICENSE.md`.

No patient-level or personal data are included. These data are not medical advice.
