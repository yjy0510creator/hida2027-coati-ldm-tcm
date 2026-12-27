# Data sheet — Longyao Tier-A library (2,827 compounds)

This data sheet documents the version of the library used in the HIDA 2027 manuscript
*Adapting a latent diffusion model to a small traditional Chinese medicine compound library:
a two-level data-analysis study of fingerprint fidelity and scaffold diversity*.
All counts below were either recomputed from `library/longyao_tierA_2827.csv` with RDKit
(2026-12-27) or taken from the upstream curation log (`数据集说明_README.md`, 2026-11-17).

## 1. What the dataset is

- A **curated compilation** of compounds from TCMSP, LOTUS and HERB for 12 Gansu herbs,
  not new experimental measurements.
- **Original data**: source database records and SMILES.
- **Derived data**: RDKit-standardised structures, descriptors, CDF-transformed condition
  values, COATI latent vectors, generated molecules, scaffold assignments and summary tables.
- The released library has 2,827 rows. All 2,827 SMILES parse with RDKit, are single-fragment
  and have no duplicate canonical structure. Molecular weight, LogP, TPSA, QED, HBD/HBA,
  rotatable bonds, heavy atoms, synthetic accessibility and Lipinski/Veber flags are
  complete. Missingness elsewhere is explicit: 11 compound names are blank, 441 Murcko
  scaffolds are empty because the molecules are acyclic, and TCMSP-derived OB/DL values
  are available for 1,325 of the 2,827 compounds (1,502 are blank).

## 2. Herb list and species scope

The 12 herbs are *Angelica sinensis*, *Astragalus membranaceus*, *Codonopsis pilosula*,
*Rheum palmatum*, *Glycyrrhiza uralensis*, *Lycium barbarum*, *Ephedra sinica*,
*Gentiana macrophylla*, *Polyporus umbellatus*, *Cynomorium songaricum*,
*Cistanche deserticola* and *Tussilago farfara*.

LOTUS records were restricted to the pharmacopoeial species (strict-species Tier-A);
congeneric species from the broad-genus Tier-B set were excluded. The 12 herbs are a
multi-label membership: a compound may belong to more than one herb, so per-herb counts
sum to more than 2,827.

## 3. Records and curation

| Source | Submitted records | Accepted records | Exclusions (major reasons) |
|---|---:|---:|---|
| TCMSP 2.3 (old site) | 1,339 | 1,338 | 1 too-small structure (ethane, CC) |
| LOTUS | 5,531 | 5,527 | multi-fragment salts/solvents (3), too-small structure (1) |
| HERB | 2,141 | 1,907 | unparsable "Not Available" (128), carbon-count mismatch (71), formula mismatch (9), too small (8), multi-fragment (18) |
| **Total** | **9,011** | **8,772** | |

These submitted/accepted counts are **before** strict-species restriction, cross-source
deduplication and the stereo/protonation merges. In particular, the 5,531 submitted LOTUS
records comprise 1,659 strict-species (Tier-A) and 3,872 broad-genus records; the broad-genus
records are not part of the dataset analysed here. The 8,772 chemically valid records
therefore overstate the records that enter the final Tier-A library.

Validation and exclusion rules (before cross-source deduplication):

1. RDKit-unparsable SMILES or placeholder strings were removed.
2. Structures whose carbon count or molecular formula disagreed with the source
   annotation were removed; HERB contained several name/structure mismatches.
3. Structures with fewer than 3 heavy atoms were removed.
4. Multi-fragment salts or solvent complexes (SMILES containing `.`) were removed.
5. The remaining structures were put in a single-fragment form and matched by
   connectivity, charge and documented protonation state.

**Directional neutralisation** merged neutral/anionic duplicates (carboxylate and
phenolate anions were protonated), while leaving genuinely charged natural products
(cations such as quaternary ammonium/betaine species and 5 anions) in the library.

## 4. Deduplication levels

| Level | Count | Definition |
|---|---:|---|
| Accepted source records | 8,772 | before strict-species restriction and cross-source deduplication |
| Exact stereo + charge InChIKey | 3,267 | stereo or protonation state different = different entry |
| **Principal Tier-A library** | **2,827** | neutralised + conservative stereo merging; used for training and all main evaluations |
| Upstream "skeleton" grouping | 2,304 | `骨架InChIKey` in the upstream CSV (a finer connectivity-level grouping; **not** the Murcko framework count) |
| Murcko frameworks (this paper) | 733 | non-empty Murcko scaffold; 441 compounds are acyclic; 433 scaffolds are singletons |

The reduction from 3,267 to 2,827 (440 records) consists of 15 protonation-state
duplicate groups and 425 stereo-annotation differences merged conservatively. A
stereo-annotated compound was merged with an unannotated record only when exactly one
stereo-annotated form existed in that scaffold group; groups with two or more annotated
stereoisomers were retained. Full merge logs are in the upstream curation folder
(`TierA_质子化态合并日志.json`, `TierA_立体标注合并日志.json`, etc.).

Source overlap in the principal library: 318 compounds in all three sources, 738 in two
and 1,771 in one (verified from the `source_db` column).

## 5. Released library statistics

| Characteristic | Value |
|---|---:|
| Compounds | 2,827 |
| Murcko scaffolds (non-empty) | 733 (433 singletons) |
| Compounds with at least one ring | 2,386 |
| Ring composition (cyclic subset) | mono 17.5%, bi 17.9%, tri+ 64.7% |
| Median molecular weight (quartiles) | 342.3 Da (204.2–458.6) |
| Median TPSA (quartiles) | 69.7 Å² (26.3–136.3) |
| Median QED (quartiles) | 0.451 (0.275–0.575) |
| Median cLogP | 2.71 |
| Lipinski / Veber pass | 57.1% / 69.8% |
| Median nearest-neighbour Tanimoto | 0.793 |
| Compounds with a library neighbour ≥ 0.7 | 61.5% |
| TCMSP-annotated compounds (OB and DL present) | 1,325 |
| High-activity subset (OB ≥ 30%, DL ≥ 0.18) | 231 of the 1,325 annotated |

The OB/DL values come from TCMSP only, so the high-activity subset is not a random subset
of the full library. Within the 1,325 annotated compounds, the 231 high-activity compounds
have median QED 0.487 vs 0.479 and cLogP 4.09 vs 2.83, but also higher median TPSA (69.7 vs
37.3 Å²) and lower synthetic-accessibility score (3.57 vs 3.19; Mann–Whitney two-sided
p < 0.01 for all four). Comparisons against all remaining compounds (including those with
missing OB/DL) are not reported, because the missingness is source-dependent.

## 6. Splits and leakage

- **No held-out compound or scaffold split was used.** All 2,827 compounds (11,132
  augmented SMILES records) were used to train the denoiser; all evaluations are
  distributional against that same library.
- The multi-source subset (1,056 compounds from at least two sources) is part of the
  training library; it is not a held-out validation set.
- A pretraining-overlap audit between the COATI-LDM pretraining corpus and this library
  has **not** been performed; no such claim is made.
- "Novelty" in the manuscript is novelty relative to the training library, not to an
  independent test set.

## 7. Licences and availability

- TCMSP: ODbL-1.0 (Ru et al., *J. Cheminform.* 2014;6:13).
- LOTUS: CC-BY-4.0, credited (Rutz et al., *eLife* 2022;11:e70780).
- HERB: academic use (Fang et al., *Nucleic Acids Res.* 2021;49:D1197–D1206).
- Generated molecules and derived tables: CC-BY-4.0.
- The source records are public; the compiled library and derived files are provided in
  this data package. The full scripts are available from the corresponding author and
  key routines are reproduced in the manuscript's Appendix A.

## 8. What this dataset does not support

It is a chemical library for computational adaptation/evaluation. It does not establish
bioactivity, efficacy, safety or clinical utility; the docking analysis is a ranking
exercise with AutoDock Vina only. See the manuscript's limitations section.
