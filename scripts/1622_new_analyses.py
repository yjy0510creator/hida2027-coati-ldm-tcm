"""New analysis-only experiments on released files: fingerprint-scaffold discordance,
sampling-band null for scaffold coverage, scaffold-level sensitivity, baseline metrics."""
import json
import os

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, Crippen, QED
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import mannwhitneyu

RDLogger.DisableLog("rdApp.*")
ROOT = os.environ.get("HIDA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ART = os.path.join(ROOT, "artifacts")
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)

lib = pd.read_csv(os.path.join(ROOT, "data", "library", "longyao_tierA_2827.csv"))
lib_mols = [Chem.MolFromSmiles(s) for s in lib["canonical"]]
lib_fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in lib_mols]
lib_scaf = [MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) for m in lib_mols]
lib_nonempty = sorted({s for s in lib_scaf if s})
lib_scaf_set = set(lib_nonempty)
lib_scaf_index = {s: i for i, s in enumerate(lib_nonempty)}
lib_scaf_ids = np.array([lib_scaf_index.get(s, -1) for s in lib_scaf])
lib_scaf_sizes = np.array([Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in lib_nonempty])

ARMS = {
    "PRE": "gen2_PRE_s101.csv",
    "U2": "gen2_U2_s101.csv",
    "C2": "gen2_C2_s101.csv",
    "CG": "gen2_CG_s0.5.csv",
    "QED-only_a3": "gen2_qedonlycd_s3.0_seed101.csv",
    "GRU": "gen2_GRU_s7.csv",
    "VAE-LDM": "gen2_VAELDM_s0.csv",
}


def load_arm(path):
    df = pd.read_csv(os.path.join(ART, path))
    mols, canon = [], []
    for s in df["smiles"].fillna(""):
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            continue
        can = Chem.MolToSmiles(m, isomericSmiles=False)
        if "." in can or m.GetNumHeavyAtoms() < 3:
            continue
        mols.append(m)
        canon.append(can)
    # unique by non-stereo canonical form, matching 05_evaluate.py
    seen = {}
    for m, c in zip(mols, canon):
        if c not in seen:
            seen[c] = m
    umols = list(seen.values())
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in umols]
    maxsim = np.array([max(DataStructs.BulkTanimotoSimilarity(f, lib_fps)) for f in fps])
    scaf = [MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) for m in umols]
    return {
        "n_raw": len(df), "n_valid": len(mols), "n_unique": len(umols),
        "fps": fps, "mols": umols, "maxsim": maxsim, "scaffolds": scaf,
    }


def random_null(n, b=20000, seed=0):
    rng = np.random.default_rng(seed)
    counts = np.empty(b, dtype=int)
    for i in range(b):
        ids = lib_scaf_ids[rng.choice(len(lib_scaf_ids), size=n, replace=False)]
        counts[i] = len({int(x) for x in ids if x >= 0})
    return counts


def main():
    out = {"library": {"n": int(len(lib)), "n_nonempty_murcko": len(lib_nonempty)},
           "arms": {}}
    null_cache = {}
    for name, path in ARMS.items():
        a = load_arm(path)
        n = a["n_unique"]
        in_dom = a["maxsim"] >= 0.35
        gen_scaf = [s for s in a["scaffolds"]]
        covered = {s for s in gen_scaf if s in lib_scaf_set}
        in_dom_scaf = [s for s, ok in zip(a["scaffolds"], in_dom) if ok]
        discordant = [s for s in in_dom_scaf if s not in lib_scaf_set]
        consistent = [s for s in in_dom_scaf if s in lib_scaf_set]
        # scaffold-level tests: unique generated scaffolds vs unique library scaffolds
        gen_unique_scaf = sorted(set(s for s in gen_scaf if s))
        gen_sizes = np.array([Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in gen_unique_scaf])
        u, p = mannwhitneyu(gen_sizes, lib_scaf_sizes, alternative="two-sided")
        r = 1 - 2 * u / (len(gen_sizes) * len(lib_scaf_sizes))
        if n not in null_cache:
            null_cache[n] = random_null(n)
        nh = null_cache[n]
        out["arms"][name] = {
            "source": path,
            "n_raw": a["n_raw"],
            "n_valid": a["n_valid"],
            "n_unique": n,
            "in_domain_n": int(in_dom.sum()),
            "in_domain_pct": round(float(in_dom.mean() * 100), 1),
            "mean_max_tanimoto": round(float(a["maxsim"].mean()), 3),
            "median_max_tanimoto": round(float(np.median(a["maxsim"])), 3),
            "n_unique_scaffolds": len(set(gen_scaf)),
            "n_library_scaffolds_covered": len(covered),
            "library_coverage_pct": round(len(covered) / len(lib_nonempty) * 100, 1),
            "n_in_domain_with_scaffold_in_library": len(consistent),
            "n_in_domain_with_scaffold_not_in_library": len(discordant),
            "in_domain_scaffold_discordant_pct": round(len(discordant) / max(1, len(in_dom_scaf)) * 100, 1),
            "in_domain_with_library_scaffold_pct": round(len(consistent) / max(1, len(in_dom_scaf)) * 100, 1),
            "scaffold_level_median": int(np.median(gen_sizes)) if len(gen_sizes) else None,
            "scaffold_level_n": len(gen_sizes),
            "scaffold_level_mannwhitney_p": float(p),
            "scaffold_level_rank_biserial": round(float(r), 3),
            "random_null_scaffold_coverage_mean": round(float(nh.mean()), 1),
            "random_null_scaffold_coverage_ci95": [int(np.percentile(nh, 2.5)), int(np.percentile(nh, 97.5))],
            "empirical_p_coverage_below_null": round(float((nh <= len(covered)).mean()), 5),
            "random_null": "20,000 random library subsets of the same n (without replacement)",
        }
        print(name, out["arms"][name], flush=True)
    with open(os.path.join(OUT, "new_analyses.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved", os.path.join(OUT, "new_analyses.json"))


if __name__ == "__main__":
    main()
