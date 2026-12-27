"""Audit the 2,827-compound Tier-A library using the released CSV and RDKit."""
import json
import os

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
ROOT = os.environ.get("HIDA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV = os.path.join(ROOT, "data", "library", "longyao_tierA_2827.csv")
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(CSV)
mols, smis = [], []
for s in d["canonical"]:
    m = Chem.MolFromSmiles(s)
    mols.append(m)
    if m is not None:
        smis.append(Chem.MolToSmiles(m))
valid = [m for m in mols if m is not None]
ring_counts = [m.GetRingInfo().NumRings() for m in valid]
cyclic = [n for n in ring_counts if n > 0]
scaf = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in valid]
vc = pd.Series([s for s in scaf if s]).value_counts()

out = {
    "n_rows": int(len(d)),
    "n_unique_canonical_smiles": int(len(set(smis))),
    "n_rdkit_parseable": int(len(valid)),
    "n_multi_fragment": int(sum("." in s for s in smis)),
    "source_db": {k: int(v) for k, v in d["source_db"].value_counts().items()},
    "n_three_source": int((d["source_db"] == "TCMSP+LOTUS+HERB").sum()),
    "n_two_source": int(d["source_db"].isin(["TCMSP+HERB", "LOTUS+HERB", "TCMSP+LOTUS"]).sum()),
    "n_single_source": int(d["source_db"].isin(["TCMSP", "LOTUS", "HERB"]).sum()),
    "n_murcko_scaffolds": int(len(vc)),
    "n_singleton_scaffolds": int((vc == 1).sum()),
    "n_acyclic_compounds": int(sum(not s for s in scaf)),
    "scaffold_to_molecule": round(len(vc) / len(d), 4),
    "n_cyclic": int(len(cyclic)),
    "ring_composition": {
        "mono": round(sum(n == 1 for n in cyclic) / len(cyclic) * 100, 2),
        "bi": round(sum(n == 2 for n in cyclic) / len(cyclic) * 100, 2),
        "tri_plus": round(sum(n >= 3 for n in cyclic) / len(cyclic) * 100, 2),
    },
    "median_MW": round(float(d["MW"].median()), 2),
    "median_TPSA": round(float(d["TPSA"].median()), 2),
    "median_QED": round(float(d["QED"].median()), 3),
    "median_LogP": round(float(d["LogP"].median()), 2),
    "MW_quartiles": [round(float(x), 2) for x in d["MW"].quantile([0.25, 0.5, 0.75])],
    "TPSA_quartiles": [round(float(x), 2) for x in d["TPSA"].quantile([0.25, 0.5, 0.75])],
    "QED_quartiles": [round(float(x), 3) for x in d["QED"].quantile([0.25, 0.5, 0.75])],
    "lipinski_pass_pct": round(float(d["Lipinski_pass"].mean() * 100), 1),
    "veber_pass_pct": round(float(d["Veber_pass"].mean() * 100), 1),
    "herb_membership": {},
}
# per-herb membership (multi-label)
for h in sorted({x for s in d["herb"].fillna("") for x in str(s).split("|") if x}):
    out["herb_membership"][h] = int(sum(h in str(s).split("|") for s in d["herb"].fillna("")))

# NN Tanimoto on 2,048-bit Morgan fingerprints (radius 2)
fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in valid]
nn = np.zeros(len(fps))
for i, fp in enumerate(fps):
    sims = DataStructs.BulkTanimotoSimilarity(fp, fps)
    sims[i] = -1
    nn[i] = max(sims)
out["median_NN_Tanimoto"] = round(float(np.median(nn)), 3)
out["pct_at_least_one_neighbour_gt_0.7"] = round(float((nn > 0.7).mean() * 100), 1)

# high-activity subset comparison (as documented: OB>=30 & DL>=0.18)
if "OB" in d and "DL" in d:
    hi = d[(d["OB"] >= 30) & (d["DL"] >= 0.18)]
    out["n_high_activity_ob30_dl018"] = int(len(hi))
    out["high_activity_median_QED"] = round(float(hi["QED"].median()), 3)
    out["rest_median_QED"] = round(float(d.loc[~d.index.isin(hi.index), "QED"].median()), 3)
    out["high_activity_median_LogP"] = round(float(hi["LogP"].median()), 2)
    out["rest_median_LogP"] = round(float(d.loc[~d.index.isin(hi.index), "LogP"].median()), 2)

with open(os.path.join(OUT, "dataset_audit.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=2))
