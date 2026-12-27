"""Evaluate extra seeds for QED-only (a=3.0) and CG (s=0.5) stability."""
import json
import os

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
ROOT = os.environ.get("HIDA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ART = os.path.join(ROOT, "artifacts")
OUT = os.path.join(ROOT, "results")
lib = pd.read_csv(os.path.join(ROOT, "data", "library", "longyao_tierA_2827.csv"))
lib_mols = [Chem.MolFromSmiles(s) for s in lib["canonical"]]
lib_fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in lib_mols]
lib_scaf = {MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) for m in lib_mols}
lib_scaf.discard("")


def ev(path):
    d = pd.read_csv(path)
    seen = {}
    for s in d["smiles"].fillna(""):
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            continue
        can = Chem.MolToSmiles(m, isomericSmiles=False)
        if "." in can or m.GetNumHeavyAtoms() < 3:
            continue
        seen.setdefault(can, m)
    mols = list(seen.values())
    mx = [max(DataStructs.BulkTanimotoSimilarity(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048), lib_fps)) for m in mols]
    scafs, rings = [], []
    for m in mols:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        sm = Chem.MolFromSmiles(sc) if sc else None
        scafs.append(sc)
        rings.append(sm.GetRingInfo().NumRings() if sm else 0)
    cyc = [r for r in rings if r > 0]
    tri = sum(r >= 3 for r in cyc) / len(cyc) * 100 if cyc else 0
    return dict(n=len(mols), ind=round(100 * sum(v >= 0.35 for v in mx) / len(mx), 1),
                tri=round(tri, 1),
                covered=len({s for s in scafs if s} & lib_scaf),
                coverage=round(100 * len({s for s in scafs if s} & lib_scaf) / 733, 1))


groups = {
    "qed_a3": [("101", "gen2_qedonlycd_s3.0_seed101.csv"), ("102", "gen2_qedonlycd_s3.0_seed102.csv"),
               ("103", "gen2_qedonlycd_s3.0_seed103.csv")],
    "cg_s05": [("0", "gen2_CG_s0.5.csv"), ("1", "gen2_CG_s0.5_seed1.csv"), ("2", "gen2_CG_s0.5_seed2.csv")],
}
out = {}
for name, items in groups.items():
    out[name] = {}
    for seed, f in items:
        p = os.path.join(ART, f)
        if os.path.exists(p):
            out[name][seed] = ev(p)
            print(name, seed, out[name][seed], flush=True)
        else:
            print("MISSING", p)
with open(os.path.join(OUT, "seed_stability.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("saved")
