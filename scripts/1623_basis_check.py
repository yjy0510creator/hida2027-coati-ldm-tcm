"""Check unique-vs-all-valid evaluation basis for secondary analyses."""
import glob
import os

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
ROOT = os.environ.get("HIDA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ART = os.path.join(ROOT, "artifacts")
lib = pd.read_csv(os.path.join(ROOT, "data", "library", "longyao_tierA_2827.csv"))
lib_mols = [Chem.MolFromSmiles(s) for s in lib["canonical"]]
lib_fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in lib_mols]


def scaf_of(m):
    s = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    sm = Chem.MolFromSmiles(s) if s else None
    return (sm.GetNumHeavyAtoms() if sm else 0), (sm.GetRingInfo().NumRings() if sm else 0)


def eval_file(f, unique):
    d = pd.read_csv(f)
    chosen = {}
    for s in d["smiles"].fillna(""):
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            continue
        can = Chem.MolToSmiles(m, isomericSmiles=False)
        if "." in can or m.GetNumHeavyAtoms() < 3:
            continue
        if unique:
            chosen.setdefault(can, m)
        else:
            chosen[len(chosen)] = m
    mols = list(chosen.values())
    if not mols:
        return dict(n=0)
    mx = [max(DataStructs.BulkTanimotoSimilarity(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048), lib_fps)) for m in mols]
    rings = [scaf_of(m) for m in mols]
    cyc = [r for r in rings if r[1] > 0]
    tri = sum(r[1] >= 3 for r in cyc) / len(cyc) * 100 if cyc else 0
    med = np.median([r[0] for r in cyc]) if cyc else 0
    return dict(n=len(mols), indom=round(sum(v >= 0.35 for v in mx) / len(mx) * 100, 1),
                tri=round(tri, 1), med=med)


for pat in ["gen2_qedonlycd_s*.csv", "gen2_dose_s*.csv"]:
    print("==", pat, "==")
    for f in sorted(glob.glob(os.path.join(ART, pat))):
        u = eval_file(f, True)
        a = eval_file(f, False)
        print(os.path.basename(f), "unique", u, "allvalid", a)
