"""Audit sample counts and scaffold composition for selected arms (real files only)."""
import glob
import os

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
ROOT = os.environ.get("HIDA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ART = os.path.join(ROOT, "artifacts")


def stats(path):
    d = pd.read_csv(path)
    smis, valid = [], []
    for s in d["smiles"].fillna(""):
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is not None:
            smis.append(Chem.MolToSmiles(m))
            valid.append(m)
    uniq = set(smis)
    ring = [m for m in valid if m.GetRingInfo().NumRings() > 0]
    tri = (sum(1 for m in ring if m.GetRingInfo().NumRings() >= 3) / len(ring) * 100) if ring else float("nan")
    scaf = {MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in valid}
    return dict(rows=len(d), valid=len(valid), unique_valid=len(uniq), ring=len(ring),
                tri=round(tri, 1), n_scaffolds=len(scaf))


print("== library ==")
lib = pd.read_csv(os.path.join(ROOT, "data", "library", "longyao_tierA_2827.csv"))
print("library rows", len(lib))
print(lib.columns.tolist())
print("== sample arms ==")
for pat in ["gen2_U2_s10*.csv", "gen2_C2_s10*.csv", "gen2_PRE_s101.csv", "gen2_CG_s*.csv",
            "gen2_qedonly*seed101.csv", "gen2_GRU_s7.csv", "gen2_VAELDM_s0.csv"]:
    for f in sorted(glob.glob(os.path.join(ART, pat))):
        st = stats(f)
        print(os.path.basename(f), st)
print("== latent shapes ==")
for pat in ["lat_gen2_U2_s10*.npy", "lat_gen2_C2_s10*.npy", "lat_gen2_CG_s*.npy",
            "lat_gen2_qedonly*seed101.npy", "lat_gen2_PRE_s101.npy"]:
    for f in sorted(glob.glob(os.path.join(ART, pat))):
        print(os.path.basename(f), np.load(f).shape)
