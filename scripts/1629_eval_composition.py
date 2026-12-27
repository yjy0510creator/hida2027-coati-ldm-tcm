"""Consistent unique-molecule evaluation for single-property models and dose sweep."""
import glob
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


def scaf_of(m):
    # Work on a stereo-stripped copy: includeChirality=False is intended to
    # ignore stereo, and this also avoids an RDKit bad-bond-stereo edge case
    # in MurckoScaffoldSmiles for a few generated molecules.
    mc = Chem.Mol(m)
    Chem.RemoveStereochemistry(mc)
    s = MurckoScaffold.MurckoScaffoldSmiles(mol=mc, includeChirality=False)
    sm = Chem.MolFromSmiles(s) if s else None
    return (s, (sm.GetNumHeavyAtoms() if sm else 0), (sm.GetRingInfo().NumRings() if sm else 0))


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
    srows = [scaf_of(m) for m in mols]
    cyc = [r for r in srows if r[2] > 0]
    tri = sum(r[2] >= 3 for r in cyc) / len(cyc) * 100 if cyc else 0
    med = float(np.median([r[1] for r in cyc])) if cyc else 0
    scafs = {r[0] for r in srows if r[0]}
    ind = [v >= 0.35 for v in mx]
    in_scafs = [r[0] for r, ok in zip(srows, ind) if ok]
    return dict(n=len(mols), ind=round(100 * sum(ind) / len(mols), 1), tri=round(tri, 1),
                med=med, scaffolds=len(scafs), covered=len(scafs & lib_scaf),
                coverage=round(100 * len(scafs & lib_scaf) / 733, 1),
                ind_scaf_in=sum(s in lib_scaf for s in in_scafs),
                ind_scaf_out=sum(s not in lib_scaf for s in in_scafs),
                discordant=round(100 * sum(s not in lib_scaf for s in in_scafs) / max(1, len(in_scafs)), 1))


out = {"qed_only": {}, "clogp_only": {}, "tpsa_only": {}, "three_property": {}}
for key, pattern in [
    ("qed_only", "gen2_qedonlycd_s{scale}_seed101.csv"),
    ("clogp_only", "gen2_clogponlycd_s{scale}_seed101.csv"),
    ("tpsa_only", "gen2_tpsaonlycd_s{scale}_seed101.csv"),
    ("three_property", "gen2_dose_s{scale}_seed101.csv"),
]:
    for scale in ("0.5", "1.0", "3.0"):
        f = os.path.join(ART, pattern.format(scale=scale))
        if os.path.exists(f):
            out[key][scale] = ev(f)
            print(key, scale, out[key][scale], flush=True)
        else:
            print("MISSING", f)
with open(os.path.join(OUT, "composition_unique.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("saved")
