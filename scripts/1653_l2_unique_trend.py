"""Second-library amplitude sweep on the unique-molecule basis, with trend test."""
import json
import os

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import norm

RDLogger.DisableLog("rdApp.*")
ROOT = os.environ.get("HIDA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ART = os.path.join(ROOT, "artifacts")
OUT = os.path.join(ROOT, "results")
FILES = [("1.0", "gen2_C_sp2s1.csv"), ("1.5", "gen2_CFGw0.5_sp2s1.csv"),
         ("2.0", "gen2_CFGw1_sp2s1.csv"), ("3.0", "gen2_CFGw2_sp2s1.csv"),
         ("5.0", "gen2_CFGw4_sp2s1.csv")]
rows = []
for scale, f in FILES:
    p = os.path.join(ART, f)
    if not os.path.exists(p):
        print("MISSING", p, flush=True)
        continue
    d = pd.read_csv(p)
    seen = {}
    for s in d["smiles"].fillna(""):
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            continue
        can = Chem.MolToSmiles(m, isomericSmiles=False)
        if "." in can or m.GetNumHeavyAtoms() < 3:
            continue
        seen.setdefault(can, m)
    cyc = 0
    tri = 0
    for m in seen.values():
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
        sm = Chem.MolFromSmiles(sc) if sc else None
        if sm is None:
            continue
        r = sm.GetRingInfo().NumRings()
        if r == 0:
            continue
        cyc += 1
        tri += (r >= 3)
    pct = 100 * tri / cyc if cyc else 0
    rows.append({"scale": float(scale), "n_unique": len(seen), "cyclic": cyc,
                 "tri_cyclic_plus": tri, "pct": round(pct, 1)})
    print(scale, len(seen), cyc, tri, round(pct, 1), flush=True)

df = pd.DataFrame(rows).sort_values("scale")
if len(df) == 5:
    scores = df["scale"].rank().values
    n = df["cyclic"].values
    x = df["tri_cyclic_plus"].values
    pbar = x.sum() / n.sum()
    num = np.sum(scores * (x - n * pbar))
    den = np.sqrt(pbar * (1 - pbar) * np.sum(n * (scores - np.average(scores, weights=n)) ** 2))
    z = float(num / den)
    pval = float(2 * (1 - norm.cdf(abs(z))))
    df_out = {"arms": rows, "z": z, "p": pval}
else:
    df_out = {"arms": rows, "z": None, "p": None}
print(df_out, flush=True)
with open(os.path.join(OUT, "l2_unique_trend.json"), "w", encoding="utf-8") as fh:
    json.dump(df_out, fh, ensure_ascii=False, indent=2)
print("saved")
