"""Rebuild step 5: generation metrics (validity / novelty / diversity / properties)."""
import os, sys, json, argparse
sys.path.insert(0, os.environ.get("COATI_ROOT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vendor", "COATI-LDM")))
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, RDConfig, DataStructs
from rdkit.Chem import AllChem, Descriptors, Crippen, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import wasserstein_distance

RDLogger.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # noqa: E402

ROOT = os.environ.get("HIDA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ART = os.path.join(ROOT, "artifacts")
NOVELTY_CUT = 0.7


def fp(m):
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)


def props(m):
    return {"MW": Descriptors.MolWt(m), "LogP": Crippen.MolLogP(m),
            "TPSA": rdMolDescriptors.CalcTPSA(m), "QED": QED.qed(m),
            "HBD": rdMolDescriptors.CalcNumHBD(m), "HBA": rdMolDescriptors.CalcNumHBA(m),
            "RotB": rdMolDescriptors.CalcNumRotatableBonds(m), "SA": sascorer.calculateScore(m),
            "Scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", required=True)
    args = ap.parse_args()

    tr = pd.read_csv(os.path.join(ART, "train_table.csv"))
    train_mols = [m for m in (Chem.MolFromSmiles(s) for s in tr["canonical"]) if m is not None]
    train_fps = [fp(m) for m in train_mols]
    train_scaf = {MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) for m in train_mols}
    tp = {k: tr[k].values.astype(float) for k in ("MW", "LogP", "TPSA", "QED", "SA")}

    rows = []
    for name in args.sets:
        p = os.path.join(ART, name + ".csv")
        if not os.path.exists(p):
            print("missing", p); continue
        df = pd.read_csv(p)
        mols, canon, skipped = [], [], 0
        for s in df["smiles"].fillna("").tolist():
            try:
                m = Chem.MolFromSmiles(s) if s else None
                if m is None:
                    continue
                can = Chem.MolToSmiles(m, isomericSmiles=False)
                if "." in can or m.GetNumHeavyAtoms() < 3:
                    continue
            except Exception:
                skipped += 1
                continue
            mols.append(m); canon.append(can)
        if skipped:
            print(f"{name}: skipped {skipped} molecules that failed sanitisation", flush=True)
        uniq = sorted(set(canon))
        umols = [Chem.MolFromSmiles(s) for s in uniq]
        ufps = [fp(m) for m in umols]
        maxsim = np.array([max(DataStructs.BulkTanimotoSimilarity(f, train_fps)) for f in ufps])
        sims = []
        for i, f in enumerate(ufps):
            sims.extend(DataStructs.BulkTanimotoSimilarity(f, ufps[i + 1:]))
        pr = [props(m) for m in umols]
        pt = pd.DataFrame(pr)
        lip = float(np.mean([(q["MW"] <= 500 and q["LogP"] <= 5 and q["HBD"] <= 5 and q["HBA"] <= 10) for q in pr]))
        veb = float(np.mean([(q["RotB"] <= 10 and q["TPSA"] <= 140) for q in pr]))
        scaf = set(pt["Scaffold"])
        row = {"set": name, "model": name.split("_")[1] if name.startswith("gen") else name,
               "n_raw": len(df), "n_valid": len(mols), "n_unique": len(uniq),
               "validity": len(mols) / len(df), "uniqueness": len(uniq) / max(1, len(mols)),
               "novelty@0.7": float((maxsim < NOVELTY_CUT).mean()),
               "scaffold_novelty": 1 - len(scaf & train_scaf) / len(scaf) if scaf else float("nan"),
               "n_scaffold": len(scaf),
               "internal_div": 1 - float(np.mean(sims)) if sims else float("nan"),
               "max_tanimoto_mean": float(maxsim.mean()),
               "max_tanimoto_median": float(np.median(maxsim)),
               "lipinski_pass": lip, "veber_pass": veb}
        for k in ("MW", "LogP", "TPSA", "QED", "SA"):
            row[f"{k}_mean"] = float(pt[k].mean())
            row[f"{k}_std"] = float(pt[k].std())
            row[f"{k}_W1_vs_train"] = float(wasserstein_distance(pt[k].values.astype(float), tp[k]))
        rows.append(row)
        print(f"{name}: valid={row['validity']:.3f} uniq={row['n_unique']} "
              f"novelty={row['novelty@0.7']:.3f} maxT={row['max_tanimoto_mean']:.3f} QED={row['QED_mean']:.3f}",
              flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ART, "metrics_all.csv"), index=False, encoding="utf-8-sig")
    print(out[["set", "validity", "novelty@0.7", "max_tanimoto_mean", "QED_mean",
               "lipinski_pass", "internal_div"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
