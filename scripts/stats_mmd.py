"""Step 16: quantities demanded by the review - MMD null distribution, threshold sensitivity."""
import os, sys, json
sys.path.insert(0, os.environ.get("COATI_ROOT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vendor", "COATI-LDM")))
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem
from sklearn.metrics import pairwise_distances

RDLogger.DisableLog("rdApp.*")
ROOT = os.environ.get("HIDA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ART = os.path.join(ROOT, "artifacts")
COATI = os.environ.get("COATI_WEIGHTS", os.path.join(ROOT, "vendor", "COATI-LDM", "models", "general_doc.pt"))


def encode_latents(files):
    from coatiLDM.models.coati.io import load_coati2
    torch.set_num_threads(8)
    enc, tok = load_coati2(COATI, device="cpu", force_cpu=True); enc.eval()
    out = {}
    for name, path in files.items():
        smis = []
        for s in pd.read_csv(path)["smiles"].fillna(""):
            m = Chem.MolFromSmiles(s) if s else None
            if m is not None:
                smis.append(Chem.MolToSmiles(m))
        embs = []
        for i in range(0, len(smis), 64):
            tk, _ = tok.batch_smiles(smis[i:i + 64])
            with torch.no_grad():
                embs.append(enc.encode_tokens(tk, tok).numpy())
        out[name] = np.vstack(embs)
    return out


def mmd_rbf(A, B, sigma=None):
    X = np.vstack([A, B]); mu, sd = X.mean(0), X.std(0) + 1e-8
    A2, B2 = (A - mu) / sd, (B - mu) / sd
    d2 = pairwise_distances(A2, B2, squared=True)
    if sigma is None:
        all2 = pairwise_distances(X, X, squared=True)
        sigma = np.median(all2[all2 > 0])
    K = np.exp(-d2 / sigma)
    Kxx = np.exp(-pairwise_distances(A2, A2, squared=True) / sigma)
    Kyy = np.exp(-pairwise_distances(B2, B2, squared=True) / sigma)
    m, n = len(A2), len(B2)
    val = (Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) + (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1)) - 2 * K.mean()
    return float(val), float(sigma)


def main():
    files = {"PRE": "gen2_PRE_s101.csv", "U2": "gen2_U2_s101.csv", "C2": "gen2_C2_s101.csv"}
    files = {k: os.path.join(ART, v) for k, v in files.items()}
    sets = encode_latents(files)
    Z = np.load(os.path.join(ART, "coati_latents.npy"))
    rng = np.random.RandomState(0)
    idx = rng.choice(len(Z), size=400, replace=False)
    ref = Z[idx]

    out = {}
    for k, A in sets.items():
        obs, sigma = mmd_rbf(A, ref)
        # permutation null: pool and re-split
        pool = np.vstack([A, ref])
        null = []
        for _ in range(200):
            perm = rng.permutation(len(pool))
            n1 = len(A)
            a, b = pool[perm[:n1]], pool[perm[n1:]]
            v, _ = mmd_rbf(a, b)
            null.append(v)
        null = np.array(null)
        p = float((null >= obs).mean())
        out[k] = {"mmd": round(obs, 5), "bandwidth_sq": round(sigma, 3),
                  "null_mean": round(float(null.mean()), 5),
                  "null_p95": round(float(np.percentile(null, 95)), 5),
                  "p_value": p}
        print(k, out[k], flush=True)
    json.dump(out, open(os.path.join(ART, "mmd_stats.json"), "w"), indent=2)

    # threshold sensitivity: novelty and in-domain vs cutoffs
    tr = pd.read_csv(os.path.join(ART, "train_table.csv"))
    tf = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
          for m in (Chem.MolFromSmiles(s) for s in tr.canonical) if m is not None]
    sens = {}
    for name in ("PRE", "U2", "C2", "GRU"):
        p = os.path.join(ART, f"gen2_{name}_s1" + ("01" if name != "GRU" else "") + ".csv")
        if not os.path.exists(p):
            p = os.path.join(ART, {"PRE": "gen2_PRE_s101.csv", "U2": "gen2_U2_s101.csv",
                                   "C2": "gen2_C2_s101.csv", "GRU": "gen2_GRU_s7.csv"}[name])
        uniq = []
        for s in pd.read_csv(p)["smiles"].fillna(""):
            m = Chem.MolFromSmiles(s) if s else None
            if m is not None and "." not in Chem.MolToSmiles(m):
                uniq.append(Chem.MolToSmiles(m))
        uniq = sorted(set(uniq))
        fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=2048) for s in uniq]
        mx = np.array([max(DataStructs.BulkTanimotoSimilarity(f, tf)) for f in fps])
        sens[name] = {"novelty": {str(t): round(float((mx < t).mean()), 3) for t in (0.6, 0.7, 0.8)},
                      "in_domain": {str(t): round(float((mx >= t).mean()), 3) for t in (0.3, 0.35, 0.4)}}
        print(name, sens[name], flush=True)
    json.dump(sens, open(os.path.join(ART, "threshold_sensitivity.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
