"""Recompute MMD for all five Table-2 arms using the exact mmd_stats.json convention."""
import os
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = os.environ.get("HIDA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ART = os.path.join(ROOT, "artifacts")
sys.path.insert(0, os.path.join(ROOT, "vendor", "COATI-LDM"))
torch.set_num_threads(8)

from coatiLDM.models.coati.io import load_coati2  # noqa: E402

enc, tok = load_coati2(os.environ.get("COATI_WEIGHTS", os.path.join(ROOT, "vendor", "COATI-LDM", "models", "general_doc.pt")), device="cpu", force_cpu=True)
enc.eval()
Z = np.load(os.path.join(ART, "coati_latents.npy"))
rng = np.random.RandomState(0)
ref = Z[rng.choice(len(Z), size=400, replace=False)]


def encode_smiles(smis):
    out = []
    for i in range(0, len(smis), 64):
        tk, _ = tok.batch_smiles(smis[i:i + 64])
        with torch.no_grad():
            out.append(enc.encode_tokens(tk, tok).numpy())
    return np.vstack(out)


def mmd_rbf(A, B):
    from sklearn.metrics import pairwise_distances
    X = np.vstack([A, B])
    mu, sd = X.mean(0), X.std(0) + 1e-8
    A2, B2 = (A - mu) / sd, (B - mu) / sd
    Xraw = np.vstack([A, B])
    all2 = pairwise_distances(Xraw, Xraw, squared=True)
    sigma = np.median(all2[all2 > 0])
    d2 = pairwise_distances(A2, B2, squared=True)
    K = np.exp(-d2 / sigma)
    Kxx = np.exp(-pairwise_distances(A2, A2, squared=True) / sigma)
    Kyy = np.exp(-pairwise_distances(B2, B2, squared=True) / sigma)
    m, n = len(A2), len(B2)
    return float((Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) + (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1)) - 2 * K.mean())


FILES = [("未微调", "gen2_PRE_s101.csv"), ("无条件", "gen2_U2_s101.csv"),
         ("CFG（w = 2）", "gen2_C2_s101.csv"), ("CG（s = 0.3）", "gen2_CG_s0.3.csv"),
         ("CG（s = 0.5）", "gen2_CG_s0.5.csv")]
for label, f in FILES:
    smis = []
    for s in pd.read_csv(os.path.join(ART, f))["smiles"].fillna(""):
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None:
            smis.append(Chem.MolToSmiles(m))
    A = encode_smiles(smis)
    print(f"{label}  n={len(A)}  MMD={mmd_rbf(A, ref):.4f}", flush=True)
