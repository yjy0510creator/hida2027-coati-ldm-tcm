"""Sample a single-property conditional model (cLogP-only or TPSA-only) with CFG."""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.environ.get("HIDA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "vendor", "COATI-LDM"))
ART = os.path.join(ROOT, "artifacts")
COATI = os.environ.get("COATI_WEIGHTS", os.path.join(ROOT, "vendor", "COATI-LDM", "models", "general_doc.pt"))


def build_cond(net, n, q):
    from coatiLDM.data.transforms import embed_scalar
    if net.cond_dim == 0:
        return None
    return embed_scalar(torch.full((n,), q, dtype=torch.float32), embedding_dim=16)


def sample(net, n, cond, scale, steps=1000, seed=101):
    torch.manual_seed(seed)
    np.random.seed(seed)
    sched = net.scheduler
    x = torch.randn(n, net.x_dim)
    null = torch.zeros_like(cond)
    for t_ in reversed(range(steps)):
        T = torch.ones(n, dtype=torch.long) * t_
        with torch.no_grad():
            e_c = net(x, t=T.float(), cond=cond)
            e_u = net(x, t=T.float(), cond=null)
            eps = e_u + scale * (e_c - e_u)
        at, barat = sched.alpha(T), sched.bar_alpha(T)
        z = torch.randn(n, net.x_dim) if t_ > 0 else torch.zeros(n, net.x_dim)
        x = at.pow(-0.5) * (x - ((1 - at) / (1 - barat).sqrt()) * eps) + sched.beta(T).sqrt() * z
    return x.cpu().numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prop", required=True, choices=["clogp", "tpsa"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--scales", default="0.5,1.0,3.0")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--q", type=float, default=0.5)
    args = ap.parse_args()
    tag = args.prop + "onlycd"
    ckpt = os.path.join(ROOT, "models", f"ddpm_C_{args.prop}only_final.pkl")

    from coatiLDM.models.io import load_score_model_from_model_doc
    from coatiLDM.models.coati.io import load_coati2
    from coatiLDM.data.decoding import force_decode_valid_batch_efficient

    net, _, _ = load_score_model_from_model_doc(ckpt, device="cpu")
    print(f"loaded {ckpt} cond_dim={net.cond_dim}", flush=True)
    cond = build_cond(net, args.n, args.q)
    enc, tok = load_coati2(COATI, device="cpu", force_cpu=True)
    enc.eval()
    for s in [float(x) for x in args.scales.split(",")]:
        V = sample(net, args.n, cond, s, seed=args.seed)
        smiles = []
        for i in range(0, len(V), 16):
            out = force_decode_valid_batch_efficient(
                torch.as_tensor(V[i:i + 16]), enc, tok, max_attempts=4, inv_temp=1.2,
                k=100, chiral=True, silent=True)
            smiles.extend(out)
        out_tag = f"{tag}_s{s}_seed{args.seed}"
        np.save(os.path.join(ART, f"lat_gen2_{out_tag}.npy"), V)
        pd.DataFrame({"smiles": smiles, "model": out_tag, "seed": args.seed}).to_csv(
            os.path.join(ART, f"gen2_{out_tag}.csv"), index=False)
        print(f"  saved {out_tag}: {sum(1 for x in smiles if x)} decoded", flush=True)
