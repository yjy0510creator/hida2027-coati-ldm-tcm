"""Sample classifier guidance (L1, QED top-tertile classifier) at a chosen seed."""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.environ.get("HIDA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "vendor", "COATI-LDM"))
ART = os.path.join(ROOT, "artifacts")
MODELS = os.path.join(ROOT, "models")
COATI = os.environ.get("COATI_WEIGHTS", os.path.join(ROOT, "vendor", "COATI-LDM", "models", "general_doc.pt"))


class Clf(nn.Module):
    def __init__(self, dim=512, k=3, hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(),
                                 nn.Linear(hid, k))

    def forward(self, z):
        return self.net(z)


def sample(net, n, scale, seed, steps=1000):
    ck = torch.load(os.path.join(MODELS, "qed_clf.pt"), map_location="cpu", weights_only=False)
    clf = Clf()
    clf.load_state_dict(ck["state"])
    clf.eval()
    mu, sd = torch.as_tensor(ck["mu"]), torch.as_tensor(ck["sd"])
    sched = net.scheduler
    torch.manual_seed(seed)
    np.random.seed(seed)
    x = torch.randn(n, net.x_dim)
    target = torch.full((n,), 2, dtype=torch.long)
    t0 = time.time()
    for t_ in reversed(range(steps)):
        T = torch.ones(n, dtype=torch.long) * t_
        x = x.detach().requires_grad_(True)
        eps = net(x, t=T.float(), cond=None)
        at, barat = sched.alpha(T), sched.bar_alpha(T)
        x0 = (x - (1 - at).sqrt() * eps) / at.sqrt()
        logits = clf((x0 - mu) / sd)
        logp = F.log_softmax(logits, dim=-1)[:, target].sum()
        grad = torch.autograd.grad(logp, x)[0]
        x = x.detach()
        grad = grad / (grad.norm(dim=1, keepdim=True) + 1e-8)
        z = torch.randn(n, net.x_dim) if t_ > 0 else torch.zeros(n, net.x_dim)
        x = at.pow(-0.5) * (x - ((1 - at) / (1 - barat).sqrt()) * eps) + sched.beta(T).sqrt() * z
        x = x + scale * (1 - barat).sqrt() * grad
    print(f"sampled {n} in {time.time()-t0:.0f}s", flush=True)
    return x.detach().numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    from coatiLDM.models.io import load_score_model_from_model_doc
    from coatiLDM.models.coati.io import load_coati2
    from coatiLDM.data.decoding import force_decode_valid_batch_efficient

    ckpt = os.path.join(MODELS, "ddpm_U_v2_final.pkl")
    net, _, _ = load_score_model_from_model_doc(ckpt, device="cpu")
    V = sample(net, args.n, args.scale, args.seed)
    enc, tok = load_coati2(COATI, device="cpu", force_cpu=True)
    enc.eval()
    smiles = []
    for i in range(0, len(V), 16):
        out = force_decode_valid_batch_efficient(
            torch.as_tensor(V[i:i + 16]), enc, tok, max_attempts=4, inv_temp=1.2,
            k=100, chiral=True, silent=True)
        smiles.extend(out)
    tag = f"CG_s{args.scale}_seed{args.seed}"
    np.save(os.path.join(ART, f"lat_gen2_{tag}.npy"), V)
    pd.DataFrame({"smiles": smiles, "model": "CG", "seed": args.seed, "cfg_w": 0.0}).to_csv(
        os.path.join(ART, f"gen2_{tag}.csv"), index=False)
    print(f"saved {tag}: {sum(1 for x in smiles if x)} decoded", flush=True)
