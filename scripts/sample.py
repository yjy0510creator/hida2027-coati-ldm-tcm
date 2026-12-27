"""Rebuild step 4: sampling (DDPM, optional CFG) + chunked SMILES decoding."""
import os, sys, time, argparse
sys.path.insert(0, os.environ.get("COATI_ROOT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vendor", "COATI-LDM")))
import numpy as np
import pandas as pd
import torch

ROOT = os.environ.get("HIDA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ART = os.environ.get("ART_DIR", os.path.join(ROOT, "artifacts"))
MODELS = os.environ.get("MODELS_DIR", os.path.join(ROOT, "models"))
COATI = os.environ.get("COATI_WEIGHTS", os.path.join(ROOT, "vendor", "COATI-LDM", "models", "general_doc.pt"))
PRE = os.environ.get("COATI_DIFFUSER", os.path.join(ROOT, "vendor", "COATI-LDM", "models", "general_coati_diffuser.pt"))
PATHS = {"U2": os.path.join(MODELS, "ddpm_U_v2_final.pkl"),
         "C2": os.path.join(MODELS, "ddpm_C_v2_final.pkl"),
         "U_n500s0": os.path.join(MODELS, "ddpm_U_n500s0_final.pkl"),
         "U_n500s1": os.path.join(MODELS, "ddpm_U_n500s1_final.pkl"),
         "U_n1000s0": os.path.join(MODELS, "ddpm_U_n1000s0_final.pkl"),
         "U_n1000s1": os.path.join(MODELS, "ddpm_U_n1000s1_final.pkl"),
         "U_s3": os.path.join(MODELS, "ddpm_U_s3_final.pkl"),
         "C_s3": os.path.join(MODELS, "ddpm_C_s3_final.pkl"),
         "U_s1": os.path.join(MODELS, "ddpm_U_s1_final.pkl"),
         "U_s2": os.path.join(MODELS, "ddpm_U_s2_final.pkl"),
         "C_s1": os.path.join(MODELS, "ddpm_C_s1_final.pkl"),
         "C_s2": os.path.join(MODELS, "ddpm_C_s2_final.pkl"),
         "U1": os.path.join(MODELS, "ddpm_U_v1_final.pkl"),
         "C1": os.path.join(MODELS, "ddpm_C_v1_final.pkl"),
         "U_lr": os.path.join(MODELS, "ddpm_U_lr_final.pkl"),
         "U_aug": os.path.join(MODELS, "ddpm_U_aug_final.pkl"),
         "PRE": PRE}


def build_cond(net, n, q):
    from coatiLDM.data.transforms import embed_scalar
    if net.cond_dim == 0:
        return None
    return torch.cat([embed_scalar(torch.full((n,), v, dtype=torch.float32), embedding_dim=16)
                      for v in (q["qed"], q["logp"], q["tpsa"])], -1)


def sample_cfg(net, n, cond, w, steps=1000):
    sched = net.scheduler
    x = torch.randn(n, net.x_dim)
    null = torch.zeros_like(cond) if cond is not None else None
    for t_ in reversed(range(steps)):
        T = torch.ones(n, dtype=torch.long) * t_
        z = torch.randn(n, net.x_dim) if t_ > 0 else torch.zeros(n, net.x_dim)
        with torch.no_grad():
            if cond is None:
                eps = net(x, t=T.float(), cond=None)
            elif w > 0:
                eps = (1.0 + w) * net(x, t=T.float(), cond=cond) - w * net(x, t=T.float(), cond=null)
            else:
                eps = net(x, t=T.float(), cond=cond)
        at, barat = sched.alpha(T), sched.bar_alpha(T)
        noise_factor = (1.0 - at) / ((1.0 - barat).sqrt())
        x = at.pow(-0.5) * (x - noise_factor * eps) + sched.beta(T).sqrt() * z
    return x.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--w", type=float, default=0.0)
    ap.add_argument("--qed_q", type=float, default=0.5)
    ap.add_argument("--logp_q", type=float, default=0.5)
    ap.add_argument("--tpsa_q", type=float, default=0.5)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--attempts", type=int, default=4)
    ap.add_argument("--latents", default="")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("NTHREADS", "6")))
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    from coatiLDM.models.io import load_score_model_from_model_doc
    ck_path = args.ckpt or PATHS.get(args.model) or os.path.join(MODELS, f"ddpm_{args.model}_final.pkl")
    net, _, _ = load_score_model_from_model_doc(ck_path, device="cpu")
    print(f"loaded {os.path.basename(ck_path)} cond_dim={net.cond_dim}", flush=True)

    q = {"qed": args.qed_q, "logp": args.logp_q, "tpsa": args.tpsa_q}
    if args.latents:
        V = torch.from_numpy(np.load(args.latents).astype(np.float32))
    else:
        cond = build_cond(net, args.n, q)
        t0 = time.time()
        V = sample_cfg(net, args.n, cond, args.w) if cond is not None else \
            sample_cfg(net, args.n, None, 0.0)
        print(f"sampled {args.n} in {time.time()-t0:.0f}s", flush=True)
        np.save(os.path.join(ART, f"lat_{args.out}.npy"), V.cpu().numpy())

    from coatiLDM.data.decoding import force_decode_valid_batch_efficient
    from coatiLDM.models.coati.io import load_coati2
    enc, tok = load_coati2(COATI, device="cpu", force_cpu=True); enc.eval()

    p = os.path.join(ART, args.out + ".csv")
    done = 0
    if args.resume and os.path.exists(p):
        done = len(pd.read_csv(p))
        print(f"resuming at {done}/{len(V)}", flush=True)
    smiles, t0 = [], time.time()
    for i in range(done - done % args.chunk, len(V), args.chunk):
        out = force_decode_valid_batch_efficient(
            V[i:i + args.chunk], enc, tok, max_attempts=args.attempts, inv_temp=1.2,
            k=args.k, chiral=True, silent=True)
        block = pd.DataFrame({"smiles": out, "model": args.model, "seed": args.seed,
                              "cfg_w": args.w, "qed_q": args.qed_q, "logp_q": args.logp_q,
                              "tpsa_q": args.tpsa_q})
        block.to_csv(p, mode="a", header=not os.path.exists(p), index=False, encoding="utf-8-sig")
        smiles += out
        print(f"  decoded {i + len(out)}/{len(V)} {time.time()-t0:.0f}s", flush=True)

    df = pd.read_csv(p)
    print(f"wrote {p} rows={len(df)} nonempty={(df.smiles.fillna('')!='').sum()}", flush=True)


if __name__ == "__main__":
    main()
