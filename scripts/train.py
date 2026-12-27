"""Rebuild step 3: latent diffusion trainer (configurable schedule, condition dropout, checkpoints)."""
import os, re, sys, json, time, argparse, random, pickle
sys.path.insert(0, os.environ.get("COATI_ROOT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vendor", "COATI-LDM")))
import numpy as np
import torch
from torch.utils.data.datapipes.iter import IterableWrapper

ROOT = os.environ.get("HIDA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ART = os.environ.get("ART_DIR", os.path.join(ROOT, "artifacts"))
MODELS = os.environ.get("MODELS_DIR", os.path.join(ROOT, "models"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["U", "C"], required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--cond_dropout", type=float, default=0.0)
    ap.add_argument("--data", default="dataset_aug.pkl")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--ckpt_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", default=None)
    ap.add_argument("--time_dim", type=int, default=16)
    ap.add_argument("--fields", default="cdfd_qed,cdfd_logp,cdfd_tpsa")
    args_cli = ap.parse_args()

    torch.manual_seed(args_cli.seed); random.seed(args_cli.seed); np.random.seed(args_cli.seed)
    torch.set_num_threads(int(os.environ.get("NTHREADS", "7")))

    from coatiLDM.models.score_models.non_conv_unet import NonConvUNet
    from coatiLDM.models.diffusion_models.schedulers import DDPMScheduler
    from coatiLDM.models.diffusion_models.ddpm_lightweight import DDPMScoreNetTrainer
    from coatiLDM.data.transforms import xform_basic
    from coatiLDM.common.ema import ExponentialMovingAverage

    ds = pickle.load(open(os.path.join(ART, args_cli.data), "rb"))
    records, cdfs = ds["train"], ds.get("cond_cdfs")
    fields = [f.strip() for f in args_cli.fields.split(",") if f.strip()] if args_cli.mode == "C" else []
    pipe = (IterableWrapper(records, deepcopy=False).shuffle()
            .batch(args_cli.batch_size)
            .collate(lambda b: xform_basic(b, x_field="emb_smiles", scalar_cond_fields=fields,
                                           cond_emb_dim=16, device="cpu")))
    first = next(iter(pipe))
    x_dim = first["samples"].shape[-1]
    cond_dim = 0 if first["cond_vector"] is None else first["cond_vector"].shape[-1]
    print(f"records {len(records)} x_dim {x_dim} cond_dim {cond_dim}", flush=True)

    sched = DDPMScheduler(schedule="linear", timesteps=1000, beta_start=1e-4, beta_end=0.02)
    params = {"x_dim": x_dim, "cond_dim": cond_dim, "time_max": 1000,
              "time_dim": args_cli.time_dim,
              "dropout": 0.0, "scheduler": sched, "bias": False, "use_weight_norm": True}
    net = NonConvUNet(**params)
    if args_cli.init:
        blob = pickle.load(open(args_cli.init, "rb"))
        src = blob["model"]
        tgt = net.state_dict()
        moved, skipped = {}, []
        for k, v in src.items():
            if k in tgt and tuple(tgt[k].shape) == tuple(v.shape):
                moved[k] = v
            else:
                skipped.append(k)
        tgt.update(moved)
        net.load_state_dict(tgt)
        print(f"warm start: {len(moved)} tensors / {sum(v.numel() for v in moved.values())/1e6:.2f}M, skipped {len(skipped)}", flush=True)
    trainer = DDPMScoreNetTrainer(net).to("cpu")
    print(f"params {sum(p.numel() for p in net.parameters())/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(trainer.parameters(), lr=2e-4, weight_decay=1e-4)
    ema = ExponentialMovingAverage(trainer.parameters(), decay=0.996)
    lr_sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=args_cli.gamma)

    train_args = vars(args_cli).copy()
    train_args.update({"x_dim": x_dim, "cond_dim": cond_dim, "score_model": "non_conv_unet",
                       "diff_type": "ddpm", "scalar_cond_fields": fields})

    def save(tag_suffix=""):
        with ema.average_parameters():
            state = {k: v.clone() for k, v in trainer.score_net.state_dict().items()}
        doc = {"model": state, "norm_summary": cdfs, "score_model_params": params,
               "train_args": train_args}
        out = os.path.join(MODELS, f"ddpm_{args_cli.mode}_{args_cli.tag}{tag_suffix}_final.pkl")
        with open(out, "wb") as f:
            f.write(pickle.dumps(doc))
        return out

    start_epoch = 0
    if args_cli.resume:
        import glob as _glob
        cands = sorted(_glob.glob(os.path.join(MODELS, f"ddpm_{args_cli.mode}_{args_cli.tag}_ep*_final.pkl")),
                       key=lambda p: int(re.search(r"_ep(\d+)_", p).group(1)))
        if cands:
            ck = cands[-1]
            n = int(re.search(r"_ep(\d+)_", ck).group(1))
            blob = pickle.load(open(ck, "rb"))
            trainer.score_net.load_state_dict(blob["model"])
            for _ in range(n):
                lr_sched.step()
            start_epoch = n
            print(f"resumed from {os.path.basename(ck)} at epoch {n}, lr {opt.param_groups[0]['lr']:.2e}", flush=True)

    losses, t0 = [], time.time()
    for epoch in range(start_epoch, args_cli.epochs):
        ep = []
        for batch in pipe:
            opt.zero_grad()
            cond = batch["cond_vector"]
            if cond is not None and args_cli.cond_dropout > 0:
                keep = (torch.rand(cond.shape[0]) > args_cli.cond_dropout).float().unsqueeze(1)
                cond = cond * keep
            loss = trainer(batch["samples"], cond=cond, loss_weight=None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainer.parameters(), 1.0)
            opt.step(); ema.update()
            ep.append(loss.item())
        lr_sched.step()
        losses.append(float(np.mean(ep)))
        if epoch % 20 == 0 or epoch == args_cli.epochs - 1:
            print(f"epoch {epoch} loss {losses[-1]:.5f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if args_cli.ckpt_every and (epoch + 1) % args_cli.ckpt_every == 0 and epoch < args_cli.epochs - 1:
            p = save(f"_ep{epoch+1}")
            print("checkpoint", p, flush=True)

    trainer.eval()
    out = save()
    json.dump({"losses": losses, "seconds": time.time() - t0, "gamma": args_cli.gamma,
               "cond_dropout": args_cli.cond_dropout, "epochs": args_cli.epochs,
               "n_records": len(records)},
              open(os.path.join(ART, f"train_{args_cli.mode}_{args_cli.tag}.json"), "w"), indent=2)
    print(f"saved {out} final_loss={losses[-1]:.5f} wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
