"""2-stage fine-tuning (stage 1: encoder frozen; stage 2: all, encoder lr × encoder_lr_mult) with AMP,
periodic full-res validation, best/last checkpoints and --resume.

    PYTHONPATH=src python -m ocelot.engine.train --config configs/cell_r50bt.yaml [--resume] [--opts k=v ...]
Run dir: runs/<exp_name>/ {config.yaml, train.log, metrics.csv, tb/, last.pt, best.pt}
"""
import argparse
import logging
import math
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from ocelot.data.dataset import OcelotDataset, collate
from ocelot.engine.evaluate import AMP_DTYPES, evaluate, make_loader
from ocelot.losses import build_loss
from ocelot.models.build import build_model
from ocelot.models.organ_film import apply_organ_dropout, organ_ids, shuffled_organ_map
from ocelot.utils import git_hash, load_config, resolve, save_checkpoint, seed_everything


def setup_logger(path):
    log = logging.getLogger("train")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def set_encoder_trainable(model, trainable, freeze_bn):
    for p in model.encoder.parameters():
        p.requires_grad = trainable
    if freeze_bn:  # BN affine params frozen as well
        for m in model.encoder.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                for p in m.parameters():
                    p.requires_grad = False


def set_train_mode(model, stage, freeze_bn):
    model.train()
    if stage == 1:
        model.encoder.eval()  # frozen encoder: keep BN running stats fixed too
    elif freeze_bn:
        for m in model.encoder.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()


def lr_factor(epoch, frac, tc):
    """Stage 1: constant. Stage 2: linear warmup then cosine to 0. frac = progress within `epoch` in (0, 1]."""
    e1, e2, wu = tc["epochs_stage1"], tc["epochs_stage2"], tc.get("warmup_epochs_stage2", 0)
    if epoch < e1:
        return 1.0
    t = epoch - e1 + frac
    if wu and t < wu:
        return (t + 1e-3) / wu
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (t - wu) / max(e2 - wu, 1e-8))))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--opts", nargs="*", default=[], help="dotted overrides, e.g. train.batch_size=4")
    ap.add_argument("--resume", action="store_true", help="continue from runs/<exp>/last.pt if present")
    ap.add_argument("--val-on-train-subset", action="store_true",
                    help="overfit test: validate on the (un-augmented) train subset instead of val")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.opts)
    tc = cfg["train"]
    run = resolve("runs") / cfg["exp_name"]
    run.mkdir(parents=True, exist_ok=True)
    log = setup_logger(run / "train.log")
    cfg["_meta"] = {"git": git_hash(), "argv": sys.argv, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    seed_everything(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    task = cfg["task"]

    # data
    train_ids = None
    if tc.get("subset"):
        train_ids = sorted(p.stem for p in (resolve(cfg["data"]["root"]) / "images/train/cell").glob("*.jpg"))
        train_ids = train_ids[: tc["subset"]]
    augment = tc.get("augment", True)
    train_ds = OcelotDataset("train", task, cfg["data"], augment=augment, ids=train_ids)
    g = torch.Generator()
    g.manual_seed(cfg["seed"])
    train_dl = DataLoader(train_ds, batch_size=tc["batch_size"], shuffle=True, drop_last=len(train_ds) > tc["batch_size"],
                          num_workers=cfg["data"]["num_workers"], collate_fn=collate, pin_memory=True,
                          persistent_workers=cfg["data"]["num_workers"] > 0, generator=g)
    if args.val_on_train_subset:
        val_dl = make_loader(cfg, "train", ids=train_ids)
    else:
        val_dl = make_loader(cfg, "val")
    log.info(f"exp={cfg['exp_name']} task={task} train={len(train_ds)} val={len(val_dl.dataset)} git={cfg['_meta']['git']}")
    if (cfg["model"].get("organ_film") or {}).get("enabled"):
        log.info(f"organ_film={cfg['model']['organ_film']}")

    # model / optim
    model = build_model(cfg).to(dev)
    loss_fn = build_loss(cfg["loss"]).to(dev)
    # A-2 organ FiLM (None unless model.organ_film.enabled)
    film = getattr(model, "organ_film", None)
    film_cfg = cfg["model"].get("organ_film") or {}
    film_l2 = float(film_cfg.get("l2_delta", 0.0)) if film is not None else 0.0
    film_drop = float(film_cfg.get("dropout_p", 0.0)) if film is not None else 0.0
    shuffle_map = None
    if film is not None and film_cfg.get("shuffle_seed") is not None:
        shuffle_map = shuffled_organ_map(resolve(cfg["data"]["root"]), int(film_cfg["shuffle_seed"]))
    enc_params = list(model.encoder.parameters())
    film_params = list(film.parameters()) if film is not None else []
    skip = {id(p) for p in enc_params} | {id(p) for p in film_params}
    dec_params = [p for p in model.parameters() if id(p) not in skip]
    groups = [{"params": dec_params, "base_lr": tc["lr"]},
              {"params": enc_params, "base_lr": tc["lr"] * tc["encoder_lr_mult"]}]
    if film_params:  # no AdamW weight decay on FiLM; organ deltas get the explicit L2 term instead
        # lr_mult: FiLM-only learning-rate multiplier. The 11/22 screening (lr_mult 1) left every FiLM value at
        # random-walk size (~lr * sqrt(steps)), so A2-5 tests whether FiLM uses organs once it can move.
        groups.append({"params": film_params, "base_lr": tc["lr"] * float(film_cfg.get("lr_mult", 1.0)),
                       "weight_decay": 0.0})
    opt = torch.optim.AdamW([{"params": g_["params"], "lr": g_["base_lr"],
                              **({"weight_decay": g_["weight_decay"]} if "weight_decay" in g_ else {})}
                             for g_ in groups], weight_decay=tc["weight_decay"])
    amp_dt = AMP_DTYPES[tc.get("amp", "fp16")]
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dt == torch.float16)
    total_epochs = tc["epochs_stage1"] + tc["epochs_stage2"]
    steps_per_epoch = max(1, len(train_dl) // tc.get("grad_accum", 1))

    start_epoch, step, best = 0, 0, -1.0
    last_path, best_path = run / "last.pt", run / "best.pt"
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, step, best = ck["epoch"] + 1, ck["step"], ck["best"]
        torch.set_rng_state(ck["rng_torch"])
        np.random.set_state(ck["rng_np"])
        log.info(f"resumed from {last_path} at epoch {start_epoch} (best {best:.4f})")
    elif not args.resume and last_path.exists():
        log.info("NOTE: last.pt exists but --resume not given -> starting from scratch (overwriting)")

    tb = SummaryWriter(run / "tb")
    metrics_csv = run / "metrics.csv"
    history = pd.read_csv(metrics_csv).to_dict("records") if args.resume and metrics_csv.exists() else []
    metric_key = cfg["val_metric"]
    freeze_bn = tc.get("freeze_encoder_bn", False)
    max_steps = tc.get("max_steps")

    for epoch in range(start_epoch, total_epochs):
        stage = 1 if epoch < tc["epochs_stage1"] else 2
        set_encoder_trainable(model, stage == 2, freeze_bn)
        set_train_mode(model, stage, freeze_bn)
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        run_loss, n_loss = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for it, b in enumerate(train_dl):
            x = b[f"{task}_img"].to(dev, non_blocking=True)
            y = b[f"{task}_mask"].to(dev, non_blocking=True)
            organ = None
            if film is not None:
                organ = apply_organ_dropout(organ_ids(b["meta"], shuffle_map, dev), film_drop)
            with torch.autocast("cuda", dtype=amp_dt, enabled=amp_dt is not None):
                logits = model(x) if organ is None else model(x, organ=organ)
            loss = loss_fn(logits.float(), y)
            if film_l2 > 0:
                loss = loss + film_l2 * film.l2_penalty()
            if not torch.isfinite(loss):
                log.info(f"non-finite loss at epoch {epoch} it {it}: {loss.item()} — skipping batch")
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss / tc.get("grad_accum", 1)).backward()
            if (it + 1) % tc.get("grad_accum", 1) == 0:
                f = lr_factor(epoch, (it + 1) / len(train_dl), tc)
                for pg, g_ in zip(opt.param_groups, groups):
                    pg["lr"] = g_["base_lr"] * f
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    tb.add_scalar("train/loss", loss.item(), step)
                    tb.add_scalar("train/lr", opt.param_groups[0]["lr"], step)
            run_loss += loss.item()
            n_loss += 1
            if max_steps and step >= max_steps:
                break
        ep_time = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 2**30
        train_loss = run_loss / max(n_loss, 1)
        tb.add_scalar("train/epoch_loss", train_loss, epoch)
        row = {"epoch": epoch, "stage": stage, "step": step, "train_loss": train_loss, "lr": opt.param_groups[0]["lr"],
               "epoch_time_s": round(ep_time, 1), "peak_mem_gib": round(peak, 2)}

        last_epoch = epoch == total_epochs - 1 or (max_steps and step >= max_steps)
        if (epoch + 1) % tc["val_every"] == 0 or last_epoch:
            t1 = time.time()
            res = evaluate(model, val_dl, cfg, dev)
            row["val_time_s"] = round(time.time() - t1, 1)
            for k, v in res.items():
                if isinstance(v, (int, float)):
                    row[f"val_{k}"] = v
                    tb.add_scalar(f"val/{k}", v, epoch)
            if res[metric_key] > best:
                best = res[metric_key]
                save_checkpoint(best_path, model=model.state_dict(), epoch=epoch, metrics=res, cfg=cfg)
                row["best"] = 1
        log.info(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        history = [r for r in history if r["epoch"] < epoch] + [row]
        pd.DataFrame(history).to_csv(metrics_csv, index=False)  # rewrite: columns differ between epochs
        if (epoch + 1) % tc.get("save_every", 1) == 0 or last_epoch:
            save_checkpoint(last_path, model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                            epoch=epoch, step=step, best=best, rng_torch=torch.get_rng_state(),
                            rng_np=np.random.get_state(), cfg=cfg)
        if max_steps and step >= max_steps:
            break
    tb.close()
    log.info(f"done. best val {metric_key} = {best:.4f}")
    return best


if __name__ == "__main__":
    main()
