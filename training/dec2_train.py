"""Fast shared trainer (Dec 2 protocol): RAM cache, AMP, 12 epochs, last-epoch evaluation.

Run from the repo root:  python -m training.dec2_train --exp E1 --seed 42
"""
import argparse, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from augmentation.basic import get_eval_transform, get_train_transform
from augmentation.dec2_cgda import budget_matched_p, build_transform_with_prob, load_dec2_probs
from data_utils.dec2_cache import CachedGTSRBDataset, load_or_build_cache
from data_utils.gtsrb import load_samples, track_aware_split
from evaluation.metrics import compute_metrics, predict
from models.resnet18 import build_resnet18
from utils import get_device, load_config, save_json, set_seed

EXP_NAMES = {"E1": "E1_baseline", "E2": "E2_uniform", "E3": "E3_static_cgda"}


def get_train_transforms(exp: str, cfg: dict, train_targets):
    """Returns (transform, class_transforms, extra_json_fields) for the regime."""
    size = cfg["img_size"]
    if exp == "E1":
        return get_train_transform(size), None, {}
    probs = load_dec2_probs()
    if exp == "E2":
        p_bar = budget_matched_p(probs, train_targets)
        print(f"Budget-matched uniform p = {p_bar:.4f}")
        return build_transform_with_prob(p_bar, size), None, {"uniform_prob": p_bar}
    # E3: per-class transforms
    print("Boosted classes:", [int(c) for c in np.where(probs > probs.min())[0]])
    class_tf = {c: build_transform_with_prob(float(p), size) for c, p in enumerate(probs)}
    return None, class_tf, {"class_probs": {str(c): float(p) for c, p in enumerate(probs)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="E1", choices=list(EXP_NAMES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=None)  # override for smoke tests
    args = ap.parse_args()

    cfg = load_config("dec2_config.yaml")
    epochs = args.epochs or cfg["epochs"]
    name = EXP_NAMES[args.exp]
    set_seed(args.seed)
    device = get_device()
    # The two 15,000-s E1 runs were not on a GPU; fail fast instead.
    assert device.type == "cuda", "No GPU found: Runtime > Change runtime type > GPU"
    torch.backends.cudnn.benchmark = True  # fixed 64x64 input -> faster convolutions
    print("Device:", torch.cuda.get_device_name(0))

    # ---- data (decoded + resized once, then served from RAM) ----
    all_train = load_samples(cfg["data_root"], "train")
    test_samples = load_samples(cfg["data_root"], "test")
    tr_idx, va_idx = track_aware_split(all_train, cfg["split_file"], cfg["split_seed"], cfg["n_splits"])
    train_imgs, test_imgs = load_or_build_cache(all_train, test_samples, cfg["cache_file"], cfg["img_size"])
    labels = np.array([y for _, y in all_train])

    transform, class_transforms, extra = get_train_transforms(args.exp, cfg, labels[tr_idx])
    eval_tf = get_eval_transform(cfg["img_size"])
    train_ds = CachedGTSRBDataset(train_imgs[tr_idx], labels[tr_idx], transform, class_transforms)
    val_ds = CachedGTSRBDataset(train_imgs[va_idx], labels[va_idx], eval_tf)
    test_ds = CachedGTSRBDataset(test_imgs, [y for _, y in test_samples], eval_tf)
    print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    g = torch.Generator().manual_seed(args.seed)
    kw = dict(batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
              pin_memory=True, persistent_workers=True)
    train_loader = DataLoader(train_ds, shuffle=True, generator=g, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, shuffle=False, **kw)

    # ---- model / optimisation (unchanged except AMP) ----
    model = build_resnet18(cfg["num_classes"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")
    amp = lambda: torch.autocast("cuda", dtype=torch.float16)

    history, t0 = [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp():
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * x.size(0)
        scheduler.step()

        # Val is logged for learning curves only; it no longer selects the checkpoint.
        with amp():
            m = compute_metrics(*predict(model, val_loader, device), cfg["num_classes"])
        train_loss = running / len(train_ds)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_acc": m["accuracy"], "val_macro_f1": m["macro_f1"]})
        print(f"epoch {epoch}: loss={train_loss:.4f} val_acc={m['accuracy']:.4f} "
              f"val_f1={m['macro_f1']:.4f}  ({time.time() - t0:.0f}s)")

    train_time = time.time() - t0

    # ---- final evaluation: last epoch (LR has annealed to 0) ----
    ckpt_dir = Path(cfg["checkpoint_dir"]); ckpt_dir.mkdir(exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"dec2_{name}_seed{args.seed}.pth")
    with amp():
        val_m = compute_metrics(*predict(model, val_loader, device), cfg["num_classes"])
        yt, pt = predict(model, test_loader, device)
    test_m = compute_metrics(yt, pt, cfg["num_classes"])
    test_m["pred"] = pt.tolist()  # per-image predictions, for McNemar / bootstrap later
    print(f"TEST acc={test_m['accuracy']:.4f}  macro_f1={test_m['macro_f1']:.4f}  train_time={train_time:.0f}s")

    save_json({"experiment": name, "seed": args.seed, "protocol": "dec2", "epochs": epochs,
               "train_time_sec": train_time, **extra, "history": history,
               "val": val_m, "test": test_m},
              Path(cfg["metrics_dir"]) / f"dec2_{name}_seed{args.seed}.json")


if __name__ == "__main__":
    main()
