"""Bearing-disjoint 3-fold OOF training of the edge models (PHASE1_SPEC sec 3), per sensor arm."""
import argparse
import math
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score

warnings.filterwarnings("ignore", category=ConvergenceWarning)

from ml.src.models import data as D
from ml.src.models.edge import MODEL_NAMES, build_model, inspect_model


def run_dir(smoke: bool, arm: str = "3k2", out_dir=None) -> Path:
    # Smoke outputs live apart so they can never overwrite or mix with real runs
    base = Path(out_dir) if out_dir else D.ROOT / "runs" / D.ARMS[arm]["runs"]
    if smoke and not base.name.endswith("_smoke"):
        base = base.with_name(base.name + "_smoke")
    return base


def assert_out_dir_compatible(out_dir: Path, cfg_hash: str) -> None:
    """Refuses to write next to (or over) OOF files that came from a different dataset build."""
    for p in sorted(Path(out_dir).glob("*.npz")):
        if p.name.startswith(MODEL_NAMES):
            with np.load(p, allow_pickle=False) as z:
                found = str(z["cfg_hash"])
            if found != cfg_hash:
                raise RuntimeError(f"{p} has cfg_hash={found}, this run is {cfg_hash}: use another --out-dir")


@torch.no_grad()
def infer(model, S, z, batch: int = 1024):
    model.eval()
    feats = torch.cat([model.features(S[i : i + batch], z[i : i + batch]) for i in range(0, len(S), batch)])
    return model.head(feats).cpu().numpy(), feats.cpu().numpy()


def bearing_probe(feats: np.ndarray, y: np.ndarray, bearing: np.ndarray, meta: np.ndarray) -> float:
    """Memorization diagnostic: within-class bearing-ID linear probe on in-fold features.

    Fit on every other file of each bearing, score on the remaining files; mean over classes.
    """
    even_file = np.zeros(len(y), bool)
    for b in np.unique(bearing):
        files = np.unique(meta[bearing == b])
        even_file |= np.isin(meta, files[::2])
    accs = []
    for c in np.unique(y):
        fit, score = (y == c) & even_file, (y == c) & ~even_file
        clf = LogisticRegression(max_iter=1000).fit(feats[fit], bearing[fit])
        accs.append(clf.score(feats[score], bearing[score]))
    return float(np.mean(accs))


def amplitude_baseline(log_rms: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray) -> np.ndarray:
    """Shortcut diagnostic: predictions of a LogReg on z(log vib_rms) alone, fit on the fold's training
    windows (in-fold z-score) and applied to its OOF windows."""
    mu, sd = D.fit_scaler(log_rms[tr])
    clf = LogisticRegression(max_iter=1000).fit(((log_rms[tr] - mu) / sd)[:, None], y[tr])
    return clf.predict(((log_rms[va] - mu) / sd)[:, None])


def input_probe(data: dict, tr: np.ndarray) -> float:
    """bearing_probe on the flattened input S of the fold's training windows: the baseline that the
    penultimate-feature probe has to be read against."""
    return bearing_probe(data["S"][tr].reshape(len(tr), -1), data["y"][tr], data["bearing"][tr], data["meta"][tr])


def run_one(name, fold, seed, data, masks, cfg, device, smoke, out_dir, arm, cfg_hash, in_probe=np.nan) -> dict:
    recipe, aug = cfg["phase1"]["recipe"], cfg["phase1"]["augment"]
    z_clip = float(cfg["dsp"]["z_clip"])
    epochs = 2 if smoke else recipe["epochs"]
    tag = f"{name}_f{fold}_s{seed}"

    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    gen = torch.Generator(device=device).manual_seed(seed)

    train_mask, held_mask = masks[fold]
    tr = np.flatnonzero(train_mask)                              # all stride-512 windows
    va = D.nonoverlap_indices(data["meta"], held_mask)           # [::2] per file
    log_rms = D.log_vib_rms(data["F_raw"])
    mu, sd = D.fit_scaler(log_rms[tr])

    def tensors(idx):
        S = torch.from_numpy(data["S"][idx]).to(device)
        lr = torch.from_numpy(log_rms[idx]).to(device).unsqueeze(1)
        return S, lr

    S_tr, lr_tr = tensors(tr)
    y_tr = torch.from_numpy(data["y"][tr]).to(device)
    S_va, lr_va = tensors(va)

    model = build_model(name, recipe["dropout"]).to(device)
    info = inspect_model(model)
    opt = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])

    bs, n = recipe["batch_size"], len(tr)
    steps_per_epoch = n // bs + int(n % bs > 1)  # a 1-sample remainder would break BatchNorm
    total, warm = steps_per_epoch * epochs, steps_per_epoch * recipe["warmup_epochs"]

    def lr_factor(step):  # linear warm-up, then cosine to 0
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    t0 = time.time()
    with open(out_dir / f"{tag}.log", "w", encoding="utf-8") as log:
        log.write(
            f"{tag} arm={arm} cfg_hash={cfg_hash} smoke={smoke} device={device} torch={torch.__version__} params={info['n_params']} "
            f"train_windows={n} oof_windows={len(va)} heldout={sorted(set(data['bearing'][va].tolist()))}\n"
            f"recipe={recipe} epochs={epochs} augment={aug} log_rms_mu={mu:.6f} log_rms_sd={sd:.6f}\n"
        )
        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n, generator=gen, device=device)
            loss_sum, correct, seen = 0.0, 0, 0
            for i in range(steps_per_epoch):
                idx = perm[i * bs : (i + 1) * bs]
                S = D.augment_s(S_tr[idx], gen, aug, z_clip, env_offset=D.ARMS[arm]["env_offset"])
                z = (D.augment_log_rms(lr_tr[idx], gen, aug["log_rms_jitter"]) - mu) / sd
                logits = model(S, z)
                loss = F.cross_entropy(logits, y_tr[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                loss_sum += loss.item() * len(idx)
                correct += int((logits.argmax(1) == y_tr[idx]).sum())
                seen += len(idx)
            log.write(f"epoch {epoch:3d} loss={loss_sum / seen:.4f} aug_train_acc={correct / seen:.4f} "
                      f"lr={opt.param_groups[0]['lr']:.2e}\n")

        # Last-epoch weights only
        tr_logits, tr_feats = infer(model, S_tr, (lr_tr - mu) / sd)
        logits, feats = infer(model, S_va, (lr_va - mu) / sd)
        y_va, pred = data["y"][va], logits.argmax(1)
        amp_pred = amplitude_baseline(log_rms, data["y"], tr, va)
        res = {
            "fold": fold,
            "seed": seed,
            "train_acc": float(np.mean(tr_logits.argmax(1) == data["y"][tr])),
            "oof_acc": float(np.mean(pred == y_va)),
            "mf1": float(f1_score(y_va, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
            "recall": recall_score(y_va, pred, labels=[0, 1, 2], average=None, zero_division=0),
            "probe": bearing_probe(tr_feats, data["y"][tr], data["bearing"][tr], data["meta"][tr]),
            "input_probe": float(in_probe),
            "amp_mf1": float(f1_score(y_va, amp_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
            "amp_agree": float(np.mean(amp_pred == pred)),
        }
        log.write(
            f"train_acc={res['train_acc']:.4f} oof_acc={res['oof_acc']:.4f} gap={res['train_acc'] - res['oof_acc']:.4f} "
            f"oof_mf1={res['mf1']:.4f} recall[H,OR,IR]={np.round(res['recall'], 4).tolist()} "
            f"bearing_probe={res['probe']:.4f} input_probe={res['input_probe']:.4f} "
            f"amp_only_mf1={res['amp_mf1']:.4f} amp_agree={res['amp_agree']:.4f} seconds={time.time() - t0:.1f}\n"
        )

    np.savez_compressed(
        out_dir / f"{tag}.npz",
        logits=logits.astype(np.float32), features=feats.astype(np.float32), y=y_va,
        meta=data["meta"][va], bearing=data["bearing"][va], file_key=data["meta"][va],
        fold=fold, seed=seed, model=name, smoke=smoke,
        cfg_hash=cfg_hash, arm=arm, amp_pred=amp_pred.astype(np.int64),
        train_acc=res["train_acc"], probe=res["probe"], input_probe=res["input_probe"],
    )
    # Last-epoch weights + this fold's log(vib_rms) scaler, for INT8 PTQ-sim and OOD scoring
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "rms_mean": mu, "rms_std": sd, "model": name, "fold": fold, "seed": seed,
        },
        out_dir / f"{tag}.pt",
    )
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=MODEL_NAMES, default="E1")
    ap.add_argument("--fold", choices=["0", "1", "2", "all"], default="all")
    ap.add_argument("--seed", choices=["0", "1", "2", "all"], default="all")
    ap.add_argument("--smoke", action="store_true", help="synthetic data, 2 epochs")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--arm", choices=list(D.ARMS), default="3k2", help="sensor arm (dataset build)")
    ap.add_argument("--data-dir", default=None, help="override the arm's processed data folder")
    ap.add_argument("--out-dir", default=None, help="override the arm's runs/ folder")
    args = ap.parse_args(argv)

    cfg = D.load_cfg()
    folds = D.frozen_folds(cfg)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() and not args.smoke else "cpu"
    else:
        device = args.device

    if args.smoke:
        data = D.make_synthetic(folds, win=D.arm_dataset(cfg, args.arm)["win_len"])
        cfg_hash = "synthetic"
    else:
        proc = D.data_dir(args.arm, args.data_dir)
        data = D.load_split("train", proc, arm=args.arm)
        cfg_hash = D.expected_cfg_hash(args.arm, proc)
        D.assert_matches_sgkf(data["y"], data["bearing"], folds)
    del data["X"]  # raw windows are only needed for the load-time ordering asserts
    masks = D.build_folds(data["y"], data["bearing"], folds)

    out_dir = run_dir(args.smoke, args.arm, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_out_dir_compatible(out_dir, cfg_hash)
    sel_folds = range(len(folds)) if args.fold == "all" else [int(args.fold)]
    sel_seeds = cfg["phase1"]["seeds"] if args.seed == "all" else [int(args.seed)]

    print(f"{args.model} | arm={args.arm} | device={device} | "
          f"{'SMOKE (synthetic)' if args.smoke else 'cfg_hash=' + cfg_hash} | outputs: {out_dir}")
    for k, held in enumerate(folds):
        print(f"  fold {k} held out: {held}")
    print(f"{'fold':>4} {'seed':>4} {'train_acc':>9} {'oof_acc':>8} {'oof_mf1':>8} {'worst_rec':>9} "
          f"{'bid_probe':>9} {'in_probe':>9} {'amp_mf1':>8} {'amp_agree':>9}")

    results = []
    for fold in sel_folds:
        in_probe = input_probe(data, np.flatnonzero(masks[fold][0]))  # identical for every seed
        for seed in sel_seeds:
            r = run_one(args.model, fold, seed, data, masks, cfg, device, args.smoke, out_dir, args.arm,
                        cfg_hash, in_probe)
            results.append(r)
            print(f"{fold:>4} {seed:>4} {r['train_acc']:>9.4f} {r['oof_acc']:>8.4f} {r['mf1']:>8.4f} "
                  f"{r['recall'].min():>9.4f} {r['probe']:>9.4f} {r['input_probe']:>9.4f} "
                  f"{r['amp_mf1']:>8.4f} {r['amp_agree']:>9.4f}", flush=True)

    print("\nPer fold, mean +/- std over seeds:")
    for fold in sel_folds:
        rs = [r for r in results if r["fold"] == fold]
        mf1 = np.array([r["mf1"] for r in rs])
        rec = np.mean([r["recall"] for r in rs], axis=0)
        print(f"  fold {fold}: MF1 {mf1.mean():.4f} +/- {mf1.std():.4f} | recall H/OR/IR "
              f"{rec[0]:.4f}/{rec[1]:.4f}/{rec[2]:.4f} | worst-class {rec.min():.4f}")


if __name__ == "__main__":
    main()
