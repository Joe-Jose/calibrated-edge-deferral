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
from ml.src.models.cloud import CLOUD_MODELS, augment_raw, build_cloud, burst_of
from ml.src.models.edge import MODEL_NAMES, build_model, inspect_model

ALL_MODELS = MODEL_NAMES + tuple(CLOUD_MODELS)
CLOUD_RUNS = {"v2": "slice3_cw", "3k2": "slice3_3k2"}  # each Cloud model is defined on one arm (cloud.py)


def run_dir(smoke: bool, arm: str = "3k2", out_dir=None, cloud: bool = False) -> Path:
    # Smoke outputs live apart so they can never overwrite or mix with real runs
    base = Path(out_dir) if out_dir else D.ROOT / "runs" / (CLOUD_RUNS[arm] if cloud else D.ARMS[arm]["runs"])
    if smoke and not base.name.endswith("_smoke"):
        base = base.with_name(base.name + "_smoke")
    return base


def assert_out_dir_compatible(out_dir: Path, cfg_hash: str) -> None:
    """Refuses to write next to (or over) OOF files that came from a different dataset build."""
    for p in sorted(Path(out_dir).glob("*.npz")):
        if p.name.startswith(ALL_MODELS):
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
    va = oof_rows(data, held_mask)                               # [::2] per file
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


def cosine_warmup(total: int, warm: int):
    def lr_factor(step):  # linear warm-up, then cosine to 0
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    return lr_factor


def oof_rows(data: dict, held_mask: np.ndarray) -> np.ndarray:
    """The OOF evaluation windows of a fold: [::2] per held-out file. Shared by Edge and Cloud runs."""
    return D.nonoverlap_indices(data["meta"], held_mask)


@torch.no_grad()
def infer_cloud(model, raw, S, bursts: np.ndarray, batch: int = 256, z=None):
    """Logits and penultimate features for (n, k) burst rows into the device tensors raw (N, L), S, z (N, 1)."""
    model.eval()
    step = max(1, batch // bursts.shape[1])
    feats = []
    for i in range(0, len(bursts), step):
        b = torch.from_numpy(bursts[i : i + step]).to(raw.device)
        with torch.autocast(device_type=raw.device.type, dtype=torch.bfloat16, enabled=raw.is_cuda):
            feats.append(model.features(raw[b], S[b], None if z is None else z[b]).float())
    feats = torch.cat(feats)
    return model.head(feats).cpu().numpy(), feats.cpu().numpy()


def run_one_cloud(name, fold, seed, data, masks, cfg, device, smoke, out_dir, arm, cfg_hash) -> dict:
    """Cloud ladder run: same folds, seeds and OOF windows as the Edge runs (row j <-> Edge row j)."""
    recipe, aug, raw_aug = cfg["phase1"]["cloud_recipe"], cfg["phase1"]["augment"], cfg["phase1"]["cloud_augment"]
    z_clip = float(cfg["dsp"]["z_clip"])
    k, use_rms = burst_of(name), CLOUD_MODELS[name]["use_rms"]
    epochs = 2 if smoke else recipe["epochs"]
    tag = f"{name}_f{fold}_s{seed}"

    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    gen = torch.Generator(device=device).manual_seed(seed)

    train_mask, held_mask = masks[fold]
    tr = np.flatnonzero(train_mask)
    va = oof_rows(data, held_mask)
    tr_bursts = D.train_bursts(data["meta"], train_mask, k)          # all in-file bursts of training files
    va_bursts = D.oof_bursts(data["meta"], va, k)                     # one burst per OOF window
    tr_eval = D.oof_bursts(data["meta"], D.nonoverlap_indices(data["meta"], train_mask), k)

    raw = torch.from_numpy(data["X"][:, 0]).to(device)  # accelerometer only
    S = torch.from_numpy(data["S"]).to(device)
    y_all = torch.from_numpy(data["y"]).to(device)
    tr_b = torch.from_numpy(tr_bursts).to(device)
    log_rms = D.log_vib_rms(data["F_raw"])
    mu, sd = D.fit_scaler(log_rms[tr]) if use_rms else (np.nan, np.nan)  # fold-training windows only
    lr_all = torch.from_numpy(log_rms).to(device).unsqueeze(1) if use_rms else None
    z_all = (lr_all - mu) / sd if use_rms else None

    model = build_cloud(name, recipe["dropout"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    per_step = max(2, recipe["batch_size"] // k)                      # bursts per step
    steps_per_epoch = math.ceil(len(tr) / recipe["batch_size"])      # same windows/epoch for every k
    total, warm = steps_per_epoch * epochs, steps_per_epoch * recipe["warmup_epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_warmup(total, warm))
    amp = dict(device_type=device if isinstance(device, str) else device.type, dtype=torch.bfloat16,
               enabled=str(device).startswith("cuda"))

    t0 = time.time()
    with open(out_dir / f"{tag}.log", "w", encoding="utf-8") as log:
        log.write(
            f"{tag} arm={arm} cfg_hash={cfg_hash} smoke={smoke} device={device} torch={torch.__version__} "
            f"params={n_params} burst={k} train_windows={len(tr)} train_bursts={len(tr_bursts)} "
            f"oof_windows={len(va)} heldout={sorted(set(data['bearing'][va].tolist()))}\n"
            f"recipe={recipe} epochs={epochs} augment={aug} cloud_augment={raw_aug} bursts/step={per_step} "
            f"model_cfg={CLOUD_MODELS[name]} log_rms_mu={mu:.6f} log_rms_sd={sd:.6f}\n")
        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(tr_b), generator=gen, device=device)
            loss_sum, correct, seen = 0.0, 0, 0
            for i in range(steps_per_epoch):
                idx = perm[i * per_step : (i + 1) * per_step]
                if len(idx) < 2:  # a 1-sample batch would break BatchNorm
                    continue
                rows = tr_b[idx]                                       # (b, k)
                x = augment_raw(raw[rows], gen, raw_aug)
                s = D.augment_s(S[rows].reshape(-1, *S.shape[1:]), gen, aug, z_clip,
                                env_offset=D.ARMS[arm]["env_offset"]).reshape(*rows.shape, *S.shape[1:])
                yb = y_all[rows[:, 0]]
                zb = (D.augment_log_rms(lr_all[rows], gen, aug["log_rms_jitter"]) - mu) / sd if use_rms else None
                with torch.autocast(**amp):
                    logits = model(x, s, zb)
                loss = F.cross_entropy(logits.float(), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                loss_sum += loss.item() * len(idx)
                correct += int((logits.argmax(1) == yb).sum())
                seen += len(idx)
            log.write(f"epoch {epoch:3d} loss={loss_sum / seen:.4f} aug_train_acc={correct / seen:.4f} "
                      f"lr={opt.param_groups[0]['lr']:.2e} t={time.time() - t0:.0f}s\n")
            log.flush()

        # Last-epoch weights only
        tr_logits, tr_feats = infer_cloud(model, raw, S, tr_eval, z=z_all)
        logits, feats = infer_cloud(model, raw, S, va_bursts, z=z_all)
        tr_rows = tr_eval[:, -1] if k == 1 else D.nonoverlap_indices(data["meta"], train_mask)
        y_va, pred = data["y"][va], logits.argmax(1)
        amp_pred = amplitude_baseline(log_rms, data["y"], tr, va)
        res = {
            "fold": fold, "seed": seed,
            "train_acc": float(np.mean(tr_logits.argmax(1) == data["y"][tr_rows])),
            "oof_acc": float(np.mean(pred == y_va)),
            "mf1": float(f1_score(y_va, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
            "recall": recall_score(y_va, pred, labels=[0, 1, 2], average=None, zero_division=0),
            "probe": bearing_probe(tr_feats, data["y"][tr_rows], data["bearing"][tr_rows], data["meta"][tr_rows]),
            "input_probe": np.nan,
            "amp_mf1": float(f1_score(y_va, amp_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
            "amp_agree": float(np.mean(amp_pred == pred)),
        }
        log.write(
            f"train_acc={res['train_acc']:.4f} oof_acc={res['oof_acc']:.4f} gap={res['train_acc'] - res['oof_acc']:.4f} "
            f"oof_mf1={res['mf1']:.4f} recall[H,OR,IR]={np.round(res['recall'], 4).tolist()} "
            f"bearing_probe={res['probe']:.4f} amp_only_mf1={res['amp_mf1']:.4f} "
            f"amp_agree={res['amp_agree']:.4f} seconds={time.time() - t0:.1f}\n")

    np.savez_compressed(
        out_dir / f"{tag}.npz",
        logits=logits.astype(np.float32), features=feats.astype(np.float32), y=y_va,
        meta=data["meta"][va], bearing=data["bearing"][va], file_key=data["meta"][va],
        row_idx=va.astype(np.int64), burst_rows=va_bursts, burst=k,
        fold=fold, seed=seed, model=name, smoke=smoke, cfg_hash=cfg_hash, arm=arm,
        amp_pred=amp_pred.astype(np.int64), train_acc=res["train_acc"], probe=res["probe"],
        input_probe=res["input_probe"], rms_mean=mu, rms_std=sd,
    )
    torch.save({"state_dict": {kk: v.cpu() for kk, v in model.state_dict().items()}, "model": name,
                "fold": fold, "seed": seed, "burst": k, "rms_mean": mu, "rms_std": sd}, out_dir / f"{tag}.pt")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=ALL_MODELS, default="E1")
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

    cloud = args.model in CLOUD_MODELS
    if cloud and args.arm != CLOUD_MODELS[args.model]["arm"]:
        ap.error(f"{args.model} runs on --arm {CLOUD_MODELS[args.model]['arm']} only")
    if args.smoke:
        data = D.make_synthetic(folds, win=D.arm_dataset(cfg, args.arm)["win_len"])
        cfg_hash = "synthetic"
    else:
        proc = D.data_dir(args.arm, args.data_dir)
        data = D.load_split("train", proc, arm=args.arm)
        cfg_hash = D.expected_cfg_hash(args.arm, proc)
        D.assert_matches_sgkf(data["y"], data["bearing"], folds)
    if not cloud:
        del data["X"]  # edge: raw windows are only needed for the load-time ordering asserts
    masks = D.build_folds(data["y"], data["bearing"], folds)

    out_dir = run_dir(args.smoke, args.arm, args.out_dir, cloud=cloud)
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
        in_probe = np.nan if cloud else input_probe(data, np.flatnonzero(masks[fold][0]))  # same for every seed
        for seed in sel_seeds:
            if cloud:
                r = run_one_cloud(args.model, fold, seed, data, masks, cfg, device, args.smoke, out_dir,
                                  args.arm, cfg_hash)
            else:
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
