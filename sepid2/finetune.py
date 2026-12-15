"""Fine-tune pretrained SepFormer (WSJ0-mix, 8 kHz) on IndoMix with permutation-invariant SI-SNR loss.

Logs the pretrained model's valid SI-SNRi first (the cross-lingual baseline), keeps the best epoch by
valid SI-SNRi, and stops early when the time budget (Kaggle sessions end after 12 h) runs out.

Train: python -m sepid2.finetune train.csv valid.csv out_dir --n-src 2 --epochs 20
Test:  python -m sepid2.finetune --eval test.csv --n-src 2 [--ckpt out_dir/best.ckpt]
"""
import argparse
import csv
import json
import logging
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from speechbrain.nnet.losses import get_si_snr_with_pitwrapper

SR = 8000
SOURCES = {2: "speechbrain/sepformer-wsj02mix", 3: "speechbrain/sepformer-wsj03mix",
           4: "speechbrain/sepformer-wsj03mix"}  # no pretrained 4-speaker model: grow the 3-speaker one
SPEAKER_LAYER = "masknet.conv2d"  # the only layer whose size depends on the number of speakers
NEW_SPEAKER_NOISE = 0.5  # spread of a new output around the mean of the old ones, relative to their own spread
MODEL_DIR = Path("pretrained_models")
VALID_MAX_ITEMS = 300  # cap per evaluation so an epoch's validation stays a few minutes
VALID_MAX_S = 10.0
EVAL_RESERVE_S = 15 * 60  # stop training this long before the budget ends: validation + saving still run
PROGRESS_EVERY = 1000  # log a running loss every N steps (one epoch is ~8.5k steps on IndoMix 2spk)
# Room augmentation (--augment): IndoMix is clean read speech, the SepID party recordings are a real room.
AUG_RT60_S = (0.2, 0.8)  # reverberation time range
AUG_DRR_DB = (0.0, 12.0)  # direct-to-reverberant ratio range (phones sit near the talkers)
AUG_REVERB_P = 0.8  # share of examples that get reverb (the rest stay dry)
AUG_SNR_DB = (5.0, 25.0)  # mixture-to-noise ratio range
AUG_NOISE_P = 0.8
AUG_PEAK_LIMIT = 0.9
VALID_AUG_SEED = 777  # fixed: every run validates on the same augmented conditions

log = logging.getLogger("finetune")


def synthetic_rir(rng: np.random.Generator, rt60: float, drr_db: float = 5.0) -> np.ndarray:
    """Direct path (1.0) plus an exponentially decaying Gaussian tail, 60 dB down at rt60, at the given DRR.

    ponytail: statistical tail, no early reflections or room geometry; use pyroomacoustics if that matters.
    """
    n = int(rt60 * SR)
    tail = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)  # ln(1000) = 6.9: amplitude -60 dB at rt60
    tail[0] = 0.0
    tail *= np.sqrt(10 ** (-drr_db / 10) / max(float(np.sum(tail ** 2)), 1e-12))
    tail[0] = 1.0
    return tail


def augment_room(srcs: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(T, C) dry sources -> (mix, reverberant sources). Targets keep their reverb; noise goes into the mix only.

    The CSV mix is not used: IndoMix writes mix = sum of the scaled sources (indomix.mix_sources), so rebuilding
    it from the sources is equivalent.
    """
    from scipy.signal import fftconvolve, lfilter

    t = len(srcs)
    if rng.random() < AUG_REVERB_P:
        rt60 = rng.uniform(*AUG_RT60_S)
        srcs = np.stack([fftconvolve(s, synthetic_rir(rng, rt60, rng.uniform(*AUG_DRR_DB)))[:t] for s in srcs.T], -1)
    mix = srcs.sum(-1)
    if rng.random() < AUG_NOISE_P:
        noise = lfilter([1.0], [1.0, -rng.uniform(0.0, 0.95)], rng.standard_normal(t))  # white to brownish
        gain = np.sqrt(np.mean(mix ** 2) / (np.mean(noise ** 2) + 1e-12) / 10 ** (rng.uniform(*AUG_SNR_DB) / 10))
        mix = mix + gain * noise
    peak = float(np.abs(mix).max())
    if peak > AUG_PEAK_LIMIT:
        mix, srcs = mix * (AUG_PEAK_LIMIT / peak), srcs * (AUG_PEAK_LIMIT / peak)
    return mix.astype(np.float32), srcs.astype(np.float32)


class MixDataset(torch.utils.data.Dataset):
    """IndoMix CSV rows -> (mix (T,), sources (T, C), genders). crop_s: random fixed-length crop for training.

    augment: add synthetic room reverb + noise. aug_seed fixes the conditions per item (validation);
    None draws new ones on every read (training).
    """

    def __init__(self, csv_path: Path, crop_s: float | None = None, seed: int = 0, max_s: float | None = None,
                 augment: bool = False, aug_seed: int | None = None):
        self.augment, self.aug_seed = augment, aug_seed
        with Path(csv_path).open(encoding="utf-8", newline="") as fh:
            self.rows = list(csv.DictReader(fh))
        self.root = Path(csv_path).parent  # wav paths are relative to the CSV (absolute paths also work)
        if not self.rows:
            raise SystemExit(f"{csv_path}: no rows")
        self.n_src = sum(bool(re.fullmatch(r"s\d+_wav", k)) for k in self.rows[0])
        self.crop = int(crop_s * SR) if crop_s else None
        self.max_len = int(max_s * SR) if max_s else None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        r = self.rows[i]
        mix, sr = sf.read(self.root / r["mix_wav"], dtype="float32")
        if sr != SR:
            raise ValueError(f"{r['mix_wav']}: expected {SR} Hz, got {sr}")
        srcs = np.stack([sf.read(self.root / r[f"s{k}_wav"], dtype="float32")[0] for k in range(1, self.n_src + 1)], -1)
        if self.crop:
            if len(mix) > self.crop:
                o = int(torch.randint(0, len(mix) - self.crop + 1, ()))  # torch reseeds each worker every epoch
                mix, srcs = mix[o:o + self.crop], srcs[o:o + self.crop]
            else:
                pad = self.crop - len(mix)
                mix, srcs = np.pad(mix, (0, pad)), np.pad(srcs, ((0, pad), (0, 0)))
        elif self.max_len:
            mix, srcs = mix[: self.max_len], srcs[: self.max_len]
        if self.augment:
            seed = self.aug_seed + i if self.aug_seed is not None else int(torch.randint(0, 2 ** 31 - 1, ()))
            mix, srcs = augment_room(srcs, np.random.default_rng(seed))
        return torch.from_numpy(mix), torch.from_numpy(srcs), r.get("genders", "")


def si_snri(est: torch.Tensor, srcs: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
    """Mean SI-SNR improvement (dB) of est over the mixture, best permutation. Shapes [B, T, C] / [B, T]."""
    mix_rep = mix.unsqueeze(-1).expand_as(srcs)
    return (get_si_snr_with_pitwrapper(srcs, mix_rep) - get_si_snr_with_pitwrapper(srcs, est)).mean()


def expand_state(state: dict, n_src: int) -> dict:
    """State dict with n_src speaker outputs. Old outputs are kept; new ones = their mean + noise, to break the tie."""
    weight = state[SPEAKER_LAYER + ".weight"]
    n_old = weight.shape[0] // weight.shape[1]
    if n_old > n_src:
        raise ValueError(f"checkpoint has {n_old} speakers, cannot shrink it to {n_src}")
    if n_old == n_src:
        return state
    gen = torch.Generator().manual_seed(0)  # same start on every run
    out = dict(state)
    for key in (SPEAKER_LAYER + ".weight", SPEAKER_LAYER + ".bias"):
        old = state[key]
        per = old.unflatten(0, (n_old, -1))
        new = [per.mean(0) + NEW_SPEAKER_NOISE * per.std(0) * torch.randn(per.shape[1:], generator=gen).to(old)
               for _ in range(n_src - n_old)]
        out[key] = torch.cat([old, *new])
    return out


def load_model(n_src: int, device: str):
    from speechbrain.inference.separation import SepformerSeparation
    from speechbrain.utils.fetching import LocalStrategy

    source = SOURCES[n_src]
    model = SepformerSeparation.from_hparams(source, savedir=str(MODEL_DIR / source.split("/")[1]),
                                             run_opts={"device": device}, local_strategy=LocalStrategy.COPY)
    if model.hparams.num_spks != n_src:
        state, net = expand_state(model.mods.state_dict(), n_src), model.mods.masknet
        net.conv2d = torch.nn.Conv2d(net.conv2d.in_channels, net.conv2d.in_channels * n_src, 1).to(device)
        net.num_spks = model.hparams.num_spks = n_src
        model.mods.load_state_dict(state)
    return model


@torch.no_grad()
def evaluate(model, ds: MixDataset, device: str, max_items: int | None = VALID_MAX_ITEMS) -> dict:
    """Mean SI-SNRi overall and per gender combination (e.g. FM, MM) over up to max_items examples."""
    model.mods.eval()
    per = defaultdict(list)
    for i in range(min(len(ds), max_items or len(ds))):
        mix, srcs, genders = ds[i]
        est = model.separate_batch(mix[None].to(device))
        per["".join(sorted(genders))].append(si_snri(est, srcs[None].to(device), mix[None].to(device)).item())
    allv = [v for vs in per.values() for v in vs]
    return {"si_snri": float(np.mean(allv)), "n": len(allv),
            "by_gender": {g: round(float(np.mean(v)), 2) for g, v in sorted(per.items())}}


def _train_epoch(model, loader, opt, scaler, device: str, clip: float, max_steps: int | None,
                 deadline: float | None = None) -> tuple[float, bool]:
    """Returns (mean loss, ran_out_of_time)."""
    model.mods.train()
    losses, skipped = [], 0
    for step, (mix, srcs, _) in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        if deadline is not None and time.monotonic() > deadline:
            return (float(np.mean(losses)) if losses else float("nan")), True
        mix, srcs = mix.to(device), srcs.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            est = model.separate_batch(mix)
        loss = get_si_snr_with_pitwrapper(srcs, est.float()).mean()  # SI-SNR in fp32: fp16 energies overflow
        if not torch.isfinite(loss):
            skipped += 1
            if skipped in (1, 10, 100) or skipped % 1000 == 0:
                log.warning("non-finite loss: %d batches skipped so far", skipped)
            opt.zero_grad(set_to_none=True)
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.mods.parameters(), clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if (step + 1) % PROGRESS_EVERY == 0:
            log.info("  step %d/%d loss %.2f", step + 1, len(loader), float(np.mean(losses[-PROGRESS_EVERY:])))
    return (float(np.mean(losses)) if losses else float("nan")), False


def run(train_csv: Path, valid_csv: Path, out_dir: Path, n_src: int, epochs: int = 20, crop_s: float = 4.0,
        lr: float = 2e-5, batch_size: int = 2, max_steps_per_epoch: int | None = None, device: str | None = None,
        clip: float = 5.0, max_hours: float | None = None, workers: int = 0, seed: int = 2026,
        init_ckpt: Path | None = None, augment: bool = False) -> dict:
    """max_hours counts from this call (data building before it is NOT included: lower it accordingly).

    init_ckpt: start from these weights (e.g. an earlier run's last.ckpt). Optimizer state starts fresh.
    augment: room reverb + noise on training (fresh per read) and validation (fixed VALID_AUG_SEED).
    """
    if init_ckpt and init_ckpt.resolve().parent == out_dir.resolve():
        raise SystemExit(f"--init-ckpt {init_ckpt} is inside out_dir: use a new out_dir so the old run is kept")
    if init_ckpt:
        seed += 1  # new shuffle/crop order: do not replay the earlier run's samples
    start = time.monotonic()
    deadline = start + max_hours * 3600 - EVAL_RESERVE_S if max_hours else None
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_ds = MixDataset(train_csv, crop_s=crop_s, seed=seed, augment=augment, aug_seed=None)
    valid_ds = MixDataset(valid_csv, max_s=VALID_MAX_S, augment=augment,
                          aug_seed=VALID_AUG_SEED if augment else None)
    if train_ds.n_src != n_src or valid_ds.n_src != n_src:
        raise SystemExit(f"CSV has {train_ds.n_src}/{valid_ds.n_src} sources, model expects {n_src}")
    model = load_model(n_src, device)
    if init_ckpt:
        model.mods.load_state_dict(expand_state(torch.load(init_ckpt, map_location=device, weights_only=True), n_src))
        log.info("weights loaded from %s", init_ckpt)
    for p in model.mods.parameters():
        p.requires_grad_(True)
    pre = evaluate(model, valid_ds, device)
    start_key = "init" if init_ckpt else "pretrained"
    log.info("%s valid SI-SNRi %.2f dB %s", start_key, pre["si_snri"], pre["by_gender"])
    summary = {"n_src": n_src, "lr": lr, "crop_s": crop_s, "batch_size": batch_size,
               f"{start_key}_valid_si_snri": pre["si_snri"], f"{start_key}_by_gender": pre["by_gender"],
               "best_valid_si_snri": pre["si_snri"], "best_epoch": 0, "history": [],
               "init_ckpt": str(init_ckpt) if init_ckpt else None, "augment": augment}
    torch.save(model.mods.state_dict(), out_dir / "best.ckpt")  # epoch 0 = starting weights, in case nothing improves
    loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers,
                                         drop_last=True, pin_memory=device == "cuda")
    opt = torch.optim.Adam(model.mods.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    for epoch in range(1, epochs + 1):
        loss, out_of_time = _train_epoch(model, loader, opt, scaler, device, clip, max_steps_per_epoch, deadline)
        val = evaluate(model, valid_ds, device)
        summary["history"].append({"epoch": epoch, "train_loss": loss, "valid_si_snri": val["si_snri"],
                                   "by_gender": val["by_gender"], "minutes": round((time.monotonic() - start) / 60, 1),
                                   "partial_epoch": out_of_time})
        log.info("epoch %d train loss %.2f valid SI-SNRi %.2f dB %s", epoch, loss, val["si_snri"], val["by_gender"])
        torch.save(model.mods.state_dict(), out_dir / "last.ckpt")
        if val["si_snri"] > summary["best_valid_si_snri"]:
            summary.update(best_valid_si_snri=val["si_snri"], best_epoch=epoch)
            torch.save(model.mods.state_dict(), out_dir / "best.ckpt")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        if out_of_time:
            log.warning("time budget %.1f h used, stopped inside epoch %d (checkpoints saved)", max_hours, epoch)
            break
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description="Fine-tune / evaluate SepFormer on IndoMix")
    ap.add_argument("train_csv", type=Path, nargs="?")
    ap.add_argument("valid_csv", type=Path, nargs="?")
    ap.add_argument("out_dir", type=Path, nargs="?")
    ap.add_argument("--n-src", type=int, choices=sorted(SOURCES), default=2)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--crop-s", type=float, default=4.0)
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--eval", type=Path, help="evaluate this CSV only (no training)")
    ap.add_argument("--ckpt", type=Path, help="fine-tuned weights for --eval (default: pretrained)")
    ap.add_argument("--init-ckpt", type=Path, help="resume training from these weights (e.g. ft2/last.ckpt)")
    ap.add_argument("--augment", action="store_true", help="synthetic room reverb + noise (train, valid, --eval)")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.eval:
        model = load_model(a.n_src, device)
        if a.ckpt:
            model.mods.load_state_dict(torch.load(a.ckpt, map_location=device, weights_only=True))
        ds = MixDataset(a.eval, augment=a.augment, aug_seed=VALID_AUG_SEED if a.augment else None)
        res = evaluate(model, ds, device, max_items=None)  # full-length test mixtures
        log.info("%s: SI-SNRi %.2f dB over %d mixtures, by gender %s", a.eval, res["si_snri"], res["n"], res["by_gender"])
        return
    if not (a.train_csv and a.valid_csv and a.out_dir):
        ap.error("train_csv, valid_csv and out_dir are required unless --eval is given")
    run(a.train_csv, a.valid_csv, a.out_dir, a.n_src, a.epochs, a.crop_s, a.lr, a.batch_size,
        device=device, max_hours=a.max_hours, workers=a.workers, init_ckpt=a.init_ckpt, augment=a.augment)


if __name__ == "__main__":
    main()
