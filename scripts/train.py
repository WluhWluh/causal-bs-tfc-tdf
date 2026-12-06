"""Minimal trainer for the Causal Band-Split 2-Stem TFC-TDF Separator.

Exposes only the hyperparameters used by the final winning recipe:
  - Architecture: band5_f0_16 + RepVGG + mul_skip + CSM + 256-pt transient bypass (L=0, 34.83 ms)
  - Data: 2-stem float16 caches, -20 dBFS per-song RMS alignment, balanced accompaniment remixing
  - Loss: Complex MSE + 0.2 Mag L1 + 0.05 BinSNR + 0.3 MB-TSNR + 0.2 MR-STFT + 0.4 WavLM-Base+

Examples:
  # 86-song MUSDB18-HQ recipe (200k steps)
  python scripts/train.py \
      --train-roots data/musdb86-fp16 \
      --valid-root data/musdb14-valid \
      --out outputs/musdb86_200k

  # 539-song multi-source pool recipe (200k steps)
  python scripts/train.py \
      --train-roots data/musdb80-fp16 data/moises240-fp16 data/medleydb20-fp16 data/fma199-fp16 \
      --valid-root data/musdb14-valid \
      --out outputs/pool539_200k
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causal_bs_tfc_tdf.dataset import (
    TwoStemPrefetcher,
    TwoStemSegmentStore,
    load_stereo_mmap,
    prepare_two_stem_batch,
    sample_two_stem_slots,
)
from causal_bs_tfc_tdf.frontend import (
    compute_transient_env,
    pack_complex,
    spectrogram,
    sqrt_hann_window,
    to_audio,
)
from causal_bs_tfc_tdf.losses import (
    DEFAULT_WAVLM_MODEL,
    DEFAULT_WAVLM_REVISION,
    FrozenWavLMPerceptualLoss,
    two_stem_objective,
)
from causal_bs_tfc_tdf.model import CausalBsTfcTdf, ModelConfig, infer_vocal_spec, strip_batch_norm


def _atomic_torch_save(payload: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(path)


def _serializable_args(args: argparse.Namespace) -> dict:
    out: dict = {}
    for k, v in vars(args).items():
        if isinstance(v, Path):
            out[k] = str(v)
        elif isinstance(v, list):
            out[k] = [str(x) if isinstance(x, Path) else x for x in v]
        else:
            out[k] = v
    return out


def _vocal_window(vocals: np.ndarray, length: int, stride: int) -> int:
    best, at = -1.0, 0
    for start in range(0, max(len(vocals) - length, 1), stride):
        energy = float(np.mean(vocals[start : start + length].astype(np.float64) ** 2))
        if energy > best:
            best, at = energy, start
    return at


@torch.no_grad()
def _predict_song(
    model: CausalBsTfcTdf,
    mixture: np.ndarray,
    config: ModelConfig,
    device: torch.device,
    window: torch.Tensor,
    short_window: torch.Tensor,
    audio_caches: dict,
) -> np.ndarray:
    audio = torch.from_numpy(np.array(mixture, dtype=np.float32, copy=True)).transpose(0, 1).to(device)
    spec = spectrogram(audio, config, window)
    frames = (spec.shape[1] // 8) * 8
    packed = pack_complex(spec[:, :frames].permute(1, 0, 2).unsqueeze(0))
    samples_needed = (frames - 1) * config.hop_length + config.n_fft
    env = compute_transient_env(
        audio[:, :samples_needed].unsqueeze(0),
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        short_n_fft=config.transient_n_fft,
        short_window=short_window,
    )
    vocal_spec = infer_vocal_spec(model, packed, env, frames, chunk=1024)
    left = torch.complex(vocal_spec[0, :, 0].float(), vocal_spec[0, :, 1].float())
    right = torch.complex(vocal_spec[0, :, 2].float(), vocal_spec[0, :, 3].float())
    waves = to_audio(torch.stack((left, right), dim=0), config, window, audio_caches)
    return waves.transpose(0, 1).cpu().numpy().astype(np.float32)


def _usdr(ref: np.ndarray, est: np.ndarray) -> float:
    r = ref.astype(np.float64)
    e = est.astype(np.float64)
    rp = float(np.sum(r * r))
    if rp <= 1e-12:
        return float("nan")
    ep = float(np.sum((r - e) ** 2))
    return float(10.0 * np.log10((rp + 1e-12) / (ep + 1e-12)))


@torch.no_grad()
def evaluate_validation(
    eval_model: CausalBsTfcTdf,
    valid_dirs: list[Path],
    config: ModelConfig,
    device: torch.device,
    window: torch.Tensor,
    short_window: torch.Tensor,
    audio_caches: dict,
    eval_seconds: float = 20.0,
    eval_warmup: float = 10.0,
) -> dict[str, float]:
    """Quick validation check (20 s loudest vocal window + 10 s causal warmup + BN fold gap)."""
    limit = int(eval_seconds * config.sample_rate)
    warm = int(eval_warmup * config.sample_rate)
    v_sdrs: list[float] = []
    a_sdrs: list[float] = []
    for song_dir in valid_dirs:
        mix_full = np.asarray(load_stereo_mmap(song_dir / "mixture.npy"), dtype=np.float32)
        voc_full = np.asarray(load_stereo_mmap(song_dir / "vocals.npy"), dtype=np.float32)
        start = _vocal_window(voc_full, limit, config.sample_rate * 5)
        w_start = max(0, start - warm)
        trim = start - w_start
        v_hat = _predict_song(
            eval_model, mix_full[w_start : start + limit], config, device, window, short_window, audio_caches
        )
        v_hat = v_hat[trim : trim + limit]
        n = min(len(v_hat), limit, len(mix_full) - start, len(voc_full) - start)
        v_ref = voc_full[start : start + n]
        m_ref = mix_full[start : start + n]
        v_sdrs.append(_usdr(v_ref, v_hat[:n]))
        a_sdrs.append(_usdr(m_ref - v_ref, m_ref - v_hat[:n]))

    plain = CausalBsTfcTdf(ModelConfig(use_bn=True, repvgg=True)).eval()
    plain.load_state_dict({k: v.detach().cpu() for k, v in eval_model.state_dict().items()})
    folded = strip_batch_norm(plain)
    px = torch.randn(1, 32, 4, config.bins)
    pe = torch.randn(1, 32, 4, config.transient_bins).abs()
    a, _ = plain(px, plain.zero_caches(1, torch.device("cpu")), pe)
    b, _ = folded(px, folded.zero_caches(1, torch.device("cpu")), pe)
    fold_gap = float((a - b).abs().max() / max(float(a.abs().max()), 1e-3))

    v_arr = [x for x in v_sdrs if np.isfinite(x)]
    a_arr = [x for x in a_sdrs if np.isfinite(x)]
    return {
        "scoredSongs": len(v_arr),
        "vocalUsdrMedian": round(float(np.median(v_arr)), 4) if v_arr else float("nan"),
        "vocalUsdrMean": round(float(np.mean(v_arr)), 4) if v_arr else float("nan"),
        "accompUsdrMean": round(float(np.mean(a_arr)), 4) if a_arr else float("nan"),
        "foldGap": fold_gap,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Data & output
    p.add_argument("--train-roots", type=Path, nargs="+", required=True, help="One or more 2-stem cache directories.")
    p.add_argument("--valid-root", type=Path, default=None, help="Optional held-out validation cache directory.")
    p.add_argument("--out", type=Path, required=True, help="Output directory for checkpoints and logs.")
    p.add_argument("--resume", type=Path, default=None, help="Optional full checkpoint (.pt) to resume from.")
    # Optimization schedule
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--frames", type=int, default=512, help="STFT frames per training crop (multiple of 8; 512 ~= 5.94 s).")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-floor", type=float, default=0.05, help="Cosine decay floor as fraction of --lr.")
    p.add_argument("--warmup", type=int, default=2_000, help="Linear warmup steps for LR and auxiliary losses.")
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=0)
    # Data sampling & augmentation
    p.add_argument("--song-rms-db", type=float, default=-20.0, help="Per-song active RMS alignment target in dBFS.")
    p.add_argument("--remix-prob", type=float, default=0.25, help="Probability of balanced cross-song accompaniment remix.")
    p.add_argument("--augment-db", type=float, default=2.2, help="Spectral EQ tilt/bell magnitude in dB (0 disables).")
    p.add_argument("--vocal-deess", type=float, default=0.5, help="Probability of stochastic 4-13 kHz vocal de-esser.")
    p.add_argument("--silent-pass", type=float, default=0.3, help="Probability of retaining low-vocal crops.")
    # Loss weights & WavLM distillation
    p.add_argument("--w-mag", type=float, default=0.2)
    p.add_argument("--w-binsnr", type=float, default=0.05)
    p.add_argument("--w-mbtsnr", type=float, default=0.3)
    p.add_argument("--w-mrstft", type=float, default=0.2)
    p.add_argument("--w-ssl", type=float, default=0.4, help="Frozen WavLM-Base+ perceptual loss weight (0 disables).")
    p.add_argument("--ssl-model", default=DEFAULT_WAVLM_MODEL)
    p.add_argument(
        "--ssl-revision",
        default=DEFAULT_WAVLM_REVISION,
        help="Pinned Hugging Face commit SHA for --ssl-model (pass empty string for latest).",
    )
    p.add_argument("--ssl-layers", default="4,6,8")
    # Runtime & checkpointing
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--prefetch-depth", type=int, default=4, help="Background prefetch queue depth (0 disables).")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--log-every", type=int, default=1_000)
    p.add_argument("--eval-every", type=int, default=20_000)
    p.add_argument("--save-every", type=int, default=20_000)
    p.add_argument("--rolling-every", type=int, default=5_000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.frames % 8 != 0:
        raise SystemExit(f"--frames must be a multiple of 8, got {args.frames}")

    valid_dirs: list[Path] = []
    if args.valid_root is not None:
        if not args.valid_root.is_dir():
            raise SystemExit(f"--valid-root does not exist or is not a directory: {args.valid_root}")
        valid_dirs = sorted(d for d in args.valid_root.iterdir() if d.is_dir())
        if not valid_dirs:
            raise SystemExit(f"--valid-root contains no song directories: {args.valid_root}")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = False
    if args.bf16 and device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            use_bf16 = True
        else:
            print(
                "WARNING: --bf16 requested but GPU does not support bfloat16; falling back to FP32.",
                flush=True,
            )
    use_cl = bool(args.channels_last and device.type == "cuda")
    cuda_cache_limit_bytes = 0
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        total_vram = torch.cuda.get_device_properties(device).total_memory
        if total_vram <= int(10.5 * 1024**3):
            cuda_cache_limit_bytes = int(total_vram * 0.85)

    config = ModelConfig(use_bn=True, repvgg=True)
    window = sqrt_hann_window(config.n_fft).to(device)
    short_window = torch.hann_window(config.transient_n_fft, periodic=True, device=device, dtype=torch.float32)

    store = TwoStemSegmentStore(args.train_roots, song_rms_db=args.song_rms_db)
    pool = list(range(len(store.songs)))
    samples_needed = (args.frames - 1) * config.hop_length + config.n_fft

    model = CausalBsTfcTdf(config).to(device)
    if use_cl:
        model = model.to(memory_format=torch.channels_last)
    model.train()

    ema_pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    if args.ema_decay > 0.0:
        for name, p in model.named_parameters():
            ema_pairs.append((name, p, p.detach().clone().float()))
        for name, b in model.named_buffers():
            if b.dtype.is_floating_point:
                ema_pairs.append((name, b, b.detach().clone().float()))
    ema_dict = {n: t for n, _, t in ema_pairs} if ema_pairs else None
    ema_sources = [p.detach() for _, p, _ in ema_pairs]
    ema_targets = [t for _, _, t in ema_pairs]

    ssl_loss_fn: FrozenWavLMPerceptualLoss | None = None
    if args.w_ssl > 0.0:
        rng_cpu = torch.get_rng_state()
        rng_cuda = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
        ssl_layers = tuple(int(x.strip()) for x in args.ssl_layers.split(",") if x.strip())
        ssl_loss_fn = FrozenWavLMPerceptualLoss(
            model_id=args.ssl_model,
            layers=ssl_layers,
            orig_sr=config.sample_rate,
            use_bf16=use_bf16,
            revision=(args.ssl_revision or None),
        ).to(device)
        torch.set_rng_state(rng_cpu)
        if rng_cuda is not None:
            torch.cuda.set_rng_state_all(rng_cuda)

    optimiser = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda")
    )
    rng = np.random.default_rng(args.seed)

    start_step = 0
    resume_state = None
    if args.resume is not None:
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(resume_state["model"], strict=True)
        if "optimiser" in resume_state:
            optimiser.load_state_dict(resume_state["optimiser"])
        start_step = int(resume_state.get("step", 0))
        saved_ema = resume_state.get("ema")
        if isinstance(saved_ema, dict) and ema_dict is not None:
            for name, target in ema_dict.items():
                src = saved_ema.get(name)
                if torch.is_tensor(src) and src.shape == target.shape:
                    target.copy_(src.to(device=target.device, dtype=target.dtype))
        if resume_state.get("sample_rng") is not None:
            try:
                rng.bit_generator.state = resume_state["sample_rng"]
            except Exception:
                pass
        if resume_state.get("torch_rng") is not None:
            try:
                torch.set_rng_state(resume_state["torch_rng"])
            except Exception:
                pass
        if resume_state.get("cuda_rng") is not None and device.type == "cuda":
            try:
                torch.cuda.set_rng_state_all(resume_state["cuda_rng"])
            except Exception:
                pass
        print(f"Resumed {args.resume} at step {start_step}", flush=True)

    prefetcher = (
        TwoStemPrefetcher(
            store,
            pool,
            args.batch_size,
            samples_needed,
            silent_pass=args.silent_pass,
            remix_prob=args.remix_prob,
            device=device,
            seed=args.seed + 1,
            depth=args.prefetch_depth,
            rng_state=(resume_state or {}).get("prefetch_rng"),
        )
        if args.prefetch_depth > 0
        else None
    )
    sync_buf = (
        None
        if prefetcher is not None
        else torch.empty(
            (args.batch_size, 2, samples_needed, 2),
            dtype=torch.float16 if device.type == "cuda" else torch.float32,
            pin_memory=(device.type == "cuda"),
        )
    )

    args.out.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    if (args.out / "history.json").exists():
        try:
            history = json.loads((args.out / "history.json").read_text(encoding="utf-8"))
        except Exception:
            history = []

    caches = model.zero_caches(args.batch_size, device)
    audio_caches: dict = {}
    train_args_dict = _serializable_args(args)
    cfg_dict = asdict(config)
    ssl_desc = f"{args.ssl_model}:L({args.ssl_layers})" if ssl_loss_fn is not None else "off"
    print(
        f"train: device={device}, pool={len(pool)} songs ({store.rms_summary()}), "
        f"steps={args.steps}, batch={args.batch_size}, frames={args.frames}, bf16={use_bf16}, "
        f"params={sum(p.numel() for p in model.parameters()):,}, remix={args.remix_prob}, "
        f"aug={args.augment_db}dB, deess={args.vocal_deess}, ssl={args.w_ssl} ({ssl_desc})",
        flush=True,
    )

    started = time.time()
    last_log = started
    last_log_step = start_step
    last_loss = float("nan")
    non_finite_steps = 0

    try:
        for step in range(start_step + 1, args.steps + 1):
            if step <= args.warmup:
                lr_scale = step / max(args.warmup, 1)
            else:
                progress = (step - args.warmup) / max(args.steps - args.warmup, 1)
                lr_scale = args.lr_floor + (1.0 - args.lr_floor) * 0.5 * (
                    1.0 + np.cos(np.pi * min(progress, 1.0))
                )
            for group in optimiser.param_groups:
                group["lr"] = args.lr * lr_scale

            aux_ramp = min(step / args.warmup, 1.0) if args.warmup > 0 else 1.0
            eff_mbtsnr = args.w_mbtsnr * aux_ramp
            eff_mrstft = args.w_mrstft * aux_ramp
            eff_ssl = (args.w_ssl * aux_ramp) if ssl_loss_fn is not None else 0.0

            if prefetcher is not None:
                batch_buf = prefetcher.take()
            else:
                assert sync_buf is not None
                slots = sample_two_stem_slots(
                    store,
                    rng,
                    pool,
                    args.batch_size,
                    samples_needed,
                    silent_pass=args.silent_pass,
                    remix_prob=args.remix_prob,
                )
                store.fill(sync_buf, slots, samples_needed, rng=rng)
                batch_buf = sync_buf

            mix_spec, voc_true, env = prepare_two_stem_batch(
                batch_buf,
                config,
                device,
                window,
                short_window,
                augment_db=args.augment_db,
                deess_prob=args.vocal_deess,
                audio_caches=audio_caches,
            )

            want_detail = (step == start_step + 1) or (step % args.log_every == 0)

            optimiser.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                voc_hat, _ = model(mix_spec, caches, env)
                loss, parts = two_stem_objective(
                    voc_hat,
                    voc_true,
                    mix_spec,
                    config,
                    window,
                    audio_caches,
                    w_mag=args.w_mag,
                    w_binsnr=args.w_binsnr,
                    w_mbtsnr=eff_mbtsnr,
                    w_mrstft=eff_mrstft,
                    w_ssl=eff_ssl,
                    ssl_loss_fn=ssl_loss_fn,
                    detail=want_detail,
                )

            if not torch.isfinite(loss):
                non_finite_steps += 1
                print(f"  [step {step}] WARNING: non-finite loss; skipping step", flush=True)
                continue

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, foreach=True)
            if not torch.isfinite(grad_norm):
                non_finite_steps += 1
                print(f"  [step {step}] WARNING: non-finite grad_norm; skipping step", flush=True)
                optimiser.zero_grad(set_to_none=True)
                continue

            optimiser.step()
            del voc_hat, loss
            if (
                ssl_loss_fn is not None
                and cuda_cache_limit_bytes > 0
                and torch.cuda.memory_reserved() > cuda_cache_limit_bytes
            ):
                torch.cuda.empty_cache()

            if ema_dict is not None:
                decay = min(args.ema_decay, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    torch._foreach_lerp_(ema_targets, ema_sources, 1.0 - decay)

            if want_detail:
                last_loss = parts["loss"]
                now = time.time()
                rate = max(step - last_log_step, 1) / max(now - last_log, 1e-6) if step > start_step + 1 else 0.0
                eta_min = (args.steps - step) / max(rate, 1e-6) / 60.0 if rate > 0 else 0.0
                last_log, last_log_step = now, step
                print(
                    f"  step {step:6d}  loss {parts['loss']:.4f}  stem {parts['stem']:.4f}  "
                    f"mag {parts['mag']:.4f}  mrstft {parts['mrstft']:.4f}  mbsnr {parts['mbtsnr']:+.3f}  "
                    f"binsnr {parts['binsnr']:+.3f}  ssl {parts['ssl']:.4f}  gn {float(grad_norm):.2f}  "
                    f"lr {args.lr * lr_scale:.1e}  {rate:.2f} steps/s  ~{eta_min:.0f}m left",
                    flush=True,
                )

            save_due = args.save_every > 0 and (step % args.save_every == 0)
            roll_due = args.rolling_every > 0 and (step % args.rolling_every == 0)
            if save_due or roll_due:
                payload = {
                    "model": model.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "ema": ema_dict,
                    "step": step,
                    "model_config": cfg_dict,
                    "train_config": train_args_dict,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                    "prefetch_rng": prefetcher.rng_state() if prefetcher is not None else None,
                    "sample_rng": rng.bit_generator.state,
                }
                if save_due:
                    _atomic_torch_save(payload, args.out / f"step{step:06d}.pt")
                if roll_due:
                    _atomic_torch_save(payload, args.out / "rolling.pt")

            if args.eval_every > 0 and step % args.eval_every == 0 and valid_dirs:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                eval_model = CausalBsTfcTdf(config).to(device).eval()
                eval_model.load_state_dict(ema_dict if ema_dict is not None else model.state_dict())
                val = evaluate_validation(
                    eval_model, valid_dirs, config, device, window, short_window, audio_caches
                )
                val["step"] = step
                val["trainLoss"] = last_loss
                val["nonFiniteSteps"] = non_finite_steps
                history.append(val)
                (args.out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
                print(
                    f"  [val step {step}] vocalUsdrMed {val['vocalUsdrMedian']:+.3f}  "
                    f"vocalUsdrMean {val['vocalUsdrMean']:+.3f}  accompUsdrMean {val['accompUsdrMean']:+.2f}  "
                    f"foldGap {val['foldGap']:.1e}",
                    flush=True,
                )
                del eval_model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        if prefetcher is not None:
            prefetcher.close()
        store.close()

    # Final full resume checkpoint + portable EMA release checkpoint (weights_only=True compatible)
    final_payload = {
        "model": model.state_dict(),
        "optimiser": optimiser.state_dict(),
        "ema": ema_dict,
        "step": args.steps,
        "model_config": cfg_dict,
        "train_config": train_args_dict,
    }
    _atomic_torch_save(final_payload, args.out / "checkpoint.pt")
    if ema_dict is not None:
        ema_cpu = {k: v.detach().cpu() for k, v in ema_dict.items()}
        _atomic_torch_save(
            {
                "model": ema_cpu,
                "step": args.steps,
                "model_config": cfg_dict,
                "train_config": train_args_dict,
            },
            args.out / "checkpoint-ema.pt",
        )
    elapsed = time.time() - started
    done = max(args.steps - start_step, 1)
    print(f"Training complete in {elapsed:.1f}s ({done / max(elapsed, 1e-6):.2f} steps/s)", flush=True)


if __name__ == "__main__":
    main()
