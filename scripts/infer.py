"""Lightweight stereo WAV vocal/accompaniment separator (PyTorch .pt or LiteRT/TFLite .tflite).

Examples:
  # Using PyTorch EMA checkpoint
  python scripts/infer.py --input mix.wav --checkpoint weights/pool539-200k-ema.pt --out-dir out/

  # Using exported TFLite flatbuffer (exact 8-frame streaming blocks + optional 0-lookahead AGC)
  python scripts/infer.py --input mix.wav --tflite weights/pool539-200k-fp16.tflite --agc --out-dir out/
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causal_bs_tfc_tdf.frontend import (
    HOP,
    N_FFT,
    SAMPLE_RATE,
    WOLA_DELAY_SAMPLES,
    align_env_numpy,
    causal_agc_gains,
    compute_transient_env,
    pack_complex,
    resolve_tflite_io,
    spectrogram,
    spectrogram_packed_numpy,
    sqrt_hann_window,
    synthesise_numpy,
    to_audio,
    transient_env_numpy,
)
from causal_bs_tfc_tdf.model import ModelConfig, infer_vocal_spec, load_checkpoint_model


def _read_stereo_44k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    if sr != SAMPLE_RATE:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(sr, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, sr // g, axis=0).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def separate_pytorch(
    mixture: np.ndarray,
    checkpoint: Path,
    *,
    device_str: str = "auto",
    fold_bn: bool = True,
) -> np.ndarray:
    import torch

    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str)
    model = load_checkpoint_model(checkpoint, device=dev, fold_bn=fold_bn)
    cfg = model.config
    win = sqrt_hann_window(cfg.n_fft).to(dev)
    swin = torch.hann_window(cfg.transient_n_fft, periodic=True, device=dev, dtype=torch.float32)

    orig_len = len(mixture)
    # Zero-pad WOLA_DELAY_SAMPLES (1536) on both ends so every output sample has full 4-frame WOLA overlap
    lead = WOLA_DELAY_SAMPLES
    padded_core = np.pad(mixture, ((lead, lead), (0, 0)))
    min_frames = max(8, ((1 + max(len(padded_core) - cfg.n_fft, 0) // cfg.hop_length) + 7) // 8 * 8)
    need_samples = (min_frames - 1) * cfg.hop_length + cfg.n_fft
    padded = np.pad(padded_core, ((0, max(0, need_samples - len(padded_core))), (0, 0)))

    audio_t = torch.from_numpy(padded).transpose(0, 1).to(dev)
    spec = spectrogram(audio_t, cfg, win)
    frames = (spec.shape[1] // 8) * 8
    packed = pack_complex(spec[:, :frames].permute(1, 0, 2).unsqueeze(0))
    env = compute_transient_env(
        audio_t[:, : (frames - 1) * cfg.hop_length + cfg.n_fft].unsqueeze(0),
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        short_n_fft=cfg.transient_n_fft,
        short_window=swin,
    )
    vspec = infer_vocal_spec(model, packed, env, frames, chunk=1024)
    left = torch.complex(vspec[0, :, 0].float(), vspec[0, :, 1].float())
    right = torch.complex(vspec[0, :, 2].float(), vspec[0, :, 3].float())
    voc = to_audio(torch.stack((left, right), dim=0), cfg, win).transpose(0, 1).cpu().numpy()
    return voc[lead : lead + orig_len].astype(np.float32)


def separate_tflite(mixture: np.ndarray, tflite_path: Path) -> np.ndarray:
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore

        interp = Interpreter(model_path=str(tflite_path))
    except Exception:
        import tensorflow as tf

        interp = tf.lite.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    io = resolve_tflite_io(interp)
    block_frames = int(io["packed"]["shape"][1])
    cache_size = int(io["cache_in"]["shape"][1])

    orig_len = len(mixture)
    lead = WOLA_DELAY_SAMPLES
    padded_core = np.pad(mixture, ((lead, lead), (0, 0)))
    n_frames = max(
        block_frames,
        ((1 + max(len(padded_core) - N_FFT, 0) // HOP) + block_frames - 1) // block_frames * block_frames,
    )
    need_samples = (n_frames - 1) * HOP + N_FFT
    padded = np.pad(padded_core, ((0, max(0, need_samples - len(padded_core))), (0, 0)))

    packed = spectrogram_packed_numpy(padded)[:n_frames]  # (T, 1024, 4)
    env_aligned = align_env_numpy(transient_env_numpy(padded)[:n_frames])  # (T, 128, 4)
    cache = np.zeros((1, cache_size), dtype=np.float32)

    vocal_spec = np.empty_like(packed)
    for start in range(0, n_frames, block_frames):
        end = start + block_frames
        interp.set_tensor(io["packed"]["index"], packed[start:end][None])
        interp.set_tensor(io["env"]["index"], env_aligned[start:end][None])
        interp.set_tensor(io["cache_in"]["index"], cache)
        interp.invoke()
        vocal_spec[start:end] = interp.get_tensor(io["vocal"]["index"])[0]
        cache = interp.get_tensor(io["cache_out"]["index"]).copy()

    return synthesise_numpy(vocal_spec)[lead : lead + orig_len].astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="Input stereo audio file (WAV/FLAC/etc.).")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--checkpoint", type=Path, help="PyTorch .pt checkpoint path.")
    grp.add_argument("--tflite", type=Path, help="Exported .tflite model path.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/infer"))
    parser.add_argument("--agc", action="store_true", help="Apply 0-lookahead `causal_iir_gated` AGC before model and undo after.")
    parser.add_argument("--device", default="auto", help="PyTorch device (`auto`, `cuda`, `cpu`).")
    args = parser.parse_args()

    t0 = time.time()
    mix = _read_stereo_44k(args.input)
    gain = causal_agc_gains(mix, SAMPLE_RATE).astype(np.float32) if args.agc else None
    feed = (mix * gain[:, None]).astype(np.float32) if gain is not None else mix

    if args.checkpoint is not None:
        voc = separate_pytorch(feed, args.checkpoint, device_str=args.device)
    else:
        voc = separate_tflite(feed, args.tflite)

    if gain is not None:
        voc = (voc / np.maximum(gain[:, None], 1e-6)).astype(np.float32)
    acc = (mix - voc).astype(np.float32)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem
    voc_path = args.out_dir / f"{stem}_vocals.wav"
    acc_path = args.out_dir / f"{stem}_accomp.wav"
    sf.write(str(voc_path), voc, SAMPLE_RATE, subtype="PCM_16")
    sf.write(str(acc_path), acc, SAMPLE_RATE, subtype="PCM_16")
    dur = len(mix) / float(SAMPLE_RATE)
    elapsed = time.time() - t0
    print(f"Separated {dur:.1f}s in {elapsed:.2f}s (RTF={elapsed / max(dur, 1e-6):.3f}x): {voc_path}, {acc_path}")


if __name__ == "__main__":
    main()
