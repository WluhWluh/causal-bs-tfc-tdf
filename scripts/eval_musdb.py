"""Standard 50-song MUSDB18-HQ stereo benchmark (`museval` BSS-Eval v4, uSDR, 1 s cSDR, 5-band SNR, Silent Bleed).

Supports evaluating either PyTorch `.pt` checkpoints or exported `.tflite` flatbuffers on
MUSDB18-HQ `test` (either a raw MUSDB18-HQ `test/` WAV folder or a prepared `.npy` cache dir)
under both `no_agc` and zero-lookahead `causal_iir_gated` AGC.

Usage:
  python scripts/eval_musdb.py \
      --model weights/pool539-200k-ema.pt \
      --test-root /path/to/musdb18hq/test \
      --out outputs/eval-pool539-musdb50.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import multiprocessing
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
    align_env_numpy,
    causal_agc_gains,
    compute_transient_env,
    pack_complex,
    padded_frame_count,
    resolve_tflite_io,
    spectrogram,
    spectrogram_packed_numpy,
    sqrt_hann_window,
    synthesise_numpy,
    to_audio,
    transient_env_numpy,
)
from causal_bs_tfc_tdf.model import infer_vocal_spec, load_checkpoint_model

EVAL_SUBBANDS: tuple[tuple[str, float, float], ...] = (
    ("vocal_band_200_1600", 200.0, 1600.0),
    ("vocal_band_1600_5000", 1600.0, 5000.0),
    ("vocal_band_5000_11000", 5000.0, 11000.0),
    ("vocal_band_11025_16538", 11025.0, 16537.5),
    ("vocal_band_16538_22050", 16537.5, 22050.0),
)


def _load_stereo_file(song_dir: Path, stem: str) -> np.ndarray:
    npy = song_dir / f"{stem}.npy"
    if npy.exists():
        arr = np.load(npy, mmap_mode="r")
        if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] != 2:
            arr = arr.T
        return np.asarray(arr, dtype=np.float32)
    wav = song_dir / f"{stem}.wav"
    if wav.exists():
        data, sr = sf.read(str(wav), dtype="float32", always_2d=True)
        if sr != SAMPLE_RATE:
            raise SystemExit(f"{wav}: expected {SAMPLE_RATE} Hz, got {sr}")
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        return data
    raise FileNotFoundError(f"Missing {stem}.npy or {stem}.wav in {song_dir}")


def load_song_references(song_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    voc = _load_stereo_file(song_dir, "vocals")
    has_stems = all(
        (song_dir / f"{s}.npy").exists() or (song_dir / f"{s}.wav").exists()
        for s in ("drums", "bass", "other")
    )
    if has_stems:
        acc = (
            _load_stereo_file(song_dir, "drums")
            + _load_stereo_file(song_dir, "bass")
            + _load_stereo_file(song_dir, "other")
        )
        mix = (voc + acc).astype(np.float32)
    else:
        mix = _load_stereo_file(song_dir, "mixture")
        acc = (mix - voc).astype(np.float32)
    n = min(len(mix), len(voc), len(acc))
    return mix[:n], voc[:n], acc[:n]


def compute_usdr(ref: np.ndarray, est: np.ndarray) -> float:
    r = ref.astype(np.float64)
    e = est.astype(np.float64)
    rp = float(np.sum(r * r))
    if rp <= 1e-12:
        return float("nan")
    ep = float(np.sum((r - e) ** 2))
    return float(10.0 * np.log10((rp + 1e-12) / (ep + 1e-12)))


def compute_chunk_csdr(ref: np.ndarray, est: np.ndarray, chunk_samples: int = SAMPLE_RATE) -> float:
    r = ref.astype(np.float64)
    e = est.astype(np.float64)
    n_chunks = min(len(r), len(e)) // chunk_samples
    if n_chunks <= 0:
        return float("nan")
    u = n_chunks * chunk_samples
    rc = r[:u].reshape(n_chunks, chunk_samples, -1)
    ec = e[:u].reshape(n_chunks, chunk_samples, -1)
    rp = np.sum(rc * rc, axis=(1, 2))
    ep = np.sum((rc - ec) ** 2, axis=(1, 2))
    valid = rp > 1e-8
    if not np.any(valid):
        return float("nan")
    return float(np.median(10.0 * np.log10((rp[valid] + 1e-12) / (ep[valid] + 1e-12))))


def compute_vocal_bands_and_bleed(
    v_ref: np.ndarray,
    v_hat: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    size: int = 2048,
    hop: int = 512,
) -> dict[str, float]:
    """Compute active-frame 5-band vocal SNR (dB) and 200 ms-eroded silent vocal bleed (dB)."""
    n = min(len(v_ref), len(v_hat))
    n_fr = (n - size) // hop
    if n_fr <= 0:
        out = {name: float("nan") for name, _, _ in EVAL_SUBBANDS}
        out["vocal_silent_bleed_db"] = float("nan")
        return out

    idx = np.arange(size)[None, :] + hop * np.arange(n_fr)[:, None]
    win = np.hanning(size)
    freqs = np.fft.rfftfreq(size, 1.0 / float(sample_rate))
    v_mono = v_ref[:n].mean(1).astype(np.float64)
    vh_mono = v_hat[:n].mean(1).astype(np.float64)

    v_spec = np.fft.rfft(v_mono[idx] * win, axis=1)
    spec_power = np.mean(np.abs(v_spec) ** 2, axis=1)
    active = spec_power > (spec_power.max() * 1e-4)

    pv = np.abs(v_spec[active]) ** 2
    pe = np.abs(np.fft.rfft((vh_mono[idx[active]] - v_mono[idx[active]]) * win, axis=1)) ** 2

    out: dict[str, float] = {}
    for name, lo, hi in EVAL_SUBBANDS:
        mask = (freqs >= lo) & (freqs < hi)
        pv_sum = float(pv[:, mask].sum() + 1e-20)
        pe_sum = float(pe[:, mask].sum() + 1e-20)
        out[name] = float(10.0 * np.log10(pv_sum / pe_sum))

    v_pow = np.mean(v_mono[idx] ** 2, axis=1)
    silent_mask = v_pow < (v_pow.max() * 1e-4)
    # Erode silent mask by 17 frames (~200 ms) on both sides
    pad = np.pad(silent_mask.astype(np.int32), (17, 17), constant_values=0)
    clean_silent = np.ones_like(silent_mask, dtype=bool)
    for k in range(35):
        clean_silent &= pad[k : k + len(silent_mask)] == 1

    bleed_db = float("nan")
    if np.any(clean_silent):
        e_hat = float(np.mean(vh_mono[idx[clean_silent]] ** 2))
        bleed_db = float(10.0 * np.log10((e_hat + 1e-20) / (float(v_pow.max()) + 1e-20)))
    out["vocal_silent_bleed_db"] = bleed_db
    return out


def _score_song_worker(args: tuple[str, str, np.ndarray, int, bool]) -> tuple[str, str, dict[str, float]]:
    mode, song_dir_str, v_hat, sr, run_museval = args
    song_dir = Path(song_dir_str)
    mix, v_ref, a_ref = load_song_references(song_dir)
    n = min(len(v_hat), len(mix), len(v_ref), len(a_ref))
    v_h = v_hat[:n]
    a_h = (mix[:n] - v_h).astype(np.float32)

    row: dict[str, float] = {}
    if run_museval:
        import museval

        scores = museval.metrics.bss_eval(
            np.stack((v_ref[:n], a_ref[:n])).astype(np.float64),
            np.stack((v_h, a_h)).astype(np.float64),
            window=sr,
            hop=sr,
            compute_permutation=False,
        )
        sdr, isr, sir, sar = scores[0], scores[1], scores[2], scores[3]

        def _med(arr: np.ndarray, idx: int) -> float:
            vals = np.asarray(arr[idx], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            return float(np.median(vals)) if vals.size else float("nan")

        row.update(
            {
                "vocal_museval_sdr": _med(sdr, 0),
                "accomp_museval_sdr": _med(sdr, 1),
                "vocal_museval_isr": _med(isr, 0),
                "accomp_museval_isr": _med(isr, 1),
                "vocal_museval_sir": _med(sir, 0),
                "accomp_museval_sir": _med(sir, 1),
                "vocal_museval_sar": _med(sar, 0),
                "accomp_museval_sar": _med(sar, 1),
            }
        )

    row["vocal_usdr"] = compute_usdr(v_ref[:n], v_h)
    row["accomp_usdr"] = compute_usdr(a_ref[:n], a_h)
    row["vocal_chunk_csdr"] = compute_chunk_csdr(v_ref[:n], v_h, chunk_samples=sr)
    row["accomp_chunk_csdr"] = compute_chunk_csdr(a_ref[:n], a_h, chunk_samples=sr)
    row.update(compute_vocal_bands_and_bleed(v_ref[:n], v_h, sample_rate=sr))
    row["duration_sec"] = float(n / sr)

    del mix, v_ref, a_ref, a_h, v_h
    gc.collect()
    return mode, song_dir.name, row


def _summarize(per_song: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    if not per_song:
        return {}
    metrics = list(next(iter(per_song.values())).keys())
    out: dict[str, dict[str, float]] = {}
    for m in metrics:
        vals = np.array([row[m] for row in per_song.values()], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            out[m] = {
                "median": round(float(np.median(vals)), 4),
                "mean": round(float(np.mean(vals)), 4),
                "n": int(vals.size),
            }
    return out


class _Predictor:
    """Loads a PyTorch checkpoint or TFLite flatbuffer once and runs song inference."""

    def __init__(self, model_path: Path, device_str: str = "auto") -> None:
        self.is_tflite = model_path.suffix.lower() == ".tflite"
        if self.is_tflite:
            try:
                from ai_edge_litert.interpreter import Interpreter  # type: ignore

                self.interp = Interpreter(model_path=str(model_path))
            except Exception:
                import tensorflow as tf

                self.interp = tf.lite.Interpreter(model_path=str(model_path))
            self.interp.allocate_tensors()
            self.io = resolve_tflite_io(self.interp)
            self.block_frames = int(self.io["packed"]["shape"][1])
            self.cache_size = int(self.io["cache_in"]["shape"][1])
        else:
            import torch

            self.device = torch.device(
                ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
            )
            self.model = load_checkpoint_model(model_path, device=self.device, fold_bn=True)
            self.cfg = self.model.config
            self.win_cpu = sqrt_hann_window(self.cfg.n_fft)
            self.swin_cpu = torch.hann_window(self.cfg.transient_n_fft, periodic=True, dtype=torch.float32)

    def predict(self, mixture: np.ndarray) -> np.ndarray:
        orig_len = len(mixture)
        if self.is_tflite:
            bf = self.block_frames
            n_frames = padded_frame_count(orig_len, N_FFT, HOP, bf)
            need = (n_frames - 1) * HOP + N_FFT
            padded = np.pad(mixture, ((0, max(0, need - orig_len)), (0, 0)))
            packed = spectrogram_packed_numpy(padded)[:n_frames]
            env_aligned = align_env_numpy(transient_env_numpy(padded)[:n_frames])
            cache = np.zeros((1, self.cache_size), dtype=np.float32)
            vspec = np.empty_like(packed)
            for s in range(0, n_frames, bf):
                e = s + bf
                self.interp.set_tensor(self.io["packed"]["index"], packed[s:e][None])
                self.interp.set_tensor(self.io["env"]["index"], env_aligned[s:e][None])
                self.interp.set_tensor(self.io["cache_in"]["index"], cache)
                self.interp.invoke()
                vspec[s:e] = self.interp.get_tensor(self.io["vocal"]["index"])[0]
                cache = self.interp.get_tensor(self.io["cache_out"]["index"]).copy()
            return synthesise_numpy(vspec)[:orig_len].astype(np.float32)

        import torch

        cfg = self.cfg
        n_frames = padded_frame_count(orig_len, cfg.n_fft, cfg.hop_length, cfg.frames_per_block)
        need = (n_frames - 1) * cfg.hop_length + cfg.n_fft
        padded = np.pad(mixture, ((0, max(0, need - orig_len)), (0, 0)))
        audio_cpu = torch.from_numpy(padded).transpose(0, 1)
        spec = spectrogram(audio_cpu, cfg, self.win_cpu)
        frames = (spec.shape[1] // 8) * 8
        packed = pack_complex(spec[:, :frames].permute(1, 0, 2).unsqueeze(0))
        env = compute_transient_env(
            audio_cpu[:, : (frames - 1) * cfg.hop_length + cfg.n_fft].unsqueeze(0),
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            short_n_fft=cfg.transient_n_fft,
            short_window=self.swin_cpu,
        )
        vspec = infer_vocal_spec(self.model, packed, env, frames, chunk=1024)
        left = torch.complex(vspec[0, :, 0].float(), vspec[0, :, 1].float())
        right = torch.complex(vspec[0, :, 2].float(), vspec[0, :, 3].float())
        voc = to_audio(torch.stack((left, right), dim=0), cfg, self.win_cpu).transpose(0, 1).numpy()
        return voc[:orig_len].astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="Path to .pt checkpoint or .tflite flatbuffer.")
    parser.add_argument("--test-root", type=Path, required=True, help="MUSDB18-HQ test/ directory (WAV or .npy).")
    parser.add_argument("--agc-modes", default="no_agc,causal_iir_gated", help="Comma-separated: no_agc, causal_iir_gated.")
    parser.add_argument("--skip-museval", action="store_true", help="Skip BSS-Eval v4 museval (compute uSDR/cSDR/5-band/bleed only).")
    parser.add_argument("--workers", type=int, default=2, help="Spawned worker processes for scoring.")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate first N songs (0 = all).")
    parser.add_argument("--device", default="auto", help="PyTorch device (`auto`, `cuda`, `cpu`).")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    valid_agc_modes = ("no_agc", "causal_iir_gated")
    modes = [m.strip() for m in args.agc_modes.split(",") if m.strip()]
    if not modes:
        raise SystemExit(f"--agc-modes must specify at least one mode: {', '.join(valid_agc_modes)}")
    bad_modes = [m for m in modes if m not in valid_agc_modes]
    if bad_modes:
        raise SystemExit(f"Unsupported --agc-modes {bad_modes}; allowed: {', '.join(valid_agc_modes)}")
    if not args.skip_museval:
        try:
            import museval  # noqa: F401
        except ImportError as exc:
            raise SystemExit(
                "museval is required unless --skip-museval is set. Install with `pip install museval`."
            ) from exc
    if not args.test_root.is_dir():
        raise SystemExit(f"--test-root does not exist or is not a directory: {args.test_root}")
    song_dirs = sorted(d for d in args.test_root.iterdir() if d.is_dir())
    if args.limit > 0:
        song_dirs = song_dirs[: args.limit]
    if not song_dirs:
        raise SystemExit(f"No song directories found in {args.test_root}")

    t0 = time.time()
    predictor = _Predictor(args.model, device_str=args.device)
    per_song: dict[str, dict[str, dict[str, float]]] = {m: {} for m in modes}
    mp_ctx = multiprocessing.get_context("spawn")
    inflight: list = []

    def _drain() -> None:
        fut = inflight.pop(0)
        mode, name, row = fut.result()
        per_song[mode][name] = row
        done = sum(len(v) for v in per_song.values())
        total = len(song_dirs) * len(modes)
        if done % 5 == 0 or done == total:
            print(f"[eval] {done}/{total} done ({time.time() - t0:.1f}s)", flush=True)

    with ProcessPoolExecutor(max_workers=max(1, args.workers), mp_context=mp_ctx) as pool:
        for song_dir in song_dirs:
            mix, _, _ = load_song_references(song_dir)
            for mode in modes:
                gain = causal_agc_gains(mix, SAMPLE_RATE).astype(np.float32) if mode == "causal_iir_gated" else None
                feed = (mix * gain[:, None]).astype(np.float32) if gain is not None else mix
                v_hat = predictor.predict(feed)
                if gain is not None:
                    v_hat = (v_hat / np.maximum(gain[:, None], 1e-6)).astype(np.float32)
                inflight.append(
                    pool.submit(_score_song_worker, (mode, str(song_dir), v_hat, SAMPLE_RATE, not args.skip_museval))
                )
                if len(inflight) >= max(2, args.workers * 2):
                    _drain()
            del mix
            gc.collect()
        while inflight:
            _drain()

    payload = {
        "model": str(args.model),
        "testRoot": str(args.test_root),
        "songs": len(song_dirs),
        "elapsedSec": round(time.time() - t0, 1),
        "summary": {m: _summarize(per_song[m]) for m in modes},
        "perSong": per_song,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
