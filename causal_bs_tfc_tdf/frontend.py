"""STFT/WOLA frontend, 256-pt causal transient envelope, and streaming `causal_iir_gated` AGC.

Provides matched PyTorch (training / GPU inference) and NumPy (TFLite / host reference)
implementations so PyTorch and TFLite pipelines agree to float32 precision.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .model import BAND_BINS, BAND_POSITIONS, ModelConfig

SAMPLE_RATE = 44_100
N_FFT = 2_048
HOP = 512
BINS = 1_024
SHORT_N_FFT = 256
SHORT_BINS = 128
WOLA_DELAY_SAMPLES = N_FFT - HOP  # 1536 samples = 34.83 ms at 44.1 kHz
AGC_TARGET_DB = -20.0


# --------------------------------------------------------------------------- #
# PyTorch frontend (training & PyTorch inference)
# --------------------------------------------------------------------------- #


def sqrt_hann_window(n_fft: int = N_FFT) -> torch.Tensor:
    return torch.sqrt(torch.hann_window(n_fft, periodic=True, dtype=torch.float64)).to(torch.float32)


def spectrogram(waves: torch.Tensor, config: ModelConfig, window: torch.Tensor) -> torch.Tensor:
    """`(N, samples)` real -> `(N, T, 1024)` complex (`center=False`, Nyquist dropped)."""
    spec = torch.stft(
        waves,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        window=window,
        center=False,
        return_complex=True,
    )
    return spec.permute(0, 2, 1)[:, :, : config.bins]


def pack_complex(frames: torch.Tensor) -> torch.Tensor:
    """`(B, T, 2, 1024)` complex -> `(B, T, 4, 1024)` real `(L_re, L_im, R_re, R_im)`."""
    left, right = frames[..., 0, :], frames[..., 1, :]
    return torch.stack((left.real, left.imag, right.real, right.imag), dim=2).contiguous()


def to_audio(
    spec: torch.Tensor,
    config: ModelConfig,
    window: torch.Tensor,
    caches: dict | None = None,
) -> torch.Tensor:
    """Vectorized causal WOLA iSTFT: `(N, T, 1024)` complex -> `(N, samples)` real."""
    n_batch, n_frames, _ = spec.shape
    padded = F.pad(spec, (0, 1))  # restore zero Nyquist bin -> 1025
    time_frames = torch.fft.irfft(padded, n=config.n_fft, dim=-1) * window
    blocks = time_frames.permute(0, 2, 1)  # (N, n_fft, T)
    length = (n_frames - 1) * config.hop_length + config.n_fft
    signal = F.fold(
        blocks,
        output_size=(1, length),
        kernel_size=(1, config.n_fft),
        stride=(1, config.hop_length),
    ).view(n_batch, length)

    key = ("wola_norm", n_frames, length, str(window.device))
    if caches is not None and key in caches:
        norm = caches[key]
    else:
        squares = (window * window).view(1, config.n_fft, 1).expand(1, config.n_fft, n_frames)
        norm = F.fold(
            squares,
            output_size=(1, length),
            kernel_size=(1, config.n_fft),
            stride=(1, config.hop_length),
        ).view(1, length)
        if caches is not None:
            caches[key] = norm
    return signal / norm.clamp_min(1e-8)


def compute_transient_env(
    waves: torch.Tensor,
    n_fft: int = N_FFT,
    hop_length: int = HOP,
    short_n_fft: int = SHORT_N_FFT,
    short_window: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal 256-pt `log1p(|rfft|)` transient envelope aligned to STFT frames (0 lookahead).

    Takes the newest `hop_length` (512) samples of each 2048-sample STFT window and splits them
    into two contiguous 256-sample sub-frames (5.8 ms each at 44.1 kHz).

    Args:
        waves: `(B, 2, samples)` or `(2, samples)` stereo waveform.

    Returns:
        `(B, T, 4, 128)` float32 tensor with channels `(L_sub0, L_sub1, R_sub0, R_sub1)`.
    """
    if waves.ndim == 2:
        waves = waves.unsqueeze(0)
    batch, channels, samples = waves.shape
    num_frames = 1 + (samples - n_fft) // hop_length
    if num_frames <= 0:
        raise ValueError(f"waves too short ({samples} samples) for n_fft={n_fft}")

    sub_per_frame = hop_length // short_n_fft
    offset = n_fft - hop_length
    tail = waves[..., offset : offset + num_frames * hop_length]
    subframes = tail.reshape(batch, channels, num_frames, sub_per_frame, short_n_fft)

    win = (
        torch.hann_window(short_n_fft, periodic=True, device=waves.device, dtype=waves.dtype)
        if short_window is None
        else short_window
    )
    windowed = subframes * win.view(1, 1, 1, 1, short_n_fft)
    spec = torch.fft.rfft(windowed, n=short_n_fft, dim=-1)[..., : short_n_fft // 2]
    env = torch.log1p(spec.abs())
    return env.permute(0, 2, 1, 3, 4).reshape(batch, num_frames, 4, short_n_fft // 2).contiguous()


# --------------------------------------------------------------------------- #
# NumPy host reference (for TFLite export & mobile/CPU streaming inference)
# --------------------------------------------------------------------------- #


def sqrt_hann_numpy(n_fft: int = N_FFT) -> np.ndarray:
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)
    return np.sqrt(w).astype(np.float32)


def hann_periodic_numpy(n: int = SHORT_N_FFT) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n, dtype=np.float64) / n)).astype(np.float32)


def spectrogram_packed_numpy(waves: np.ndarray) -> np.ndarray:
    """`(samples, 2)` float32 -> `(T, 1024, 4)` float32 NHWC `(L_re, L_im, R_re, R_im)`."""
    arr = np.asarray(waves, dtype=np.float32)
    frames = 1 + (len(arr) - N_FFT) // HOP
    win = sqrt_hann_numpy(N_FFT)
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(frames)[:, None]
    spec = np.fft.rfft(arr[idx] * win[None, :, None], n=N_FFT, axis=1)[:, :BINS, :]
    out = np.empty((frames, BINS, 4), dtype=np.float32)
    out[..., 0] = spec[:, :, 0].real
    out[..., 1] = spec[:, :, 0].imag
    out[..., 2] = spec[:, :, 1].real
    out[..., 3] = spec[:, :, 1].imag
    return out


def transient_env_numpy(waves: np.ndarray) -> np.ndarray:
    """`(samples, 2)` float32 -> `(T, 128, 4)` float32 `(L_sub0, L_sub1, R_sub0, R_sub1)`."""
    arr = np.asarray(waves, dtype=np.float32)
    frames = 1 + (len(arr) - N_FFT) // HOP
    tail = arr[WOLA_DELAY_SAMPLES : WOLA_DELAY_SAMPLES + frames * HOP]
    sub = tail.reshape(frames, 2, SHORT_N_FFT, 2)
    windowed = sub * hann_periodic_numpy(SHORT_N_FFT)[None, None, :, None]
    spec = np.fft.rfft(windowed, n=SHORT_N_FFT, axis=2)[:, :, :SHORT_BINS, :]
    env = np.log1p(np.abs(spec)).astype(np.float32)
    out = np.empty((frames, SHORT_BINS, 4), dtype=np.float32)
    out[..., 0] = env[:, 0, :, 0]
    out[..., 1] = env[:, 1, :, 0]
    out[..., 2] = env[:, 0, :, 1]
    out[..., 3] = env[:, 1, :, 1]
    return out


def align_env_numpy(
    transient_env: np.ndarray,
    band_bins: tuple[int, ...] = BAND_BINS,
    band_positions: tuple[int, ...] = BAND_POSITIONS,
    bins: int = BINS,
    transient_bins: int = SHORT_BINS,
) -> np.ndarray:
    """Align `(T, 128, 4)` transient envelope to the 128 perceptual trunk positions for TFLite."""
    env = np.asarray(transient_env, dtype=np.float32)
    frames = env.shape[0]
    ratio = bins // transient_bins
    pieces = []
    offset = 0
    for b_bins, pos in zip(band_bins, band_positions):
        e_bins = b_bins // ratio
        seg = env[:, offset : offset + e_bins, :]
        offset += e_bins
        if pos == e_bins:
            pieces.append(seg)
        elif pos > e_bins:
            pieces.append(np.repeat(seg, pos // e_bins, axis=1))
        else:
            pieces.append(seg.reshape(frames, pos, e_bins // pos, 4).mean(axis=2))
    return np.concatenate(pieces, axis=1).astype(np.float32)


def synthesise_numpy(vocal_spec: np.ndarray) -> np.ndarray:
    """`(T, 1024, 4)` NHWC complex vocal spec -> `(samples, 2)` float32 stereo waveform."""
    frames = vocal_spec.shape[0]
    cspec = np.stack(
        (
            vocal_spec[..., 0] + 1j * vocal_spec[..., 1],
            vocal_spec[..., 2] + 1j * vocal_spec[..., 3],
        ),
        axis=-1,
    )
    padded = np.concatenate([cspec, np.zeros((frames, 1, 2), dtype=np.complex64)], axis=1)
    win = sqrt_hann_numpy(N_FFT)
    blocks = np.fft.irfft(padded, n=N_FFT, axis=1).astype(np.float32) * win[None, :, None]
    span = (frames - 1) * HOP + N_FFT
    out = np.zeros((span, 2), dtype=np.float64)
    norm = np.zeros(span, dtype=np.float64)
    sq = (win * win).astype(np.float64)
    for t in range(frames):
        s = t * HOP
        out[s : s + N_FFT] += blocks[t]
        norm[s : s + N_FFT] += sq
    return (out / np.maximum(norm, 1e-8)[:, None]).astype(np.float32)


# --------------------------------------------------------------------------- #
# Zero-lookahead streaming AGC (`causal_iir_gated`, optional inference frontend)
# --------------------------------------------------------------------------- #


def causal_agc_gains(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    target_db: float = AGC_TARGET_DB,
    tau_rms: float = 0.050,
    attack: float = 0.075,
    release: float = 4.0,
    gate_db: float = -60.0,
    min_gain_db: float = -20.0,
    max_gain_db: float = 20.0,
    sub: int = 64,
) -> np.ndarray:
    """Compute per-sample 0-lookahead `causal_iir_gated` AGC gains for stereo/mono audio."""
    from scipy.signal import lfilter

    arr = np.asarray(audio, dtype=np.float64)
    power = arr ** 2 if arr.ndim == 1 else np.mean(arr ** 2, axis=1)
    n_samples = len(power)
    if n_samples == 0:
        return np.empty(0, dtype=np.float64)

    p_target = 10.0 ** (target_db / 10.0)
    a_p = 1.0 - np.exp(-1.0 / (tau_rms * sample_rate))
    env_p, _ = lfilter([a_p], [1.0, -(1.0 - a_p)], power, zi=[(1.0 - a_p) * p_target])

    sample_idx = np.arange(0, n_samples, sub)
    env_db = 10.0 * np.log10(np.maximum(env_p[sample_idx], 1e-20))
    dt = sub / float(sample_rate)
    a_atk = 1.0 - np.exp(-dt / max(attack, 1e-6))
    a_rel = 1.0 - np.exp(-dt / max(release, 1e-6))

    n_chunks = len(sample_idx)
    cur_db = np.empty(n_chunks, dtype=np.float64)
    prev_db = np.empty(n_chunks, dtype=np.float64)
    current = 0.0
    for k in range(n_chunks):
        prev_db[k] = current
        edb = float(env_db[k])
        if edb >= gate_db:
            want = float(np.clip(target_db - edb, min_gain_db, max_gain_db))
            alpha = a_atk if want < current else a_rel
            current = float(current + alpha * (want - current))
        cur_db[k] = current

    prev_s = 10.0 ** (prev_db / 20.0)
    cur_s = 10.0 ** (cur_db / 20.0)
    t = (np.arange(sub, dtype=np.float64) + 1.0) / float(sub)
    out = (prev_s[:, None] + (cur_s - prev_s)[:, None] * t[None, :]).reshape(-1)
    if len(out) >= n_samples:
        return out[:n_samples]
    return np.pad(out, (0, n_samples - len(out)), mode="edge")


class CausalAgcIirGated:
    """Bit-exact stateful streaming `causal_iir_gated` AGC (0-sample lookahead, no scipy)."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        target_db: float = AGC_TARGET_DB,
        tau_rms: float = 0.050,
        attack: float = 0.075,
        release: float = 4.0,
        gate_db: float = -60.0,
        min_gain_db: float = -20.0,
        max_gain_db: float = 20.0,
        sub: int = 64,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.target_db = float(target_db)
        self.gate_db = float(gate_db)
        self.min_gain_db = float(min_gain_db)
        self.max_gain_db = float(max_gain_db)
        self.sub = int(sub)
        self.p_target = float(10.0 ** (self.target_db / 10.0))
        self.a_p = float(1.0 - np.exp(-1.0 / (tau_rms * self.sample_rate)))
        dt = self.sub / float(self.sample_rate)
        self.alpha_attack = float(1.0 - np.exp(-dt / max(attack, 1e-6)))
        self.alpha_release = float(1.0 - np.exp(-dt / max(release, 1e-6)))
        self.reset()

    def reset(self) -> None:
        self.env_p = self.p_target
        self.current_db = 0.0
        self.prev_scale = 1.0
        self.cur_scale = 1.0
        self.sub_pos = 0

    def process_block(self, audio: np.ndarray) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float64)
        power = arr ** 2 if arr.ndim == 1 else np.mean(arr ** 2, axis=1)
        out = np.empty(len(power), dtype=np.float64)
        inv_sub = 1.0 / float(self.sub)
        for i, p_val in enumerate(power):
            self.env_p = self.env_p + self.a_p * (float(p_val) - self.env_p)
            if self.sub_pos == 0:
                self.prev_scale = self.cur_scale
                edb = 10.0 * np.log10(self.env_p if self.env_p > 1e-20 else 1e-20)
                if edb >= self.gate_db:
                    want = min(max(self.target_db - edb, self.min_gain_db), self.max_gain_db)
                    alpha = self.alpha_attack if want < self.current_db else self.alpha_release
                    self.current_db = self.current_db + alpha * (want - self.current_db)
                self.cur_scale = 10.0 ** (self.current_db / 20.0)
            out[i] = self.prev_scale + (self.cur_scale - self.prev_scale) * ((self.sub_pos + 1) * inv_sub)
            self.sub_pos = (self.sub_pos + 1) % self.sub
        return out


class WolaGainDelayLine:
    """Ring buffer delaying per-sample input AGC gains by `WOLA_DELAY_SAMPLES` (1536) for undo."""

    def __init__(self, delay_samples: int = WOLA_DELAY_SAMPLES) -> None:
        self.delay_samples = int(delay_samples)
        self.buf = np.ones(self.delay_samples, dtype=np.float32)
        self.pos = 0

    def reset(self) -> None:
        self.buf.fill(1.0)
        self.pos = 0

    def push_and_pop(self, input_gains: np.ndarray) -> np.ndarray:
        gains = np.asarray(input_gains, dtype=np.float32)
        n = len(gains)
        d = self.delay_samples
        if d == 0 or n == 0:
            return gains.copy()
        out = np.empty(n, dtype=np.float32)
        if n >= d:
            tail = d - self.pos
            out[:tail] = self.buf[self.pos :]
            out[tail:d] = self.buf[: self.pos]
            out[d:] = gains[: n - d]
            self.buf[:] = gains[n - d :]
            self.pos = 0
        else:
            first = min(n, d - self.pos)
            out[:first] = self.buf[self.pos : self.pos + first]
            self.buf[self.pos : self.pos + first] = gains[:first]
            rem = n - first
            if rem > 0:
                out[first:] = self.buf[:rem]
                self.buf[:rem] = gains[first:]
                self.pos = rem
            else:
                self.pos = (self.pos + first) % d
        return out


# --------------------------------------------------------------------------- #
# Version-safe TFLite input/output tensor resolver
# --------------------------------------------------------------------------- #


def padded_frame_count(
    num_samples: int,
    n_fft: int = N_FFT,
    hop_length: int = HOP,
    block_frames: int = 8,
) -> int:
    """Smallest multiple of `block_frames` whose causal WOLA span covers `num_samples`."""
    raw = 1 + (max(int(num_samples) - int(n_fft), 0) + int(hop_length) - 1) // int(hop_length)
    return max(int(block_frames), ((raw + int(block_frames) - 1) // int(block_frames)) * int(block_frames))


def resolve_tflite_io(interpreter) -> dict[str, dict]:
    """Resolve TFLite flat-cache I/O details by tensor shape (immune to TF signature reordering).

    Returns a dict with keys: `packed`, `env`, `cache_in`, `vocal`, `cache_out`.
    """
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    resolved: dict[str, dict] = {}

    for det in inputs:
        shape = [int(x) for x in det["shape"]]
        if len(shape) == 4 and shape[2] == BINS and shape[3] == 4:
            resolved["packed"] = det
        elif len(shape) == 4 and shape[2] == SHORT_BINS and shape[3] == 4:
            resolved["env"] = det
        elif len(shape) == 2:
            resolved["cache_in"] = det

    for det in outputs:
        shape = [int(x) for x in det["shape"]]
        if len(shape) == 4 and shape[2] == BINS and shape[3] == 4:
            resolved["vocal"] = det
        elif len(shape) == 2:
            resolved["cache_out"] = det

    missing = [k for k in ("packed", "env", "cache_in", "vocal", "cache_out") if k not in resolved]
    if missing:
        in_shapes = [[int(x) for x in d["shape"]] for d in inputs]
        out_shapes = [[int(x) for x in d["shape"]] for d in outputs]
        raise ValueError(
            f"Unexpected TFLite graph signature (missing {missing}); inputs={in_shapes}, outputs={out_shapes}"
        )
    return resolved
