"""2-stem float16 memory-mapped dataset, balanced accompaniment remixing, and spectral augmentation."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import queue
import threading

import numpy as np
import torch
import torch.nn.functional as F

from .frontend import SAMPLE_RATE, compute_transient_env, pack_complex, spectrogram, to_audio
from .model import ModelConfig


def load_stereo_mmap(path: Path) -> np.ndarray:
    """Memory-map a stereo `.npy` array normalized to `(N, 2)` view without copying."""
    arr = np.load(path, mmap_mode="r")
    if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] > 2:
        return arr.T
    return arr


def _close_mmap(arr: np.ndarray) -> None:
    """Explicitly release OS file descriptor held by an `np.memmap` (or transposed view)."""
    cur: object = arr
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        mm = getattr(cur, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
            return
        cur = getattr(cur, "base", None)


class TwoStemSegmentStore:
    """Reads 2-stem song directories (`mixture.npy` + `vocals.npy`) with bounded FD usage.

    Precomputes per-song lengths and `-20 dBFS` active-RMS scalar gains at init without keeping
    all memmaps open, and uses a bounded LRU cache (`max_open_songs`, default 64 -> <=128 FDs)
    so 539-song pools never hit POSIX `ulimit -n` (1024 on Linux / 256 on macOS).
    """

    def __init__(
        self,
        roots: list[Path],
        song_rms_db: float | None = -20.0,
        max_open_songs: int = 64,
    ) -> None:
        self.songs: list[Path] = []
        for root in roots:
            found = sorted(d for d in Path(root).iterdir() if d.is_dir())
            if not found:
                raise SystemExit(f"No song directories found under {root}")
            self.songs.extend(found)
        self.max_open_songs = max(4, int(max_open_songs))
        self.cache: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()
        self.song_rms_db = float(song_rms_db) if song_rms_db is not None else None
        self._lengths: list[int] = []
        self._song_gains: list[float] = []

        # Single startup scan computing lengths & active-RMS gains while releasing all FDs
        for path in self.songs:
            arrays = self._open_song_files(path)
            try:
                self._lengths.append(int(arrays["vocals"].shape[0]))
                self._song_gains.append(self._compute_gain(arrays["mixture"]))
            finally:
                for arr in arrays.values():
                    _close_mmap(arr)

    @staticmethod
    def _open_song_files(path: Path) -> dict[str, np.ndarray]:
        arrays = {"vocals": load_stereo_mmap(path / "vocals.npy")}
        mix_path = path / "mixture.npy"
        if mix_path.exists():
            arrays["mixture"] = load_stereo_mmap(mix_path)
        else:
            drums = load_stereo_mmap(path / "drums.npy")
            bass = load_stereo_mmap(path / "bass.npy")
            other = load_stereo_mmap(path / "other.npy")
            try:
                arrays["mixture"] = (
                    np.asarray(arrays["vocals"], dtype=np.float32)
                    + np.asarray(drums, dtype=np.float32)
                    + np.asarray(bass, dtype=np.float32)
                    + np.asarray(other, dtype=np.float32)
                ).astype(np.float16)
            finally:
                _close_mmap(drums)
                _close_mmap(bass)
                _close_mmap(other)
        return arrays

    def _compute_gain(self, mix_arr: np.ndarray, stride: int = 64) -> float:
        if self.song_rms_db is None:
            return 1.0
        step = max(1, stride)
        mix = np.asarray(mix_arr[::step], dtype=np.float32)
        if mix.size == 0:
            return 1.0
        blk = max(1, SAMPLE_RATE // step)
        n_blk = mix.shape[0] // blk
        if n_blk > 0:
            e_blk = np.mean(mix[: n_blk * blk].reshape(n_blk, blk, -1) ** 2, axis=(1, 2))
            active = e_blk[e_blk > 1e-5]
            mean_e = float(np.mean(active)) if active.size > 0 else float(np.mean(e_blk))
        else:
            mean_e = float(np.mean(mix * mix))
        rms = float(np.sqrt(max(mean_e, 1e-12)))
        target_rms = float(10.0 ** (self.song_rms_db / 20.0))
        return float(np.clip(target_rms / rms, 0.125, 8.0))

    def song(self, index: int) -> dict[str, np.ndarray]:
        path = self.songs[index]
        cached = self.cache.get(path)
        if cached is not None:
            self.cache.move_to_end(path)
            return cached
        while len(self.cache) >= self.max_open_songs:
            _, old_arrays = self.cache.popitem(last=False)
            for arr in old_arrays.values():
                _close_mmap(arr)
        arrays = self._open_song_files(path)
        self.cache[path] = arrays
        return arrays

    def close(self) -> None:
        while self.cache:
            _, arrays = self.cache.popitem(last=False)
            for arr in arrays.values():
                _close_mmap(arr)

    def song_gain(self, index: int) -> float:
        return self._song_gains[index]

    def rms_summary(self) -> str:
        if self.song_rms_db is None or not self._song_gains:
            return "songRms=off"
        gains = np.asarray(self._song_gains, dtype=np.float64)
        return (
            f"songRms={self.song_rms_db:g}dB"
            f"(g={gains.min():.2f}..{gains.max():.2f},p50={float(np.median(gains)):.2f})"
        )

    def length(self, index: int) -> int:
        return self._lengths[index]

    def vocal_energy(self, index: int, start: int, samples: int, stride: int = 16) -> float:
        voc = np.asarray(
            self.song(index)["vocals"][start : start + samples : max(1, stride)], dtype=np.float32
        )
        if not voc.size:
            return 0.0
        g = self._song_gains[index]
        return float(np.mean(voc * voc)) * (g * g)

    def accomp_energy(self, index: int, start: int, samples: int, stride: int = 16) -> float:
        step = max(1, stride)
        s = self.song(index)
        mix = np.asarray(s["mixture"][start : start + samples : step], dtype=np.float32)
        voc = np.asarray(s["vocals"][start : start + samples : step], dtype=np.float32)
        n = min(mix.shape[0], voc.shape[0])
        if n == 0:
            return 0.0
        acc = mix[:n] - voc[:n]
        g = self._song_gains[index]
        return float(np.mean(acc * acc)) * (g * g)

    def slice_raw(
        self, index: int, name: str, start: int, samples: int, dtype: np.dtype
    ) -> np.ndarray:
        arr = self.song(index)[name]
        g = self._song_gains[index]
        if g != 1.0:
            chunk = (np.array(arr[start : start + samples], dtype=np.float32, copy=True) * g).astype(
                dtype, copy=False
            )
        else:
            chunk = np.array(arr[start : start + samples], dtype=dtype, copy=True)
        if chunk.shape[0] < samples:
            chunk = np.pad(chunk, ((0, samples - chunk.shape[0]), (0, 0)))
        return chunk

    def fill(
        self,
        buffer: torch.Tensor,
        slots: list[tuple[int, int, int, int]],
        samples: int,
        rng: np.random.Generator,
    ) -> None:
        """Fill `(B, 2, samples, 2)` buffer (slot 0 = mixture, slot 1 = vocals) with balanced remix."""
        np_dtype = np.float16 if buffer.dtype == torch.float16 else np.float32
        dst = buffer.numpy()
        for row, (v_idx, v_start, p_idx, p_start) in enumerate(slots):
            if p_idx == v_idx and p_start == v_start:
                mixture = self.slice_raw(v_idx, "mixture", v_start, samples, np_dtype)
                vocals = self.slice_raw(v_idx, "vocals", v_start, samples, np_dtype)
            else:
                voc_f32 = self.slice_raw(v_idx, "vocals", v_start, samples, np.float32)
                p_mix = self.slice_raw(p_idx, "mixture", p_start, samples, np.float32)
                p_voc = self.slice_raw(p_idx, "vocals", p_start, samples, np.float32)
                acc_f32 = p_mix - p_voc
                ve = float(np.mean(voc_f32 * voc_f32))
                ae = float(np.mean(acc_f32 * acc_f32))
                if ve >= 1e-6 and ae >= 1e-6:
                    target_snr_db = float(rng.uniform(-10.0, 2.0))
                    scale_b = float(
                        np.clip(
                            np.sqrt(ve / ae) * (10.0 ** (-target_snr_db / 20.0)), 0.25, 4.0
                        )
                    )
                    acc_f32 = acc_f32 * scale_b
                mix_f32 = voc_f32 + acc_f32
                np.clip(mix_f32, -4.0, 4.0, out=mix_f32)
                np.clip(voc_f32, -4.0, 4.0, out=voc_f32)
                mixture = mix_f32.astype(np_dtype, copy=False)
                vocals = voc_f32.astype(np_dtype, copy=False)
            dst[row, 0] = mixture
            dst[row, 1] = vocals


def sample_two_stem_slots(
    store: TwoStemSegmentStore,
    rng: np.random.Generator,
    pool: list[int],
    batch: int,
    samples: int,
    silent_pass: float = 0.3,
    remix_prob: float = 0.25,
) -> list[tuple[int, int, int, int]]:
    """Sample `(v_idx, v_start, p_idx, p_start)` crop slots with active-stem screening."""
    slots: list[tuple[int, int, int, int]] = []
    for _ in range(batch):
        choice = (pool[0], 0)
        for _attempt in range(4):
            idx = int(rng.choice(pool))
            start = int(rng.integers(0, max(store.length(idx) - samples, 1)))
            choice = (idx, start)
            if store.vocal_energy(idx, start, samples) >= 1e-6:
                break
            if rng.random() < silent_pass:
                break
        v_idx, v_start = choice
        if remix_prob > 0.0 and rng.random() < remix_prob:
            p_choice = (v_idx, v_start)
            for _p_try in range(4):
                p_idx = int(rng.choice(pool))
                p_start = int(rng.integers(0, max(store.length(p_idx) - samples, 1)))
                p_choice = (p_idx, p_start)
                if store.accomp_energy(p_idx, p_start, samples) >= 1e-5:
                    break
            p_idx, p_start = p_choice
        else:
            p_idx, p_start = v_idx, v_start
        slots.append((v_idx, v_start, p_idx, p_start))
    return slots


class TwoStemPrefetcher:
    """Background thread filling pinned fp16/fp32 crop buffers overlapped with GPU steps."""

    def __init__(
        self,
        store: TwoStemSegmentStore,
        pool: list[int],
        batch: int,
        samples: int,
        silent_pass: float,
        remix_prob: float,
        device: torch.device,
        seed: int,
        depth: int = 4,
        rng_state: dict | None = None,
    ) -> None:
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.store = store
        self.pool = pool
        self.batch = batch
        self.samples = samples
        self.silent_pass = silent_pass
        self.remix_prob = remix_prob
        self.buffers = [
            torch.empty((batch, 2, samples, 2), dtype=dtype, pin_memory=device.type == "cuda")
            for _ in range(depth)
        ]
        self.free: queue.Queue[int] = queue.Queue()
        for i in range(depth):
            self.free.put(i)
        self.ready: queue.Queue[int] = queue.Queue()
        self.pending: int | None = None
        self.stop = threading.Event()
        self._error: BaseException | None = None
        self._rng_lock = threading.Lock()
        self.rng = np.random.default_rng(seed)
        if rng_state is not None:
            try:
                self.rng.bit_generator.state = rng_state
            except Exception:
                pass
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            while not self.stop.is_set():
                try:
                    idx = self.free.get(timeout=0.3)
                except queue.Empty:
                    continue
                if self.stop.is_set():
                    self.free.put(idx)
                    return
                with self._rng_lock:
                    slots = sample_two_stem_slots(
                        self.store,
                        self.rng,
                        self.pool,
                        self.batch,
                        self.samples,
                        silent_pass=self.silent_pass,
                        remix_prob=self.remix_prob,
                    )
                    self.store.fill(self.buffers[idx], slots, self.samples, rng=self.rng)
                self.ready.put(idx)
        except BaseException as exc:
            self._error = exc
            self.ready.put(-1)

    def rng_state(self) -> dict:
        with self._rng_lock:
            return dict(self.rng.bit_generator.state)

    def take(self) -> torch.Tensor:
        if self.pending is not None:
            self.free.put(self.pending)
            self.pending = None
        idx = self.ready.get()
        if idx < 0:
            raise RuntimeError(f"Prefetch worker failed: {self._error}") from self._error
        self.pending = idx
        return self.buffers[idx]

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=2.0)


def _deess_two_stem(
    voc_spec: torch.Tensor,
    accomp_spec: torch.Tensor,
    prob: float,
    low_band: tuple[float, float] = (100.0, 4000.0),
    high_band: tuple[float, float] = (4000.0, 13000.0),
    theta_range: tuple[float, float] = (-18.0, -10.0),
    ratio_range: tuple[float, float] = (2.5, 5.0),
    max_reduction_db: float = 9.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stochastic split-band vocal de-esser preserving exact vocal + accomp conservation."""
    device = voc_spec.device
    batch = voc_spec.shape[0]
    bins = voc_spec.shape[-1]
    hz = torch.linspace(0.0, float(SAMPLE_RATE) / 2.0, bins, device=device)
    low = (hz >= low_band[0]) & (hz < low_band[1])
    high = (hz >= high_band[0]) & (hz < high_band[1])

    power_low = voc_spec[..., low].abs().pow(2).sum(dim=(-1, -2)) + 1e-10
    power_high = voc_spec[..., high].abs().pow(2).sum(dim=(-1, -2)) + 1e-10
    sibilance = 10.0 * torch.log10(power_high / power_low)

    theta = torch.empty((batch, 1), device=device).uniform_(*theta_range)
    ratio = torch.empty((batch, 1), device=device).uniform_(*ratio_range)
    reduction = (-(1.0 - 1.0 / ratio) * torch.clamp(sibilance - theta, min=0.0)).clamp(
        min=-max_reduction_db
    )
    kernel = torch.ones(1, 1, 5, device=device) / 5.0
    smoothed = F.conv1d(reduction.unsqueeze(1), kernel, padding=2).squeeze(1)

    engaged = torch.rand(batch, device=device) < prob
    gain_db = torch.where(engaged.view(-1, 1), smoothed, torch.zeros_like(smoothed))
    gain = 10.0 ** (gain_db / 20.0)
    response = torch.where(
        high.view(1, 1, -1), gain.unsqueeze(-1), torch.ones_like(gain).unsqueeze(-1)
    )
    return voc_spec * response.unsqueeze(2), accomp_spec


def _augment_two_stem_spectra(
    voc_spec: torch.Tensor,
    accomp_spec: torch.Tensor,
    db: float = 2.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Balanced shared+relative gain, log-freq EQ tilt/bell, and random stereo flip."""
    device = voc_spec.device
    batch = voc_spec.shape[0]
    bins = voc_spec.shape[-1]
    stems = torch.stack((voc_spec, accomp_spec), dim=1)  # (B, 2, T, 2, bins)
    shape = (batch, 2, 1, 1, 1)

    hz = torch.linspace(0.0, float(SAMPLE_RATE) / 2.0, bins, device=device).clamp_min(40.0)
    freq = (torch.log2(hz / 1200.0) / 4.5).clamp(-1.0, 1.0).view(1, 1, 1, 1, -1)

    shared_db = torch.empty((batch, 1, 1, 1, 1), device=device).uniform_(-4.5, 3.5)
    bal_db = torch.empty((batch, 1, 1, 1, 1), device=device).uniform_(-1.5, 1.5)
    gain = (10.0 ** (shared_db / 20.0)) * torch.cat(
        (10.0 ** (bal_db / 20.0), 10.0 ** (-bal_db / 20.0)), dim=1
    )
    tilt = torch.empty(shape, device=device).uniform_(-db, db) / 8.6859
    centre = torch.empty(shape, device=device).uniform_(-0.85, 0.85)
    bell = torch.empty(shape, device=device).uniform_(-db, db) / 8.6859
    flip_mask = (torch.rand(batch, device=device) < 0.5).view(batch, 1, 1, 1, 1)

    response = torch.exp(tilt * freq + bell * torch.exp(-((freq - centre) / 0.25) ** 2))
    stems = stems * gain * response
    stems = torch.where(flip_mask, stems.flip(dims=(3,)), stems)
    return stems[:, 0], stems[:, 1]


def prepare_two_stem_batch(
    buffer: torch.Tensor,
    config: ModelConfig,
    device: torch.device,
    window: torch.Tensor,
    short_window: torch.Tensor,
    *,
    augment_db: float = 2.2,
    deess_prob: float = 0.5,
    audio_caches: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(B, 2, samples, 2)` -> `mix_packed (B, T, 4, 1024)`, `vocal_target`, `env (B, T, 4, 128)`."""
    batch = buffer.shape[0]
    waves = (
        buffer.to(device, dtype=torch.float32, non_blocking=device.type == "cuda")
        .permute(0, 1, 3, 2)
        .contiguous()
    )  # (B, 2, 2, samples)
    spec = spectrogram(waves.reshape(batch * 4, -1), config, window)
    frames = spec.shape[1]
    spec = spec.reshape(batch, 2, 2, frames, config.bins).permute(0, 1, 3, 2, 4)

    mix_c = spec[:, 0]
    voc_c = spec[:, 1]
    mix_waves = waves[:, 0]

    modified = (deess_prob > 0.0) or (augment_db > 0.0)
    if modified:
        accomp_c = mix_c - voc_c
        if deess_prob > 0.0:
            voc_c, accomp_c = _deess_two_stem(voc_c, accomp_c, deess_prob)
        if augment_db > 0.0:
            voc_c, accomp_c = _augment_two_stem_spectra(voc_c, accomp_c, db=augment_db)
        mix_c = voc_c + accomp_c
        # Re-synthesize augmented mixture so the 256-pt transient envelope matches the 2048-pt STFT.
        mix_flat = mix_c.permute(0, 2, 1, 3).reshape(batch * 2, frames, config.bins)
        mix_waves = to_audio(mix_flat, config, window, audio_caches).reshape(batch, 2, -1)

    mix_packed = pack_complex(mix_c)
    vocal_target = pack_complex(voc_c)
    env = compute_transient_env(
        mix_waves,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        short_n_fft=config.transient_n_fft,
        short_window=short_window,
    )
    return mix_packed, vocal_target, env
