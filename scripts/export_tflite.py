"""Export a trained CausalBsTfcTdf checkpoint to 9-op flat-cache FP32 / FP16 .tflite models.

Pipeline:
  1. Load portable checkpoint -> fold RepVGG branches + BatchNorm2d in float64 (1,253,312 params).
  2. Mirror the folded graph in TensorFlow using strictly rank<=4 builtins and `shuffle`
     upsampling (1x1 CONV_2D + rank-4 interleave, eliminating TRANSPOSE_CONV compatibility bugs
     on LiteRT GPU/XNNPACK delegates) with a single flat cache tensor `[1, 221184]`.
  3. Convert to FP32 and/or FP16 `.tflite`, verify op whitelist & rank<=4 constraint, and check
     end-to-end LiteRT/TFLite parity against PyTorch folded reference.

Graph I/O contract (`frames = 8`, 92.88 ms/block, 34.83 ms WOLA latency):
  Inputs:
    packed  [1, 8, 1024, 4]   float32 NHWC (L_re, L_im, R_re, R_im)
    env     [1, 8, 128, 4]    float32 NHWC (pre-aligned transient envelope via align_env_numpy)
    cache   [1, 221184]       float32 flat concatenation of all 28 recurrent caches
  Outputs:
    vocal   [1, 8, 1024, 4]   float32 NHWC complex vocal spectrogram
    cache   [1, 221184]       float32 updated recurrent caches

Usage:
  CUDA_VISIBLE_DEVICES=-1 python scripts/export_tflite.py \
      --checkpoint weights/pool539-200k-ema.pt \
      --out-dir weights \
      --prefix pool539-200k \
      --precision both
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causal_bs_tfc_tdf.frontend import (
    HOP,
    N_FFT,
    SAMPLE_RATE,
    WOLA_DELAY_SAMPLES,
    align_env_numpy,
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
from causal_bs_tfc_tdf.model import CausalBsTfcTdf, infer_vocal_spec, load_checkpoint_model

ALLOWED_FP32_OPS = {
    "ADD",
    "CONCATENATION",
    "CONV_2D",
    "MUL",
    "PAD",
    "RELU",
    "RESHAPE",
    "SLICE",
    "TRANSPOSE",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    r = ref.astype(np.float64)
    num = float(np.sum(r * r))
    den = float(np.sum((r - test.astype(np.float64)) ** 2))
    return float(10.0 * np.log10(max(num, 1e-30) / max(den, 1e-30)))


def _pack_input_order(group: int) -> list[int]:
    return [(i % 4) * group + (i // 4) for i in range(4 * group)]


def _unpack_output_order(group: int, feature_channels: int = 12) -> list[int]:
    return [(i % feature_channels) * group + (i // feature_channels) for i in range(feature_channels * group)]


def _conv_hwio(
    module: torch.nn.Conv2d,
    perm_in: list[int] | None = None,
    perm_out: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    w = module.weight.detach().to(torch.float64)
    b = (
        module.bias.detach().to(torch.float64)
        if module.bias is not None
        else torch.zeros(module.out_channels, dtype=torch.float64)
    )
    if perm_in is not None:
        w = w[:, perm_in, :, :]
    if perm_out is not None:
        w = w[perm_out, :, :, :]
        b = b[perm_out]
    return w.permute(2, 3, 1, 0).numpy().astype(np.float32), b.numpy().astype(np.float32)


def _deconv_hwio(module: torch.nn.ConvTranspose2d) -> tuple[np.ndarray, np.ndarray]:
    w = module.weight.detach().to(torch.float64).permute(2, 3, 1, 0).numpy().astype(np.float32)
    b = module.bias.detach().to(torch.float64).numpy().astype(np.float32)
    return w, b


def build_tf_function(model: CausalBsTfcTdf, frames: int = 8):
    """Build rank<=4, flat-cache, 9-op TensorFlow serving function matching `model`."""
    import tensorflow as tf

    config = model.config
    params: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def reg(name: str, mod, perm_in=None, perm_out=None) -> None:
        if isinstance(mod, torch.nn.ConvTranspose2d):
            params[name] = _deconv_hwio(mod)
        else:
            params[name] = _conv_hwio(mod, perm_in=perm_in, perm_out=perm_out)

    for i in range(model.num_bands):
        g = config.band_bins[i] // config.band_positions[i]
        reg(f"band{i}_stem", getattr(model, f"band{i}_stem"), perm_in=_pack_input_order(g))
    reg("env_proj", model.env_proj)
    reg("pre_skip", model.pre_skip)

    widths = config.level_channels
    for lvl in range(len(widths)):
        for bi, blk in enumerate(model.enc[lvl].blocks()):
            p = f"enc{lvl}_b{bi}"
            reg(f"{p}_conv1", blk.conv1)
            reg(f"{p}_conv2", blk.conv2)
            reg(f"{p}_res", blk.residual)
            reg(f"{p}_tdf_r", blk.tdf.reduce)
            reg(f"{p}_tdf_e", blk.tdf.expand)
        if lvl < len(widths) - 1:
            reg(f"down{lvl}", model.downs[lvl])

    for offset in range(len(widths) - 1):
        lvl = len(widths) - 2 - offset
        reg(f"up{lvl}", model.ups[offset])
        for bi, blk in enumerate(model.dec[offset].blocks()):
            p = f"dec{lvl}_b{bi}"
            reg(f"{p}_conv1", blk.conv1)
            reg(f"{p}_conv2", blk.conv2)
            reg(f"{p}_res", blk.residual)
            reg(f"{p}_tdf_r", blk.tdf.reduce)
            reg(f"{p}_tdf_e", blk.tdf.expand)

    for i in range(model.num_bands):
        g = config.band_bins[i] // config.band_positions[i]
        reg(
            f"unpack{i}",
            getattr(model, f"unpack{i}"),
            perm_out=_unpack_output_order(g, model.feature_channels),
        )

    groups = config.subbands
    h1_pg = model.head1.out_channels // groups
    h2_pg = model.head2.out_channels // groups
    for g in range(groups):
        lo1 = g * h1_pg
        params[f"head1_g{g}"] = (
            model.head1.weight.detach().to(torch.float64)[lo1 : lo1 + h1_pg]
            .permute(2, 3, 1, 0)
            .numpy()
            .astype(np.float32),
            model.head1.bias.detach().to(torch.float64)[lo1 : lo1 + h1_pg].numpy().astype(np.float32),
        )
        lo2 = g * h2_pg
        params[f"head2_g{g}"] = (
            model.head2.weight.detach().to(torch.float64)[lo2 : lo2 + h2_pg]
            .permute(2, 3, 1, 0)
            .numpy()
            .astype(np.float32),
            model.head2.bias.detach().to(torch.float64)[lo2 : lo2 + h2_pg].numpy().astype(np.float32),
        )

    tensors = {k: (tf.constant(w), tf.constant(b)) for k, (w, b) in params.items()}

    specs = model.cache_specs
    offsets: list[int] = []
    sizes: list[int] = []
    cursor = 0
    for s in specs:
        sz = s["frames"] * s["positions"] * s["channels"]
        offsets.append(cursor)
        sizes.append(sz)
        cursor += sz
    cache_total = cursor

    def cache_tensor(flat, idx: int):
        s = specs[idx]
        piece = tf.slice(flat, [0, offsets[idx]], [1, sizes[idx]])
        return tf.reshape(piece, [1, s["frames"], s["positions"], s["channels"]])

    def conv(val, name: str, relu: bool = True, dilation: int = 1):
        w, b = tensors[name]
        out = tf.nn.conv2d(val, w, strides=[1, 1, 1, 1], padding="VALID", dilations=[1, 1, dilation, 1])
        out = tf.nn.bias_add(out, b)
        return tf.nn.relu(out) if relu else out

    def conv_pad_freq(val, name: str, freq_pad: int, relu: bool = True, dilation: int = 1):
        if freq_pad:
            val = tf.pad(val, [[0, 0], [0, 0], [freq_pad, freq_pad], [0, 0]])
        return conv(val, name, relu=relu, dilation=dilation)

    def conv_stride2(val, name: str):
        w, b = tensors[name]
        return tf.nn.bias_add(tf.nn.conv2d(val, w, strides=[1, 2, 2, 1], padding="VALID"), b)

    def deconv_shuffle_stride2(val, name: str):
        """Exact 2x2 stride-2 transposed conv via 1x1 CONV_2D + rank-4 interleave (no TRANSPOSE_CONV)."""
        w, b = tensors[name]
        in_ch, out_ch = int(w.shape[3]), int(w.shape[2])
        f_in, p_in = int(val.shape[1]), int(val.shape[2])
        fused = tf.reshape(tf.transpose(w, [3, 1, 0, 2]), [1, 1, in_ch, 4 * out_ch])
        fused_b = tf.tile(tf.reshape(b, [out_ch]), [4])
        z = tf.nn.relu(tf.nn.bias_add(tf.nn.conv2d(val, fused, strides=[1, 1, 1, 1], padding="VALID"), fused_b))
        z = tf.reshape(z, [1, f_in, p_in, 4 * out_ch])
        left = tf.slice(z, [0, 0, 0, 0], [1, f_in, p_in, 2 * out_ch])
        right = tf.slice(z, [0, 0, 0, 2 * out_ch], [1, f_in, p_in, 2 * out_ch])
        woven_pos = tf.reshape(tf.concat([left, right], axis=3), [1, f_in, 2 * p_in, 2 * out_ch])
        a0 = tf.slice(woven_pos, [0, 0, 0, 0], [1, f_in, 2 * p_in, out_ch])
        a1 = tf.slice(woven_pos, [0, 0, 0, out_ch], [1, f_in, 2 * p_in, out_ch])
        a0t = tf.transpose(a0, [0, 2, 1, 3])
        a1t = tf.transpose(a1, [0, 2, 1, 3])
        woven = tf.reshape(tf.concat([a0t, a1t], axis=3), [1, 2 * p_in, 2 * f_in, out_ch])
        return tf.transpose(woven, [0, 2, 1, 3])

    def tdf(val, prefix: str):
        h = tf.transpose(val, [0, 1, 3, 2])
        h = conv(h, f"{prefix}_tdf_r", relu=True)
        h = conv(h, f"{prefix}_tdf_e", relu=True)
        return val + tf.transpose(h, [0, 1, 3, 2])

    def slice_pos(val, begin: int, size: int):
        return tf.slice(val, [0, 0, begin, 0], [1, int(val.shape[1]), size, int(val.shape[3])])

    def slice_ch(val, begin: int, size: int):
        return tf.slice(val, [0, 0, 0, begin], [1, int(val.shape[1]), int(val.shape[2]), size])

    def concat_tree(pieces, axis: int, max_inputs: int = 5):
        """Balanced concat tree keeping <= 5 inputs per node for full XNNPACK delegation."""
        while len(pieces) > 1:
            merged = []
            for s in range(0, len(pieces), max_inputs):
                grp = pieces[s : s + max_inputs]
                merged.append(grp[0] if len(grp) == 1 else tf.concat(grp, axis=axis))
            pieces = merged
        return pieces[0]

    def two_layer_block(val, c1, c2, prefix: str, dil: int, pos: int, in_ch: int, ch: int):
        f_in = int(val.shape[1])
        j1 = tf.concat([c1, val], axis=1)
        h = tdf(conv_pad_freq(j1, f"{prefix}_conv1", 1, relu=True), prefix)
        j2 = tf.concat([c2, h], axis=1)
        out = conv_pad_freq(j2, f"{prefix}_conv2", dil, relu=True, dilation=dil) + conv(val, f"{prefix}_res", relu=False)
        nc1 = tf.slice(j1, [0, f_in, 0, 0], [1, 2, pos, in_ch])
        nc2 = tf.slice(j2, [0, f_in, 0, 0], [1, 2, pos, ch])
        return out, nc1, nc2

    def run_stage(val, st_caches, prefix: str, n_blk: int, pos: int, in_ch: int, ch: int):
        out = val
        produced = []
        for bi in range(n_blk):
            dil = 2 if (bi % 2 == 1 and pos >= 32) else 1
            out, nc1, nc2 = two_layer_block(
                out, st_caches[2 * bi], st_caches[2 * bi + 1], f"{prefix}_b{bi}", dil, pos, in_ch if bi == 0 else ch, ch
            )
            produced.extend((nc1, nc2))
        return out, produced

    input_spec = [
        tf.TensorSpec([1, frames, config.bins, config.complex_channels], tf.float32, name="packed"),
        tf.TensorSpec([1, frames, config.total_positions, 4], tf.float32, name="env"),
        tf.TensorSpec([1, cache_total], tf.float32, name="cache"),
    ]

    def serving_default(packed, env, cache_flat):
        caches = [cache_tensor(cache_flat, i) for i in range(len(specs))]

        encoded = []
        off = 0
        for i, (b_bins, pos, k) in enumerate(zip(config.band_bins, config.band_positions, config.band_kernels)):
            seg = slice_pos(packed, off, b_bins)
            off += b_bins
            packed_seg = tf.reshape(seg, [1, int(seg.shape[1]), pos, 4 * (b_bins // pos)])
            encoded.append(conv_pad_freq(packed_seg, f"band{i}_stem", k // 2, relu=True))
        stem_feat = tf.concat(encoded, axis=2) + conv(env, "env_proj", relu=True)
        skip = conv(stem_feat, "pre_skip", relu=False)

        x = stem_feat
        produced = []
        skips = []
        cur = 0
        levels = len(widths)
        for lvl in range(levels):
            pos = config.total_positions >> lvl
            n_b = config.level_blocks[lvl]
            n_c = 2 * n_b
            x, used = run_stage(x, caches[cur : cur + n_c], f"enc{lvl}", n_b, pos, widths[lvl], widths[lvl])
            cur += n_c
            produced.extend(used)
            if lvl < levels - 1:
                skips.append(x)
                x = tf.nn.relu(conv_stride2(x, f"down{lvl}"))

        for offset in range(levels - 1):
            lvl = levels - 2 - offset
            x = tf.concat([deconv_shuffle_stride2(x, f"up{lvl}"), skips[-(offset + 1)]], axis=-1)
            pos = config.total_positions >> lvl
            n_b = config.level_blocks[lvl]
            n_c = 2 * n_b
            x, used = run_stage(x, caches[cur : cur + n_c], f"dec{lvl}", n_b, pos, widths[lvl] * 2, widths[lvl])
            cur += n_c
            produced.extend(used)

        x = x * skip
        unpacked = []
        p_off = 0
        for i, (b_bins, pos) in enumerate(zip(config.band_bins, config.band_positions)):
            u = conv(slice_pos(x, p_off, pos), f"unpack{i}", relu=True)
            p_off += pos
            unpacked.append(tf.reshape(u, [1, int(u.shape[1]), b_bins, model.feature_channels]))
        head_in = tf.concat([packed, tf.concat(unpacked, axis=2)], axis=-1)

        sb = config.subband_bins
        h = tf.concat([conv(slice_pos(head_in, g * sb, sb), f"head1_g{g}", relu=True) for g in range(groups)], axis=-1)
        vocal = tf.concat(
            [conv(slice_ch(h, g * h1_pg, h1_pg), f"head2_g{g}", relu=False) for g in range(groups)],
            axis=2,
        )
        cache_out = concat_tree([tf.reshape(t, [1, sizes[i]]) for i, t in enumerate(produced)], axis=1)
        return vocal, cache_out

    return serving_default, input_spec, specs


def _load_interpreter(path: Path, *, disable_delegates: bool = False):
    if disable_delegates:
        try:
            from ai_edge_litert.interpreter import Interpreter, OpResolverType  # type: ignore

            return (
                Interpreter(
                    model_path=str(path),
                    experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
                ),
                "ai_edge_litert",
            )
        except Exception:
            try:
                from ai_edge_litert.interpreter import Interpreter  # type: ignore

                return Interpreter(model_path=str(path)), "ai_edge_litert"
            except Exception:
                pass
    else:
        try:
            from ai_edge_litert.interpreter import Interpreter  # type: ignore

            return Interpreter(model_path=str(path)), "ai_edge_litert"
        except Exception:
            pass

    import tensorflow as tf

    if disable_delegates:
        try:
            op_resolver = tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
            return (
                tf.lite.Interpreter(model_path=str(path), experimental_op_resolver_type=op_resolver),
                "tensorflow.lite",
            )
        except Exception:
            pass
    return tf.lite.Interpreter(model_path=str(path)), "tensorflow.lite"


def verify_flatbuffer(
    model: CausalBsTfcTdf,
    tflite_path: Path,
    *,
    frames: int = 8,
    fp16: bool = False,
    seed: int = 7,
) -> dict:
    """Audit op whitelist, max tensor rank <= 4, and numerical parity vs PyTorch folded model."""
    config = model.config
    specs = model.cache_specs
    rng = np.random.default_rng(seed)

    packed = rng.standard_normal((1, frames, config.bins, config.complex_channels)).astype(np.float32)
    env_raw = np.abs(rng.standard_normal((1, frames, 4, config.transient_bins))).astype(np.float32)
    env_aligned = align_env_numpy(env_raw[0].transpose(0, 2, 1), config.band_bins, config.band_positions)[None]
    flat = np.concatenate(
        [rng.standard_normal(s["frames"] * s["positions"] * s["channels"]).astype(np.float32) * 0.1 for s in specs]
    )[None]

    def unflatten(row: np.ndarray) -> list[np.ndarray]:
        out, cur = [], 0
        for s in specs:
            n = s["frames"] * s["positions"] * s["channels"]
            out.append(row[cur : cur + n].reshape(s["frames"], s["positions"], s["channels"]))
            cur += n
        return out

    with torch.no_grad():
        vocal_ref_t, caches_ref = model(
            torch.from_numpy(packed).permute(0, 1, 3, 2),
            [torch.from_numpy(c).permute(2, 0, 1).unsqueeze(0) for c in unflatten(flat[0])],
            torch.from_numpy(env_raw),
        )
    vocal_ref = vocal_ref_t.permute(0, 1, 3, 2).numpy()

    interp, backend = _load_interpreter(tflite_path, disable_delegates=True)
    interp.allocate_tensors()
    io = resolve_tflite_io(interp)

    ops_counts: dict[str, int] = {}
    if hasattr(interp, "_get_ops_details"):
        for entry in interp._get_ops_details():
            ops_counts[entry["op_name"]] = ops_counts.get(entry["op_name"], 0) + 1
    allowed = ALLOWED_FP32_OPS | ({"DEQUANTIZE"} if fp16 else set())
    illegal_ops = sorted(set(ops_counts) - allowed)

    all_tensors = interp.get_tensor_details()
    max_rank = max(len(t["shape"]) for t in all_tensors)
    over4 = [t["name"] for t in all_tensors if len(t["shape"]) > 4]

    interp.set_tensor(io["packed"]["index"], packed.astype(np.float32))
    interp.set_tensor(io["env"]["index"], env_aligned.astype(np.float32))
    interp.set_tensor(io["cache_in"]["index"], flat.astype(np.float32))
    interp.invoke()
    vocal_tf = interp.get_tensor(io["vocal"]["index"])
    flat_tf = interp.get_tensor(io["cache_out"]["index"])

    worst_cache = min(
        _snr_db(want.permute(0, 2, 3, 1).numpy()[0], got)
        for want, got in zip(caches_ref, unflatten(flat_tf[0]))
    )
    vocal_snr = _snr_db(vocal_ref, vocal_tf)
    vocal_max_abs = float(np.max(np.abs(vocal_ref - vocal_tf)))

    if illegal_ops:
        raise SystemExit(f"{tflite_path.name}: illegal ops present: {illegal_ops}")
    if over4:
        raise SystemExit(f"{tflite_path.name}: rank>4 tensors present: {over4[:5]}")
    min_snr = 30.0 if fp16 else 80.0
    if vocal_snr < min_snr:
        raise SystemExit(f"{tflite_path.name}: parity too low ({vocal_snr:.2f} dB < {min_snr:.1f} dB)")

    return {
        "file": tflite_path.name,
        "precision": "fp16" if fp16 else "fp32",
        "bytes": tflite_path.stat().st_size,
        "sha256": sha256_file(tflite_path),
        "backend": backend,
        "opTotal": sum(ops_counts.values()),
        "opCounts": ops_counts,
        "maxTensorRank": int(max_rank),
        "vocalSnrDb": round(vocal_snr, 2),
        "vocalMaxAbs": vocal_max_abs,
        "worstCacheSnrDb": round(worst_cache, 2),
    }


def _read_verify_audio(path: Path, max_seconds: float = 0.0) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path, mmap_mode="r")
        if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] != 2:
            arr = arr.T
        audio = np.asarray(arr, dtype=np.float32)
    else:
        import soundfile as sf

        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2]
        if sr != SAMPLE_RATE:
            from math import gcd
            from scipy.signal import resample_poly

            g = gcd(sr, SAMPLE_RATE)
            audio = resample_poly(audio, SAMPLE_RATE // g, sr // g, axis=0).astype(np.float32)
    if max_seconds > 0.0:
        audio = audio[: int(round(max_seconds * SAMPLE_RATE))]
    return np.ascontiguousarray(audio, dtype=np.float32)


def _infer_pt_wave(model: CausalBsTfcTdf, mix: np.ndarray) -> np.ndarray:
    cfg = model.config
    win = sqrt_hann_window(cfg.n_fft)
    swin = torch.hann_window(cfg.transient_n_fft, periodic=True, dtype=torch.float32)
    orig_len = len(mix)
    n_frames = padded_frame_count(orig_len, cfg.n_fft, cfg.hop_length, cfg.frames_per_block)
    need = (n_frames - 1) * cfg.hop_length + cfg.n_fft
    padded = np.pad(mix, ((0, max(0, need - orig_len)), (0, 0)))
    audio_t = torch.from_numpy(padded).transpose(0, 1)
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
    return to_audio(torch.stack((left, right), dim=0), cfg, win).transpose(0, 1).numpy()[:orig_len].astype(np.float32)


def _infer_tflite_wave(tflite_path: Path, mix: np.ndarray) -> np.ndarray:
    interp, _ = _load_interpreter(tflite_path)
    interp.allocate_tensors()
    io = resolve_tflite_io(interp)
    bf = int(io["packed"]["shape"][1])
    cache_size = int(io["cache_in"]["shape"][1])

    orig_len = len(mix)
    n_frames = padded_frame_count(orig_len, N_FFT, HOP, bf)
    need = (n_frames - 1) * HOP + N_FFT
    padded = np.pad(mix, ((0, max(0, need - orig_len)), (0, 0)))
    packed = spectrogram_packed_numpy(padded)[:n_frames]
    env_aligned = align_env_numpy(transient_env_numpy(padded)[:n_frames])
    cache = np.zeros((1, cache_size), dtype=np.float32)
    vspec = np.empty_like(packed)
    for s in range(0, n_frames, bf):
        e = s + bf
        interp.set_tensor(io["packed"]["index"], packed[s:e][None])
        interp.set_tensor(io["env"]["index"], env_aligned[s:e][None])
        interp.set_tensor(io["cache_in"]["index"], cache)
        interp.invoke()
        vspec[s:e] = interp.get_tensor(io["vocal"]["index"])[0]
        cache = interp.get_tensor(io["cache_out"]["index"]).copy()
    return synthesise_numpy(vspec)[:orig_len].astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Input .pt checkpoint (EMA preferred).")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for exported .tflite files.")
    parser.add_argument("--prefix", default="model", help="Filename prefix -> <prefix>-fp32.tflite / <prefix>-fp16.tflite.")
    parser.add_argument("--precision", choices=("fp32", "fp16", "both"), default="both")
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--verify-wav", type=Path, default=None, help="Optional stereo WAV/FLAC/.npy for real-audio BN-fold & TFLite wave SNR check.")
    parser.add_argument("--verify-seconds", type=float, default=15.0, help="Max seconds from --verify-wav (0 = full track).")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    import tensorflow as tf

    model = load_checkpoint_model(args.checkpoint, device="cpu", fold_bn=True)
    mac = model.mac_report()
    serving_default, input_spec, specs = build_tf_function(model, frames=args.frames)
    cache_total = sum(s["frames"] * s["positions"] * s["channels"] for s in specs)
    print(
        f"Loaded folded model: {sum(p.numel() for p in model.parameters()):,} params, "
        f"{mac['macPerBlock']:,} MAC/block, flat cache {cache_total:,} floats",
        flush=True,
    )

    verify_mix: np.ndarray | None = None
    ref_fold_wave: np.ndarray | None = None
    bn_fold_wave_snr: float | None = None
    if args.verify_wav is not None:
        verify_mix = _read_verify_audio(args.verify_wav, max_seconds=args.verify_seconds)
        unfolded = load_checkpoint_model(args.checkpoint, device="cpu", fold_bn=False)
        ref_unfold_wave = _infer_pt_wave(unfolded, verify_mix)
        ref_fold_wave = _infer_pt_wave(model, verify_mix)
        m = WOLA_DELAY_SAMPLES
        if len(ref_fold_wave) > 2 * m:
            bn_fold_wave_snr = _snr_db(ref_unfold_wave[m:-m], ref_fold_wave[m:-m])
        else:
            bn_fold_wave_snr = _snr_db(ref_unfold_wave, ref_fold_wave)
        print(
            f"Real-audio BN/RepVGG fold parity ({args.verify_wav.name}, {len(verify_mix)/SAMPLE_RATE:.1f}s): "
            f"waveSNR={bn_fold_wave_snr:.2f} dB",
            flush=True,
        )

    concrete = tf.function(serving_default).get_concrete_function(*input_spec)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    precisions = ("fp32", "fp16") if args.precision == "both" else (args.precision,)
    results: list[dict] = []
    for prec in precisions:
        is_fp16 = prec == "fp16"
        converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete], serving_default)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        converter.experimental_enable_resource_variables = True
        if is_fp16:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        blob = converter.convert()
        out_path = args.out_dir / f"{args.prefix}-{prec}.tflite"
        out_path.write_bytes(blob)

        info = verify_flatbuffer(model, out_path, frames=args.frames, fp16=is_fp16)
        wave_msg = ""
        if verify_mix is not None and ref_fold_wave is not None:
            tf_wave = _infer_tflite_wave(out_path, verify_mix)
            w_snr = _snr_db(ref_fold_wave, tf_wave)
            info["realAudioWaveSnrDb"] = round(w_snr, 2)
            info["realAudioWaveMaxAbs"] = float(np.max(np.abs(ref_fold_wave - tf_wave)))
            wave_msg = f", realWaveSNR={w_snr:.2f} dB"
        results.append(info)
        print(
            f"  [{prec}] {out_path} ({info['bytes']:,} B, {info['opTotal']} ops, "
            f"maxRank={info['maxTensorRank']}, randSNR={info['vocalSnrDb']:.2f} dB, "
            f"worstCache={info['worstCacheSnrDb']:.2f} dB{wave_msg})\n"
            f"         sha256={info['sha256']}",
            flush=True,
        )

    if args.report is not None:
        payload = {
            "checkpoint": str(args.checkpoint),
            "checkpointSha256": sha256_file(args.checkpoint),
            "foldedParams": int(sum(p.numel() for p in model.parameters())),
            "macPerBlock": int(mac["macPerBlock"]),
            "cacheElements": int(cache_total),
            "bnFoldWaveSnrDb": round(bn_fold_wave_snr, 2) if bn_fold_wave_snr is not None else None,
            "exports": results,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
