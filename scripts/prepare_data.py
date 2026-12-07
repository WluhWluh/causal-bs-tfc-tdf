"""Build 2-stem float16 training caches (`mixture.npy`, `vocals.npy`, 44.1 kHz stereo).

Supports all four data sources used by the 86-song and 539-song recipes:
  1. `musdb18hq`   - MUSDB18-HQ folder or zip -> `train_86`, `train_80`, `valid_14`, or `test_50`
  2. `moisesdb`    - MoisesDB extracted directory -> 240 tracks matching `manifests/moisesdb_240.csv`
  3. `medleydb`    - MedleyDB V1/V2 extracted directory -> 20 clean vocal tracks (`--subset train`)
                     or held-out 19 instrumental + 65 solo stems (`--subset eval`)
  4. `download-fma`- Download all 199 FMA MP3s from `manifests/fma_199.csv` (`files.freemusicarchive.org` CDN)
  5. `pseudolabel` - Stereo FMA audio folder (>=160 kbps) -> pseudo-labeled with
                     `pcunwa/BS-Roformer-Leap` (`Xe/bs_leap_xe_voc.ckpt`, `overlap=2`, `fp16`)

Examples:
  # 86-song MUSDB18-HQ training set + 14-song validation set
  python scripts/prepare_data.py musdb18hq --src /path/to/musdb18hq --subset train_86 --out data/musdb86-fp16
  python scripts/prepare_data.py musdb18hq --src /path/to/musdb18hq --subset valid_14 --out data/musdb14-valid

  # Additional pools for 539-song recipe
  python scripts/prepare_data.py musdb18hq    --src /path/to/musdb18hq --subset train_80 --out data/musdb80-fp16
  python scripts/prepare_data.py moisesdb     --src /path/to/moisesdb_v0.1 --out data/moises240-fp16
  python scripts/prepare_data.py medleydb     --src /path/to/MedleyDB --subset train --out data/medleydb20-fp16
  python scripts/prepare_data.py download-fma --out data/fma_audio
  python scripts/prepare_data.py pseudolabel  --audio-dir data/fma_audio --manifest manifests/fma_199.csv --out data/fma199-fp16
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = REPO_ROOT / "manifests"
SAMPLE_RATE = 44_100
DEFAULT_TEACHER_REPO = "pcunwa/BS-Roformer-Leap"
DEFAULT_TEACHER_REVISION = "4e47d6662ae82eaa8b4ac4329fe66099a843b48e"
MUSDB_STEMS = ("bass", "drums", "other", "vocals")
MEDLEYDB_VOCAL_KEYWORDS = (
    "singer",
    "vocal",
    "rapper",
    "choir",
    "speaker",
    "screamer",
    "beatbox",
)


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp.npy")
    with open(tmp, "wb") as f:
        np.save(f, arr, allow_pickle=False)
    os.replace(tmp, path)


def _read_wav_stereo_44k(src: Path | bytes) -> np.ndarray:
    data, sr = sf.read(io.BytesIO(src) if isinstance(src, bytes) else str(src), dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(sr, SAMPLE_RATE)
        data = resample_poly(data, SAMPLE_RATE // g, sr // g, axis=0).astype(np.float32)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return np.ascontiguousarray(data, dtype=np.float32)


def _save_2stem_fp16(dst_dir: Path, mix_f32: np.ndarray, voc_f32: np.ndarray) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    _atomic_save_npy(dst_dir / "mixture.npy", np.ascontiguousarray(mix_f32.astype(np.float16)))
    _atomic_save_npy(dst_dir / "vocals.npy", np.ascontiguousarray(voc_f32.astype(np.float16)))


# --------------------------------------------------------------------------- #
# 1. MUSDB18-HQ
# --------------------------------------------------------------------------- #


def cmd_musdb18hq(args: argparse.Namespace) -> None:
    manifest_path = args.manifest or (MANIFEST_DIR / "musdb18hq_split.csv")
    split = "test" if args.subset == "test_50" else "train"
    wanted_keys: set[str] | None = None
    if split == "train":
        wanted_keys = set()
        with manifest_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                role = row["role"].strip()
                if args.subset == "train_86" and role in ("train_80", "train_86_only_bleed"):
                    wanted_keys.add(_norm_key(row["slug"]))
                elif args.subset == "train_80" and role == "train_80":
                    wanted_keys.add(_norm_key(row["slug"]))
                elif args.subset == "valid_14" and role == "valid_14":
                    wanted_keys.add(_norm_key(row["slug"]))

    args.out.mkdir(parents=True, exist_ok=True)
    src = args.src
    count = 0
    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as zf:
            groups: dict[str, dict[str, str]] = {}
            for member in zf.namelist():
                norm = member.replace("\\", "/").strip("/")
                parts = norm.split("/")
                if len(parts) >= 3 and parts[-3] == split and parts[-1].lower().endswith(".wav"):
                    stem = parts[-1][:-4].lower()
                    if stem in MUSDB_STEMS:
                        groups.setdefault(parts[-2], {})[stem] = member
            for song, members in sorted(groups.items()):
                if len(members) != 4:
                    continue
                slug = _slugify(song)
                if wanted_keys is not None and _norm_key(slug) not in wanted_keys:
                    continue
                stems = {s: _read_wav_stereo_44k(zf.read(members[s])) for s in MUSDB_STEMS}
                n = min(len(a) for a in stems.values())
                mix = sum(a[:n].astype(np.float64) for a in stems.values()).astype(np.float32)
                _save_2stem_fp16(args.out / slug, mix, stems["vocals"][:n])
                count += 1
    else:
        split_dir = src / split
        if not split_dir.is_dir():
            if src.is_dir() and src.name == split:
                split_dir = src
            elif src.is_dir():
                nested = [d / split for d in src.iterdir() if d.is_dir() and (d / split).is_dir()]
                if len(nested) == 1:
                    split_dir = nested[0]
        if not split_dir.is_dir():
            raise SystemExit(f"Expected directory {src / split}")
        for song_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            slug = _slugify(song_dir.name)
            if wanted_keys is not None and _norm_key(slug) not in wanted_keys:
                continue
            if not all((song_dir / f"{s}.wav").exists() for s in MUSDB_STEMS):
                continue
            stems = {s: _read_wav_stereo_44k(song_dir / f"{s}.wav") for s in MUSDB_STEMS}
            n = min(len(a) for a in stems.values())
            mix = sum(a[:n].astype(np.float64) for a in stems.values()).astype(np.float32)
            _save_2stem_fp16(args.out / slug, mix, stems["vocals"][:n])
            count += 1
    if count == 0:
        raise SystemExit(f"[musdb18hq:{args.subset}] wrote 0 tracks from {args.src}; check --src layout and --manifest")
    print(f"[musdb18hq:{args.subset}] wrote {count} tracks to {args.out}", flush=True)


# --------------------------------------------------------------------------- #
# 2. MoisesDB (240 tracks matched by official UUID)
# --------------------------------------------------------------------------- #


def cmd_moisesdb(args: argparse.Namespace) -> None:
    if not args.src.is_dir():
        raise SystemExit(f"MoisesDB --src does not exist or is not a directory: {args.src}")
    manifest_path = args.manifest or (MANIFEST_DIR / "moisesdb_240.csv")
    with manifest_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    # Index <uuid> directories up to depth 2 to handle outer wrapper dirs (e.g. moisesdb_v0.1/moisesdb_v0.1/<uuid>)
    uuid_dirs: dict[str, Path] = {}
    for d in args.src.iterdir():
        if not d.is_dir():
            continue
        uuid_dirs[d.name] = d
        for sub in d.iterdir():
            if sub.is_dir():
                uuid_dirs.setdefault(sub.name, sub)

    args.out.mkdir(parents=True, exist_ok=True)
    count = 0
    for row in rows:
        uid = row["uuid"].strip()
        slug = row["slug"].strip()
        track_dir = (args.src / uid) if (args.src / uid).is_dir() else uuid_dirs.get(uid)
        if track_dir is None or not track_dir.is_dir():
            print(f"  [skip missing] {uid} ({row['artist']} - {row['title']})", flush=True)
            continue
        voc_parts: list[np.ndarray] = []
        acc_parts: list[np.ndarray] = []
        for stem_dir in sorted(d for d in track_dir.iterdir() if d.is_dir()):
            is_voc = stem_dir.name.lower() == "vocals"
            for wav in sorted(stem_dir.glob("*.wav")):
                arr = _read_wav_stereo_44k(wav)
                (voc_parts if is_voc else acc_parts).append(arr)
        all_parts = voc_parts + acc_parts
        if not all_parts:
            continue
        n = min(len(a) for a in all_parts)
        voc = sum((a[:n].astype(np.float64) for a in voc_parts), np.zeros((n, 2), dtype=np.float64))
        acc = sum((a[:n].astype(np.float64) for a in acc_parts), np.zeros((n, 2), dtype=np.float64))
        mix = (voc + acc).astype(np.float32)
        _save_2stem_fp16(args.out / slug, mix, voc.astype(np.float32))
        count += 1
        if count % 25 == 0:
            print(f"[moisesdb] {count}/{len(rows)} tracks written", flush=True)
    if count == 0:
        raise SystemExit(f"[moisesdb] wrote 0/{len(rows)} tracks from {args.src}; check --src directory")
    print(f"[moisesdb] wrote {count}/{len(rows)} tracks to {args.out}", flush=True)


# --------------------------------------------------------------------------- #
# 3. MedleyDB (20 clean-vocal training tracks OR held-out eval S1/S2 cache)
# --------------------------------------------------------------------------- #


def _extract_active_audio(
    audio: np.ndarray,
    rate: int = SAMPLE_RATE,
    thresh_dbfs: float = -45.0,
    hop_sec: float = 0.25,
    pad_sec: float = 0.25,
    fade_sec: float = 0.02,
    max_seconds: float = 180.0,
) -> np.ndarray:
    """Keep active playing regions (above thresh_dbfs) with smooth crossfades."""
    n = len(audio)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    hop = max(1, int(round(hop_sec * rate)))
    n_blocks = (n + hop - 1) // hop
    thresh_pow = 10.0 ** (thresh_dbfs / 10.0)
    active = np.zeros(n_blocks, dtype=bool)
    for b in range(n_blocks):
        seg = audio[b * hop : min(n, (b + 1) * hop)]
        if float(np.mean(seg.astype(np.float64) ** 2)) >= thresh_pow:
            active[b] = True
    if not np.any(active):
        return np.zeros((0, 2), dtype=np.float32)

    pad_blocks = max(1, int(round(pad_sec / hop_sec)))
    dilated = active.copy()
    for b in np.where(active)[0]:
        dilated[max(0, b - pad_blocks) : min(n_blocks, b + pad_blocks + 1)] = True

    fade = min(int(round(fade_sec * rate)), hop // 2)
    chunks: list[np.ndarray] = []
    max_samples = int(round(max_seconds * rate))
    total = 0
    b = 0
    while b < n_blocks and total < max_samples:
        if not dilated[b]:
            b += 1
            continue
        start_b = b
        while b < n_blocks and dilated[b]:
            b += 1
        s0 = start_b * hop
        s1 = min(n, b * hop)
        if total + (s1 - s0) > max_samples:
            s1 = s0 + (max_samples - total)
        seg = np.array(audio[s0:s1], dtype=np.float32, copy=True)
        if fade > 1 and len(seg) > 2 * fade:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
            seg[:fade] *= ramp
            seg[-fade:] *= ramp[::-1]
        chunks.append(seg)
        total += len(seg)
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 2), dtype=np.float32)


def _slug_underscore(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


def cmd_medleydb(args: argparse.Namespace) -> None:
    if not args.src.is_dir():
        raise SystemExit(f"MedleyDB --src does not exist or is not a directory: {args.src}")

    # Index audio directories separately from metadata files so both official sibling
    # Audio/ + Metadata/ trees and co-located track folders work without collision.
    audio_by_track: dict[str, Path] = {}
    for mix_wav in args.src.rglob("*_MIX.wav"):
        tname = mix_wav.name[: -len("_MIX.wav")]
        audio_by_track.setdefault(tname, mix_wav.parent)
    for stems_dir in args.src.rglob("*_STEMS"):
        if stems_dir.is_dir():
            tname = stems_dir.name[: -len("_STEMS")]
            audio_by_track.setdefault(tname, stems_dir.parent)

    args.out.mkdir(parents=True, exist_ok=True)

    if args.subset == "eval":
        # Build held-out S1 (19 pure-instrumental full mixes) + S2 (65 isolated confuser stems); no PyYAML needed.
        inst_manifest = args.manifest or (MANIFEST_DIR / "medleydb_eval_19_inst.csv")
        stems_manifest = args.stems_manifest or (MANIFEST_DIR / "medleydb_eval_65_stems.csv")
        max_samples = int(round(180.0 * SAMPLE_RATE))

        n_mix = 0
        with inst_manifest.open(encoding="utf-8", newline="") as f:
            inst_rows = list(csv.DictReader(f))
        for row in inst_rows:
            track = row["track"].strip()
            ver = row["version"].strip().lower()
            tdir = audio_by_track.get(track)
            if tdir is None or not (tdir / f"{track}_MIX.wav").exists():
                print(f"  [skip missing mix] {track}", flush=True)
                continue
            audio = _read_wav_stereo_44k(tdir / f"{track}_MIX.wav")[:max_samples]
            dst = args.out / "eval-mix" / f"{ver}_{track}"
            dst.mkdir(parents=True, exist_ok=True)
            _atomic_save_npy(dst / "mixture.npy", np.clip(audio, -65000.0, 65000.0).astype(np.float16))
            n_mix += 1

        n_stems = 0
        with stems_manifest.open(encoding="utf-8", newline="") as f:
            stem_rows = list(csv.DictReader(f))
        for row in stem_rows:
            track = row["track"].strip()
            ver = row["version"].strip().lower()
            stem_idx = int(row["stem_index"].strip().lstrip("Ss"))
            cat = row["category"].strip()
            inst = row["instrument"].strip()
            tdir = audio_by_track.get(track)
            if tdir is None:
                print(f"  [skip missing track] {track} S{stem_idx:02d}", flush=True)
                continue
            stem_wav = tdir / f"{track}_STEMS" / f"{track}_STEM_{stem_idx:02d}.wav"
            if not stem_wav.exists():
                print(f"  [skip missing stem] {stem_wav.name}", flush=True)
                continue
            active = _extract_active_audio(_read_wav_stereo_44k(stem_wav), SAMPLE_RATE, max_seconds=180.0)
            if len(active) < int(round(3.0 * SAMPLE_RATE)):
                continue
            dst_dir = args.out / "eval-stems" / cat
            dst_dir.mkdir(parents=True, exist_ok=True)
            fname = f"{ver}_{track}_S{stem_idx:02d}_{_slug_underscore(inst)}.npy"
            _atomic_save_npy(dst_dir / fname, np.clip(active, -65000.0, 65000.0).astype(np.float16))
            n_stems += 1

        if n_mix == 0 and n_stems == 0:
            raise SystemExit(
                f"[medleydb:eval] wrote 0 eval-mix and 0 eval-stems from {args.src}; check --src directory"
            )
        print(
            f"[medleydb:eval] wrote {n_mix}/{len(inst_rows)} eval-mix tracks and "
            f"{n_stems}/{len(stem_rows)} eval-stems to {args.out}",
            flush=True,
        )
        return

    try:
        import yaml
    except ImportError as exc:
        raise SystemExit(
            "PyYAML is required for `prepare_data.py medleydb --subset train`. Install with `pip install pyyaml`."
        ) from exc

    meta_by_track: dict[str, Path] = {}
    for meta_file in args.src.rglob("*_METADATA.yaml"):
        tname = meta_file.name[: -len("_METADATA.yaml")]
        meta_by_track.setdefault(tname, meta_file)

    manifest_path = args.manifest or (MANIFEST_DIR / "medleydb_20_clean_vocals.csv")
    with manifest_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    count = 0
    for row in rows:
        track = row["track"].strip()
        ver = row["version"].strip().lower()
        meta_path = meta_by_track.get(track)
        audio_dir = audio_by_track.get(track) or (meta_path.parent if meta_path is not None else None)
        if meta_path is None or audio_dir is None:
            print(f"  [skip missing] {track}", flush=True)
            continue
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        stems_dir = audio_dir / f"{track}_STEMS"
        if not stems_dir.is_dir():
            print(f"  [skip missing stems] {track}", flush=True)
            continue
        voc_parts: list[np.ndarray] = []
        acc_parts: list[np.ndarray] = []
        for s_info in (meta.get("stems") or {}).values():
            fname = s_info.get("filename")
            inst = str(s_info.get("instrument", "")).lower()
            if not fname:
                continue
            p = stems_dir / fname
            if not p.exists():
                continue
            arr = _read_wav_stereo_44k(p)
            if any(kw in inst for kw in MEDLEYDB_VOCAL_KEYWORDS):
                voc_parts.append(arr)
            else:
                acc_parts.append(arr)
        all_parts = voc_parts + acc_parts
        if not all_parts:
            continue
        n = min(len(a) for a in all_parts)
        voc = sum((a[:n].astype(np.float64) for a in voc_parts), np.zeros((n, 2), dtype=np.float64))
        acc = sum((a[:n].astype(np.float64) for a in acc_parts), np.zeros((n, 2), dtype=np.float64))
        mix = (voc + acc).astype(np.float32)
        _save_2stem_fp16(args.out / f"{ver}_{track}", mix, voc.astype(np.float32))
        count += 1
    if count == 0:
        raise SystemExit(f"[medleydb:train] wrote 0/{len(rows)} tracks from {args.src}; check --src directory")
    print(f"[medleydb:train] wrote {count}/{len(rows)} tracks to {args.out}", flush=True)


# --------------------------------------------------------------------------- #
# 4. BS-RoFormer-Leap pseudo-labeling (199 FMA tracks)
# --------------------------------------------------------------------------- #


def _build_bs_roformer(cfg_model: dict):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from einops import pack, rearrange, repeat, unpack

    class RMSNorm(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.scale = dim ** 0.5
            self.gamma = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.normalize(x, dim=-1) * self.scale * self.gamma

    class RotaryEmbedding(nn.Module):
        def __init__(self, dim: int, theta: float = 10_000.0) -> None:
            super().__init__()
            freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
            self.freqs = nn.Parameter(freqs, requires_grad=False)

        def rotate_queries_or_keys(self, t: torch.Tensor) -> torch.Tensor:
            pos = torch.arange(t.shape[-2], device=t.device, dtype=torch.float32)
            freqs = repeat(torch.einsum("n,f->nf", pos, self.freqs.float()), "n f -> n (f r)", r=2)
            rot_dim = freqs.shape[-1]
            t_rot, t_unrot = t[..., :rot_dim].float(), t[..., rot_dim:]
            x1, x2 = t_rot.reshape(*t_rot.shape[:-1], -1, 2).unbind(dim=-1)
            t_half = torch.stack((-x2, x1), dim=-1).reshape_as(t_rot)
            out_rot = (t_rot * freqs.cos() + t_half * freqs.sin()).to(t.dtype)
            return torch.cat((out_rot, t_unrot), dim=-1) if t_unrot.shape[-1] > 0 else out_rot

    class FeedForward(nn.Module):
        def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0) -> None:
            super().__init__()
            di = int(dim * mult)
            self.net = nn.Sequential(
                RMSNorm(dim), nn.Linear(dim, di), nn.GELU(), nn.Dropout(dropout), nn.Linear(di, dim), nn.Dropout(dropout)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class Attention(nn.Module):
        def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0, rotary_embed=None) -> None:
            super().__init__()
            self.heads = heads
            self.rotary_embed = rotary_embed
            self.norm = RMSNorm(dim)
            self.to_qkv = nn.Linear(dim, heads * dim_head * 3, bias=False)
            self.to_gates = nn.Linear(dim, heads)
            self.to_out = nn.Sequential(nn.Linear(heads * dim_head, dim, bias=False), nn.Dropout(dropout))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.norm(x)
            q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)
            if self.rotary_embed is not None:
                q = self.rotary_embed.rotate_queries_or_keys(q)
                k = self.rotary_embed.rotate_queries_or_keys(k)
            out = F.scaled_dot_product_attention(q, k, v)
            out = out * rearrange(self.to_gates(x), "b n h -> b h n 1").sigmoid()
            return self.to_out(rearrange(out, "b h n d -> b n (h d)"))

    class Transformer(nn.Module):
        def __init__(self, dim: int, depth: int, dim_head: int, heads: int, attn_dropout: float, ff_dropout: float, rotary_embed) -> None:
            super().__init__()
            self.layers = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            Attention(dim, heads, dim_head, attn_dropout, rotary_embed),
                            FeedForward(dim, 4, ff_dropout),
                        ]
                    )
                    for _ in range(depth)
                ]
            )
            self.norm = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for attn, ff in self.layers:
                x = attn(x) + x
                x = ff(x) + x
            return self.norm(x)

    class BandSplit(nn.Module):
        def __init__(self, dim: int, dim_inputs: tuple[int, ...]) -> None:
            super().__init__()
            self.dim_inputs = dim_inputs
            self.to_features = nn.ModuleList([nn.Sequential(RMSNorm(d), nn.Linear(d, dim)) for d in dim_inputs])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.stack([fn(seg) for seg, fn in zip(x.split(self.dim_inputs, dim=-1), self.to_features)], dim=-2)

    class MaskEstimator(nn.Module):
        def __init__(self, dim: int, dim_inputs: tuple[int, ...], depth: int = 2, exp: int = 4) -> None:
            super().__init__()
            dh = dim * exp
            mlps = []
            for d_in in dim_inputs:
                dims = (dim, *((dh,) * (depth - 1)), d_in * 2)
                seq: list[nn.Module] = []
                for idx, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
                    seq.append(nn.Linear(a, b))
                    if idx < len(dims) - 2:
                        seq.append(nn.Tanh())
                mlps.append(nn.Sequential(nn.Sequential(*seq), nn.GLU(dim=-1)))
            self.to_freqs = nn.ModuleList(mlps)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cat([fn(feat) for feat, fn in zip(x.unbind(dim=-2), self.to_freqs)], dim=-1)

    class BSRoformer(nn.Module):
        def __init__(self, mc: dict) -> None:
            super().__init__()
            self.audio_channels = 2 if bool(mc.get("stereo", True)) else 1
            self.num_stems = int(mc.get("num_stems", 1))
            self.stft_win_length = int(mc.get("stft_win_length", 2048))
            self.stft_kwargs = dict(
                n_fft=int(mc.get("stft_n_fft", 2048)),
                hop_length=int(mc.get("stft_hop_length", 512)),
                win_length=self.stft_win_length,
                normalized=bool(mc.get("stft_normalized", False)),
            )
            fpb = tuple(int(x) for x in mc["freqs_per_bands"])
            dim_in = tuple(f * 2 * self.audio_channels for f in fpb)
            dim = int(mc["dim"])
            dim_head = int(mc.get("dim_head", 64))
            heads = int(mc.get("heads", 8))
            self.layers = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            Transformer(
                                dim, int(mc.get("time_transformer_depth", 1)), dim_head, heads,
                                float(mc.get("attn_dropout", 0.0)), float(mc.get("ff_dropout", 0.0)),
                                RotaryEmbedding(dim_head),
                            ),
                            Transformer(
                                dim, int(mc.get("freq_transformer_depth", 1)), dim_head, heads,
                                float(mc.get("attn_dropout", 0.0)), float(mc.get("ff_dropout", 0.0)),
                                RotaryEmbedding(dim_head),
                            ),
                        ]
                    )
                    for _ in range(int(mc["depth"]))
                ]
            )
            self.final_norm = RMSNorm(dim)
            self.band_split = BandSplit(dim, dim_in)
            self.mask_estimators = nn.ModuleList(
                [
                    MaskEstimator(dim, dim_in, int(mc.get("mask_estimator_depth", 2)), int(mc.get("mlp_expansion_factor", 4)))
                    for _ in range(self.num_stems)
                ]
            )

        def forward(self, raw_audio: torch.Tensor) -> torch.Tensor:
            packed_audio, ps0 = pack([raw_audio], "* t")
            win = torch.hann_window(self.stft_win_length, device=raw_audio.device, dtype=torch.float32)
            with torch.amp.autocast("cuda", enabled=False):
                stft_c = torch.stft(packed_audio.float(), **self.stft_kwargs, window=win, return_complex=True)
            (stft_repr,) = unpack(torch.view_as_real(stft_c), ps0, "* f t c")
            stft_repr = rearrange(stft_repr, "b s f t c -> b (f s) t c")
            x = self.band_split(rearrange(stft_repr, "b f t c -> b t (f c)"))
            for time_tf, freq_tf in self.layers:
                x, ps = pack([rearrange(x, "b t f d -> b f t d")], "* t d")
                (x,) = unpack(time_tf(x), ps, "* t d")
                x, ps = pack([rearrange(x, "b f t d -> b t f d")], "* f d")
                (x,) = unpack(freq_tf(x), ps, "* f d")
            x = self.final_norm(x)
            mask = rearrange(torch.stack([fn(x) for fn in self.mask_estimators], dim=1), "b n t (f c) -> b n f t c", c=2)
            with torch.amp.autocast("cuda", enabled=False):
                stft_in = rearrange(stft_repr.float(), "b f t c -> b 1 f t c")
                masked = torch.view_as_complex(stft_in.contiguous()) * torch.view_as_complex(mask.float().contiguous())
                masked = rearrange(masked, "b n (f s) t -> (b n s) f t", s=self.audio_channels)
                recon = torch.istft(masked, **self.stft_kwargs, window=win, return_complex=False, length=raw_audio.shape[-1])
            recon = rearrange(recon, "(b n s) t -> b n s t", b=raw_audio.shape[0], n=self.num_stems, s=self.audio_channels)
            return recon[:, 0] if self.num_stems == 1 else recon

    return BSRoformer(cfg_model)


def _decode_ffmpeg_44k(path: Path) -> tuple[np.ndarray, int, float]:
    if shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg and ffprobe must be installed and available on PATH for `prepare_data.py pseudolabel`.")
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=bit_rate,sample_rate,channels:format=bit_rate", "-of", "json", str(path),
        ],
        text=True,
    )
    probe = json.loads(out)
    st = (probe.get("streams") or [{}])[0]
    fmt = probe.get("format") or {}
    channels = int(st.get("channels") or 0)
    orig_sr = int(st.get("sample_rate") or SAMPLE_RATE)
    raw_br = st.get("bit_rate") or fmt.get("bit_rate")
    kbps = (int(raw_br) / 1000.0) if (raw_br and str(raw_br).isdigit()) else 320.0
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2"]
    if orig_sr != SAMPLE_RATE:
        cmd.extend(["-af", f"aresample={SAMPLE_RATE}:resampler=swr:filter_size=64:phase_shift=10"])
    else:
        cmd.extend(["-ar", str(SAMPLE_RATE)])
    cmd.extend(["-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"])
    raw = subprocess.check_output(cmd)
    n = len(raw) // 8
    audio = np.frombuffer(raw[: n * 8], dtype=np.float32).reshape(n, 2).copy()
    return audio, channels, kbps


def _match_pseudolabel_manifest(files: list[Path], manifest_path: Path) -> tuple[list[tuple[Path, str]], int]:
    """Filter discovered audio files against a CSV manifest (e.g. `manifests/fma_199.csv`)."""
    with manifest_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    by_id: dict[str, tuple[int, dict[str, str]]] = {}
    by_slug: dict[str, tuple[int, dict[str, str]]] = {}
    for idx, row in enumerate(rows):
        sid = (row.get("source_id") or "").strip()
        if sid.isdigit():
            by_id[str(int(sid))] = (idx, row)
        artist = (row.get("artist") or "").strip()
        title = (row.get("title") or "").strip()
        if artist or title:
            by_slug.setdefault(_norm_key(f"{artist}{title}"), (idx, row))
        url = (row.get("source_url") or "").strip().rstrip("/")
        if url:
            tail = url.rsplit("/", 1)[-1]
            if tail:
                by_slug.setdefault(_norm_key(tail), (idx, row))

    matched: list[tuple[Path, str]] = []
    claimed: set[int] = set()
    id_pat = re.compile(r"^(?:fma[-_]?|track[-_]?)0*(\d+)(?:[^0-9].*)?$", re.IGNORECASE)
    for fpath in files:
        stem = fpath.stem
        hit: tuple[int, dict[str, str]] | None = None
        if stem.isdigit():
            hit = by_id.get(str(int(stem)))
        else:
            m = id_pat.match(stem)
            if m:
                hit = by_id.get(str(int(m.group(1))))
        if hit is None:
            hit = by_slug.get(_norm_key(stem))
        if hit is None:
            continue
        row_idx, row = hit
        if row_idx in claimed:
            continue
        claimed.add(row_idx)
        sid = (row.get("source_id") or "").strip()
        label = _slugify(f"{row.get('artist', '')}-{row.get('title', '')}")[:64].strip("-")
        if sid.isdigit():
            slug = f"fma-{int(sid):06d}-{label}" if label else f"fma-{int(sid):06d}"
        else:
            slug = label or _slugify(stem) or f"track-{row_idx + 1}"
        matched.append((fpath, slug))
    return matched, len(rows)


def cmd_pseudolabel(args: argparse.Namespace) -> None:
    if not args.audio_dir.is_dir():
        raise SystemExit(f"--audio-dir does not exist or is not a directory: {args.audio_dir}")
    if shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg and ffprobe must be installed and available on PATH for `prepare_data.py pseudolabel`.")

    exts = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
    files = sorted(p for p in args.audio_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if args.manifest is not None:
        targets, total_manifest = _match_pseudolabel_manifest(files, args.manifest)
        print(
            f"[pseudolabel] matched {len(targets)}/{total_manifest} manifest tracks from {len(files)} files",
            flush=True,
        )
    else:
        seen_slugs: dict[str, int] = {}
        targets = []
        for fpath in files:
            base = _slugify(fpath.stem) or "track"
            cnt = seen_slugs.get(base, 0) + 1
            seen_slugs[base] = cnt
            targets.append((fpath, base if cnt == 1 else f"{base}-{cnt}"))
    if not targets:
        raise SystemExit(f"[pseudolabel] found 0 matching audio files in {args.audio_dir}")

    import torch
    import yaml
    from huggingface_hub import hf_hub_download

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rev = args.teacher_revision or None
    ckpt_path = Path(hf_hub_download(args.teacher_repo, args.teacher_ckpt, revision=rev))
    cfg_path = Path(hf_hub_download(args.teacher_repo, args.teacher_cfg, revision=rev))
    cfg = yaml.load(cfg_path.read_text(encoding="utf-8"), Loader=yaml.FullLoader)
    chunk_size = int(cfg.get("audio", {}).get("chunk_size", 881_559))

    teacher = _build_bs_roformer(cfg["model"])
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    teacher.load_state_dict(sd, strict=True)
    teacher.to(device).eval()

    args.out.mkdir(parents=True, exist_ok=True)

    fade = chunk_size // 10
    win = np.ones(chunk_size, dtype=np.float32)
    win[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    win[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)

    kept = 0
    for idx, (fpath, slug) in enumerate(targets, start=1):
        dst = args.out / slug
        if (dst / "vocals.npy").exists() and (dst / "mixture.npy").exists():
            kept += 1
            continue
        mix, channels, kbps = _decode_ffmpeg_44k(fpath)
        if channels < 2 or kbps < args.min_bitrate_kbps:
            print(f"  [drop] {fpath.name} (ch={channels}, {kbps:.0f} kbps)", flush=True)
            continue

        mix_2xn = np.ascontiguousarray(mix.T, dtype=np.float32)
        orig_len = mix_2xn.shape[1]
        step = max(chunk_size // max(args.overlap, 1), 1)
        border = chunk_size - step
        padded = np.pad(mix_2xn, ((0, 0), (border, border)), mode="reflect") if (orig_len > 2 * border > 0) else mix_2xn
        if orig_len <= 2 * border:
            border = 0
        pad_len = padded.shape[1]
        out_acc = np.zeros((2, pad_len), dtype=np.float64)
        w_acc = np.zeros(pad_len, dtype=np.float64)

        pos = 0
        with torch.no_grad():
            while pos < pad_len:
                seg = padded[:, pos : min(pos + chunk_size, pad_len)]
                slen = seg.shape[1]
                if slen < chunk_size:
                    pr = chunk_size - slen
                    seg_in = np.pad(seg, ((0, 0), (0, pr)), mode=("reflect" if slen > pr else "constant"))
                else:
                    seg_in = seg
                wc = win.copy()
                if pos == 0:
                    wc[:fade] = 1.0
                if pos + step >= pad_len:
                    wc[-fade:] = 1.0
                t_in = torch.from_numpy(seg_in).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    pred = teacher(t_in)[0].float().cpu().numpy()[:, :slen]
                out_acc[:, pos : pos + slen] += pred.astype(np.float64) * wc[:slen][None, :]
                w_acc[pos : pos + slen] += wc[:slen].astype(np.float64)
                if pos + chunk_size >= pad_len:
                    break
                pos += step
        voc = (out_acc / np.maximum(w_acc[None, :], 1e-8))[:, border : border + orig_len].T.astype(np.float32)
        _save_2stem_fp16(dst, mix, voc)
        kept += 1
        if kept % 10 == 0 or idx == len(targets):
            print(f"[pseudolabel] {kept} kept ({idx}/{len(targets)} scanned)", flush=True)
    if kept == 0:
        raise SystemExit(
            f"[pseudolabel] wrote 0 tracks from {args.audio_dir}; "
            f"verify files are stereo and >= {args.min_bitrate_kbps} kbps"
        )
    print(f"[pseudolabel] wrote {kept} tracks to {args.out}", flush=True)


# --------------------------------------------------------------------------- #
# 5. Download the 199 FMA tracks directly from FMA static CDN
# --------------------------------------------------------------------------- #


def _is_valid_audio_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 16_384:
        return False
    with path.open("rb") as f:
        head = f.read(512).lower()
    return (b"<html" not in head) and (b"<!doctype" not in head)


def _download_one_fma(
    row: dict[str, str],
    out_dir: Path,
    *,
    force: bool = False,
    retries: int = 4,
    timeout: float = 120.0,
) -> tuple[str, str, int, str]:
    sid = (row.get("source_id") or "").strip()
    url = (row.get("download_url") or "").strip()
    if not url and row.get("track_file"):
        url = "https://files.freemusicarchive.org/storage-freemusicarchive-org/" + urllib.parse.quote(
            row["track_file"].strip(), safe="/"
        )
    if not sid.isdigit() or not url:
        return sid or "?", "error", 0, "missing numeric source_id or download_url"

    ext = Path(urllib.parse.urlparse(url).path).suffix.lower() or ".mp3"
    dst = out_dir / f"{int(sid):06d}{ext}"
    if not force and _is_valid_audio_file(dst):
        return sid, "reused", dst.stat().st_size, dst.name

    tmp = dst.with_name(dst.name + ".part")
    last_err: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "causal-bs-tfc-tdf/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out_f:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    out_f.write(chunk)
            if not _is_valid_audio_file(tmp):
                size = tmp.stat().st_size if tmp.exists() else 0
                raise ValueError(f"invalid or HTML payload ({size} B)")
            os.replace(tmp, dst)
            return sid, "downloaded", dst.stat().st_size, dst.name
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(attempt * 2.0)
    return sid, "error", 0, f"{type(last_err).__name__}: {last_err}"


def cmd_download_fma(args: argparse.Namespace) -> None:
    manifest_path = args.manifest or (MANIFEST_DIR / "fma_199.csv")
    if not manifest_path.is_file():
        raise SystemExit(f"Manifest not found: {manifest_path}")
    with manifest_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if args.ids:
        wanted = {str(int(x.strip())) for x in args.ids.split(",") if x.strip()}
        rows = [r for r in rows if (r.get("source_id") or "").strip().isdigit() and str(int(r["source_id"])) in wanted]
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"[download-fma] no tracks selected from {manifest_path}")

    args.out.mkdir(parents=True, exist_ok=True)
    downloaded = reused = failed = 0
    total_bytes = 0
    failures: list[tuple[str, str]] = []
    lock = threading.Lock()
    total = len(rows)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [
            pool.submit(
                _download_one_fma,
                row,
                args.out,
                force=args.force,
                retries=args.retries,
                timeout=args.timeout,
            )
            for row in rows
        ]
        done = 0
        for fut in as_completed(futs):
            sid, status, nbytes, detail = fut.result()
            with lock:
                done += 1
                if status == "downloaded":
                    downloaded += 1
                    total_bytes += nbytes
                elif status == "reused":
                    reused += 1
                    total_bytes += nbytes
                else:
                    failed += 1
                    failures.append((sid, detail))
                    print(f"  [fail] id={sid}: {detail}", flush=True)
                if done % 10 == 0 or done == total:
                    print(
                        f"[download-fma] {done}/{total} "
                        f"(downloaded={downloaded}, reused={reused}, failed={failed}, "
                        f"{total_bytes / (1024 * 1024):.1f} MiB)",
                        flush=True,
                    )
    if failures:
        bad_ids = ",".join(sid for sid, _ in failures)
        raise SystemExit(
            f"[download-fma] {failed}/{total} downloads failed (re-run to resume; failed ids: {bad_ids})"
        )
    print(
        f"[download-fma] ready: {downloaded + reused}/{total} tracks in {args.out} "
        f"({total_bytes / (1024 * 1024):.1f} MiB)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("musdb18hq", help="Build MUSDB18-HQ 2-stem fp16 cache.")
    p1.add_argument("--src", type=Path, required=True, help="MUSDB18-HQ directory or musdb18hq.zip.")
    p1.add_argument("--subset", choices=("train_86", "train_80", "valid_14", "test_50"), required=True)
    p1.add_argument("--manifest", type=Path, default=None)
    p1.add_argument("--out", type=Path, required=True)

    p2 = sub.add_parser("moisesdb", help="Build MoisesDB-240 2-stem fp16 cache.")
    p2.add_argument("--src", type=Path, required=True, help="MoisesDB root directory containing <uuid>/ folders.")
    p2.add_argument("--manifest", type=Path, default=None)
    p2.add_argument("--out", type=Path, required=True)

    p3 = sub.add_parser("medleydb", help="Build MedleyDB train (20 clean vocals) or eval (19 inst + 65 stems) cache.")
    p3.add_argument("--src", type=Path, required=True, help="MedleyDB V1/V2 root directory.")
    p3.add_argument("--subset", choices=("train", "eval"), default="train")
    p3.add_argument("--manifest", type=Path, default=None, help="Override clean-vocals (train) or eval-19-inst (eval) CSV.")
    p3.add_argument("--stems-manifest", type=Path, default=None, help="Override eval-65-stems CSV (eval subset only).")
    p3.add_argument("--out", type=Path, required=True)

    p4 = sub.add_parser("pseudolabel", help="Pseudo-label stereo audio tracks via BS-RoFormer-Leap.")
    p4.add_argument("--audio-dir", type=Path, required=True, help="Directory of downloaded stereo audio files.")
    p4.add_argument("--manifest", type=Path, default=None, help="Optional CSV manifest (e.g. manifests/fma_199.csv) to select only listed tracks.")
    p4.add_argument("--out", type=Path, required=True)
    p4.add_argument("--teacher-repo", default=DEFAULT_TEACHER_REPO)
    p4.add_argument("--teacher-revision", default=DEFAULT_TEACHER_REVISION, help="Pinned HF commit SHA for --teacher-repo (empty = latest).")
    p4.add_argument("--teacher-ckpt", default="Xe/bs_leap_xe_voc.ckpt")
    p4.add_argument("--teacher-cfg", default="Xe/leap_xe_config_voc.yaml")
    p4.add_argument("--overlap", type=int, default=2)
    p4.add_argument("--min-bitrate-kbps", type=float, default=160.0)

    p5 = sub.add_parser("download-fma", help="Download the 199 FMA MP3s from manifests/fma_199.csv (resumable).")
    p5.add_argument("--manifest", type=Path, default=None, help="FMA manifest CSV with `download_url` (default manifests/fma_199.csv).")
    p5.add_argument("--out", type=Path, required=True, help="Output directory for downloaded MP3 files.")
    p5.add_argument("--workers", type=int, default=4, help="Concurrent download threads (default 4).")
    p5.add_argument("--retries", type=int, default=4, help="Retry attempts per track.")
    p5.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout in seconds.")
    p5.add_argument("--limit", type=int, default=0, help="Optional max number of tracks to download (0 = all).")
    p5.add_argument("--ids", default=None, help="Optional comma-separated FMA source_id filter (e.g. 9985,19443).")
    p5.add_argument("--force", action="store_true", help="Re-download existing valid files.")

    args = parser.parse_args()
    t0 = time.time()
    if args.cmd == "musdb18hq":
        cmd_musdb18hq(args)
    elif args.cmd == "moisesdb":
        cmd_moisesdb(args)
    elif args.cmd == "medleydb":
        cmd_medleydb(args)
    elif args.cmd == "pseudolabel":
        cmd_pseudolabel(args)
    elif args.cmd == "download-fma":
        cmd_download_fma(args)
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
