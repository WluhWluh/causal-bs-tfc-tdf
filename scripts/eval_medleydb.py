"""MedleyDB held-out confuser leakage & vocal co-occurrence benchmark (Suites S1 / S2 / S3).

Reproduces the MedleyDB evaluation table in README.md using either a PyTorch `.pt` checkpoint
or an exported `.tflite` flatbuffer:
  - S1 (`eval-mix/`):   19 artist-disjoint pure-instrumental ensembles (`manifests/medleydb_eval_19_inst.csv`).
                        Measures full-band vocal leakage (dB), 300-4000 Hz vocal-band leakage, and 1 s peak/p95 leak.
  - S2 (`eval-stems/`): 65 isolated brass/strings/woodwind solo stems (`manifests/medleydb_eval_65_stems.csv`),
                        normalized to -20 dBFS (up to 20 s active audio each).
  - S3 (optional, with `--valid-root`):
                        14 held-out MUSDB18-HQ validation tracks scored clean AND overlaid with deterministic
                        held-out brass (7) or strings (7) stems at 0 dB relative to track vocal RMS.

Usage:
  # Prepare held-out MedleyDB evaluation cache first:
  python scripts/prepare_data.py medleydb --src /path/to/MedleyDB --subset eval --out data/medleydb-eval-fp16

  # Run S1 + S2 + S3:
  python scripts/eval_medleydb.py \
      --model weights/pool539-200k-ema.pt \
      --medleydb-eval-root data/medleydb-eval-fp16 \
      --valid-root data/musdb14-valid \
      --out outputs/eval-pool539-medleydb.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causal_bs_tfc_tdf.frontend import SAMPLE_RATE, causal_agc_gains
from scripts.eval_musdb import _Predictor, compute_vocal_bands_and_bleed, load_song_references

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = REPO_ROOT / "manifests"


def _slug_underscore(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


def _load_npy_stereo(path: Path) -> np.ndarray:
    arr = np.load(path, mmap_mode="r")
    if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] != 2:
        arr = arr.T
    return np.asarray(arr, dtype=np.float32)


def _predict_with_agc(predictor: _Predictor, audio: np.ndarray, agc_mode: str) -> np.ndarray:
    if agc_mode == "no_agc":
        return predictor.predict(np.asarray(audio, dtype=np.float32))
    gain = causal_agc_gains(audio, SAMPLE_RATE).astype(np.float32)
    feed = (np.asarray(audio, dtype=np.float32) * gain[:, None]).astype(np.float32)
    v_hat = predictor.predict(feed)
    n = min(len(v_hat), len(gain))
    return (v_hat[:n] / np.maximum(gain[:n, None], 1e-6)).astype(np.float32)


def measure_pure_bleed(
    mix: np.ndarray,
    v_hat: np.ndarray,
    sr: int = SAMPLE_RATE,
    trim_sec: float = 2.0,
) -> dict:
    """Measure vocal false-positive leakage on a guaranteed vocal-free recording."""
    n = min(len(mix), len(v_hat))
    trim = min(int(round(trim_sec * sr)), max(0, n // 4))
    m = mix[trim:n].astype(np.float64)
    v = v_hat[trim:n].astype(np.float64)

    e_mix = max(float(np.sum(m * m)), 1e-20)
    e_voc = max(float(np.sum(v * v)), 1e-30)
    leak_db = float(10.0 * np.log10(e_voc / e_mix))

    n_fft, hop = 2048, 512
    n_frames = max(1, (len(m) - n_fft) // hop + 1)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    vband = (freqs >= 300.0) & (freqs <= 4000.0)
    win = np.hanning(n_fft)[:, None]
    vb_mix = vb_voc = 0.0
    for t in range(0, n_frames, 2):
        s = t * hop
        if s + n_fft > len(m):
            break
        vb_mix += float(np.sum(np.abs(np.fft.rfft(m[s : s + n_fft] * win, axis=0)[vband]) ** 2))
        vb_voc += float(np.sum(np.abs(np.fft.rfft(v[s : s + n_fft] * win, axis=0)[vband]) ** 2))
    vocal_band_leak_db = float(10.0 * np.log10(max(vb_voc, 1e-30) / max(vb_mix, 1e-20)))

    w_len, w_hop = sr, sr // 2
    active_thresh = 10.0 ** (-40.0 / 10.0)
    win_leaks: list[float] = []
    for s in range(0, max(1, len(m) - w_len + 1), w_hop):
        mp = float(np.mean(m[s : s + w_len] ** 2))
        if mp < active_thresh:
            continue
        vp = max(float(np.mean(v[s : s + w_len] ** 2)), 1e-30)
        win_leaks.append(float(10.0 * np.log10(vp / mp)))

    if win_leaks:
        vals = np.array(win_leaks, dtype=np.float64)
        peak_1s = float(np.max(vals))
        p95_1s = float(np.percentile(vals, 95))
        frac_m20 = float(np.mean(vals > -20.0))
        frac_m15 = float(np.mean(vals > -15.0))
    else:
        peak_1s = p95_1s = leak_db
        frac_m20 = frac_m15 = 0.0

    return {
        "leak_db": round(leak_db, 3),
        "vocal_band_leak_db": round(vocal_band_leak_db, 3),
        "p95_1s_leak_db": round(p95_1s, 3),
        "peak_1s_leak_db": round(peak_1s, 3),
        "frac_1s_over_m20db": round(frac_m20, 4),
        "frac_1s_over_m15db": round(frac_m15, 4),
    }


def _agg_bleed(rows: list[dict]) -> dict:
    if not rows:
        return {}
    return {
        "count": len(rows),
        "mean_leak_db": round(float(np.mean([r["leak_db"] for r in rows])), 3),
        "median_leak_db": round(float(np.median([r["leak_db"] for r in rows])), 3),
        "mean_vocal_band_leak_db": round(float(np.mean([r["vocal_band_leak_db"] for r in rows])), 3),
        "mean_p95_1s_leak_db": round(float(np.mean([r["p95_1s_leak_db"] for r in rows])), 3),
        "mean_peak_1s_leak_db": round(float(np.mean([r["peak_1s_leak_db"] for r in rows])), 3),
        "worst_peak_1s_leak_db": round(float(np.max([r["peak_1s_leak_db"] for r in rows])), 3),
        "mean_frac_over_m20db": round(float(np.mean([r["frac_1s_over_m20db"] for r in rows])), 4),
    }


def _score_s3_track(v_hat: np.ndarray, mix: np.ndarray, v_ref: np.ndarray) -> dict[str, float]:
    import museval

    n = min(len(v_hat), len(mix), len(v_ref))
    v_h, v_r, m_r = v_hat[:n], v_ref[:n], mix[:n]
    scores = museval.metrics.bss_eval(
        np.stack((v_r, m_r - v_r)).astype(np.float64),
        np.stack((v_h, m_r - v_h)).astype(np.float64),
        compute_permutation=False,
    )
    sdr = np.nanmedian(np.asarray(scores[0]), axis=1)
    bands = compute_vocal_bands_and_bleed(v_r, v_h, sample_rate=SAMPLE_RATE)
    e_v = max(float(np.sum(v_r.astype(np.float64) ** 2)), 1e-20)
    ret = float(np.sum(v_h.astype(np.float64) * v_r.astype(np.float64)) / e_v)
    return {
        "vocal_sdr": float(sdr[0]),
        "accomp_sdr": float(sdr[1]),
        "band_200_1600": bands["vocal_band_200_1600"],
        "band_1600_5000": bands["vocal_band_1600_5000"],
        "band_5000_11000": bands["vocal_band_5000_11000"],
        "silent_bleed_db": bands["vocal_silent_bleed_db"],
        "vocal_retention": ret,
    }


def _load_valid_windows(valid_root: Path) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, int]]:
    limit = int(round(20.0 * SAMPLE_RATE))
    warmup = int(round(10.0 * SAMPLE_RATE))
    hop = 4410
    loaded = []
    for song_dir in sorted(d for d in valid_root.iterdir() if d.is_dir()):
        mix, voc, _ = load_song_references(song_dir)
        n = min(len(mix), len(voc))
        if n <= limit:
            start = 0
        else:
            n_h = n // hop
            p_h = np.mean(voc[: n_h * hop].reshape(n_h, hop, 2).astype(np.float64) ** 2, axis=(1, 2))
            w_h = max(1, limit // hop)
            csum = np.concatenate([[0.0], np.cumsum(p_h)])
            start = int(np.argmax(csum[w_h:] - csum[:-w_h])) * hop
        seg_start = max(0, start - warmup)
        trim = start - seg_start
        seg_end = min(n, start + limit)
        loaded.append((song_dir.name, mix[seg_start:seg_end], mix[start:seg_end], voc[start:seg_end], trim))
    return loaded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="Path to .pt checkpoint or .tflite flatbuffer.")
    parser.add_argument("--medleydb-eval-root", type=Path, required=True, help="Directory with eval-mix/ and eval-stems/.")
    parser.add_argument("--valid-root", type=Path, default=None, help="Optional MUSDB18-HQ valid-14 directory for S3 co-occurrence.")
    parser.add_argument("--agc-mode", choices=("causal_iir_gated", "no_agc"), default="causal_iir_gated")
    parser.add_argument("--stem-seconds", type=float, default=20.0)
    parser.add_argument("--device", default="auto", help="PyTorch device (`auto`, `cuda`, `cpu`).")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not args.medleydb_eval_root.is_dir():
        raise SystemExit(f"--medleydb-eval-root does not exist or is not a directory: {args.medleydb_eval_root}")
    if args.valid_root is not None:
        if not args.valid_root.is_dir():
            raise SystemExit(f"--valid-root does not exist or is not a directory: {args.valid_root}")
        try:
            import museval  # noqa: F401
        except ImportError as exc:
            raise SystemExit(
                "museval is required for Suite S3 (--valid-root). Install with `pip install museval` "
                "or omit --valid-root to run Suites S1 + S2 only."
            ) from exc

    t0 = time.time()
    predictor = _Predictor(args.model, device_str=args.device)

    inst_rows = list(csv.DictReader((MANIFEST_DIR / "medleydb_eval_19_inst.csv").open(encoding="utf-8", newline="")))
    stem_meta_rows = list(csv.DictReader((MANIFEST_DIR / "medleydb_eval_65_stems.csv").open(encoding="utf-8", newline="")))

    # ---- Suite 1: 19 held-out pure-instrumental mixes ----
    s1_rows: list[dict] = []
    for item in inst_rows:
        ver = item["version"].strip().lower()
        track = item["track"].strip()
        p = args.medleydb_eval_root / "eval-mix" / f"{ver}_{track}" / "mixture.npy"
        if not p.exists():
            raise SystemExit(f"Missing S1 file: {p}")
        mix = _load_npy_stereo(p)
        v_hat = _predict_with_agc(predictor, mix, args.agc_mode)
        m = measure_pure_bleed(mix, v_hat, SAMPLE_RATE, trim_sec=2.0)
        m["track"] = track
        m["categories"] = [c for c in item["categories"].split(";") if c]
        s1_rows.append(m)

    s1_summary: dict[str, dict] = {"all": _agg_bleed(s1_rows)}
    for cat in ("brass", "strings", "woodwind"):
        sub = [r for r in s1_rows if cat in r["categories"]]
        if sub:
            s1_summary[cat] = _agg_bleed(sub)

    # ---- Suite 2: 65 isolated confuser stems normalized to -20 dBFS ----
    s2_rows: list[dict] = []
    stem_cap = int(round(args.stem_seconds * SAMPLE_RATE))
    target_rms = float(10.0 ** (-20.0 / 20.0))
    resolved_stems: list[dict] = []
    for item in stem_meta_rows:
        ver = item["version"].strip().lower()
        track = item["track"].strip()
        sidx = int(item["stem_index"].strip().lstrip("Ss"))
        cat = item["category"].strip()
        inst = item["instrument"].strip()
        rel_path = f"eval-stems/{cat}/{ver}_{track}_S{sidx:02d}_{_slug_underscore(inst)}.npy"
        p = args.medleydb_eval_root / rel_path
        if not p.exists():
            raise SystemExit(f"Missing S2 file: {p}")
        resolved_stems.append(
            {"path": rel_path, "abs_path": p, "track": track, "category": cat, "instrument": inst, "seconds": float(item["duration_sec"])}
        )
        raw = _load_npy_stereo(p)[:stem_cap]
        if len(raw) < int(round(4.0 * SAMPLE_RATE)):
            continue
        rms = float(np.sqrt(max(float(np.mean(raw.astype(np.float64) ** 2)), 1e-20)))
        normed = (raw * (target_rms / rms)).astype(np.float32)
        v_hat = _predict_with_agc(predictor, normed, args.agc_mode)
        m = measure_pure_bleed(normed, v_hat, SAMPLE_RATE, trim_sec=1.5)
        m["track"] = track
        m["category"] = cat
        m["instrument"] = inst
        s2_rows.append(m)

    s2_summary: dict[str, dict] = {"all": _agg_bleed(s2_rows)}
    for cat in ("brass", "strings", "woodwind"):
        sub = [r for r in s2_rows if r["category"] == cat]
        if sub:
            s2_summary[cat] = _agg_bleed(sub)

    # ---- Suite 3: valid-14 clean vs 0 dB unseen brass/strings co-occurrence ----
    s3_summary: dict | None = None
    s3_clean: list[dict] = []
    s3_cooccur: list[dict] = []
    if args.valid_root is not None:
        valid_loaded = _load_valid_windows(args.valid_root)
        brass = [x for x in resolved_stems if x["category"] == "brass"]
        strings = [x for x in resolved_stems if x["category"] == "strings"]
        brass.sort(key=lambda x: (0 if "trumpet" in x["instrument"].lower() else 1, -x["seconds"], x["path"]))
        strings.sort(key=lambda x: (0 if x["instrument"].lower() == "violin" else 1, -x["seconds"], x["path"]))
        cooccur_stems = []
        for i in range(14):
            src = brass[(i // 2) % len(brass)] if i % 2 == 0 else strings[(i // 2) % len(strings)]
            arr = _load_npy_stereo(src["abs_path"])[: int(30.0 * SAMPLE_RATE)]
            cooccur_stems.append((src["category"], f"{src['track']}:{src['instrument']}", arr))

        eval_limit = int(round(20.0 * SAMPLE_RATE))
        for i, (name, mix_seg, mix_eval, voc_eval, trim) in enumerate(valid_loaded):
            v_clean = _predict_with_agc(predictor, mix_seg, args.agc_mode)
            vc = v_clean[trim : trim + eval_limit]
            n_c = min(len(vc), len(voc_eval), len(mix_eval))
            mc = _score_s3_track(vc[:n_c], mix_eval[:n_c], voc_eval[:n_c])
            mc["name"] = name
            s3_clean.append(mc)

            cat, inst_label, stem_arr = cooccur_stems[i % len(cooccur_stems)]
            reps = (len(mix_seg) + len(stem_arr) - 1) // len(stem_arr)
            tiled = np.tile(stem_arr, (reps, 1))[: len(mix_seg)].astype(np.float32)
            voc_rms = float(np.sqrt(max(float(np.mean(voc_eval[:n_c].astype(np.float64) ** 2)), 1e-20)))
            stem_rms = float(np.sqrt(max(float(np.mean(tiled[trim : trim + n_c].astype(np.float64) ** 2)), 1e-20)))
            mix_over = (mix_seg + tiled * (voc_rms / stem_rms)).astype(np.float32)
            v_over = _predict_with_agc(predictor, mix_over, args.agc_mode)
            vo = v_over[trim : trim + n_c]
            n_o = min(len(vo), n_c)
            mo = _score_s3_track(vo[:n_o], mix_over[trim : trim + n_o], voc_eval[:n_o])
            mo["name"] = name
            mo["overlay_category"] = cat
            mo["overlay_instrument"] = inst_label
            mo["sdr_delta_vs_clean"] = float(mo["vocal_sdr"] - mc["vocal_sdr"])
            s3_cooccur.append(mo)

        def _sum_s3(rows: list[dict]) -> dict:
            def vals(k: str) -> list[float]:
                return [r[k] for r in rows if np.isfinite(r[k])]

            return {
                "count": len(rows),
                "vocalMedian": round(float(np.median(vals("vocal_sdr"))), 3),
                "vocalMean": round(float(np.mean(vals("vocal_sdr"))), 3),
                "accompMean": round(float(np.mean(vals("accomp_sdr"))), 3),
                "vocalRetention": round(float(np.mean(vals("vocal_retention"))), 4),
            }

        s3_summary = {
            "clean": _sum_s3(s3_clean),
            "cooccur_all": _sum_s3(s3_cooccur),
            "cooccur_brass": _sum_s3([r for r in s3_cooccur if r["overlay_category"] == "brass"]),
            "cooccur_strings": _sum_s3([r for r in s3_cooccur if r["overlay_category"] == "strings"]),
            "mean_sdr_drop_db": round(float(np.mean([r["sdr_delta_vs_clean"] for r in s3_cooccur])), 3),
        }

    payload = {
        "model": str(args.model),
        "agcMode": args.agc_mode,
        "elapsedSec": round(time.time() - t0, 1),
        "S1_eval_mix": s1_summary,
        "S2_eval_stems": s2_summary,
        "S3_cooccur_valid14": s3_summary,
        "S1_tracks": s1_rows,
        "S2_stems": s2_rows,
        "S3_clean": s3_clean,
        "S3_cooccur": s3_cooccur,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary_print = {
        "S1_all_mean_leak_db": s1_summary["all"]["mean_leak_db"],
        "S2_all_mean_leak_db": s2_summary["all"]["mean_leak_db"],
        "S3_clean_vocalMean": s3_summary["clean"]["vocalMean"] if s3_summary else None,
        "S3_cooccur_all_vocalMean": s3_summary["cooccur_all"]["vocalMean"] if s3_summary else None,
    }
    print(json.dumps(summary_print, indent=2), flush=True)


if __name__ == "__main__":
    main()
