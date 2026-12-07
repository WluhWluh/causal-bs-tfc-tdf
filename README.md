# causal-bs-tfc-tdf

Causal low-latency 2-stem vocal separator (`44.1 kHz` stereo, **34.83 ms** algorithmic latency, zero lookahead) designed for real-time on-device inference via LiteRT / TFLite (XNNPACK / OpenCL GPU).

- **Model budget (folded deploy graph):** `1,253,312` params · `350.63 MMAC` / 8-frame block (`92.88 ms`) · `221,184` flat cache floats (`864 KiB` FP32) · `9` builtin TFLite op types (no `TRANSPOSE_CONV`, max tensor rank `4`).
- **Two released 200k-step models** trained with the same final recipe on an **86-song MUSDB18-HQ** pool (`5.33 h`) and a **539-song multi-source** pool (`33.31 h`).

---

## Pretrained Weights (GitHub Releases)

Pretrained `.pt` checkpoints and exported `.tflite` flatbuffers are **not** stored in Git; download them from this repository's **GitHub Releases** into `weights/` and verify integrity against [`manifests/checksums.sha256`](manifests/checksums.sha256):

| Release Asset | Pool | Format | Size | Ops (max rank) | Wave Parity vs Folded PT | SHA-256 |
| :--- | :---: | :---: | ---: | :---: | :---: | :--- |
| `musdb86-200k-ema.pt` | 86 songs (`5.33 h`) | PyTorch EMA (`weights_only=True`) | `7,098,795 B` (`6.77 MiB`) | — | Ref (`68.30 dB` BN-fold) | `848755547500819bd814fd56a3fec0ab13c411ca016b85fd66fd2845889db7ea` |
| `musdb86-200k-fp32.tflite` | 86 songs (`5.33 h`) | TFLite FP32 (flat cache) | `5,095,040 B` (`4.86 MiB`) | `399` (`rank <= 4`) | `125.08 dB` (`106.07 dB` rand) | `8573d15d7e39c7df28f1bdba6dfa5e15ace7bc39c1160b6134eb65519c0512e5` |
| `musdb86-200k-fp16.tflite` | 86 songs (`5.33 h`) | TFLite FP16 weights (flat cache) | `2,608,148 B` (`2.49 MiB`) | `581` (`rank <= 4`) | `61.08 dB` (`36.58 dB` rand) | `f4fab67e5f69a32192e9d57b5c82621da4f525f35f8d759c916d6baecc04537e` |
| `pool539-200k-ema.pt` | 539 songs (`33.31 h`) | PyTorch EMA (`weights_only=True`) | `7,098,795 B` (`6.77 MiB`) | — | Ref (`71.63 dB` BN-fold) | `a9bc0ede5dd9177702b133479248bf919978762db951779f5d43c261db4962f8` |
| `pool539-200k-fp32.tflite` | 539 songs (`33.31 h`) | TFLite FP32 (flat cache) | `5,095,040 B` (`4.86 MiB`) | `399` (`rank <= 4`) | `124.90 dB` (`109.53 dB` rand) | `3f4737864a943fd34bf91e6ea0b68594e989a79578f048a5ecbfa049fe73e854` |
| `pool539-200k-fp16.tflite` | 539 songs (`33.31 h`) | TFLite FP16 weights (flat cache) | `2,608,148 B` (`2.49 MiB`) | `581` (`rank <= 4`) | `60.69 dB` (`41.19 dB` rand) | `8ee06e8d67d803c30f4068b4267abfc7517fee0b1ece410e10da95f8b247ecd2` |

```bash
cd weights && sha256sum -c ../manifests/checksums.sha256
```

---

## Final Evaluation Results

Evaluation reports both raw input (`no_agc`, standard benchmark comparison) and optional zero-lookahead streaming AGC (`causal_iir_gated`). Because training tracks are RMS-aligned to `-20 dBFS`, `causal_iir_gated` scales the input toward `-20 dBFS` before separation (`50 ms` 1-pole IIR RMS, `75 ms` attack / `4.0 s` release, `-60 dBFS` silence gate, `0` extra lookahead) and divides the separated vocal by the same gain curve (delayed by `1536` WOLA samples in real-time streaming) to restore original loudness while preserving `accomp = mix - vocal`. Implementations are provided in [`causal_bs_tfc_tdf/frontend.py`](causal_bs_tfc_tdf/frontend.py) (`causal_agc_gains`, stateful `CausalAgcIirGated`, and `WolaGainDelayLine`).

### MUSDB18-HQ 50-Song Official Test (`44.1 kHz` stereo, exact residual accomp = `mix - vocal`)

All values in dB (`Median / Mean` across 50 tracks; higher is better).

| Stem | Model | AGC Mode | `museval` SDR | `museval` ISR | `museval` SIR | `museval` SAR | `uSDR` | 1 s `cSDR` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Vocals | `musdb86-200k` | `no_agc` | `6.364 / 5.610` | `12.139 / 11.197` | `15.911 / 13.943` | `7.064 / 6.370` | `6.811 / 6.570` | `6.364 / 5.622` |
| Vocals | `musdb86-200k` | `causal_iir_gated` | `6.505 / 5.945` | `12.661 / 11.510` | `15.566 / 13.813` | `7.110 / 6.541` | `6.757 / 6.626` | `6.505 / 5.960` |
| Vocals | `pool539-200k` | `no_agc` | **`6.871 / 6.518`** | `12.231 / 11.793` | `16.259 / 14.809` | **`7.422 / 6.912`** | `7.171 / 7.162` | **`6.871 / 6.528`** |
| Vocals | `pool539-200k` | `causal_iir_gated` | `6.820 / 6.491` | `12.100 / 11.761` | **`16.591 / 15.009`** | `7.346 / 6.874` | `7.186 / 7.123` | `6.820 / 6.499` |
| Accomp | `musdb86-200k` | `no_agc` | `13.280 / 13.343` | `23.608 / 23.905` | `18.085 / 18.090` | `14.880 / 15.239` | `13.439 / 13.227` | `14.931 / 16.128` |
| Accomp | `musdb86-200k` | `causal_iir_gated` | `13.203 / 13.540` | `23.284 / 23.858` | `18.320 / 18.373` | `14.828 / 15.540` | `13.370 / 13.283` | `14.851 / 16.533` |
| Accomp | `pool539-200k` | `no_agc` | **`13.505 / 14.093`** | `24.862 / 24.568` | **`18.423 / 18.715`** | `15.377 / 15.825` | **`13.845 / 13.819`** | `15.529 / 17.212` |
| Accomp | `pool539-200k` | `causal_iir_gated` | `13.498 / 14.279` | **`24.869 / 24.831`** | `18.157 / 18.657` | `15.319 / 16.208` | `13.751 / 13.780` | `15.488 / 17.692` |

### MUSDB18-HQ 50-Song 5-Band Vocal SNR & Silent Bleed

| Model | Frontend | 0.2–1.6 kHz | 1.6–5 kHz | 5–11 kHz | 11–16.5 kHz | 16.5–22 kHz | Silent Bleed (lower better) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `musdb86-200k` | `no_agc` | `7.778` | `7.363` | `7.294` | `4.629` | `-0.308` | `-33.54 dB` |
| `musdb86-200k` | `causal_iir_gated` | `7.775` | `7.355` | `7.381` | `4.918` | `+0.053` | `-34.03 dB` |
| `pool539-200k` | `no_agc` | **`8.249`** | **`7.745`** | `7.858` | **`5.796`** | **`+0.974`** | `-38.15 dB` |
| `pool539-200k` | `causal_iir_gated` | `8.188` | `7.686` | **`7.866`** | `5.771` | `+0.880` | **`-39.02 dB`** |

### MedleyDB Held-Out Confuser & Co-Occurrence (`causal_iir_gated`)

Evaluated on 8 artist-disjoint held-out MedleyDB ensembles ([`manifests/medleydb_eval_19_inst.csv`](manifests/medleydb_eval_19_inst.csv) and [`manifests/medleydb_eval_65_stems.csv`](manifests/medleydb_eval_65_stems.csv)):

| Metric | `musdb86-200k` | `pool539-200k` |
| :--- | :---: | :---: |
| S1: Pure-instrumental ensemble vocal leakage (19 tracks, lower better) | `-20.52 dB` | **`-22.05 dB`** |
| S2: Isolated brass/strings/woodwind solo leakage (65 stems, lower better) | `-27.92 dB` | **`-35.27 dB`** |
| S3: `valid-14` clean vocal SDR / overlaid confuser co-occurrence mean SDR (higher better) | `7.141 / 4.763 dB` | **`7.413 / 5.483 dB`** |

---

## Architecture & Configuration Summary

### Model Components (`causal_bs_tfc_tdf/model.py`, `frontend.py`)
- **Causal STFT / WOLA Frontend**: `44.1 kHz` stereo, `n_fft=2048`, `hop=512` (`11.61 ms`), `sqrt-Hann` analysis/synthesis, `center=False`, Nyquist dropped (`1024` bins), `8` frames/block (`92.88 ms`), `0`-frame lookahead (`1536` samples = `34.83 ms` WOLA delay). Optional zero-lookahead `causal_iir_gated` input AGC (`-20 dBFS` target, `50 ms` IIR RMS, `75 ms` attack / `4 s` release, `-60 dBFS` silence gate).
- **Perceptual Band-Split Stem (`band5_f0_16`)**: Splits `1024` complex bins into 5 bands `(32, 224, 256, 256, 256)` mapped to `(16, 56, 32, 16, 8)` = `128` trunk positions with frequency kernels `(3, 3, 3, 1, 1)` -> `48` channels.
- **Short-Window Transient Bypass**: Splits the newest `512` samples of each frame into two `256`-pt periodic-Hann sub-frames (`5.8 ms` each), computes `log1p(|rfft_256|[:128])` for L/R (`4` ch), aligns to the `128` trunk positions, projects via `1x1` Conv (`4 -> 48`), and adds to the band-split stem.
- **Causal RepVGG TFC-TDF U-Net**: 4 levels with widths `(48, 56, 64, 72)`, `2` two-layer blocks/level, causal `3x3` time convolutions (`cache_frames=2`, `28` recurrent caches = `221,184` floats), TDF bottleneck MLP (`positions -> positions/2 -> positions`), frequency dilation `2` on every second block where `positions >= 32`. Training uses RepVGG parallel `(3x3 + 1x3 + 1x1)` branches + BatchNorm2d, folded in `float64` at export (`strip_batch_norm`) with `shuffle` `1x1` conv + rank-4 interleave replacing `TRANSPOSE_CONV`.
- **Multiplicative Skip & 2-Stem CSM Head**: `x_trunk * pre_skip` -> 5 per-band unpackers (`12` features/bin across `1024` bins) -> concatenated with raw complex mixture (`16` ch) -> 4-subband grouped `1x1` MLP (`16 -> 32 -> 4`) predicting complex vocal spectrogram (`L_re, L_im, R_re, R_im`). Accompaniment is `mixture - vocal`.

### Training Configuration (`scripts/train.py`, `losses.py`, `dataset.py`)

| Setting | Value | Notes |
| :--- | :--- | :--- |
| Optimizer & Schedule | `AdamW` (`lr=3e-4`, `wd=1e-4`), cosine to `0.05x`, `warmup=2000`, `200,000` steps | `bf16` autocast, `channels_last`, grad clip `5.0`, `EMA=0.999` |
| Batch & Crop | `batch_size=4`, `frames=512` (`~5.94 s`, `263,680` samples) | Multithreaded pinned-memory prefetcher (`depth=4`) |
| Loudness Alignment | `--song-rms-db -20.0` | Fixed per-track scalar gain on active (`>-50 dBFS`) 1 s blocks |
| Remix & Sampling | `--remix-prob 0.25`, `--silent-pass 0.3` | Cross-song accompaniment remix with vocal/accomp RMS matched to `[-10, +2] dB` |
| Augmentation | `--augment-db 2.2`, `--vocal-deess 0.5` | Shared/relative gain + log-freq tilt/bell EQ + stereo flip + `4–13 kHz` de-esser; mixture re-synthesized so `256`-pt env stays matched |
| Composite Loss | `1.0` Complex MSE + `0.2` Mag L1 + `0.05` BinSNR + `0.3` MB-TSNR + `0.2` MR-STFT + `0.4` WavLM SSL | `MB-TSNR`, `MR-STFT` (`n_fft={512,2048}`, `<11.025 kHz`), and `WavLM-Base+` (`layers 4,6,8 @ 16 kHz`) linearly ramped over `warmup=2000` |

### TFLite Streaming Graph Contract (`scripts/export_tflite.py`)
- **Inputs:** `packed [1, 8, 1024, 4]` (NHWC `L_re, L_im, R_re, R_im`), `env [1, 8, 128, 4]` (host-aligned via `align_env_numpy`), `cache [1, 221184]` (zero-initialized).
- **Outputs:** `vocal [1, 8, 1024, 4]` (NHWC), `cache [1, 221184]` (fed to next 8-frame block).

---

## Local Usage & Reproduction

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Optional extras (uncomment in `requirements.txt` as needed):
- `.tflite` export & inference: `pip install tensorflow ai-edge-litert`
- MedleyDB training cache (`medleydb --subset train`): `pip install pyyaml`
- BS-RoFormer-Leap pseudo-labeling (`pool539`): `pip install einops pyyaml` (+ `ffmpeg`/`ffprobe` on `PATH`)
- Benchmarks (`eval_musdb.py` and `eval_medleydb.py` Suite S3): `pip install museval`

### 2. Quick Inference (WAV -> Vocals + Accompaniment)

```bash
# PyTorch checkpoint
python scripts/infer.py --input mix.wav --checkpoint weights/pool539-200k-ema.pt --out-dir outputs/sep

# Exported TFLite flatbuffer with optional zero-lookahead causal AGC
python scripts/infer.py --input mix.wav --tflite weights/pool539-200k-fp16.tflite --agc --out-dir outputs/sep
```

### 3. Prepare Training Data

All exact track IDs, splits, licenses, and teacher weights are listed in `manifests/`:
- [`manifests/musdb18hq_split.csv`](manifests/musdb18hq_split.csv) — MUSDB18-HQ `train` 100 tracks: `80` clean (`train_80`) + `6` bleed-excluded in `pool539` (`train_86_only_bleed`) = `86` (`5.33 h`), plus `14` held-out validation (`valid_14`, `1.03 h`). Official `50`-song `test` split is untouched.
- [`manifests/moisesdb_240.csv`](manifests/moisesdb_240.csv) — `240` MoisesDB tracks (`14.42 h`) with official UUIDs.
- [`manifests/medleydb_20_clean_vocals.csv`](manifests/medleydb_20_clean_vocals.csv) — `20` MedleyDB clean-vocal training tracks (`1.33 h`).
- [`manifests/medleydb_eval_19_inst.csv`](manifests/medleydb_eval_19_inst.csv) & [`manifests/medleydb_eval_65_stems.csv`](manifests/medleydb_eval_65_stems.csv) — held-out artist-disjoint MedleyDB evaluation lists (`19` pure-instrumental ensembles + `65` isolated brass/strings/woodwind solo stems).
- [`manifests/fma_199.csv`](manifests/fma_199.csv) — `199` Free Music Archive (FMA) stereo tracks (`>=160 kbps`, `12.80 h`) with official FMA track IDs, direct `files.freemusicarchive.org` CDN `download_url` links, legacy web URLs, and Creative Commons licenses.
- [`manifests/teachers.json`](manifests/teachers.json) — exact teacher weight revisions & SHA-256 digests:
  - Online SSL teacher: `microsoft/wavlm-base-plus` @ `4c66d4806a428f2e922ccfa1a962776e232d487b` (`pytorch_model.bin` `377,617,425 B`, SHA-256 `3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51`; HF auto-converted `refs/pr/2` `model.safetensors` `98fd61b9c652129c839c0a25a05987d8f59256a4`, SHA-256 `1a252e49ddf1897f1f07f0d73c2a7cca86a05b0ad8d0189a6edc0ad3e55f1ae6`)
  - Offline pseudo-label teacher: `pcunwa/BS-Roformer-Leap` (**Leap Xe**, vocals) @ `4e47d6662ae82eaa8b4ac4329fe66099a843b48e` (`Xe/bs_leap_xe_voc.ckpt` `267,796,851 B`, SHA-256 `b739c1d2d87a81cd3dd3844ed9ad0bd678708c7a0a761a03a1aaff9af79a096d`; `Xe/leap_xe_config_voc.yaml`, SHA-256 `d3cb8c84be2e9bcbc64c1086e2256dc097ab5addebc5ce507818e90ff8cbdc25`; `overlap=2`)

Build 2-stem float16 caches:

```bash
# For 86-song recipe (MUSDB18-HQ only)
python scripts/prepare_data.py musdb18hq --src /path/to/musdb18hq --subset train_86 --out data/musdb86-fp16
python scripts/prepare_data.py musdb18hq --src /path/to/musdb18hq --subset valid_14 --out data/musdb14-valid

# Additional pools for 539-song recipe
python scripts/prepare_data.py musdb18hq    --src /path/to/musdb18hq --subset train_80 --out data/musdb80-fp16
python scripts/prepare_data.py moisesdb     --src /path/to/moisesdb_v0.1 --out data/moises240-fp16
python scripts/prepare_data.py medleydb     --src /path/to/MedleyDB --subset train --out data/medleydb20-fp16
python scripts/prepare_data.py download-fma --out data/fma_audio
python scripts/prepare_data.py pseudolabel  --audio-dir data/fma_audio --manifest manifests/fma_199.csv --out data/fma199-fp16
```

`download-fma` fetches all `199` MP3s (`~1.2 GB` total, resumable) directly from FMA's static storage CDN (`download_url` in `manifests/fma_199.csv`, which remains available even when legacy `freemusicarchive.org/music/...` web pages return 404), saving files as `<source_id:06d>.mp3` so you do not need to download the `943 GB` `fma_full.zip`. Alternatively, passing `--manifest manifests/fma_199.csv` to `pseudolabel` also works directly on an extracted official FMA archive (`fma_full/` or `fma_large/`). Both `prepare_data.py pseudolabel` (`--teacher-revision`) and `train.py` (`--ssl-revision`) default to the pinned Hugging Face commit SHAs in [`manifests/teachers.json`](manifests/teachers.json).

### 4. Train (Reproduce 86-Song or 539-Song 200k Checkpoints)

```bash
# 86-song MUSDB18-HQ recipe (~200k steps, single 8 GB+ GPU)
python scripts/train.py \
    --train-roots data/musdb86-fp16 \
    --valid-root data/musdb14-valid \
    --out outputs/musdb86_200k

# 539-song multi-source pool recipe (~200k steps, single 8 GB+ GPU)
python scripts/train.py \
    --train-roots data/musdb80-fp16 data/moises240-fp16 data/medleydb20-fp16 data/fma199-fp16 \
    --valid-root data/musdb14-valid \
    --out outputs/pool539_200k
```

Resume an interrupted run with `--resume outputs/<run>/rolling.pt`. All hyperparameters default to the final recipe; run `python scripts/train.py --help` for the full option list.

### 5. Export `.tflite` (FP32 & FP16)

```bash
CUDA_VISIBLE_DEVICES=-1 python scripts/export_tflite.py \
    --checkpoint outputs/pool539_200k/checkpoint-ema.pt \
    --out-dir weights \
    --prefix pool539-200k \
    --precision both \
    --verify-wav /path/to/sample.wav
# Windows PowerShell: $env:CUDA_VISIBLE_DEVICES="-1"; python scripts/export_tflite.py ...
```

The exporter automatically folds RepVGG + BatchNorm2d in `float64`, audits the 9-op whitelist and `rank <= 4` invariant, checks LiteRT/TFLite parity against PyTorch, and prints exact SHA-256 digests. Passing optional `--verify-wav` (`.wav`/`.flac`/`.npy`) also reports real-audio BN-fold waveform SNR and `.tflite` waveform parity SNR.

### 6. Evaluate Benchmarks (MUSDB18-HQ & MedleyDB)

```bash
# MUSDB18-HQ 50-song test: museval (SDR/ISR/SIR/SAR), uSDR, 1 s cSDR, 5-band Vocal SNR & Silent Bleed
python scripts/eval_musdb.py \
    --model weights/pool539-200k-ema.pt \
    --test-root /path/to/musdb18hq/test \
    --out outputs/eval-pool539-musdb50.json

# MedleyDB held-out S1 (19 inst) + S2 (65 solo stems) + S3 (valid-14 co-occurrence)
python scripts/prepare_data.py medleydb --src /path/to/MedleyDB --subset eval --out data/medleydb-eval-fp16
python scripts/eval_medleydb.py \
    --model weights/pool539-200k-ema.pt \
    --medleydb-eval-root data/medleydb-eval-fp16 \
    --valid-root data/musdb14-valid \
    --out outputs/eval-pool539-medleydb.json
```

Both `eval_musdb.py` and `eval_medleydb.py` accept either a `.pt` checkpoint or an exported `.tflite` flatbuffer via `--model`.

---

## Design Inspiration & Sources

- **TFC-TDF-UNet / MDX-Net**: Choi et al., *Investigating U-Nets with Various Intermediate Blocks for Spectrogram-based Singing Voice Separation* (ISMIR 2020) & Kim et al., *KUIELab-MDX-Net* — https://github.com/kuielab/mdx-net-submission
- **Band-Split Spectral Modeling**: Luo & Yu, *Music Source Separation with Band-Split RNN* (IEEE/ACM TASLP 2023, https://arxiv.org/abs/2209.15174); Lu et al., *Music Source Separation with Band-Split RoPE Transformer* (ICASSP 2024, https://arxiv.org/abs/2309.02612)
- **Structural Re-parameterization**: Ding et al., *RepVGG: Making VGG-style ConvNets Great Again* (CVPR 2021, https://arxiv.org/abs/2101.03697)
- **Complex Spectral Mapping**: Tan & Wang, *Learning Complex Spectral Mapping with Gated Convolutional Recurrent Networks for Monaural Speech Enhancement* (IEEE/ACM TASLP 2020, https://arxiv.org/abs/1909.04847)
- **Online SSL Distillation Teacher**: Chen et al., *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing* (IEEE JSTSP 2022, https://arxiv.org/abs/2110.13900) — `microsoft/wavlm-base-plus` @ [`4c66d480`](https://huggingface.co/microsoft/wavlm-base-plus/tree/4c66d4806a428f2e922ccfa1a962776e232d487b)
- **Offline Pseudo-Label Teacher**: `pcunwa/BS-Roformer-Leap` (**Leap Xe**, `Xe/bs_leap_xe_voc.ckpt`) @ [`4e47d666`](https://huggingface.co/pcunwa/BS-Roformer-Leap/tree/4e47d6662ae82eaa8b4ac4329fe66099a843b48e) (architecture from https://github.com/ZFTurbo/Music-Source-Separation-Training)
- **Audio Datasets**:
  - MUSDB18-HQ: https://zenodo.org/records/3338373
  - MoisesDB: https://github.com/moises-ai/moises-db
  - MedleyDB: https://medleydb.weebly.com/
  - Free Music Archive (FMA): https://github.com/mdeff/fma

---

## License

- **Code & Tools (`causal_bs_tfc_tdf/`, `scripts/`, `manifests/`):** Licensed under the **MIT License** (see [`LICENSE`](LICENSE)).
- **Pretrained Weights (`*.pt` and `*.tflite` in GitHub Releases):** **Non-commercial use only (research and personal use).** Pretrained weights are derived from datasets with non-commercial / academic licenses (MUSDB18-HQ, MoisesDB, MedleyDB, and CC-BY-NC / CC-BY-NC-SA tracks from FMA) as well as distillation from WavLM-Base+ and BS-RoFormer-Leap, and must comply with the upstream dataset licenses. If you require commercially usable weights, retrain from scratch on commercially cleared audio using the MIT-licensed training code in this repository.
