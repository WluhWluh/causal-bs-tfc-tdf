"""Training objective for the final 2-stem CausalBsTfcTdf recipe.

Combines six complementary terms (exact residual accompaniment = mixture - vocal):
  1. Complex STFT MSE (weight 1.0)
  2. Weighted STFT magnitude L1 (`w_mag = 0.2`)
  3. Per-bin normalized SNR (`w_binsnr = 0.05`, tau0 = 0.01)
  4. AUD4 multi-band log-sum-exp SNR (`w_mbtsnr = 0.3`, warmup 2000)
  5. Multi-resolution log-magnitude STFT L1 (`w_mrstft = 0.2`, n_fft={512,2048}, <11.025 kHz, warmup 2000)
  6. Frozen WavLM-Base+ perceptual semantic loss (`w_ssl = 0.4`, layers=(4,6,8) @ 16 kHz, warmup 2000)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .frontend import to_audio
from .model import ModelConfig

AUDIBLE_BANDS_HZ = ((200.0, 1000.0), (1000.0, 2500.0), (2500.0, 5500.0), (5500.0, 11025.0))
AUDIBLE_BAND_WEIGHTS = (0.18, 0.22, 0.30, 0.30)
AUDIBLE_HIGH_FROM = 2

_AUDIBLE_RANGE_CACHE: dict[tuple[int, int], list[tuple[int, int]]] = {}
_BINSNR_CACHE: dict[tuple, tuple[int, torch.Tensor]] = {}
_MBTSNR_W_CACHE: dict[tuple, torch.Tensor] = {}


class KaiserSincResampler(nn.Module):
    """Differentiable GPU zero-phase anti-aliased resampler (44.1 kHz -> 16 kHz)."""

    def __init__(
        self,
        orig_sr: int = 44_100,
        target_sr: int = 16_000,
        num_taps: int = 63,
        cutoff_ratio: float = 0.90,
        kaiser_beta: float = 6.5,
    ) -> None:
        super().__init__()
        if num_taps % 2 == 0:
            num_taps += 1
        self.orig_sr = int(orig_sr)
        self.target_sr = int(target_sr)
        self.pad = num_taps // 2

        fc = 0.5 * cutoff_ratio * (float(target_sr) / float(orig_sr))
        n = torch.arange(num_taps, dtype=torch.float64) - float(self.pad)
        sinc = 2.0 * fc * torch.sinc(2.0 * fc * n)
        window = torch.kaiser_window(num_taps, periodic=False, beta=kaiser_beta, dtype=torch.float64)
        kernel = (sinc * window / (sinc * window).sum()).to(dtype=torch.float32)
        self.register_buffer("kernel", kernel.view(1, 1, num_taps), persistent=False)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = wav.float().unsqueeze(1)
        x_lp = F.conv1d(x, self.kernel.to(device=x.device, dtype=x.dtype), padding=self.pad)
        target_len = max(1, int(round(x.shape[-1] * (float(self.target_sr) / float(self.orig_sr)))))
        return F.interpolate(x_lp, size=target_len, mode="linear", align_corners=False).squeeze(1)


DEFAULT_WAVLM_MODEL = "microsoft/wavlm-base-plus"
DEFAULT_WAVLM_REVISION = "4c66d4806a428f2e922ccfa1a962776e232d487b"
DEFAULT_WAVLM_SAFETENSORS_REVISION = "98fd61b9c652129c839c0a25a05987d8f59256a4"


class FrozenWavLMPerceptualLoss(nn.Module):
    """Frozen truncated WavLM-Base+ perceptual semantic loss (train-only, zero deploy overhead).

    Uses shared detached mixture-RMS normalization so silent/instrumental crops remain strictly
    zero on the target side without noise amplification.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_WAVLM_MODEL,
        layers: tuple[int, ...] = (4, 6, 8),
        orig_sr: int = 44_100,
        use_bf16: bool = True,
        l1_weight: float = 0.5,
        cos_weight: float = 0.5,
        revision: str | None = DEFAULT_WAVLM_REVISION,
    ) -> None:
        super().__init__()
        from transformers import WavLMModel

        self.model_id = str(model_id)
        self.revision = revision if revision else None
        self.layers = tuple(sorted(int(i) for i in layers))
        if not self.layers:
            raise ValueError("layers must be non-empty")
        self.use_bf16 = bool(use_bf16)
        self.l1_weight = float(l1_weight)
        self.cos_weight = float(cos_weight)

        load_kwargs = {"revision": self.revision} if self.revision else {}
        try:
            backbone = WavLMModel.from_pretrained(self.model_id, **load_kwargs)
        except ValueError as exc:
            # transformers>=4.49 blocks .bin weights on torch<2.6 (CVE-2025-32434);
            # fall back to the identical HF safetensors PR revision for wavlm-base-plus.
            if self.model_id == DEFAULT_WAVLM_MODEL and "2.6" in str(exc):
                print(
                    f"[wavlm] torch<2.6 blocked .bin weights; loading identical safetensors revision "
                    f"{DEFAULT_WAVLM_SAFETENSORS_REVISION}",
                    flush=True,
                )
                backbone = WavLMModel.from_pretrained(
                    self.model_id,
                    revision=DEFAULT_WAVLM_SAFETENSORS_REVISION,
                    use_safetensors=True,
                )
            else:
                raise
        max_layer = max(self.layers)
        if max_layer < len(backbone.encoder.layers):
            backbone.encoder.layers = nn.ModuleList(list(backbone.encoder.layers[:max_layer]))
            backbone.config.num_hidden_layers = max_layer
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)
        if self.use_bf16:
            for sub in backbone.modules():
                if isinstance(sub, (nn.Linear, nn.Conv1d)):
                    sub.to(dtype=torch.bfloat16)

        self.target_sr = int(getattr(backbone.config, "sample_rate", 16_000))
        self.resampler = KaiserSincResampler(orig_sr=orig_sr, target_sr=self.target_sr)
        self.backbone = backbone

    def train(self, mode: bool = True) -> "FrozenWavLMPerceptualLoss":
        super().train(False)
        self.backbone.eval()
        return self

    def _extract_layers(self, wav_sr: torch.Tensor) -> list[torch.Tensor]:
        autocast_en = self.use_bf16 and wav_sr.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_en):
            out = self.backbone(wav_sr, output_hidden_states=True, return_dict=True)
        hs = out.hidden_states
        return [hs[idx].float() for idx in self.layers]

    def forward(
        self,
        pred_voc_mono: torch.Tensor,
        true_voc_mono: torch.Tensor,
        true_mix_mono: torch.Tensor,
    ) -> torch.Tensor:
        pred_sr = self.resampler(pred_voc_mono)
        with torch.no_grad():
            true_sr = self.resampler(true_voc_mono.detach())
            mix_sr = self.resampler(true_mix_mono.detach())
            scale = mix_sr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(0.02)
            true_feats = self._extract_layers((true_sr / scale).clamp(-20.0, 20.0))

        pred_feats = self._extract_layers((pred_sr / scale).clamp(-20.0, 20.0))
        total = pred_voc_mono.new_zeros(())
        for hp, ht in zip(pred_feats, true_feats):
            l1 = F.l1_loss(hp, ht)
            cos = (1.0 - F.cosine_similarity(hp, ht, dim=-1, eps=1e-6)).mean()
            total = total + (self.l1_weight * l1 + self.cos_weight * cos)
        return total / float(len(self.layers))


def two_stem_band_snr_term(
    pred_2: torch.Tensor,
    tgt_2: torch.Tensor,
    mix: torch.Tensor,
    config: ModelConfig,
    tau: float = 10.0 ** -2.5,
    tau0: float = 0.01,
    lse_beta: float = 0.35,
) -> torch.Tensor:
    """AUD4 perceptual-band log-sum-exp SNR for 2-stem vocals + high-band accompaniment."""
    pred, tgt, mix_f = pred_2.float(), tgt_2.float(), mix.float()
    bins = pred.shape[-1]
    key = (bins, int(config.sample_rate))
    ranges = _AUDIBLE_RANGE_CACHE.get(key)
    if ranges is None:
        per_bin = float(config.sample_rate) / (2.0 * bins)
        ranges = [
            (
                max(0, min(bins - 1, int(round(lo_hz / per_bin)))),
                max(1, min(bins, int(round(hi_hz / per_bin)))),
            )
            for lo_hz, hi_hz in AUDIBLE_BANDS_HZ
        ]
        _AUDIBLE_RANGE_CACHE[key] = ranges

    band_terms = []
    for lo, hi in ranges:
        err = (pred[..., lo:hi] - tgt[..., lo:hi]).pow(2).sum(dim=(1, 3, 4))
        sig = tgt[..., lo:hi].pow(2).sum(dim=(1, 3, 4))
        floor = mix_f[..., lo:hi].pow(2).sum(dim=(1, 2, 3)).unsqueeze(1) * tau0 + 1e-10
        ratio = (err + tau * sig + floor) / (sig + floor)
        band_terms.append(10.0 * torch.log10(ratio.clamp_min(1e-10)))

    stacked = torch.stack(band_terms, dim=2)  # (B, 2, 4)
    w_key = (stacked.device, stacked.dtype)
    log_w = _MBTSNR_W_CACHE.get(w_key)
    if log_w is None:
        log_w = torch.log(
            torch.tensor(AUDIBLE_BAND_WEIGHTS, device=stacked.device, dtype=stacked.dtype)
        ).view(1, -1)
        _MBTSNR_W_CACHE[w_key] = log_w

    vocal = torch.logsumexp(lse_beta * stacked[:, 0, :] + log_w, dim=1) / lse_beta
    accomp_high = stacked[:, 1, AUDIBLE_HIGH_FROM:].mean(dim=1)
    return (1.5 * vocal + 0.5 * accomp_high).mean() / 2.0


def two_stem_per_bin_snr_term(
    pred_2: torch.Tensor,
    tgt_2: torch.Tensor,
    mix: torch.Tensor,
    config: ModelConfig,
    tau: float = 10.0 ** -2.5,
    tau0: float = 0.01,
    top_hz: float = 11_025.0,
    stem_limit_hz: float = 2_500.0,
) -> torch.Tensor:
    """Per-bin normalized SNR (vocals up to 11.025 kHz, accompaniment below 2.5 kHz)."""
    pred, tgt, mix_f = pred_2.float(), tgt_2.float(), mix.float()
    bins = pred.shape[-1]
    key = (pred.device, pred.dtype, bins, int(config.sample_rate), float(top_hz), float(stem_limit_hz))
    cached = _BINSNR_CACHE.get(key)
    if cached is None:
        per_bin_hz = float(config.sample_rate) / (2.0 * bins)
        hi = max(1, min(bins, int(round(float(top_hz) / per_bin_hz))))
        mask = torch.ones(2, hi, device=pred.device, dtype=pred.dtype)
        cut = max(1, min(hi, int(round(float(stem_limit_hz) / per_bin_hz))))
        if cut < hi:
            mask[1, cut:] = 0.0
        stem_w = torch.tensor([1.0, 0.5], device=pred.device, dtype=pred.dtype).view(2, 1) * mask
        cached = (hi, stem_w / stem_w.sum())
        _BINSNR_CACHE[key] = cached
    hi, stem_w_norm = cached

    error = (pred[..., :hi] - tgt[..., :hi]).pow(2).sum(dim=(1, 3))
    signal = tgt[..., :hi].pow(2).sum(dim=(1, 3))
    crop = mix_f.pow(2).mean().detach()
    floor = mix_f[..., :hi].pow(2).sum(dim=(1, 2)).unsqueeze(1) * tau0 + (0.01 * tau0) * crop + 1e-7
    ratio = (error + tau * signal + floor) / (signal + floor)
    term = 10.0 * torch.log10(ratio.clamp_min(1e-10))
    return (term * stem_w_norm).sum() / term.shape[0]


def mrstft_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    caches: dict,
    sample_rate: int = 44_100,
    cap_hz: float = 11_025.0,
    scales: tuple[int, ...] = (512, 2048),
) -> torch.Tensor:
    """Multi-resolution log-magnitude L1 capped below `cap_hz` (11.025 kHz)."""
    pred_f = predicted.float()
    tgt_f = target.float()
    total = torch.zeros((), device=pred_f.device, dtype=torch.float32)
    for n_fft in scales:
        w_key = ("mrstft_win", n_fft, str(pred_f.device))
        if w_key not in caches:
            caches[w_key] = torch.hann_window(n_fft, device=pred_f.device)
        win = caches[w_key]
        hop = n_fft // 4
        left = torch.stft(pred_f, n_fft=n_fft, hop_length=hop, window=win, center=True, return_complex=True)
        right = torch.stft(tgt_f, n_fft=n_fft, hop_length=hop, window=win, center=True, return_complex=True)
        err = (left.abs().clamp_min(1e-5).log() - right.abs().clamp_min(1e-5).log()).abs()
        if cap_hz > 0.0:
            hz = torch.linspace(0.0, 0.5 * float(sample_rate), err.shape[1], device=err.device)
            err = err * (hz < float(cap_hz)).to(err.dtype).view(1, -1, 1)
        total = total + err.mean()
    return total / float(len(scales))


def two_stem_objective(
    vocal_hat: torch.Tensor,
    vocal_true: torch.Tensor,
    mix_spec: torch.Tensor,
    config: ModelConfig,
    window: torch.Tensor,
    audio_caches: dict,
    *,
    w_mag: float = 0.2,
    w_binsnr: float = 0.05,
    w_mbtsnr: float = 0.3,
    w_mrstft: float = 0.2,
    w_ssl: float = 0.4,
    ssl_loss_fn: nn.Module | None = None,
    detail: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute composite 2-stem loss with exact residual accompaniment (`mix - vocal`)."""
    stem_term = (vocal_hat.float() - vocal_true.float()).pow(2).mean()

    accomp_hat = mix_spec - vocal_hat
    accomp_true = mix_spec - vocal_true
    pred_2 = torch.stack((vocal_hat, accomp_hat), dim=2)  # (B, T, 2, 4, 1024)
    true_2 = torch.stack((vocal_true, accomp_true), dim=2)

    if w_mag > 0.0 or detail:
        pred_l = torch.complex(pred_2[..., 0, :].float(), pred_2[..., 1, :].float()).abs()
        pred_r = torch.complex(pred_2[..., 2, :].float(), pred_2[..., 3, :].float()).abs()
        true_l = torch.complex(true_2[..., 0, :].float(), true_2[..., 1, :].float()).abs()
        true_r = torch.complex(true_2[..., 2, :].float(), true_2[..., 3, :].float()).abs()
        mag_err = (torch.stack((pred_l, pred_r), dim=3) - torch.stack((true_l, true_r), dim=3)).abs()
        mag_per_stem = mag_err.mean(dim=(0, 1, 3, 4))
        magnitude_term = (mag_per_stem[0] + 0.5 * mag_per_stem[1]) / 1.5
    else:
        magnitude_term = vocal_hat.new_zeros(())

    total = stem_term + w_mag * magnitude_term

    mbtsnr_term = vocal_hat.new_zeros(())
    if w_mbtsnr > 0.0:
        mbtsnr_term = two_stem_band_snr_term(pred_2, true_2, mix_spec, config)
        total = total + w_mbtsnr * mbtsnr_term

    binsnr_term = vocal_hat.new_zeros(())
    if w_binsnr > 0.0:
        binsnr_term = two_stem_per_bin_snr_term(pred_2, true_2, mix_spec, config)
        total = total + w_binsnr * binsnr_term

    mrstft_term = vocal_hat.new_zeros(())
    ssl_term = vocal_hat.new_zeros(())
    need_wav = (w_mrstft > 0.0) or (w_ssl > 0.0 and ssl_loss_fn is not None)
    if need_wav:
        def _to_wave_pairs(packed_2: torch.Tensor) -> torch.Tensor:
            val = packed_2.float()
            left = torch.complex(val[..., 0, :], val[..., 1, :])
            right = torch.complex(val[..., 2, :], val[..., 3, :])
            paired = torch.stack((left, right), dim=-2)
            return paired.permute(0, 2, 3, 1, 4).reshape(-1, val.shape[1], val.shape[-1])

        pred_wav = to_audio(_to_wave_pairs(pred_2), config, window, audio_caches)
        with torch.no_grad():
            true_wav = to_audio(_to_wave_pairs(true_2), config, window, audio_caches)
        if w_mrstft > 0.0:
            mrstft_term = mrstft_loss(pred_wav, true_wav, audio_caches, sample_rate=config.sample_rate)
            total = total + w_mrstft * mrstft_term
        if w_ssl > 0.0 and ssl_loss_fn is not None:
            bsz = vocal_hat.shape[0]
            pred_4d = pred_wav.reshape(bsz, 2, 2, -1)
            true_4d = true_wav.reshape(bsz, 2, 2, -1)
            pred_voc_mono = pred_4d[:, 0].mean(dim=1)
            true_voc_mono = true_4d[:, 0].mean(dim=1)
            true_mix_mono = (true_4d[:, 0] + true_4d[:, 1]).mean(dim=1)
            ssl_term = ssl_loss_fn(pred_voc_mono, true_voc_mono, true_mix_mono)
            total = total + w_ssl * ssl_term

    if not detail:
        return total, {}
    return total, {
        "loss": float(total.detach()),
        "stem": float(stem_term.detach()),
        "mag": float(magnitude_term.detach()),
        "mrstft": float(mrstft_term.detach()),
        "mbtsnr": float(mbtsnr_term.detach()),
        "binsnr": float(binsnr_term.detach()),
        "ssl": float(ssl_term.detach()),
    }
