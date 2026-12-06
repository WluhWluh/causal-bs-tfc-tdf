"""Causal Band-Split Dual-Resolution 2-Stem TFC-TDF Separator.

Final production architecture (zero lookahead, 34.83 ms WOLA algorithmic latency at 44.1 kHz):
  1. Asymmetric 5-band perceptual split stem (`band5_f0_16`: 1024 bins -> 128 trunk positions):
       - Band 0 (0.00 -  0.69 kHz):  32 bins -> 16 pos (1x3 conv)
       - Band 1 (0.69 -  5.51 kHz): 224 bins -> 56 pos (1x3 conv)
       - Band 2 (5.51 - 11.03 kHz): 256 bins -> 32 pos (1x3 conv)
       - Band 3 (11.03 - 16.54 kHz): 256 bins -> 16 pos (1x1 conv)
       - Band 4 (16.54 - 22.05 kHz): 256 bins ->  8 pos (1x1 conv)
  2. Causal 256-pt short-window transient envelope bypass (`log1p(|rfft_256|)`) projected into stem.
  3. 4-level causal RepVGG-style TFC-TDF U-Net (`[48, 56, 64, 72]` channels, 2 blocks/level,
     `cache_frames=2`, frequency dilation 2 on alternating blocks where positions >= 32).
  4. Multiplicative top-level skip (`x_trunk * pre_skip`) + per-band unpackers (12 ch/bin) +
     4-subband grouped Complex Spectral Mapping (CSM) vocal head.
     Accompaniment is defined by exact algebraic residual (`mixture - vocal`).

At deployment, `strip_batch_norm()` folds all RepVGG branches (3x3 + 1x3 + 1x1) and BatchNorm2d
layers in float64 into a plain single-branch causal graph with 1,253,312 parameters,
350.63 MMAC per 8-frame block, and 28 recurrent caches (221,184 floats total).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


BAND_BINS: tuple[int, ...] = (32, 224, 256, 256, 256)
BAND_POSITIONS: tuple[int, ...] = (16, 56, 32, 16, 8)
BAND_KERNELS: tuple[int, ...] = (3, 3, 3, 1, 1)


@dataclass(frozen=True)
class ModelConfig:
    sample_rate: int = 44_100
    n_fft: int = 2_048
    hop_length: int = 512
    frames_per_block: int = 8
    bins: int = 1_024
    subbands: int = 4
    complex_channels: int = 4
    output_channels: int = 4
    band_bins: tuple[int, ...] = BAND_BINS
    band_positions: tuple[int, ...] = BAND_POSITIONS
    band_kernels: tuple[int, ...] = BAND_KERNELS
    level_channels: tuple[int, ...] = (48, 56, 64, 72)
    level_blocks: tuple[int, ...] = (2, 2, 2, 2)
    cache_frames: int = 2
    transient_n_fft: int = 256
    transient_bins: int = 128
    head_hidden: int = 32
    use_bn: bool = True
    repvgg: bool = True

    @property
    def total_positions(self) -> int:
        return sum(self.band_positions)

    @property
    def subband_bins(self) -> int:
        return self.bins // self.subbands

    @property
    def block_samples(self) -> int:
        return self.frames_per_block * self.hop_length

    @property
    def wola_delay_samples(self) -> int:
        return self.n_fft - self.hop_length


def _last_frames(joined: torch.Tensor, frames: int) -> torch.Tensor:
    return joined[:, :, -frames:]


class BsTdf(nn.Module):
    """Frequency-axis bottleneck MLP implemented via permute + 1x1 Conv2d."""

    def __init__(self, positions: int, use_bn: bool = True) -> None:
        super().__init__()
        self.positions = positions
        self.bottleneck = positions // 2
        self.reduce = nn.Conv2d(positions, self.bottleneck, 1, bias=True)
        self.expand = nn.Conv2d(self.bottleneck, positions, 1, bias=True)
        self.reduce_norm = nn.BatchNorm2d(self.bottleneck) if use_bn else None
        self.expand_norm = nn.BatchNorm2d(positions) if use_bn else None

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        x = value.permute(0, 3, 2, 1).contiguous()
        x = self.reduce(x)
        if self.reduce_norm is not None:
            x = self.reduce_norm(x)
        x = F.relu(x)
        x = self.expand(x)
        if self.expand_norm is not None:
            x = self.expand_norm(x)
        x = F.relu(x)
        return value + x.permute(0, 3, 2, 1)


class BsTwoLayerBlock(nn.Module):
    """Two causal TFC layers sharing one 1x1 residual, with RepVGG branches during training."""

    def __init__(
        self,
        positions: int,
        channels: int,
        in_channels: int,
        use_bn: bool = True,
        freq_dilation: int = 1,
        repvgg: bool = True,
    ) -> None:
        super().__init__()
        self.freq_dilation = int(freq_dilation)
        self.repvgg = bool(repvgg)

        self.conv1 = nn.Conv2d(in_channels, channels, 3, bias=True)
        self.conv1_norm = nn.BatchNorm2d(channels) if use_bn else None
        self.tdf = BsTdf(positions, use_bn=use_bn)
        self.conv2 = nn.Conv2d(
            channels, channels, 3, dilation=(1, self.freq_dilation), bias=True
        )
        self.conv2_norm = nn.BatchNorm2d(channels) if use_bn else None
        self.residual = nn.Conv2d(in_channels, channels, 1, bias=False)

        if self.repvgg:
            self.conv1_1x3 = nn.Conv2d(in_channels, channels, (1, 3), padding=(0, 1), bias=True)
            self.conv1_1x3_norm = nn.BatchNorm2d(channels) if use_bn else None
            self.conv1_1x1 = nn.Conv2d(in_channels, channels, 1, bias=True)
            self.conv1_1x1_norm = nn.BatchNorm2d(channels) if use_bn else None

            self.conv2_1x3 = nn.Conv2d(
                channels,
                channels,
                (1, 3),
                padding=(0, self.freq_dilation),
                dilation=(1, self.freq_dilation),
                bias=True,
            )
            self.conv2_1x3_norm = nn.BatchNorm2d(channels) if use_bn else None
            self.conv2_1x1 = nn.Conv2d(channels, channels, 1, bias=True)
            self.conv2_1x1_norm = nn.BatchNorm2d(channels) if use_bn else None
        else:
            self.conv1_1x3 = None
            self.conv1_1x3_norm = None
            self.conv1_1x1 = None
            self.conv1_1x1_norm = None
            self.conv2_1x3 = None
            self.conv2_1x3_norm = None
            self.conv2_1x1 = None
            self.conv2_1x1_norm = None

    @staticmethod
    def _conv_repvgg(
        joined: torch.Tensor,
        current: torch.Tensor,
        freq_pad: int,
        conv3: nn.Conv2d,
        norm3: nn.BatchNorm2d | None,
        conv13: nn.Conv2d | None,
        norm13: nn.BatchNorm2d | None,
        conv11: nn.Conv2d | None,
        norm11: nn.BatchNorm2d | None,
    ) -> torch.Tensor:
        y = conv3(F.pad(joined, (freq_pad, freq_pad, 0, 0)))
        if norm3 is not None:
            y = norm3(y)
        if conv13 is not None and conv11 is not None:
            y13 = conv13(current)
            if norm13 is not None:
                y13 = norm13(y13)
            y11 = conv11(current)
            if norm11 is not None:
                y11 = norm11(y11)
            y = y + y13 + y11
        return y

    def forward(
        self,
        value: torch.Tensor,
        cache1: torch.Tensor,
        cache2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        joined1 = torch.cat((cache1, value), dim=2)
        hidden = self._conv_repvgg(
            joined1,
            value,
            1,
            self.conv1,
            self.conv1_norm,
            self.conv1_1x3,
            self.conv1_1x3_norm,
            self.conv1_1x1,
            self.conv1_1x1_norm,
        )
        hidden = self.tdf(F.relu(hidden))

        joined2 = torch.cat((cache2, hidden), dim=2)
        out = self._conv_repvgg(
            joined2,
            hidden,
            self.freq_dilation,
            self.conv2,
            self.conv2_norm,
            self.conv2_1x3,
            self.conv2_1x3_norm,
            self.conv2_1x1,
            self.conv2_1x1_norm,
        )
        out = F.relu(out) + self.residual(value)
        return out, _last_frames(joined1, 2), _last_frames(joined2, 2)


class BsStage(nn.Module):
    """Multi-block causal TFC-TDF stage (alternating blocks use freq_dilation=2 if positions >= 32)."""

    def __init__(
        self,
        positions: int,
        channels: int,
        in_channels: int,
        use_bn: bool = True,
        repvgg: bool = True,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.num_blocks = int(num_blocks)
        for idx in range(self.num_blocks):
            dil = 2 if (idx % 2 == 1 and positions >= 32) else 1
            blk = BsTwoLayerBlock(
                positions,
                channels,
                in_channels if idx == 0 else channels,
                use_bn=use_bn,
                freq_dilation=dil,
                repvgg=repvgg,
            )
            setattr(self, f"block{idx + 1}", blk)

    def blocks(self) -> tuple[BsTwoLayerBlock, ...]:
        return tuple(getattr(self, f"block{idx + 1}") for idx in range(self.num_blocks))

    def forward(
        self, value: torch.Tensor, caches: Iterable[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        out = value
        new_caches: list[torch.Tensor] = []
        cache_list = list(caches)
        for idx, blk in enumerate(self.blocks()):
            out, c1, c2 = blk(out, cache_list[2 * idx], cache_list[2 * idx + 1])
            new_caches.extend((c1, c2))
        return out, new_caches


class CausalBsTfcTdf(nn.Module):
    """Causal Band-Split Dual-Resolution 2-Stem TFC-TDF Separator."""

    def __init__(self, config: ModelConfig = ModelConfig()) -> None:
        super().__init__()
        self.config = config
        self.num_bands = len(config.band_positions)
        widths = config.level_channels
        use_bn = config.use_bn
        c0 = widths[0]

        # 1. Perceptual band-split stem (1024 bins -> 128 contiguous trunk positions)
        for i, (b_bins, pos, k) in enumerate(
            zip(config.band_bins, config.band_positions, config.band_kernels)
        ):
            g = b_bins // pos
            setattr(
                self,
                f"band{i}_stem",
                nn.Conv2d(config.complex_channels * g, c0, (1, k), padding=(0, k // 2), bias=True),
            )
            setattr(self, f"band{i}_norm", nn.BatchNorm2d(c0) if use_bn else None)

        # Short-window 256-pt transient envelope projection
        self.env_proj = nn.Conv2d(4, c0, 1, bias=True)
        self.env_norm = nn.BatchNorm2d(c0) if use_bn else None
        self.pre_skip = nn.Conv2d(c0, c0, 1, bias=True)

        # 2. 4-level causal U-Net trunk
        self.enc = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.down_norms = nn.ModuleList()
        levels = len(widths)
        for level in range(levels):
            pos = config.total_positions >> level
            self.enc.append(
                BsStage(
                    pos,
                    widths[level],
                    widths[level],
                    use_bn=use_bn,
                    repvgg=config.repvgg,
                    num_blocks=config.level_blocks[level],
                )
            )
            if level < levels - 1:
                self.downs.append(
                    nn.Conv2d(widths[level], widths[level + 1], (2, 2), stride=(2, 2), bias=True)
                )
                self.down_norms.append(
                    nn.BatchNorm2d(widths[level + 1]) if use_bn else nn.Identity()
                )

        self.ups = nn.ModuleList()
        self.up_norms = nn.ModuleList()
        self.dec = nn.ModuleList()
        for level in reversed(range(levels - 1)):
            pos = config.total_positions >> level
            self.ups.append(
                nn.ConvTranspose2d(widths[level + 1], widths[level], (2, 2), stride=(2, 2), bias=True)
            )
            self.up_norms.append(nn.BatchNorm2d(widths[level]) if use_bn else nn.Identity())
            self.dec.append(
                BsStage(
                    pos,
                    widths[level],
                    2 * widths[level],
                    use_bn=use_bn,
                    repvgg=config.repvgg,
                    num_blocks=config.level_blocks[level],
                )
            )

        # 3. Per-band unpackers (12 features per bin across 1024 bins)
        self.feature_channels = 12
        for i, (b_bins, pos) in enumerate(zip(config.band_bins, config.band_positions)):
            g = b_bins // pos
            setattr(self, f"unpack{i}", nn.Conv2d(c0, self.feature_channels * g, 1, bias=True))
            setattr(
                self,
                f"unpack{i}_norm",
                nn.BatchNorm2d(self.feature_channels * g) if use_bn else None,
            )

        # 4. Grouped 4-subband Complex Spectral Mapping (CSM) vocal head
        groups = config.subbands
        head_in_ch = config.complex_channels + self.feature_channels  # 16
        self.head1 = nn.Conv2d(
            head_in_ch * groups, config.head_hidden * groups, 1, groups=groups, bias=True
        )
        self.head2 = nn.Conv2d(
            config.head_hidden * groups, config.output_channels * groups, 1, groups=groups, bias=True
        )

    @property
    def cache_specs(self) -> list[dict[str, int]]:
        """Ordered geometry of the 28 recurrent TFC caches (221,184 floats total)."""
        widths = self.config.level_channels
        n_blocks = self.config.level_blocks
        specs: list[dict[str, int]] = []
        positions = self.config.total_positions
        for level in range(len(widths)):
            for _ in range(2 * n_blocks[level]):
                specs.append({"frames": 2, "positions": positions, "channels": widths[level]})
            positions >>= 1
        for level in reversed(range(len(widths) - 1)):
            positions = self.config.total_positions >> level
            specs.append({"frames": 2, "positions": positions, "channels": 2 * widths[level]})
            for _ in range(2 * n_blocks[level] - 1):
                specs.append({"frames": 2, "positions": positions, "channels": widths[level]})
        return specs

    def zero_caches(
        self, batch: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> list[torch.Tensor]:
        return [
            torch.zeros(
                batch, spec["channels"], spec["frames"], spec["positions"], device=device, dtype=dtype
            )
            for spec in self.cache_specs
        ]

    @staticmethod
    def _pack_band(band: torch.Tensor, positions: int) -> torch.Tensor:
        b, t, c, sub_bins = band.shape
        group = sub_bins // positions
        return (
            band.reshape(b, t, c, positions, group)
            .permute(0, 2, 4, 1, 3)
            .reshape(b, c * group, t, positions)
        )

    def _unpack_band(self, feat: torch.Tensor, positions: int, sub_bins: int) -> torch.Tensor:
        b, _, t, _ = feat.shape
        group = sub_bins // positions
        return (
            feat.reshape(b, self.feature_channels, group, t, positions)
            .permute(0, 1, 3, 4, 2)
            .reshape(b, self.feature_channels, t, sub_bins)
        )

    def _align_env(self, transient_env: torch.Tensor) -> torch.Tensor:
        env = transient_env.permute(0, 2, 1, 3)  # (B, 4, T, 128)
        b, c, t, _ = env.shape
        ratio = self.config.bins // self.config.transient_bins  # 8
        aligned = []
        e_off = 0
        for b_bins, pos in zip(self.config.band_bins, self.config.band_positions):
            e_bins = b_bins // ratio
            seg = env[..., e_off : e_off + e_bins]
            e_off += e_bins
            if pos == e_bins:
                aligned.append(seg)
            elif pos > e_bins:
                rep = pos // e_bins
                aligned.append(seg.unsqueeze(-1).expand(b, c, t, e_bins, rep).reshape(b, c, t, pos))
            else:
                pool = e_bins // pos
                aligned.append(seg.reshape(b, c, t, pos, pool).mean(dim=-1))
        return torch.cat(aligned, dim=-1)

    def _fallback_env(self, packed: torch.Tensor) -> torch.Tensor:
        b, t, _, bins = packed.shape
        l_mag = torch.sqrt(packed[:, :, 0] ** 2 + packed[:, :, 1] ** 2 + 1e-12)
        r_mag = torch.sqrt(packed[:, :, 2] ** 2 + packed[:, :, 3] ** 2 + 1e-12)
        pair = torch.stack((l_mag, r_mag), dim=2).reshape(b, t, 2, 128, bins // 128).mean(dim=-1)
        env2 = torch.log1p(pair)
        return torch.stack((env2[:, :, 0], env2[:, :, 0], env2[:, :, 1], env2[:, :, 1]), dim=2)

    def forward(
        self,
        packed: torch.Tensor,
        caches: list[torch.Tensor] | None = None,
        transient_env: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass.

        Args:
            packed: `(B, T, 4, 1024)` complex-packed stereo mixture STFT (`L_re, L_im, R_re, R_im`).
                `T` must be a multiple of 8.
            caches: optional list of 28 recurrent state tensors matching `self.cache_specs`.
            transient_env: `(B, T, 4, 128)` short-window `log1p(|rfft_256|)` transient envelope.

        Returns:
            vocal_hat: `(B, T, 4, 1024)` predicted complex vocal spectrogram.
            new_caches: updated list of 28 recurrent state tensors.
        """
        batch, frames, _, bins = packed.shape
        if caches is None:
            caches = self.zero_caches(batch, packed.device, dtype=packed.dtype)
        if transient_env is None:
            transient_env = self._fallback_env(packed)

        # 1. Band-split encoding + transient bypass
        encoded = []
        b_off = 0
        for i, (b_bins, pos) in enumerate(zip(self.config.band_bins, self.config.band_positions)):
            seg = packed[..., b_off : b_off + b_bins]
            b_off += b_bins
            b_i = getattr(self, f"band{i}_stem")(self._pack_band(seg, pos))
            norm_i = getattr(self, f"band{i}_norm")
            if norm_i is not None:
                b_i = norm_i(b_i)
            encoded.append(F.relu(b_i))

        x_spec = torch.cat(encoded, dim=-1)  # (B, 48, T, 128)
        env_feat = self.env_proj(self._align_env(transient_env))
        if self.env_norm is not None:
            env_feat = self.env_norm(env_feat)
        stem_feat = x_spec + F.relu(env_feat)
        skip = self.pre_skip(stem_feat)

        # 2. Causal multi-scale U-Net trunk
        x = stem_feat
        index = 0
        skips: list[torch.Tensor] = []
        new_caches: list[torch.Tensor] = []
        levels = len(self.config.level_channels)
        for level in range(levels):
            n_c = 2 * self.config.level_blocks[level]
            x, used = self.enc[level](x, caches[index : index + n_c])
            index += n_c
            new_caches.extend(used)
            if level < levels - 1:
                skips.append(x)
                x = F.relu(self.down_norms[level](self.downs[level](x)))

        for offset in range(levels - 1):
            level = levels - 2 - offset
            n_c = 2 * self.config.level_blocks[level]
            x = F.relu(self.up_norms[offset](self.ups[offset](x)))
            x = torch.cat((x, skips[-(offset + 1)]), dim=1)
            x, used = self.dec[offset](x, caches[index : index + n_c])
            index += n_c
            new_caches.extend(used)

        # 3. Multiplicative skip + per-band unpacking
        x = x * skip
        unpacked = []
        p_off = 0
        for i, (b_bins, pos) in enumerate(zip(self.config.band_bins, self.config.band_positions)):
            u_i = getattr(self, f"unpack{i}")(x[..., p_off : p_off + pos])
            p_off += pos
            norm_i = getattr(self, f"unpack{i}_norm")
            if norm_i is not None:
                u_i = norm_i(u_i)
            unpacked.append(self._unpack_band(F.relu(u_i), pos, b_bins))
        features = torch.cat(unpacked, dim=-1)  # (B, 12, T, 1024)

        # 4. Grouped 4-subband CSM head
        raw_in = packed.permute(0, 2, 1, 3)  # (B, 4, T, 1024)
        head_in = torch.cat((raw_in, features), dim=1)  # (B, 16, T, 1024)
        groups = self.config.subbands
        sb = self.config.subband_bins
        grouped = (
            head_in.reshape(batch, head_in.shape[1], frames, groups, sb)
            .permute(0, 3, 1, 2, 4)
            .reshape(batch, groups * head_in.shape[1], frames, sb)
        )
        out = self.head2(F.relu(self.head1(grouped)))
        vocal = (
            out.reshape(batch, groups, self.config.output_channels, frames, sb)
            .permute(0, 3, 2, 1, 4)
            .reshape(batch, frames, self.config.output_channels, bins)
            .contiguous()
        )
        return vocal, new_caches

    def mac_report(self) -> dict[str, object]:
        """Count convolution MACs for one 8-frame streaming block."""
        report: list[dict[str, object]] = []
        handles = []

        def make_hook(name: str):
            def inner(module: nn.Module, inputs, output) -> None:
                w = module.weight
                kernel = int(w.shape[2]) * int(w.shape[3])
                if isinstance(module, nn.ConvTranspose2d):
                    cost = (inputs[0].numel() * module.out_channels * kernel) // module.groups
                    report.append({"op": name, "kind": "TRANSPOSE_CONV", "mac": int(cost)})
                    return
                spatial = output.numel() // module.out_channels
                cost = spatial * module.out_channels * int(w.shape[1]) * kernel
                report.append({"op": name, "kind": "CONV_2D", "mac": int(cost)})

            return inner

        for name, mod in self.named_modules():
            if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
                handles.append(mod.register_forward_hook(make_hook(name)))
        was_training = self.training
        self.eval()
        param = next(self.parameters())
        with torch.no_grad():
            spec = torch.zeros(
                1,
                self.config.frames_per_block,
                self.config.complex_channels,
                self.config.bins,
                device=param.device,
                dtype=param.dtype,
            )
            env = torch.zeros(
                1,
                self.config.frames_per_block,
                4,
                self.config.transient_bins,
                device=param.device,
                dtype=param.dtype,
            )
            self.forward(spec, None, env)
        for h in handles:
            h.remove()
        self.train(was_training)

        total = sum(int(e["mac"]) for e in report)
        conv_mac = sum(int(e["mac"]) for e in report if e["kind"] == "CONV_2D")
        return {
            "macPerBlock": total,
            "macPerSecond": total * self.config.sample_rate / self.config.block_samples,
            "convMac": conv_mac,
            "transposeConvMac": total - conv_mac,
            "counts": {
                "CONV_2D": sum(1 for e in report if e["kind"] == "CONV_2D"),
                "TRANSPOSE_CONV": sum(1 for e in report if e["kind"] == "TRANSPOSE_CONV"),
            },
        }


# --------------------------------------------------------------------------- #
# RepVGG + BatchNorm float64 folding & portable checkpoint loader
# --------------------------------------------------------------------------- #


def _iter_conv_pairs(model: CausalBsTfcTdf):
    for i in range(model.num_bands):
        yield getattr(model, f"band{i}_stem"), getattr(model, f"band{i}_norm")
    yield model.env_proj, model.env_norm
    yield model.pre_skip, None

    def blocks(stage: BsStage):
        for blk in stage.blocks():
            yield blk.conv1, blk.conv1_norm
            yield blk.tdf.reduce, blk.tdf.reduce_norm
            yield blk.tdf.expand, blk.tdf.expand_norm
            yield blk.conv2, blk.conv2_norm
            yield blk.residual, None

    yield from blocks(model.enc[0])
    for level in range(len(model.downs)):
        yield model.downs[level], model.down_norms[level]
        yield from blocks(model.enc[level + 1])
    for offset in range(len(model.ups)):
        yield model.ups[offset], model.up_norms[offset]
        yield from blocks(model.dec[offset])

    for i in range(model.num_bands):
        yield getattr(model, f"unpack{i}"), getattr(model, f"unpack{i}_norm")
    yield model.head1, None
    yield model.head2, None


def _fold_conv_bn_f64(
    conv: nn.Module, norm: nn.BatchNorm2d | nn.Identity | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    w = conv.weight.detach().double()
    b = conv.bias.detach().double() if conv.bias is not None else None
    if norm is None or isinstance(norm, nn.Identity):
        return w, b
    scale = norm.weight.detach().double() / torch.sqrt(
        norm.running_var.detach().double() + float(norm.eps)
    )
    if isinstance(conv, nn.ConvTranspose2d):
        w_folded = w * scale.view(1, -1, 1, 1)
    else:
        w_folded = w * scale.view(-1, 1, 1, 1)
    base_bias = (
        b
        if b is not None
        else torch.zeros_like(norm.running_mean.detach(), dtype=torch.float64)
    )
    b_folded = (base_bias - norm.running_mean.detach().double()) * scale + norm.bias.detach().double()
    return w_folded, (b_folded if conv.bias is not None else None)


def _collapse_repvgg_conv_f64(
    conv3: nn.Conv2d,
    norm3: nn.BatchNorm2d | None,
    conv13: nn.Conv2d,
    norm13: nn.BatchNorm2d | None,
    conv11: nn.Conv2d,
    norm11: nn.BatchNorm2d | None,
    dst: nn.Conv2d,
) -> None:
    w3, b3 = _fold_conv_bn_f64(conv3, norm3)
    w13, b13 = _fold_conv_bn_f64(conv13, norm13)
    w11, b11 = _fold_conv_bn_f64(conv11, norm11)
    w = w3.clone()
    b = b3.clone() if b3 is not None else torch.zeros(conv3.out_channels, dtype=torch.float64, device=w.device)
    # Time index 2 in the causal 3x3 kernel aligns with current frame (dt = 0); freq center is 1.
    w[:, :, 2:3, :] += w13
    w[:, :, 2:3, 1:2] += w11
    if b13 is not None:
        b += b13
    if b11 is not None:
        b += b11
    dst.weight.copy_(w.to(dst.weight.dtype))
    if dst.bias is not None:
        dst.bias.copy_(b.to(dst.bias.dtype))


@torch.no_grad()
def strip_batch_norm(model: CausalBsTfcTdf) -> CausalBsTfcTdf:
    """Return a clean BN-free, RepVGG-collapsed copy matching `model.eval()` in float64."""
    bare = CausalBsTfcTdf(replace(model.config, use_bn=False, repvgg=False)).to(
        device=next(model.parameters()).device,
        dtype=next(model.parameters()).dtype,
    ).eval()
    for (src, norm), (dst, _) in zip(_iter_conv_pairs(model), _iter_conv_pairs(bare)):
        w_f, b_f = _fold_conv_bn_f64(src, norm)
        dst.weight.copy_(w_f.to(dst.weight.dtype))
        if dst.bias is not None and b_f is not None:
            dst.bias.copy_(b_f.to(dst.bias.dtype))
    if model.config.repvgg:
        for s_stage, d_stage in zip([*model.enc, *model.dec], [*bare.enc, *bare.dec]):
            for s_blk, d_blk in zip(s_stage.blocks(), d_stage.blocks()):
                assert s_blk.conv1_1x3 is not None and s_blk.conv1_1x1 is not None
                assert s_blk.conv2_1x3 is not None and s_blk.conv2_1x1 is not None
                _collapse_repvgg_conv_f64(
                    s_blk.conv1,
                    s_blk.conv1_norm,
                    s_blk.conv1_1x3,
                    s_blk.conv1_1x3_norm,
                    s_blk.conv1_1x1,
                    s_blk.conv1_1x1_norm,
                    d_blk.conv1,
                )
                _collapse_repvgg_conv_f64(
                    s_blk.conv2,
                    s_blk.conv2_norm,
                    s_blk.conv2_1x3,
                    s_blk.conv2_1x3_norm,
                    s_blk.conv2_1x1,
                    s_blk.conv2_1x1_norm,
                    d_blk.conv2,
                )
    return bare


def load_checkpoint_model(
    checkpoint_path: Path | str,
    *,
    device: torch.device | str = "cpu",
    fold_bn: bool = False,
    prefer_ema: bool = True,
) -> CausalBsTfcTdf:
    """Load a portable release or training checkpoint into `CausalBsTfcTdf`."""
    path = Path(checkpoint_path)
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        state = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(state, dict) and ("model" in state or "ema" in state):
        if prefer_ema and isinstance(state.get("ema"), dict):
            weights = state["ema"]
        else:
            weights = state["model"]
    else:
        weights = state

    has_bn = any(k.endswith(".running_mean") for k in weights)
    has_repvgg = any(".conv1_1x3." in k for k in weights)
    model = CausalBsTfcTdf(ModelConfig(use_bn=has_bn, repvgg=has_repvgg))
    model.load_state_dict(weights, strict=True)
    model.eval()
    if fold_bn and (has_bn or has_repvgg):
        model = strip_batch_norm(model)
    return model.to(device).eval()


@torch.no_grad()
def infer_vocal_spec(
    model: CausalBsTfcTdf,
    packed: torch.Tensor,
    env: torch.Tensor,
    frames: int,
    chunk: int = 1024,
) -> torch.Tensor:
    """Bounded-chunk streaming inference carrying recurrent caches across chunks."""
    model.eval()
    target_dev = next(model.parameters()).device
    out_dev = packed.device
    move = packed.device != target_dev
    caches = model.zero_caches(packed.shape[0], target_dev, dtype=packed.dtype)
    outs: list[torch.Tensor] = []
    for begin in range(0, frames, chunk):
        end = min(begin + chunk, frames)
        p_blk = packed[:, begin:end].to(target_dev) if move else packed[:, begin:end]
        e_blk = env[:, begin:end].to(target_dev) if move else env[:, begin:end]
        out, caches = model(p_blk, caches, e_blk)
        outs.append(out.to(out_dev) if move else out)
    return torch.cat(outs, dim=1)
