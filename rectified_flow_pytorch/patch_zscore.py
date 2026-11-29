from __future__ import annotations

import math
from inspect import signature

import torch
from torch import Tensor, cat
from torch.nn import Module

from einops import rearrange, repeat

from rectified_flow_pytorch.rectified_flow import normalize_to_neg_one_to_one

# helpers

def exists(v):
    return v is not None

def divisible_by(num, den):
    return (num % den) == 0

def cast_tuple(t, length = 1):
    return t if isinstance(t, tuple) else ((t,) * length)

# patching helpers (1d sequences/actions, 2d images, 3d video/volumes)

PATCH_PATTERNS = {
    1: ('b c (n p1) -> b c n p1',                            'b c n p1 -> b c (n p1)'),
    2: ('b c (h p1) (w p2) -> b c h w (p1 p2)',              'b c h w (p1 p2) -> b c (h p1) (w p2)'),
    3: ('b c (t p1) (h p2) (w p3) -> b c t h w (p1 p2 p3)',  'b c t h w (p1 p2 p3) -> b c (t p1) (h p2) (w p3)'),
}

def patchify(x: Tensor, patch: tuple[int, ...]) -> Tensor:
    assert all(divisible_by(s, p) for s, p in zip(x.shape[2:], patch)), \
        f'spatial shape {tuple(x.shape[2:])} must be divisible by patch_size {patch}'

    dims = {f'p{i + 1}': p for i, p in enumerate(patch)}
    return rearrange(x, PATCH_PATTERNS[len(patch)][0], **dims)

def unpatchify(patches: Tensor, patch: tuple[int, ...]) -> Tensor:
    dims = {f'p{i + 1}': p for i, p in enumerate(patch)}
    return rearrange(patches, PATCH_PATTERNS[len(patch)][1], **dims)

# packing [z | mean | scale] along channel dim

def pack_parts(z: Tensor, mean: Tensor, scale: Tensor) -> Tensor:
    return cat((
        rearrange(z, 'b c ... p -> b (c p) ...'),
        rearrange(mean, 'b c ... 1 -> b c ...'),
        rearrange(scale, 'b g ... 1 -> b g ...')
    ), dim = 1)

def unpack_parts(encoded: Tensor, channels: int, num_groups: int, patch_elems: int) -> tuple[Tensor, Tensor, Tensor]:
    z, mean, scale = encoded.split((channels * patch_elems, channels, num_groups), dim = 1)

    return (
        rearrange(z, 'b (c p) ... -> b c ... p', c = channels, p = patch_elems),
        rearrange(mean, 'b c ... -> b c ... 1'),
        rearrange(scale, 'b g ... -> b g ... 1')
    )

# per-channel or isotropic grouped variance

def group_var(centered: Tensor, groups: tuple[int, ...]) -> Tensor:
    if len(groups) == centered.shape[1]:
        return centered.square().mean(dim = -1, keepdim = True)

    return cat([
        chunk.square().mean(dim = (1, -1), keepdim = True)
        for chunk in centered.split(groups, dim = 1)
    ], dim = 1)

def expand_groups(t: Tensor, groups: tuple[int, ...], group_sizes: Tensor | None = None) -> Tensor:
    if len(groups) == sum(groups):
        return t

    if len(groups) == 1:
        return repeat(t, 'b 1 ... -> b c ...', c = groups[0])

    return torch.repeat_interleave(t, group_sizes, dim = 1)

# patch z-score transform
# isotropic grouped std and small-scale z loss gating inspired by DSD (Duan et al.) - https://arxiv.org/abs/2609.28865

class PatchZScore(Module):
    def __init__(
        self,
        patch_size: int | tuple[int, ...],
        eps: float = 1e-5,
        log_std: bool = False,
        shared_std: bool = False,
        channel_groups: tuple[int, ...] | None = None,
        channels_last: bool = False,
        clamp_log_std: tuple[float, float] = (-20., 20.)
    ):
        super().__init__()
        assert not (shared_std and exists(channel_groups)), 'specify either `shared_std` or `channel_groups`, not both'

        if isinstance(patch_size, tuple):
            assert len(patch_size) in PATCH_PATTERNS and all(p >= 1 for p in patch_size)
        else:
            assert patch_size >= 1

        self.patch_size = patch_size
        self.eps = eps
        self.log_std = log_std
        self.shared_std = shared_std
        self.channel_groups = channel_groups
        self.channels_last = channels_last
        self.clamp_log_std = clamp_log_std

        if exists(channel_groups):
            assert len(channel_groups) >= 1 and all(g >= 1 for g in channel_groups)
            self.register_buffer('_group_sizes', torch.tensor(channel_groups, dtype = torch.long), persistent = False)
        else:
            self._group_sizes = None

    def _to_cf(self, x: Tensor) -> Tensor:
        return rearrange(x, 'b ... c -> b c ...') if self.channels_last else x

    def _from_cf(self, x: Tensor) -> Tensor:
        return rearrange(x, 'b c ... -> b ... c') if self.channels_last else x

    def _patch(self, spatial_ndim: int) -> tuple[int, ...]:
        assert spatial_ndim in PATCH_PATTERNS, f'expected 1d, 2d, or 3d spatial data, got {spatial_ndim}d'
        patch = cast_tuple(self.patch_size, spatial_ndim)
        assert len(patch) == spatial_ndim and math.prod(patch) > 1
        return patch

    def _groups(self, channels: int) -> tuple[int, ...]:
        if exists(self.channel_groups):
            assert sum(self.channel_groups) == channels
            return self.channel_groups

        return (channels,) if self.shared_std else ((1,) * channels)

    def _infer_dims(self, enc_channels: int, patch_elems: int) -> tuple[int, tuple[int, ...]]:
        if exists(self.channel_groups):
            channels = sum(self.channel_groups)
            assert enc_channels == channels * (patch_elems + 1) + len(self.channel_groups)
            return channels, self.channel_groups

        if self.shared_std:
            assert divisible_by(enc_channels - 1, patch_elems + 1)
            channels = (enc_channels - 1) // (patch_elems + 1)
            return channels, (channels,)

        assert divisible_by(enc_channels, patch_elems + 2)
        channels = enc_channels // (patch_elems + 2)
        return channels, ((1,) * channels)

    def encoded_channels(self, channels: int, spatial_ndim: int = 2) -> int:
        patch = self._patch(spatial_ndim)
        return channels * (math.prod(patch) + 1) + len(self._groups(channels))

    def encoded_shape(self, data_shape: tuple[int, ...]) -> tuple[int, ...]:
        spatial_ndim = len(data_shape) - 1
        patch = self._patch(spatial_ndim)
        channels, spatial = (data_shape[-1], data_shape[:-1]) if self.channels_last else (data_shape[0], data_shape[1:])

        assert all(divisible_by(s, p) for s, p in zip(spatial, patch))

        grid = tuple(s // p for s, p in zip(spatial, patch))
        enc_channels = self.encoded_channels(channels, spatial_ndim)

        return (*grid, enc_channels) if self.channels_last else (enc_channels, *grid)

    def split(self, encoded: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        encoded = self._to_cf(encoded)
        patch_elems = math.prod(self._patch(encoded.ndim - 2))
        channels, groups = self._infer_dims(encoded.shape[1], patch_elems)
        return unpack_parts(encoded, channels, len(groups), patch_elems)

    def encode(
        self,
        x: Tensor,
        *,
        loss_weight_threshold: float | None = None,
        min_z_loss_weight: float = 0.1
    ) -> Tensor | tuple[Tensor, Tensor]:
        x = self._to_cf(x)
        patch = self._patch(x.ndim - 2)
        groups = self._groups(x.shape[1])

        patches = patchify(x, patch)
        mean = patches.mean(dim = -1, keepdim = True)
        centered = patches - mean

        std = (group_var(centered, groups) + self.eps ** 2).sqrt()
        std_per_ch = expand_groups(std, groups, self._group_sizes)

        z = centered / std_per_ch
        scale = std.log() if self.log_std else std

        encoded = self._from_cf(pack_parts(z, mean, scale))

        if not exists(loss_weight_threshold):
            return encoded

        assert loss_weight_threshold > 0. and 0. <= min_z_loss_weight <= 1.

        z_weight = (std_per_ch / loss_weight_threshold).clamp(min = min_z_loss_weight, max = 1.).expand_as(z)
        weight = self._from_cf(pack_parts(z_weight, torch.ones_like(mean), torch.ones_like(scale)))

        return encoded, weight

    def decode(self, encoded: Tensor) -> Tensor:
        patch = self._patch(encoded.ndim - 2)
        z, mean, scale = self.split(encoded)

        std = scale.clamp(*self.clamp_log_std).exp() if self.log_std else scale.clamp(min = 0.)
        groups = self._groups(z.shape[1])

        patches = z * expand_groups(std, groups, self._group_sizes) + mean
        return self._from_cf(unpatchify(patches, patch))

    def forward(self, x: Tensor) -> Tensor:
        return self.encode(x)

# flow wrapper

class PatchZScoreFlow(Module):
    def __init__(
        self,
        flow: Module,
        patch_size: int | tuple[int, ...] | PatchZScore,
        *,
        small_scale_threshold: float | None = None,
        small_scale_z_loss_weight: float = 0.1,
        **patch_zscore_kwargs
    ):
        super().__init__()
        assert getattr(flow, 'data_normalize_fn', None) is not normalize_to_neg_one_to_one, \
            'pass `auto_normalize = True` or `data_normalize_fn = None, data_unnormalize_fn = None` to RectifiedFlow when wrapping with PatchZScoreFlow'

        self.flow = flow
        self.patch_zscore = patch_size if isinstance(patch_size, PatchZScore) else PatchZScore(patch_size, **patch_zscore_kwargs)
        self.small_scale_threshold = small_scale_threshold
        self.small_scale_z_loss_weight = small_scale_z_loss_weight

        forward_params = signature(flow.forward).parameters
        self.accepts_loss_weight = 'loss_weight' in forward_params
        self.accepts_loss_reduction = 'loss_reduction' in forward_params

    @property
    def data_shape(self):
        return getattr(self.flow, 'data_shape', None)

    @data_shape.setter
    def data_shape(self, val):
        if hasattr(self.flow, 'data_shape'):
            self.flow.data_shape = val

    @property
    def normalizer(self):
        return getattr(self.flow, 'normalizer', None)

    def __setattr__(self, name, value):
        if name == 'normalizer' and 'flow' in self._modules and hasattr(self.flow, 'normalizer'):
            self.flow.normalizer = value
            return

        super().__setattr__(name, value)

    @property
    def use_consistency(self):
        return getattr(self.flow, 'use_consistency', False)

    def post_training_step_update(self):
        if hasattr(self.flow, 'post_training_step_update'):
            self.flow.post_training_step_update()

    @torch.no_grad()
    def sample(
        self,
        *args,
        data_shape: tuple[int, ...] | None = None,
        image: Tensor | None = None,
        reverse: bool = False,
        **kwargs
    ):
        if exists(data_shape):
            data_shape = self.patch_zscore.encoded_shape(data_shape)

        if exists(image):
            image = self.patch_zscore.encode(image)

        out = self.flow.sample(*args, data_shape = data_shape, image = image, reverse = reverse, **kwargs)

        if reverse:
            return out

        if isinstance(out, tuple):
            return (self.patch_zscore.decode(out[0]), *out[1:])

        return self.patch_zscore.decode(out)

    def forward(self, data: Tensor, *args, **kwargs):
        if not exists(self.small_scale_threshold):
            return self.flow(self.patch_zscore.encode(data), *args, **kwargs)

        encoded, weight = self.patch_zscore.encode(
            data,
            loss_weight_threshold = self.small_scale_threshold,
            min_z_loss_weight = self.small_scale_z_loss_weight
        )

        if self.accepts_loss_weight:
            return self.flow(encoded, *args, loss_weight = weight, **kwargs)

        assert self.accepts_loss_reduction, 'wrapped flow must accept `loss_weight` or `loss_reduction` for small_scale_threshold'

        loss = self.flow(encoded, *args, loss_reduction = 'none', **kwargs)
        return (loss * weight).mean()
