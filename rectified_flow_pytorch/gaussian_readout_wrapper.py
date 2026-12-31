from __future__ import annotations

import math
from collections import namedtuple
from contextlib import nullcontext
from inspect import Parameter, signature
from typing import Literal

import einx
import torch
from torch import Tensor, cat, is_tensor, nn
from torch.distributions import Distribution, MultivariateNormal, Normal, constraints, kl_divergence, register_kl
from torch.nn import Module
import torch.nn.functional as F

from einops import einsum, rearrange, reduce, repeat
from torch_einops_utils import clamp, mask_grad, masked_mean, masked_sum, pack_with_inverse, pad_right_ndim_to, pad_right_ndim_to_and_expand_as
from torch_einops_utils.device import module_device

# Gaussian Distillation of Flow Policies (Gaussian Action Readout / GAR)
# Saied, Sheebaelhamd, Vernade, Fleuret - https://arxiv.org/abs/2610.40271

# constants

LossBreakdown = namedtuple('LossBreakdown', ['total', 'flow_loss', 'gaussian_loss'])

PROJECTION_TYPES = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)

FLOW_ONLY_KWARGS = frozenset({
    'noise',
    'times',
    'time',
    'loss_reduction',
    'loss_weight',
    'return_loss_breakdown',
    'return_pred_flow',
    'return_dist',
    'return_entropy',
})

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def is_batch_tensor(t, batch_size: int) -> bool:
    return is_tensor(t) and t.ndim > 0 and t.shape[0] == batch_size

def repeat_batch_kwargs(kwargs: dict, batch_size: int, mult: int, pattern: str = 'b ... -> (k b) ...') -> dict:
    return {
        k: repeat(v, pattern, k = mult) if is_batch_tensor(v, batch_size) else v
        for k, v in kwargs.items()
    }

def unwrap_loss(out):
    return out[0] if isinstance(out, tuple) else out

def inv_softplus(x: float, eps: float = 1e-6, threshold: float = 20.) -> float:
    x = max(float(x), eps)
    return x + math.log(-math.expm1(-x)) if x < threshold else x

def soft_clamp(t: Tensor, lo: float, hi: float, tau: float = 5e-4) -> Tensor:
    t = lo + F.softplus((t - lo) / tau) * tau
    return hi - F.softplus((hi - t) / tau) * tau

def std_to_snr(std: float, t: float) -> float:
    ts2 = (t * std) ** 2
    return ts2 / ((1. - t) ** 2 + ts2)

def snr_to_std(r: Tensor, *, t: float, delta: float) -> Tensor:
    # sigma = ((1 - t) / t) * sqrt(r / (1 - r)), normalized so d(log sigma) / d(y_pos - y_neg) <= 1
    std = ((1. - t) / t) * (r / (1. - r)).sqrt()
    jac_scale = clamp(4. * delta * r * (1. - r) / t, hi = 1.)
    return mask_grad(std, jac_scale.detach())

def snr_to_var(r: Tensor, *, t: float, delta: float) -> Tensor:
    var = ((1. - t) / t) ** 2 * (r / (1. - r))
    jac_scale = clamp(2. * delta * r * (1. - r) / t, hi = 1.)
    return mask_grad(var, jac_scale.detach())

def unwrap_flow_backbone(flow_model: Module) -> tuple[Module, Module]:
    inner = flow_model
    while hasattr(inner, 'flow_model') and isinstance(inner.flow_model, Module):
        inner = inner.flow_model

    backbone = inner.model if hasattr(inner, 'model') and isinstance(inner.model, Module) else inner
    return inner, backbone

def find_last_projection(model: Module) -> Module:
    for module in reversed(list(model.modules())):
        if isinstance(module, PROJECTION_TYPES):
            return module

    raise ValueError(f'could not locate final Linear/Conv in {type(model).__name__}; pass `feature_layer` and `feature_dim`')

def infer_time_cond_kwarg(flow_model: Module, backbone: Module) -> str | None:
    for attr in ('time_cond_kwarg', 'times_cond_kwarg'):
        if hasattr(flow_model, attr):
            return getattr(flow_model, attr)

    params = signature(backbone.forward).parameters
    for candidate in ('times', 'time'):
        if candidate in params:
            return candidate

    return None

# bounded exact-likelihood Gaussian (Tobit / Censored Normal)

class CensoredNormal(Distribution):
    # u ~ Normal(loc, scale), a = clamp(u, low, high)

    arg_constraints = {}
    has_rsample = True

    def __init__(
        self,
        loc: Tensor,
        scale: Tensor,
        low: Tensor | float = -1.,
        high: Tensor | float = 1.,
        eps: float = 1e-5,
        prob_eps: float = 1e-12,
        validate_args = None
    ):
        self.base_dist = Normal(loc, scale, validate_args = validate_args)
        self.low = torch.as_tensor(low, device = loc.device, dtype = loc.dtype)
        self.high = torch.as_tensor(high, device = loc.device, dtype = loc.dtype)
        self.eps = eps
        self.prob_eps = prob_eps

        super().__init__(
            batch_shape = self.base_dist.batch_shape,
            event_shape = self.base_dist.event_shape,
            validate_args = False
        )

    @property
    def loc(self) -> Tensor:
        return self.base_dist.loc

    @property
    def scale(self) -> Tensor:
        return self.base_dist.scale

    @property
    def mean(self) -> Tensor:
        return torch.clamp(self.loc, self.low, self.high)

    @property
    def mode(self) -> Tensor:
        return self.mean

    @property
    def variance(self) -> Tensor:
        return self.base_dist.variance

    @property
    def support(self):
        return constraints.interval(self.low, self.high)

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        return torch.clamp(self.base_dist.rsample(sample_shape), self.low, self.high)

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        with torch.no_grad():
            return self.rsample(sample_shape)

    def log_prob(self, value: Tensor) -> Tensor:
        lp_int = self.base_dist.log_prob(value)
        lp_hi = torch.special.log_ndtr((self.loc - self.high) / self.scale)
        lp_lo = torch.special.log_ndtr((self.low - self.loc) / self.scale)

        at_hi = value >= (self.high - self.eps)
        at_lo = value <= (self.low + self.eps)
        return torch.where(at_hi, lp_hi, torch.where(at_lo, lp_lo, lp_int))

    def entropy(self) -> Tensor:
        alpha = (self.low - self.loc) / self.scale
        beta = (self.high - self.loc) / self.scale

        log_p_lo = torch.special.log_ndtr(alpha)
        log_p_hi = torch.special.log_ndtr(-beta)
        p_lo, p_hi = log_p_lo.exp(), log_p_hi.exp()
        p_int = (1. - p_lo - p_hi).clamp(min = 0.)

        inv_sqrt_2pi = 1. / math.sqrt(2. * math.pi)
        phi_a = (-0.5 * alpha.square()).exp() * inv_sqrt_2pi
        phi_b = (-0.5 * beta.square()).exp() * inv_sqrt_2pi

        def wall_ent(p: Tensor, log_p: Tensor) -> Tensor:
            return torch.where(p > self.prob_eps, -p * log_p, torch.zeros_like(p))

        ent_int = p_int * self.base_dist.entropy() + 0.5 * (alpha * phi_a - beta * phi_b)
        return ent_int + wall_ent(p_lo, log_p_lo) + wall_ent(p_hi, log_p_hi)

@register_kl(CensoredNormal, CensoredNormal)
def _kl_censored_normal(p: CensoredNormal, q: CensoredNormal) -> Tensor:
    return kl_divergence(p.base_dist, q.base_dist)

# lightweight Gaussian readout head

class GaussianReadoutHead(Module):
    def __init__(
        self,
        feature_dim: int,
        out_dim: int,
        *,
        data_shape: tuple[int, ...] | None = None,
        predict_mean: bool = False,
        var_hidden_dim: int = 128,
        mean_hidden_dim: int | None = None,
        conv_type: type[nn.Module] | None = None,
        init_std: float = 0.5,
        min_std: float = 1e-3,
        max_std: float = 10.,
        init_weight_std: float = 0.01,
    ):
        super().__init__()
        assert 0. < min_std < init_std <= max_std

        self.data_shape = data_shape
        self.predict_mean = predict_mean
        self.is_conv = exists(conv_type)
        self.min_std = min_std
        self.max_std = max_std

        def proj(dim_in: int, dim_out: int) -> Module:
            return conv_type(dim_in, dim_out, 1) if exists(conv_type) else nn.Linear(dim_in, dim_out)

        def mlp_or_linear(hidden: int | None) -> tuple[Module, Module]:
            if not exists(hidden) or hidden <= 0:
                layer = proj(feature_dim, out_dim)
                return layer, layer
            net = nn.Sequential(proj(feature_dim, hidden), nn.SiLU(), proj(hidden, out_dim))
            return net, net[-1]

        self.to_mean = None
        if predict_mean:
            self.to_mean, last = mlp_or_linear(mean_hidden_dim)
            nn.init.normal_(last.weight, std = init_weight_std)
            nn.init.zeros_(last.bias)

        self.to_std, std_last = mlp_or_linear(var_hidden_dim)
        nn.init.normal_(std_last.weight, std = init_weight_std)
        nn.init.constant_(std_last.bias, inv_softplus(init_std - min_std))

    def _unflatten(self, t: Tensor, target_shape: tuple[int, ...] | None) -> Tensor:
        if self.is_conv or not exists(target_shape) or t.shape[1:] == target_shape:
            return t
        if t.numel() != t.shape[0] * math.prod(target_shape):
            return t
        return t.unflatten(1, target_shape)

    def forward(
        self,
        features: Tensor,
        data_shape: tuple[int, ...] | None = None,
        anchor_mean: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        target_shape = default(data_shape, self.data_shape)
        std = self._unflatten(clamp(F.softplus(self.to_std(features)) + self.min_std, hi = self.max_std), target_shape)

        if not self.predict_mean:
            assert exists(anchor_mean), 'anchor_mean required when predict_mean is False'
            return anchor_mean, std

        return self._unflatten(self.to_mean(features), target_shape), std

# wrapper

class GaussianReadoutWrapper(Module):
    def __init__(
        self,
        flow_model: Module,
        *,
        data_shape: tuple[int, ...] | None = None,
        backbone: Module | None = None,
        feature_layer: Module | str | None = None,
        feature_dim: int | None = None,
        capture_layer_input: bool | None = None,
        time_cond_kwarg: str | None = None,
        gaussian_head: Module | None = None,
        share_flow_mean: bool = True,
        analytical_variance: bool = False,
        var_probe_time: float = 0.75,
        var_probe_delta: float | None = None,
        var_probe_mode: Literal['auto', 'basis', 'rademacher'] = 'auto',
        var_probe_samples: int = 1,
        var_probe_basis_max_dim: int = 16,
        var_clamp_tau: float = 5e-4,
        full_covariance: bool = False,
        var_hidden_dim: int = 128,
        mean_hidden_dim: int | None = None,
        init_std: float = 0.5,
        min_std: float = 1e-3,
        max_std: float = 10.,
        head_init_weight_std: float = 0.01,
        bounds: tuple[float | Tensor, float | Tensor] | None = None,
        gaussian_loss_weight: float = 1.,
        detach_features: bool = True,
        eps: float = 1e-5,
        weight_eps: float = 1e-8,
    ):
        super().__init__()
        assert var_probe_mode in ('auto', 'basis', 'rademacher')
        assert 0. < var_probe_time < 1.
        assert var_probe_samples >= 1 and var_probe_basis_max_dim >= 1 and var_clamp_tau > 0.
        assert gaussian_loss_weight >= 0.
        assert not (full_covariance and not analytical_variance), 'full_covariance requires analytical_variance=True'
        assert not (full_covariance and exists(bounds)), 'full_covariance requires unbounded Gaussian (bounds=None)'

        self.flow_model = flow_model
        inner_flow, inferred_backbone = unwrap_flow_backbone(flow_model)
        resolved_backbone = default(backbone, inferred_backbone)

        # avoid duplicate state_dict keys when backbone lives inside flow_model
        in_flow = any(m is resolved_backbone for m in flow_model.modules())
        self._backbone_ref = [resolved_backbone] if in_flow else None
        self._external_backbone = None if in_flow else resolved_backbone

        self.time_cond_kwarg = default(time_cond_kwarg, infer_time_cond_kwarg(inner_flow, self.backbone))
        self.analytical_variance = analytical_variance
        self.share_flow_mean = True if analytical_variance else share_flow_mean
        self.var_probe_time = float(var_probe_time)
        self.var_probe_delta = float(var_probe_delta) if exists(var_probe_delta) else None
        self.var_probe_mode = var_probe_mode
        self.var_probe_samples = var_probe_samples
        self.var_probe_basis_max_dim = var_probe_basis_max_dim
        self.var_clamp_tau = float(var_clamp_tau)
        self.full_covariance = full_covariance
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.gaussian_loss_weight = float(gaussian_loss_weight)
        self.detach_features = detach_features
        self.eps = eps
        self.weight_eps = weight_eps

        backbone_params = signature(self.backbone.forward).parameters
        self._backbone_var_kwargs = any(p.kind == Parameter.VAR_KEYWORD for p in backbone_params.values())
        self._backbone_kwarg_names = frozenset(
            k for k, p in backbone_params.items()
            if p.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
        )

        inferred_shape = default(data_shape, getattr(inner_flow, 'data_shape', None))
        self._capture_active = False
        self._captured_feature: Tensor | None = None

        if analytical_variance:
            self._capture_input = False
            self._data_shape = tuple(inferred_shape) if exists(inferred_shape) else None
            self.gaussian_head = None
        else:
            hook_module = self.backbone.get_submodule(feature_layer) if isinstance(feature_layer, str) else default(feature_layer, find_last_projection(self.backbone))
            self._capture_input = default(capture_layer_input, not exists(feature_layer))
            hook_module.register_forward_hook(self._capture_feature_hook)

            if not exists(inferred_shape) and isinstance(hook_module, nn.Linear) and self._capture_input:
                inferred_shape = (hook_module.weight.shape[0],)

            self._data_shape = tuple(inferred_shape) if exists(inferred_shape) else None
            self.gaussian_head = default(
                gaussian_head,
                self._build_default_head(
                    hook_module = hook_module,
                    feature_dim = feature_dim,
                    var_hidden_dim = var_hidden_dim,
                    mean_hidden_dim = mean_hidden_dim,
                    init_std = init_std,
                    min_std = min_std,
                    max_std = max_std,
                    init_weight_std = head_init_weight_std,
                )
            )

        self.has_bounds = exists(bounds)
        if self.has_bounds:
            low, high = (torch.as_tensor(b, dtype = torch.float32) for b in bounds)
            assert (high > low).all(), 'upper bound must exceed lower bound'
            self.register_buffer('bound_low', low, persistent = False)
            self.register_buffer('bound_high', high, persistent = False)

    def _build_default_head(
        self,
        *,
        hook_module: Module,
        feature_dim: int | None,
        var_hidden_dim: int,
        mean_hidden_dim: int | None,
        init_std: float,
        min_std: float,
        max_std: float,
        init_weight_std: float,
    ) -> GaussianReadoutHead:
        is_conv = isinstance(hook_module, (nn.Conv1d, nn.Conv2d, nn.Conv3d))
        conv_type = type(hook_module) if (is_conv and self._capture_input) else None

        if exists(feature_dim):
            feat_dim = feature_dim
        elif self._capture_input and isinstance(hook_module, PROJECTION_TYPES):
            feat_dim = hook_module.weight.shape[1]
        else:
            last_proj = find_last_projection(hook_module)
            feat_dim = last_proj.weight.shape[0]
            if isinstance(last_proj, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                conv_type = type(last_proj)

        if exists(conv_type):
            out_dim = self._data_shape[0] if exists(self._data_shape) else hook_module.weight.shape[0]
        else:
            assert exists(self._data_shape), 'pass `data_shape` to GaussianReadoutWrapper or flow_model'
            out_dim = math.prod(self._data_shape)

        return GaussianReadoutHead(
            feature_dim = feat_dim,
            out_dim = out_dim,
            data_shape = self._data_shape,
            predict_mean = not self.share_flow_mean,
            var_hidden_dim = var_hidden_dim,
            mean_hidden_dim = mean_hidden_dim,
            conv_type = conv_type,
            init_std = init_std,
            min_std = min_std,
            max_std = max_std,
            init_weight_std = init_weight_std,
        )

    @property
    def backbone(self) -> Module:
        return self._backbone_ref[0] if exists(self._backbone_ref) else self._external_backbone

    @property
    def _inner_flow(self) -> Module:
        return unwrap_flow_backbone(self.flow_model)[0]

    @property
    def _is_predict_clean(self) -> bool:
        inner = self._inner_flow
        return bool(getattr(inner, 'predict_clean', False) or getattr(inner, 'predict', None) == 'clean')

    @property
    def data_shape(self) -> tuple[int, ...] | None:
        return default(self._data_shape, getattr(self._inner_flow, 'data_shape', None))

    @data_shape.setter
    def data_shape(self, val: tuple[int, ...] | None):
        self._data_shape = tuple(val) if exists(val) else None
        if hasattr(self._inner_flow, 'data_shape'):
            self._inner_flow.data_shape = self._data_shape

    def _capture_feature_hook(self, _, inputs, output):
        if not self._capture_active:
            return
        feat = inputs[0] if self._capture_input else output
        self._captured_feature = feat[0] if isinstance(feat, tuple) else feat

    def _filter_cond_kwargs(self, kwargs: dict) -> dict:
        if self._backbone_var_kwargs:
            return {k: v for k, v in kwargs.items() if k not in FLOW_ONLY_KWARGS}
        return {k: v for k, v in kwargs.items() if k in self._backbone_kwarg_names and k not in FLOW_ONLY_KWARGS}

    def _resolve_context(
        self,
        cond_kwargs: dict,
        *,
        batch_size: int | None,
        data_shape: tuple[int, ...] | None,
        device: torch.device | None,
        dtype: torch.dtype | None,
    ) -> tuple[dict, int, tuple[int, ...], torch.device, torch.dtype]:
        cond_only = self._filter_cond_kwargs(cond_kwargs)
        tensors = [v for v in cond_only.values() if is_tensor(v) and v.ndim > 0]
        if tensors:
            ref = next((t for t in tensors if t.is_floating_point()), tensors[0])
            inferred_b, inferred_dev = ref.shape[0], ref.device
            inferred_dt = ref.dtype if ref.is_floating_point() else torch.float32
        else:
            param = next(self.backbone.parameters(), None)
            inferred_b = 1
            inferred_dev = param.device if exists(param) else module_device(self)
            inferred_dt = param.dtype if exists(param) else torch.float32

        shape = default(data_shape, self.data_shape)
        assert exists(shape), 'data_shape must be set at init, passed to call, or inferred during training'
        return cond_only, default(batch_size, inferred_b), shape, default(device, inferred_dev), default(dtype, inferred_dt)

    def _to_clean_mean(self, flow_out, x: Tensor, t: float) -> Tensor:
        if isinstance(flow_out, Distribution):
            return flow_out.mean

        flow_out = unwrap_loss(flow_out)
        if self._is_predict_clean:
            return flow_out

        # x1 = x_t + (1 - t) * v(c, x_t, t)
        return x + (1. - t) * flow_out

    def _predict_clean_at(self, x: Tensor, *, t: float, detach: bool, cond_kwargs: dict) -> Tensor:
        call_kwargs = dict(cond_kwargs)
        if exists(self.time_cond_kwarg):
            call_kwargs[self.time_cond_kwarg] = torch.full((x.shape[0],), t, device = x.device, dtype = x.dtype)

        with torch.no_grad() if detach else nullcontext():
            clean = self._to_clean_mean(self.backbone(x, **call_kwargs), x, t)

        return clean.detach() if detach else clean

    def _antithetic_slope(
        self,
        center: Tensor,
        dirs: Tensor,
        *,
        t: float,
        delta: float,
        detach: bool,
        cond_kwargs: dict,
    ) -> Tensor:
        k, batch_size = dirs.shape[:2]
        step = delta * dirs
        x_all = cat((
            einx.add('b ..., k b ... -> (k b) ...', center, step),
            einx.subtract('b ..., k b ... -> (k b) ...', center, step),
        ), dim = 0)

        rep_cond = repeat_batch_kwargs(cond_kwargs, batch_size, 2 * k)
        y_pos, y_neg = self._predict_clean_at(x_all, t = t, detach = detach, cond_kwargs = rep_cond).chunk(2, dim = 0)
        return rearrange((y_pos - y_neg) / (2. * delta), '(k b) ... -> k b ...', k = k)

    def _analytical_gaussian_params(
        self,
        batch_size: int,
        shape: tuple[int, ...],
        *,
        detach_features: bool = False,
        detach_std: bool = False,
        fixed_std: Tensor | None = None,
        device: torch.device,
        dtype: torch.dtype,
        cond_kwargs: dict,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        # pass 1: exact conditional mean at t = 0, x = 0
        mu = self._predict_clean_at(
            torch.zeros((batch_size, *shape), device = device, dtype = dtype),
            t = 0.,
            detach = detach_features,
            cond_kwargs = cond_kwargs,
        )

        if exists(fixed_std):
            return mu, fixed_std.to(device = device, dtype = dtype), None

        # pass 2: centered antithetic slope K = d x1_hat / d x_t around x_t = t * mu -> R = t * K
        t = self.var_probe_time
        delta = default(self.var_probe_delta, 1. - t)
        tau = self.var_clamp_tau
        r_min, r_max = std_to_snr(self.min_std, t), std_to_snr(self.max_std, t)
        no_std_grad = detach_features or detach_std

        center = t * mu.detach()
        flat_center, unpack_shape = pack_with_inverse(center, 'b *')
        flat_dim = flat_center.shape[-1]
        use_basis = self.var_probe_mode == 'basis' or (self.var_probe_mode == 'auto' and flat_dim <= self.var_probe_basis_max_dim)

        if not use_basis:
            z = torch.randint(0, 2, (self.var_probe_samples, batch_size, *shape), device = device, dtype = dtype) * 2. - 1.
            dy = self._antithetic_slope(center, z, t = t, delta = delta, detach = no_std_grad, cond_kwargs = cond_kwargs)
            r = soft_clamp(t * reduce(z * dy, 'k b ... -> b ...', 'mean'), r_min, r_max, tau = tau)
            return mu, snr_to_std(r, t = t, delta = delta), None

        eye = repeat(torch.eye(flat_dim, device = device, dtype = dtype), 'k d -> k b d', b = batch_size)
        dirs = unpack_shape(eye, 'k b *')
        dy = self._antithetic_slope(center, dirs, t = t, delta = delta, detach = no_std_grad, cond_kwargs = cond_kwargs)
        K = rearrange(dy, 'i b ... -> b (...) i')

        if self.full_covariance:
            R_sym = 0.5 * t * (K + rearrange(K, 'b i j -> b j i'))
            eigvals, eigvecs = torch.linalg.eigh(R_sym)
            cov_eigs = snr_to_var(soft_clamp(eigvals, r_min, r_max, tau = tau), t = t, delta = delta)
            cov = einsum(eigvecs, cov_eigs, eigvecs, 'b i k, b k, b j k -> b i j')
            std = unpack_shape(einsum(cov, 'b i i -> b i').sqrt())
            return mu, std, cov

        r = soft_clamp(t * einsum(K, 'b i i -> b i'), r_min, r_max, tau = tau)
        return mu, unpack_shape(snr_to_std(r, t = t, delta = delta)), None

    def _learned_gaussian_params(
        self,
        batch_size: int,
        shape: tuple[int, ...],
        *,
        detach_features: bool = False,
        fixed_std: Tensor | None = None,
        device: torch.device,
        dtype: torch.dtype,
        cond_kwargs: dict,
    ) -> tuple[Tensor, Tensor]:
        probe = torch.zeros((batch_size, *shape), device = device, dtype = dtype)
        call_kwargs = dict(cond_kwargs)
        if exists(self.time_cond_kwarg):
            call_kwargs[self.time_cond_kwarg] = torch.zeros((batch_size,), device = device, dtype = dtype)

        self._captured_feature = None
        self._capture_active = True
        try:
            with torch.no_grad() if detach_features else nullcontext():
                flow_out = self.backbone(probe, **call_kwargs)
            features = self._captured_feature
        finally:
            self._capture_active = False
            self._captured_feature = None

        assert exists(features), 'feature capture hook did not fire during backbone forward pass'
        features = features.detach() if detach_features else features

        anchor_mean = None
        if self.share_flow_mean:
            anchor_mean = self._to_clean_mean(flow_out, probe, 0.)
            anchor_mean = anchor_mean.detach() if detach_features else anchor_mean

        mean, std = self.gaussian_head(features, data_shape = shape, anchor_mean = anchor_mean)
        return mean, fixed_std.to(mean) if exists(fixed_std) else std

    def _unnormalize_if_needed(
        self,
        mean: Tensor,
        std: Tensor,
        cov: Tensor | None,
        shape: tuple[int, ...],
        fixed_std: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        normalizer = getattr(self._inner_flow, 'normalizer', None)
        if self.has_bounds or not exists(normalizer) or not hasattr(normalizer, '_stats') or normalizer.count.item() <= 0:
            return mean, std, cov

        norm_mean, norm_std = normalizer._stats(mean.device, mean.dtype)
        mean = mean * norm_std.to(mean.dtype) + norm_mean.to(mean.dtype)
        if not exists(fixed_std):
            std = std * norm_std.to(std.dtype)
        if exists(cov):
            flat_s = rearrange(norm_std.to(cov.dtype).expand(shape), '... -> (...)')
            cov = einsum(flat_s, cov, flat_s, 'i, b i j, j -> b i j')
        return mean, std, cov

    def build_dist(self, mean: Tensor, std: Tensor) -> Normal | CensoredNormal:
        if not self.has_bounds:
            return Normal(mean, std)
        return CensoredNormal(mean, std, low = self.bound_low, high = self.bound_high, eps = self.eps)

    def gaussian_dist(
        self,
        batch_size: int | None = None,
        *,
        data_shape: tuple[int, ...] | None = None,
        detach_features: bool = False,
        detach_std: bool = False,
        fixed_std: Tensor | None = None,
        temperature: float = 1.,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        **cond_kwargs
    ) -> Normal | MultivariateNormal | CensoredNormal:
        assert temperature > 0.

        cond_only, batch_size, shape, device, dtype = self._resolve_context(
            cond_kwargs, batch_size = batch_size, data_shape = data_shape, device = device, dtype = dtype
        )

        if self.analytical_variance:
            mean, std, cov = self._analytical_gaussian_params(
                batch_size, shape,
                detach_features = detach_features, detach_std = detach_std, fixed_std = fixed_std,
                device = device, dtype = dtype, cond_kwargs = cond_only,
            )
        else:
            mean, std = self._learned_gaussian_params(
                batch_size, shape,
                detach_features = detach_features, fixed_std = fixed_std,
                device = device, dtype = dtype, cond_kwargs = cond_only,
            )
            cov = None

        mean, std, cov = self._unnormalize_if_needed(mean, std, cov, shape, fixed_std)

        if exists(cov):
            return MultivariateNormal(rearrange(mean, 'b ... -> b (...)'), covariance_matrix = cov * (temperature ** 2))

        return self.build_dist(mean, std * temperature)

    def log_prob(
        self,
        data: Tensor,
        *,
        detach_features: bool = False,
        sum_event_dims: bool = True,
        temperature: float = 1.,
        **cond_kwargs
    ) -> Tensor:
        dist = self.gaussian_dist(
            batch_size = data.shape[0],
            data_shape = tuple(data.shape[1:]),
            detach_features = detach_features,
            temperature = temperature,
            device = data.device,
            dtype = data.dtype,
            **cond_kwargs
        )
        lp = dist.log_prob(rearrange(data, 'b ... -> b (...)') if isinstance(dist, MultivariateNormal) else data)
        return reduce(lp, 'b ... -> b', 'sum') if (sum_event_dims and lp.ndim > 1) else lp

    def sample_gaussian(
        self,
        batch_size: int | None = None,
        *,
        data_shape: tuple[int, ...] | None = None,
        deterministic: bool = False,
        temperature: float = 1.,
        rsample: bool = False,
        detach_features: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        **cond_kwargs
    ) -> Tensor:
        dist = self.gaussian_dist(
            batch_size = batch_size,
            data_shape = data_shape,
            detach_features = detach_features,
            temperature = temperature,
            device = device,
            dtype = dtype,
            **cond_kwargs
        )
        out = dist.mean if deterministic else (dist.rsample() if rsample else dist.sample())

        shape = default(data_shape, self.data_shape)
        if isinstance(dist, MultivariateNormal) and exists(shape):
            return out.unflatten(-1, shape)
        return out

    @torch.no_grad()
    def sample(self, *args, use_gaussian: bool = False, **kwargs) -> Tensor:
        if use_gaussian:
            return self.sample_gaussian(*args, detach_features = True, **kwargs)
        return self.flow_model.sample(*args, **kwargs)

    def gaussian_nll(
        self,
        data: Tensor,
        *,
        mask: Tensor | None = None,
        detach_features: bool | None = None,
        reduction: Literal['mean', 'sum', 'none'] = 'mean',
        **cond_kwargs
    ) -> Tensor:
        dist = self.gaussian_dist(
            batch_size = data.shape[0],
            data_shape = tuple(data.shape[1:]),
            detach_features = default(detach_features, self.detach_features),
            device = data.device,
            dtype = data.dtype,
            **cond_kwargs
        )
        nll = -dist.log_prob(rearrange(data, 'b ... -> b (...)') if isinstance(dist, MultivariateNormal) else data)

        if not exists(mask):
            if reduction == 'none':
                return nll
            return nll.sum() if reduction == 'sum' else nll.mean()

        mask_padded = pad_right_ndim_to_and_expand_as(mask, nll)
        if reduction == 'none':
            return nll * mask_padded.to(nll.dtype)
        return masked_sum(nll, mask_padded) if reduction == 'sum' else masked_mean(nll, mask_padded)

    def distill_gaussian(
        self,
        batch_size: int | None = None,
        *,
        num_teacher_samples: int = 8,
        teacher_samples: Tensor | None = None,
        sample_kwargs: dict | None = None,
        detach_features: bool = True,
        **cond_kwargs
    ) -> Tensor:
        cond_only = self._filter_cond_kwargs(cond_kwargs)

        if not exists(teacher_samples):
            cond_only, batch_size, _, _, _ = self._resolve_context(
                cond_only, batch_size = batch_size, data_shape = self.data_shape, device = None, dtype = None
            )
            assert num_teacher_samples >= 1
            expanded_cond = repeat_batch_kwargs(cond_only, batch_size, num_teacher_samples, pattern = 'b ... -> (b k) ...')

            with torch.no_grad():
                samples = self.flow_model.sample(
                    batch_size = batch_size * num_teacher_samples,
                    **default(sample_kwargs, {}),
                    **expanded_cond
                )
            teacher_samples = rearrange(samples, '(b k) ... -> b k ...', b = batch_size, k = num_teacher_samples)

        batch_size, data_shape = teacher_samples.shape[0], tuple(teacher_samples.shape[2:])
        self.data_shape = default(self.data_shape, data_shape)

        dist = self.gaussian_dist(
            batch_size = batch_size,
            data_shape = data_shape,
            detach_features = detach_features,
            device = teacher_samples.device,
            dtype = teacher_samples.dtype,
            **cond_only
        )
        return -dist.log_prob(rearrange(teacher_samples, 'b k ... -> k b ...')).mean()

    def sync_flow(self, data: Tensor, *, weights: Tensor | None = None, **kwargs) -> Tensor:
        if not exists(weights):
            return unwrap_loss(self.flow_model(data, **kwargs))

        flow_params = signature(self.flow_model.forward).parameters

        if 'weights' in flow_params:
            return unwrap_loss(self.flow_model(data, weights = weights, **kwargs))

        norm_w = weights.detach() / weights.detach().mean().clamp(min = self.weight_eps)

        if 'loss_weight' in flow_params:
            return unwrap_loss(self.flow_model(data, loss_weight = pad_right_ndim_to(norm_w, data.ndim), **kwargs))

        if 'loss_reduction' in flow_params:
            raw = unwrap_loss(self.flow_model(data, loss_reduction = 'none', **kwargs))
            return (raw * pad_right_ndim_to(norm_w, raw.ndim)).mean()

        return unwrap_loss(self.flow_model(data, **kwargs))

    def forward(
        self,
        data: Tensor,
        *,
        train_flow: bool = True,
        train_gaussian: bool = True,
        detach_features: bool | None = None,
        gaussian_mask: Tensor | None = None,
        return_loss_breakdown: bool = False,
        **kwargs
    ):
        assert train_flow or train_gaussian

        self._data_shape = default(self._data_shape, tuple(data.shape[1:]))
        zero = data.new_zeros(())

        flow_loss = unwrap_loss(self.flow_model(data, **kwargs)) if train_flow else zero
        run_gaussian = train_gaussian and not self.analytical_variance and self.gaussian_loss_weight > 0.

        gaussian_loss = zero
        if run_gaussian:
            gaussian_loss = self.gaussian_nll(
                data,
                mask = gaussian_mask,
                detach_features = detach_features,
                **self._filter_cond_kwargs(kwargs)
            )

        total_loss = flow_loss + self.gaussian_loss_weight * gaussian_loss
        return (total_loss, LossBreakdown(total_loss, flow_loss, gaussian_loss)) if return_loss_breakdown else total_loss
