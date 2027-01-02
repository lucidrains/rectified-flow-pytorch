from __future__ import annotations

import math
from copy import deepcopy
from collections import namedtuple
from typing import Literal, Callable

import torch
from torch import Tensor
from torch import nn, pi, cat, stack, from_numpy, is_tensor
from torch.nn import Module, ModuleList
from torch.distributions import Normal
import torch.nn.functional as F

from torchdiffeq import odeint

import torchvision
from torchvision.utils import save_image
from torchvision.models import VGG16_Weights

import einx
from einops import einsum, reduce, rearrange, repeat
from einops.layers.torch import Rearrange

from x_unet import XAttnRes

from scipy.optimize import linear_sum_assignment

from rectified_flow_pytorch.nano_flow import NanoFlow, jit_logit_normal_schedule
from rectified_flow_pytorch.self_flow import SelfFlow
from rectified_flow_pytorch.welford_normalizer import WelfordNormalizer

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def identity(t):
    return t

# tensor helpers

def append_dims(t, ndims):
    shape = t.shape
    return t.reshape(*shape, *((1,) * ndims))

# normalizing helpers

def normalize_to_neg_one_to_one(img):
    return img * 2 - 1

def unnormalize_to_zero_to_one(t):
    return (t + 1) * 0.5

# noise schedules

def cosmap(t):
    # Algorithm 21 in https://arxiv.org/abs/2403.03206
    return 1. - (1. / (torch.tan(pi / 2 * t) + 1))

# losses

class LPIPSLoss(Module):
    def __init__(
        self,
        vgg: Module | None = None,
        vgg_weights: VGG16_Weights = VGG16_Weights.DEFAULT,
    ):
        super().__init__()

        if not exists(vgg):
            vgg = torchvision.models.vgg16(weights = vgg_weights)
            vgg.classifier = nn.Sequential(*vgg.classifier[:-2])

        self.vgg = [vgg]

    def forward(self, pred_data, data, reduction = 'mean'):
        vgg, = self.vgg
        vgg = vgg.to(data.device)

        pred_embed, embed = map(vgg, (pred_data, data))

        loss = F.mse_loss(embed, pred_embed, reduction = reduction)

        if reduction == 'none':
            loss = reduce(loss, 'b ... -> b', 'mean')

        return loss

class PseudoHuberLoss(Module):
    def __init__(self, data_dim: int = 3):
        super().__init__()
        self.data_dim = data_dim

    def forward(self, pred, target, reduction = 'mean', **kwargs):
        data_dim = default(self.data_dim, kwargs.pop('data_dim', None))

        c = .00054 * self.data_dim
        loss = (F.mse_loss(pred, target, reduction = reduction) + c * c).sqrt() - c

        if reduction == 'none':
            loss = reduce(loss, 'b ... -> b', 'mean')

        return loss

class PseudoHuberLossWithLPIPS(Module):
    def __init__(self, data_dim: int = 3, lpips_kwargs: dict = dict()):
        super().__init__()
        self.pseudo_huber = PseudoHuberLoss(data_dim)
        self.lpips = LPIPSLoss(**lpips_kwargs)

    def forward(self, pred_flow, target_flow, *, pred_data, times, data):
        huber_loss = self.pseudo_huber(pred_flow, target_flow, reduction = 'none')
        lpips_loss = self.lpips(data, pred_data, reduction = 'none')

        time_weighted_loss = huber_loss * (1 - times) + lpips_loss * (1. / times.clamp(min = 1e-1))
        return time_weighted_loss.mean()

class MSELoss(Module):
    def forward(self, pred, target, reduction = 'mean', **kwargs):
        return F.mse_loss(pred, target, reduction = reduction)

class MeanVarianceNetLoss(Module):
    def forward(self, pred, target, **kwargs):
        dist = Normal(*pred)
        return -dist.log_prob(target).mean()

# loss breakdown

LossBreakdown = namedtuple('LossBreakdown', ['total', 'main', 'data_match', 'velocity_match'])

# main class

class RectifiedFlow(Module):
    def __init__(
        self,
        model: dict | Module,
        mean_variance_net: bool | None = None,
        time_cond_kwarg: str | None = 'times',
        odeint_kwargs: dict = dict(
            atol = 1e-5,
            rtol = 1e-5,
            method = 'midpoint'
        ),
        predict: Literal['flow', 'noise', 'clean'] = 'flow',
        loss_fn: Literal[
            'mse',
            'pseudo_huber',
            'pseudo_huber_with_lpips'
        ] | Module = 'mse',
        noise_schedule: Literal[
            'cosmap'
        ] | Callable = identity,
        loss_fn_kwargs: dict = dict(),
        ema_update_after_step: int = 100,
        ema_kwargs: dict = dict(),
        data_shape: tuple[int, ...] | None = None,
        immiscible = False,
        use_consistency = False,
        max_timesteps = 100,
        consistency_decay = 0.9999,
        consistency_velocity_match_alpha = 1e-5,
        consistency_delta_time = 1e-3,
        consistency_loss_weight = 1.,
        data_normalize_fn = normalize_to_neg_one_to_one,
        data_unnormalize_fn = unnormalize_to_zero_to_one,
        auto_normalize: bool | WelfordNormalizer = False,
        normalize_kwargs: dict = dict(),
        clip_during_sampling = False,
        clip_values: tuple[float, float] = (-1., 1.),
        clip_flow_during_sampling = None, # this seems to help a lot when training with predict epsilon, at least for me
        clip_flow_values: tuple[float, float] = (-3., 3),
        clean_loss_in_flow_space = True,
        schedule_fn = None,
        eps = None
    ):
        super().__init__()

        if isinstance(model, dict):
            model = Unet(**model)

        self.model = model
        self.time_cond_kwarg = time_cond_kwarg # whether the model is to be conditioned on the times

        # allow for mean variance output prediction

        if not exists(mean_variance_net):
            mean_variance_net = default(model.mean_variance_net if isinstance(model, Unet) else mean_variance_net, False)

        self.mean_variance_net = mean_variance_net

        if mean_variance_net:
            loss_fn = MeanVarianceNetLoss()

        # objective - either flow or noise (proposed by Esser / Rombach et al in SD3)

        self.predict = predict
        self.clean_loss_in_flow_space = clean_loss_in_flow_space

        self.max_timesteps = max_timesteps

        # automatically default to a working setting for predict epsilon

        clip_flow_during_sampling = default(clip_flow_during_sampling, predict == 'noise')

        # loss fn

        if loss_fn == 'mse':
            loss_fn = MSELoss()

        elif loss_fn == 'pseudo_huber':
            assert predict == 'flow'

            # section 4.2 of https://arxiv.org/abs/2405.20320v1
            loss_fn = PseudoHuberLoss(**loss_fn_kwargs)

        elif loss_fn == 'pseudo_huber_with_lpips':
            assert predict == 'flow'

            loss_fn = PseudoHuberLossWithLPIPS(**loss_fn_kwargs)

        elif not isinstance(loss_fn, Module):
            raise ValueError(f'unknown loss function {loss_fn}')

        self.loss_fn = loss_fn

        # noise schedules

        if noise_schedule == 'cosmap':
            noise_schedule = cosmap

        elif not callable(noise_schedule):
            raise ValueError(f'unknown noise schedule {noise_schedule}')

        self.noise_schedule = noise_schedule
        default_schedule_fn = jit_logit_normal_schedule if (predict == 'clean' and noise_schedule is identity) else torch.rand
        self.schedule_fn = default(schedule_fn, default_schedule_fn)

        # sampling

        self.odeint_kwargs = odeint_kwargs
        self.data_shape = data_shape

        # clipping for epsilon prediction

        self.clip_during_sampling = clip_during_sampling
        self.clip_flow_during_sampling = clip_flow_during_sampling

        self.clip_values = clip_values
        self.clip_flow_values = clip_flow_values

        # consistency flow matching

        self.use_consistency = use_consistency
        self.consistency_decay = consistency_decay
        self.consistency_velocity_match_alpha = consistency_velocity_match_alpha
        self.consistency_delta_time = consistency_delta_time
        self.consistency_loss_weight = consistency_loss_weight

        if use_consistency:
            self.ema_model = EMA(
                model,
                beta = consistency_decay,
                update_after_step = ema_update_after_step,
                include_online_model = False,
                **ema_kwargs
            )

        # immiscible diffusion paper, will be removed if does not work

        self.immiscible = immiscible

        # normalizing fn

        self.normalizer = None

        if auto_normalize:
            assert data_normalize_fn in (None, identity, normalize_to_neg_one_to_one), 'auto_normalize manages data_normalize_fn'
            assert data_unnormalize_fn in (None, identity, unnormalize_to_zero_to_one), 'auto_normalize manages data_unnormalize_fn'

            normalizer = auto_normalize if isinstance(auto_normalize, WelfordNormalizer) else WelfordNormalizer(data_shape = data_shape, **normalize_kwargs)

            self.normalizer = normalizer
            data_normalize_fn = normalizer.normalize
            data_unnormalize_fn = normalizer.denormalize

        self.data_normalize_fn = default(data_normalize_fn, identity)
        self.data_unnormalize_fn = default(data_unnormalize_fn, identity)

        # epsilon for noise / clean objectives (JiT uses 0.05 for clean prediction)

        self.eps = default(eps, 5e-2 if predict == 'clean' else 5e-3)

    def sample_times(self, batch, device = None):
        return self.schedule_fn((batch,), device = default(device, self.device))

    def post_training_step_update(self):
        if self.use_consistency:
            self.ema_model.update()

    @property
    def device(self):
        return next(self.model.parameters()).device

    def predict_flow(self, model: Module, noised, *, times, **model_kwargs):
        """
        returns the model output as well as the derived flow, depending on the `predict` objective
        """

        batch = noised.shape[0]

        # prepare maybe time conditioning for model

        time_kwarg = self.time_cond_kwarg

        times = rearrange(times, '... -> (...)')

        if times.numel() == 1:
            times = repeat(times, '1 -> b', b = batch)

        if exists(time_kwarg):
            model_kwargs.update(**{time_kwarg: times})

        output = model(noised, **model_kwargs)

        # depending on objective, derive flow

        if self.predict == 'flow':
            flow = output

        elif self.predict == 'noise':
            assert not self.mean_variance_net, f'cannot be probabilistic'

            noise = output
            padded_times = append_dims(times, noised.ndim - 1)

            flow = (noised - noise) / padded_times.clamp_min(self.eps)

        elif self.predict == 'clean':

            clean = output

            padded_times = append_dims(times, noised.ndim - 1)
            scale = 1. / (1. - padded_times).clamp_min(self.eps)

            if self.mean_variance_net:
                mean, std = clean
                new_mean = (mean - noised) * scale
                new_std = std * scale
                flow = stack((new_mean, new_std))
            else:
                flow = (clean - noised) * scale
        else:
            raise ValueError(f'unknown objective {self.predict}')

        return output, flow

    @torch.no_grad()
    def sample(
        self,
        batch_size = 1,
        steps = 16,
        noise = None,
        image = None,
        data_shape: tuple[int, ...] | None = None,
        temperature: float = 1.,
        use_ema: bool = False,
        ref_image = None,               # Follow the mean - https://arxiv.org/abs/2605.10302
        ref_image_guide_strength = 0.1,
        ref_image_max_time_guide = 0.85,
        reverse = False,
        **model_kwargs
    ):
        assert exists(image) == reverse
        assert not (exists(image) and exists(noise))

        use_ema = default(use_ema, self.use_consistency)
        assert not (use_ema and not self.use_consistency), 'in order to sample from an ema model, you must have `use_consistency` turned on'

        model = self.ema_model if use_ema else self.model

        was_training = self.training
        self.eval()

        data_shape = default(data_shape, self.data_shape)
        assert exists(data_shape), 'you need to either pass in a `data_shape` or have trained at least with one forward'

        # clipping still helps for predict noise objective
        # much like original ddpm paper trick

        maybe_clip = (lambda t: t.clamp_(*self.clip_values)) if self.clip_during_sampling else identity

        maybe_clip_flow = (lambda t: t.clamp_(*self.clip_flow_values)) if self.clip_flow_during_sampling else identity

        # ode step function

        def ode_fn(t, x):
            x = maybe_clip(x)

            _, output = self.predict_flow(model, x, times = t, **model_kwargs)

            flow = output

            if self.mean_variance_net:
                mean, std = output

                flow = torch.normal(mean, std * temperature)

            # maybe reference image guidance - eq 9

            if (
                exists(ref_image) and
                (t < ref_image_max_time_guide)
            ):
                pred_image = x + flow * (1. - t)
                delta_flow = (ref_image - pred_image) / (1. - t)
                flow = flow + delta_flow * ref_image_guide_strength

            # maybe clip

            flow = maybe_clip_flow(flow)

            return flow

        # start with random gaussian noise or image

        init = image if reverse else default(noise, torch.randn((batch_size, *data_shape), device = self.device))
        normalize_fn = self.normalizer.normalize if exists(self.normalizer) else self.data_normalize_fn
        unnormalize_fn = self.normalizer.denormalize if exists(self.normalizer) else self.data_unnormalize_fn
        init = normalize_fn(init) if reverse else init

        # time steps

        times = torch.linspace(0., 1., steps, device = self.device)

        if reverse:
            times = times.flip(0)

        # ode

        trajectory = odeint(ode_fn, init, times, **self.odeint_kwargs)

        sampled_data = trajectory[-1]

        self.train(was_training)

        # reverse sampling returns a normalized latent, forward sampling returns data

        return sampled_data if reverse else unnormalize_fn(sampled_data)

    def forward(
        self,
        data,
        noise: Tensor | None = None,
        times: Tensor | None = None,
        loss_weight: Tensor | None = None,
        return_loss_breakdown = False,
        **model_kwargs
    ):
        batch, *data_shape = data.shape

        data = self.normalizer(data) if exists(self.normalizer) else self.data_normalize_fn(data)

        self.data_shape = default(self.data_shape, data_shape)

        # x0 - gaussian noise, x1 - data

        noise = default(noise, torch.randn_like(data))

        # maybe immiscible flow

        if self.immiscible:
            cost = torch.cdist(data.flatten(1), noise.flatten(1))
            _, reorder_indices = linear_sum_assignment(cost.cpu())
            noise = noise[from_numpy(reorder_indices).to(cost.device)]

        # times, and times with dimension padding on right

        times = default(times, self.sample_times(batch, device = self.device))

        padded_times = append_dims(times, data.ndim - 1)

        # time needs to be from [0, 1 - delta_time] if using consistency loss

        if self.use_consistency:
            padded_times *= 1. - self.consistency_delta_time

        def get_noised_and_flows(model, t):

            # maybe noise schedule

            t = self.noise_schedule(t)

            # Algorithm 2 in paper
            # linear interpolation of noise with data using random times
            # x1 * t + x0 * (1 - t) - so from noise (time = 0) to data (time = 1.)

            noised = noise.lerp(data, t) # noise -> data from 0. to 1.

            # the model predicts the flow from the noised data

            flow = data - noise

            model_output, pred_flow = self.predict_flow(model, noised, times = t, **model_kwargs)

            # predicted data will be the noised xt + flow * (1. - t)

            if self.mean_variance_net:
                mean, std = pred_flow
                new_mean = noised + mean * (1. - t)
                new_std = std * (1. - t)
                pred_data = ((new_mean, new_std))
            else:
                pred_data = noised + pred_flow * (1. - t)

            return model_output, flow, pred_flow, pred_data

        # getting flow and pred flow for main model

        output, flow, pred_flow, pred_data = get_noised_and_flows(self.model, padded_times)

        # if using consistency loss, also need the ema model predicted flow

        if self.use_consistency:
            delta_t = self.consistency_delta_time

            with torch.no_grad():
                self.ema_model.eval()
                ema_output, ema_flow, ema_pred_flow, ema_pred_data = get_noised_and_flows(self.ema_model, padded_times + delta_t)

        # determine target, depending on objective

        if self.predict == 'flow':
            pred = output
            target = flow
        elif self.predict == 'noise':
            pred = output
            target = noise
        elif self.predict == 'clean':
            pred, target = (pred_flow, flow) if self.clean_loss_in_flow_space else (output, data)
        else:
            raise ValueError(f'unknown objective {self.predict}')

        # losses

        if exists(loss_weight):
            main_loss = (self.loss_fn(pred, target, reduction = 'none', pred_data = pred_data, times = times, data = data) * loss_weight).mean()
        else:
            main_loss = self.loss_fn(pred, target, pred_data = pred_data, times = times, data = data)

        consistency_loss = data_match_loss = velocity_match_loss = 0.

        if self.use_consistency:
            # consistency losses from consistency fm paper - eq (6) in https://arxiv.org/html/2407.02398v1

            data_match_loss = F.mse_loss(pred_data, ema_pred_data)
            velocity_match_loss = F.mse_loss(pred_flow, ema_pred_flow)

            consistency_loss = data_match_loss + velocity_match_loss * self.consistency_velocity_match_alpha

        # total loss

        total_loss = main_loss + consistency_loss * self.consistency_loss_weight

        if not return_loss_breakdown:
            return total_loss

        # loss breakdown

        return total_loss, LossBreakdown(total_loss, main_loss, data_match_loss, velocity_match_loss)

# unet

from functools import partial

def cast_tuple(t, length = 1):
    return t if isinstance(t, tuple) else ((t,) * length)

def divisible_by(num, den):
    return (num % den) == 0

def Upsample(dim, dim_out = None):
    return nn.Sequential(
        nn.Upsample(scale_factor = 2, mode = 'nearest'),
        nn.Conv2d(dim, default(dim_out, dim), 3, padding = 1)
    )

def Downsample(dim, dim_out = None):
    return nn.Sequential(
        Rearrange('b c (h p1) (w p2) -> b (c p1 p2) h w', p1 = 2, p2 = 2),
        nn.Conv2d(dim * 4, default(dim_out, dim), 1)
    )

class RMSNorm(Module):
    def __init__(self, dim, has_scale = True):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.zeros(dim, 1, 1)) if has_scale else 0

    def forward(self, x):
        return F.normalize(x, dim = 1) * (self.gamma + 1) * self.scale

# sinusoidal positional embeds

class SinusoidalPosEmb(Module):
    def __init__(self, dim, theta = 10000):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(self.theta) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = einx.multiply('i, j -> i j', x, emb)
        emb = cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class RandomOrLearnedSinusoidalPosEmb(Module):
    def __init__(self, dim, is_random = False):
        super().__init__()
        assert divisible_by(dim, 2)
        half_dim = dim // 2
        self.weights = nn.Parameter(torch.randn(half_dim), requires_grad = not is_random)

    def forward(self, x):
        x = rearrange(x, 'b -> b 1')
        freqs = x * rearrange(self.weights, 'd -> 1 d') * 2 * math.pi
        fouriered = cat((freqs.sin(), freqs.cos()), dim = -1)
        fouriered = cat((x, fouriered), dim = -1)
        return fouriered

class Residual(Module):
    def __init__(
        self,
        branch: Module,
        residual_transform: Module | None = None
    ):
        super().__init__()
        self.branch = branch
        self.residual_transform = default(residual_transform, nn.Identity())

    def forward(self, x, *args, **kwargs):
        return self.branch(x, *args, **kwargs) + self.residual_transform(x)

class Block(Module):
    def __init__(self, dim, dim_out, dropout = 0., accept_cond = False):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim_out, 3, padding = 1)
        self.norm = RMSNorm(dim_out, has_scale = not accept_cond)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, scale_shift = None):
        x = x.contiguous()
        x = self.proj(x)
        x = self.norm(x)

        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        x = self.act(x)
        return self.dropout(x)

class ResnetBlock(Module):
    def __init__(self, dim, dim_out, *, time_emb_dim = None, dropout = 0.):
        super().__init__()
        has_time_cond = exists(time_emb_dim)

        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, dim_out * 2)
        ) if has_time_cond else None

        self.block1 = Block(dim, dim_out, dropout = dropout, accept_cond = has_time_cond)
        self.block2 = Block(dim_out, dim_out, accept_cond = has_time_cond)

    def forward(self, x, time_emb = None):

        scale_shift = None
        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb)
            time_emb = rearrange(time_emb, 'b c -> b c 1 1')
            scale_shift = time_emb.chunk(2, dim = 1)

        h = self.block1(x, scale_shift = scale_shift)

        h = self.block2(h)

        return h

class LinearAttention(Module):
    def __init__(
        self,
        dim,
        heads = 4,
        dim_head = 32,
        num_mem_kv = 4
    ):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads

        self.norm = RMSNorm(dim)

        self.mem_kv = nn.Parameter(torch.randn(2, heads, dim_head, num_mem_kv))
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias = False)

        self.to_out = nn.Sequential(
            nn.Conv2d(hidden_dim, dim, 1),
            RMSNorm(dim)
        )

    def forward(self, x):
        b, c, h, w = x.shape

        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim = 1)
        q, k, v = tuple(rearrange(t, 'b (h c) x y -> b h c (x y)', h = self.heads) for t in qkv)

        mk, mv = tuple(repeat(t, 'h c n -> b h c n', b = b) for t in self.mem_kv)
        k, v = map(partial(cat, dim = -1), ((mk, k), (mv, v)))

        q = q.softmax(dim = -2)
        k = k.softmax(dim = -1)

        q = q * self.scale

        context = einsum(k, v, 'b h d n, b h e n -> b h d e')

        out = einsum(context, q, 'b h d e, b h d n -> b h e n')
        out = rearrange(out, 'b h c (x y) -> b (h c) x y', h = self.heads, x = h, y = w)
        return self.to_out(out)

class Attention(Module):
    def __init__(
        self,
        dim,
        heads = 4,
        dim_head = 32,
        num_mem_kv = 4,
        flash = False
    ):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads

        self.norm = RMSNorm(dim)

        self.mem_kv = nn.Parameter(torch.randn(2, heads, num_mem_kv, dim_head))
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias = False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1, bias = False)

    def forward(self, x):
        b, c, h, w = x.shape

        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim = 1)
        q, k, v = map(lambda t: rearrange(t, 'b (h c) x y -> b h (x y) c', h = self.heads), qkv)

        mk, mv = map(lambda t: repeat(t, 'h n d -> b h n d', b = b), self.mem_kv)
        k, v = map(partial(cat, dim = -2), ((mk, k), (mv, v)))

        q = q * self.scale
        sim = einsum(q, k, 'b h i d, b h j d -> b h i j')

        attn = sim.softmax(dim = -1)
        out = einsum(attn, v, 'b h i j, b h j d -> b h i d')

        out = rearrange(out, 'b h (x y) d -> b (h d) x y', x = h, y = w)
        return self.to_out(out)

# model

class Unet(Module):
    def __init__(
        self,
        dim,
        init_dim = None,
        out_dim = None,
        dim_mults: tuple[int, ...] = (1, 2, 4, 8),
        channels = 3,
        mean_variance_net = False,
        learned_sinusoidal_cond = False,
        random_fourier_features = False,
        learned_sinusoidal_dim = 16,
        sinusoidal_pos_emb_theta = 10000,
        dropout = 0.,
        attn_dim_head = 32,
        attn_heads = 4,
        full_attn = None,    # defaults to full attention only for inner most layer
        flash_attn = False,
        accept_cond = False,
        dim_cond = None,
        has_image_cond = False,
        accept_time = True,
        accept_dest_time = False,
        action_embedder: Module | None = None,
        num_outputs = 1,
        dim_proj_out_from_inner: int | None = None,
        xattnres_heads = 1,
        xattnres_pooling = 'max',
        xattnres_dim_lora: int | None = 8,
        xattnres_kwargs: dict | None = None
    ):
        super().__init__()

        # determine dimensions

        self.channels = channels

        init_dim = default(init_dim, dim)

        # maybe conditioning image

        self.has_image_cond = has_image_cond
        dim_input = channels * (2 if has_image_cond else 1)

        # initial conv

        self.init_conv = nn.Conv2d(dim_input, init_dim, 7, padding = 3)

        # dimensions across unet

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        # time embeddings

        time_dim = dim * 4
        self.accept_time = accept_time
        self.time_mlp = None

        self.action_embedder = action_embedder

        if accept_time:
            self.random_or_learned_sinusoidal_cond = learned_sinusoidal_cond or random_fourier_features

            if self.random_or_learned_sinusoidal_cond:
                sinu_pos_emb = RandomOrLearnedSinusoidalPosEmb(learned_sinusoidal_dim, random_fourier_features)
                fourier_dim = learned_sinusoidal_dim + 1
            else:
                sinu_pos_emb = SinusoidalPosEmb(dim, theta = sinusoidal_pos_emb_theta)
                fourier_dim = dim

            self.time_mlp = nn.Sequential(
                sinu_pos_emb,
                nn.Linear(fourier_dim, time_dim),
                nn.GELU(),
                nn.Linear(time_dim, time_dim)
            )

        # destination time encoding - for a variety of newer consistency research related work

        self.dest_time_mlp = None
        if accept_dest_time:
            self.dest_time_mlp = deepcopy(self.time_mlp)

        # additional cond mlp

        self.cond_mlp = None
        if accept_cond:
            assert exists(dim_cond), f'`dim_cond` must be set on init'
            first_dim = dim if dim_cond == 1 else dim_cond

            self.cond_mlp = nn.Sequential(
                SinusoidalPosEmb(dim, theta = sinusoidal_pos_emb_theta) if dim_cond == 1 else nn.Identity(),
                nn.Linear(first_dim, time_dim),
                nn.GELU(),
                nn.Linear(time_dim, time_dim)
            )

        # attention

        if not full_attn:
            full_attn = (*((False,) * (len(dim_mults) - 1)), True)

        num_stages = len(dim_mults)
        full_attn  = cast_tuple(full_attn, num_stages)
        attn_heads = cast_tuple(attn_heads, num_stages)
        attn_dim_head = cast_tuple(attn_dim_head, num_stages)

        assert len(full_attn) == len(dim_mults)

        # prepare blocks

        FullAttention = partial(Attention, flash = flash_attn)
        resnet_block = partial(ResnetBlock, time_emb_dim = time_dim if accept_time else None, dropout = dropout)
        res_conv = partial(nn.Conv2d, kernel_size = 1, bias = False)

        # attention residuals (xattnres)

        self.down_xattnres = ModuleList([])
        self.up_xattnres = ModuleList([])

        history_dims = []

        def create_xattnres(dim, append_to: ModuleList | None = None):
            attn_res = XAttnRes(
                dim,
                dim_ins = tuple(history_dims),
                heads = xattnres_heads,
                pooling = xattnres_pooling,
                dim_lora = xattnres_dim_lora,
                **default(xattnres_kwargs, {})
            )

            history_dims.append(dim)

            if exists(append_to):
                append_to.append(attn_res)

            return attn_res

        # layers

        self.downs = ModuleList([])
        num_resolutions = len(in_out)

        for ind, ((dim_in, dim_out), layer_full_attn, layer_attn_heads, layer_attn_dim_head) in enumerate(zip(in_out, full_attn, attn_heads, attn_dim_head)):
            is_last = ind >= (num_resolutions - 1)

            attn_klass = FullAttention if layer_full_attn else LinearAttention

            create_xattnres(dim_in, append_to = self.down_xattnres)

            self.downs.append(ModuleList([
                Residual(branch = resnet_block(dim_in, dim_in)),
                Residual(branch = resnet_block(dim_in, dim_in)),
                Residual(branch = attn_klass(dim_in, dim_head = layer_attn_dim_head, heads = layer_attn_heads)),
                Downsample(dim_in, dim_out) if not is_last else nn.Conv2d(dim_in, dim_out, 3, padding = 1)
            ]))

        mid_dim = dims[-1]

        self.mid_xattnres = create_xattnres(mid_dim)

        self.mid_block1 = Residual(branch = resnet_block(mid_dim, mid_dim))
        self.mid_attn = Residual(branch = FullAttention(mid_dim, heads = attn_heads[-1], dim_head = attn_dim_head[-1]))
        self.mid_block2 = Residual(branch = resnet_block(mid_dim, mid_dim))

        self.dim_proj_out_from_inner = dim_proj_out_from_inner
        if exists(dim_proj_out_from_inner):
            self.to_inner_proj = nn.Sequential(
                nn.SiLU(),
                nn.Linear(mid_dim, dim_proj_out_from_inner)
            )

        self.ups = ModuleList([])

        for ind, ((dim_in, dim_out), layer_full_attn, layer_attn_heads, layer_attn_dim_head) in enumerate(zip(*map(reversed, (in_out, full_attn, attn_heads, attn_dim_head)))):
            is_last = ind == (len(in_out) - 1)

            attn_klass = FullAttention if layer_full_attn else LinearAttention

            create_xattnres(dim_out, append_to = self.up_xattnres)

            self.ups.append(ModuleList([
                Residual(branch = resnet_block(dim_out, dim_out)),
                Residual(branch = resnet_block(dim_out, dim_out)),
                Residual(branch = attn_klass(dim_out, dim_head = layer_attn_dim_head, heads = layer_attn_heads)),
                Upsample(dim_out, dim_in) if not is_last else nn.Conv2d(dim_out, dim_in, 3, padding = 1)
            ]))

        self.mean_variance_net = mean_variance_net

        default_out_dim = channels * (1 if not mean_variance_net else 2)
        self.out_dim = default(out_dim, default_out_dim)

        self.final_res_block = Residual(branch = resnet_block(init_dim * 2, init_dim), residual_transform = res_conv(init_dim * 2, init_dim))

        # handle output
        # can predict multiple output, for testing multiple objectives

        self.num_outputs = num_outputs
        self.final_conv = nn.Conv2d(init_dim, self.out_dim * num_outputs, 1)

    @property
    def downsample_factor(self):
        return 2 ** (len(self.downs) - 1)

    def forward(self, x, times = None, s = None, cond = None, image_cond = None, action = None):
        assert all([divisible_by(d, self.downsample_factor) for d in x.shape[-2:]]), f'your input dimensions {x.shape[-2:]} need to be divisible by {self.downsample_factor}, given the unet'

        if self.has_image_cond:
            assert exists(image_cond)
            x = cat((x, image_cond), dim = 1)

        x = self.init_conv(x)

        r = x.clone()

        assert not (exists(times) and not self.accept_time), 'time cannot be passed into Unet when `accept_time` is set to False'

        t = self.time_mlp(times) if exists(self.time_mlp) and exists(times) else None

        # maybe additional time cond

        if exists(s):
            assert exists(self.dest_time_mlp)
            s = self.dest_time_mlp(s)
            t = t + s

        # maybe additional cond

        assert not (exists(cond) ^ exists(self.cond_mlp))

        if exists(cond):
            assert exists(self.cond_mlp), f'`accept_cond` and `dim_cond` must be set on init for `Unet`'
            c = self.cond_mlp(cond)
            t = t + c

        # maybe additional action

        if exists(action):
            assert exists(self.action_embedder)
            action_emb = self.action_embedder(action)
            t = t + action_emb

        history = []

        for ind, (block1, block2, attn, downsample) in enumerate(self.downs):
            x = self.down_xattnres[ind](x, history)

            x = block1(x, t)
            x = block2(x, t)
            x = attn(x)

            history.append(x)

            x = downsample(x)

        x = self.mid_xattnres(x, history)

        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        history.append(x)

        inner_x = x

        for ind, (block1, block2, attn, upsample) in enumerate(self.ups):
            x = self.up_xattnres[ind](x, history)

            x = block1(x, t)
            x = block2(x, t)
            x = attn(x)

            history.append(x)

            x = upsample(x)

        x = cat((x, r), dim = 1)

        x = self.final_res_block(x, t)

        out = self.final_conv(x)

        # handle output - perhaps probabilistic

        multi_output = self.num_outputs > 1

        if multi_output:
            out = rearrange(out, 'b (outputs c) ... -> (b outputs) c ...', outputs = self.num_outputs)

        if self.mean_variance_net:

            mean, log_var = rearrange(out, 'b (c mean_log_var) h w -> mean_log_var b c h w', mean_log_var = 2)

            std = (0.5 * log_var).exp()

            out = stack((mean, std))

        if multi_output:
            out = rearrange(out, '(b outputs) ... -> b outputs ...', outputs = self.num_outputs)

        if not exists(self.dim_proj_out_from_inner):
            return out

        inner_x = reduce(inner_x, 'b d ... -> b d', 'mean')
        inner_proj_out = self.to_inner_proj(inner_x)

        return out, inner_proj_out

# dataset classes

from pathlib import Path
from shutil import rmtree

from torch.utils.data import Dataset
import torchvision.transforms as T

from PIL import Image

class ImageDataset(Dataset):
    def __init__(
        self,
        folder: str | Path,
        image_size: int,
        exts: list[str] = ['jpg', 'jpeg', 'png', 'tiff'],
        augment_horizontal_flip = False,
        convert_image_to = None
    ):
        super().__init__()
        if isinstance(folder, str):
            folder = Path(folder)

        assert folder.is_dir()

        self.folder = folder
        self.image_size = image_size

        self.paths = [p for ext in exts for p in folder.glob(f'**/*.{ext}')]

        def convert_image_to_fn(img_type, image):
            if image.mode == img_type:
                return image

            return image.convert(img_type)

        maybe_convert_fn = partial(convert_image_to_fn, convert_image_to) if exists(convert_image_to) else nn.Identity()

        self.transform = T.Compose([
            T.Lambda(maybe_convert_fn),
            T.Resize(image_size),
            T.RandomHorizontalFlip() if augment_horizontal_flip else nn.Identity(),
            T.CenterCrop(image_size),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        img = Image.open(path)
        return self.transform(img)

# trainer

from torch.optim import Adam
from accelerate import Accelerator
from torch.utils.data import DataLoader
from ema_pytorch import EMA

def cycle(dl):
    while True:
        for batch in dl:
            yield batch

class Trainer(Module):
    def __init__(
        self,
        rectified_flow: dict | RectifiedFlow | NanoFlow | SelfFlow,
        *,
        dataset: dict | Dataset,
        num_train_steps = 70_000,
        learning_rate = 3e-4,
        batch_size = 16,
        num_workers = 0,
        checkpoints_folder: str = './checkpoints',
        results_folder: str = './results',
        save_results_every: int = 100,
        checkpoint_every: int = 1000,
        sample_temperature: float = 1.,
        num_samples: int = 16,
        sample_kwargs: dict = dict(),
        adam_kwargs: dict = dict(),
        accelerate_kwargs: dict = dict(),
        ema_kwargs: dict = dict(),
        use_ema = True,
        grad_accum_every = 1,
        max_grad_norm = 0.5,
        clear_results_folder = False,
        freeze_normalizer_after_steps: int | None = None,
        save_sample_fn: Callable | None = None
    ):
        super().__init__()

        if grad_accum_every > 1:
            accelerate_kwargs.update(gradient_accumulation_steps = grad_accum_every)

        self.accelerator = Accelerator(**accelerate_kwargs)
        self.grad_accum_every = grad_accum_every

        if isinstance(dataset, dict):
            dataset = ImageDataset(**dataset)

        if isinstance(rectified_flow, dict):
            rectified_flow = RectifiedFlow(**rectified_flow)

        self.model = rectified_flow

        # determine whether to keep track of EMA (if not using consistency FM or self-flow)
        # which will determine which model to use for sampling

        use_ema &= not getattr(self.model, 'use_consistency', False)
        use_ema &= not isinstance(self.model, SelfFlow)

        self.use_ema = use_ema
        self.ema_model = None

        if self.is_main and use_ema:
            self.ema_model = EMA(
                self.model,
                forward_method_names = ('sample',),
                **ema_kwargs
            )

            # running stats are preprocessing state, not model weights - share them with the ema model

            normalizer = getattr(rectified_flow, 'normalizer', None)

            if exists(normalizer) and exists(self.ema_model.ema_model):
                self.ema_model.ema_model.normalizer = normalizer

            self.ema_model.to(self.accelerator.device)

        # optimizer, dataloader, and all that

        self.optimizer = Adam(rectified_flow.parameters(), lr = learning_rate, **adam_kwargs)
        self.dl = DataLoader(dataset, batch_size = batch_size, shuffle = True, drop_last = True, num_workers = num_workers, pin_memory = num_workers > 0, persistent_workers = num_workers > 0)

        self.model, self.optimizer, self.dl = self.accelerator.prepare(self.model, self.optimizer, self.dl)

        self.num_train_steps = num_train_steps

        self.return_loss_breakdown = isinstance(rectified_flow, (RectifiedFlow, SelfFlow))

        # folders

        self.checkpoints_folder = Path(checkpoints_folder)
        self.results_folder = Path(results_folder)

        if self.is_main and clear_results_folder and self.results_folder.exists():
            rmtree(str(self.results_folder))

        self.checkpoints_folder.mkdir(exist_ok = True, parents = True)
        self.results_folder.mkdir(exist_ok = True, parents = True)

        self.checkpoint_every = checkpoint_every
        self.save_results_every = save_results_every
        self.sample_temperature = sample_temperature

        self.num_sample_rows = int(math.sqrt(num_samples))
        assert (self.num_sample_rows ** 2) == num_samples, f'{num_samples} must be a square'
        self.num_samples = num_samples

        self.sample_kwargs = sample_kwargs

        assert self.checkpoints_folder.is_dir()
        assert self.results_folder.is_dir()

        self.max_grad_norm = max_grad_norm
        self.freeze_normalizer_after_steps = freeze_normalizer_after_steps
        self.save_sample_fn = save_sample_fn

    @property
    def is_main(self):
        return self.accelerator.is_main_process

    def maybe_freeze_normalizer(self, model, step):
        if not exists(self.freeze_normalizer_after_steps) or step < self.freeze_normalizer_after_steps:
            return

        normalizer = getattr(model, 'normalizer', None)

        if exists(normalizer):
            normalizer.freeze()

    def save(self, path):
        if not self.is_main:
            return

        unwrapped_model = self.accelerator.unwrap_model(self.model)

        ema_state = None

        if exists(self.ema_model):
            ema_state = self.ema_model.state_dict()

        elif hasattr(unwrapped_model, 'ema_model') and unwrapped_model.ema_model is not None:
            ema_state = unwrapped_model.ema_model.state_dict()

        save_package = dict(
            model = unwrapped_model.state_dict(),
            ema_model = ema_state,
            optimizer = self.optimizer.state_dict(),
        )

        torch.save(save_package, str(self.checkpoints_folder / path))

    def load(self, path):
        if not self.is_main:
            return

        load_package = torch.load(self.checkpoints_folder / path)

        self.model.load_state_dict(load_package["model"])

        # load ema

        ema_state = load_package["ema_model"]

        if exists(ema_state):
            if exists(self.ema_model):
                self.ema_model.load_state_dict(ema_state)

            elif exists(getattr(self.model, 'ema_model', None)):
                self.model.ema_model.load_state_dict(ema_state)

        self.optimizer.load_state_dict(load_package["optimizer"])

    def log(self, *args, **kwargs):
        return self.accelerator.log(*args, **kwargs)

    def log_images(self, *args, **kwargs):
        return self.accelerator.log(*args, **kwargs)

    def sample(self, fname):
        eval_model = default(self.ema_model, self.model)

        dl = cycle(self.dl)
        mock_data = next(dl)

        additional_sample_kwargs = self.sample_kwargs.copy()

        # for conditioning
        if isinstance(mock_data, (tuple, list)):
            actual_image, label = mock_data[0], mock_data[1]
            data_shape = actual_image.shape[1:]
            cond = label[:self.num_samples]
            if cond.shape[0] < self.num_samples:
                reps = math.ceil(self.num_samples / cond.shape[0])
                cond = cond.repeat(reps, *([1] * (cond.ndim - 1)))[:self.num_samples]
            additional_sample_kwargs['cond'] = rearrange(cond, 'b 1 -> b') if cond.ndim == 2 and cond.shape[1] == 1 else cond
        else:
            data_shape = mock_data.shape[1:]

        if isinstance(eval_model.model, RectifiedFlow):
            additional_sample_kwargs.update(temperature = self.sample_temperature)

        with torch.no_grad():
            sampled = eval_model.sample(
                batch_size = self.num_samples,
                data_shape = data_shape,
                **additional_sample_kwargs
            )

        sampled.clamp_(0., 1.)

        if exists(self.save_sample_fn):
            self.save_sample_fn(sampled, fname)
        else:
            sampled = rearrange(sampled, '(row col) c h w -> c (row h) (col w)', row = self.num_sample_rows)
            save_image(sampled, str(fname))
        return sampled

    def forward(self):

        if self.is_main:
            self.accelerator.print(f'saving results to {str(self.results_folder)}')

        dl = cycle(self.dl)

        for ind in range(self.num_train_steps):
            step = ind + 1

            self.model.train()

            with self.accelerator.accumulate(self.model):
                data = next(dl)

                if self.return_loss_breakdown:
                    loss, loss_breakdown = self.model(data, return_loss_breakdown = True)
                    self.log(loss_breakdown._asdict(), step = step)

                    breakdown_str = ' | '.join(f'{k}: {v.item() if is_tensor(v) else v:.3f}' for k, v in loss_breakdown._asdict().items())
                    self.accelerator.print(f'[{step}] {breakdown_str}')
                else:
                    loss = self.model(data)
                    self.accelerator.print(f'[{step}] loss: {loss.item():.3f}')

                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                self.optimizer.step()
                self.optimizer.zero_grad()

            unwrapped_model = self.accelerator.unwrap_model(self.model)

            self.maybe_freeze_normalizer(unwrapped_model, step)

            if hasattr(unwrapped_model, 'post_training_step_update'):
                unwrapped_model.post_training_step_update()

            if self.is_main and self.use_ema:
                self.ema_model.ema_model.data_shape = unwrapped_model.data_shape

                if self.accelerator.sync_gradients:
                    self.ema_model.update()

            self.accelerator.wait_for_everyone()

            if self.is_main:

                if divisible_by(step, self.save_results_every):

                    sampled = self.sample(fname = str(self.results_folder / f'results.{step}.png'))

                    self.log_images(sampled, step = step)

                if divisible_by(step, self.checkpoint_every):
                    self.save(f'checkpoint.{step}.pt')

            self.accelerator.wait_for_everyone()

        print('training complete')
