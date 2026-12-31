# /// script
# dependencies = [
#   "adam-atan2-pytorch",
#   "einops",
#   "einx",
#   "ema-pytorch",
#   "fire",
#   "gymnasium[box2d]",
#   "hl-gauss-pytorch",
#   "hyper-connections",
#   "mean-conc-beta",
#   "numpy",
#   "rectified-flow-pytorch",
#   "torch",
#   "torch-einops-utils",
#   "tqdm",
#   "x-ppo"
# ]
# ///

# Saied et al. - https://arxiv.org/abs/2610.40271

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import einx
import fire
import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from adam_atan2_pytorch.adopt_atan2 import AdoptAtan2
from einops import einsum, pack, rearrange, reduce, repeat
from ema_pytorch import EMA
from hl_gauss_pytorch import HLGaussLoss
from hyper_connections import HyperConnections
from mean_conc_beta import Beta
from rectified_flow_pytorch import DistReadoutWrapper, beta_init_prior_std, sample_antithetic_noise
from torch import cat, nn
from torch.distributions import Beta as TorchBeta, kl_divergence
from torch.nn import Module, ModuleList
from torch.utils.data import DataLoader, TensorDataset
from torch_einops_utils import batched_index_select, clamp, masked_mean, pack_with_inverse, z_score
from torch_einops_utils.device import module_device
from tqdm import tqdm
from x_ppo import calc_gae

# constants

DEFAULT_AWR_FLOW_WEIGHT = 0.1
DEFAULT_REFLOW_WEIGHT = 0.04
DEFAULT_ANALYTICAL_MIN_STD = 0.08
DEFAULT_LEARNED_MIN_STD = 1e-2
DEFAULT_ANALYTICAL_MAX_CONC = 100.
DEFAULT_LEARNED_MAX_CONC = 200.
DEFAULT_BC_CRITIC_WARMUP_UPDATES = 2

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def divisible_by(num, den):
    return (num % den) == 0

def cycle_dl(dl):
    while True:
        yield from dl

def make_env_kwargs(env_name: str) -> dict:
    return dict(continuous = True) if ('lunar' in env_name.lower() or 'continuous' in env_name.lower()) else dict()

def weighted_loss(loss, *, weights = None, eps = 1e-8):
    if not exists(weights):
        return loss.mean()
    w = weights.to(loss.dtype)
    return einsum(loss, w, 'b, b ->') / w.sum().clamp(min = eps)

# SimBa - https://arxiv.org/abs/2410.09754

class ReluSquared(Module):
    def forward(self, x):
        return F.relu(x).square()

class SimBa(Module):
    def __init__(self, dim, dim_hidden = None, depth = 3, expansion_factor = 2, num_residual_streams = 4):
        super().__init__()
        dim_hidden = default(dim_hidden, dim * expansion_factor)
        dim_inner = dim_hidden * expansion_factor

        self.proj_in = nn.Linear(dim, dim_hidden)
        init_hc, self.expand_stream, self.reduce_stream = HyperConnections.get_init_and_expand_reduce_stream_functions(
            1, num_fracs = num_residual_streams, disable = num_residual_streams == 1
        )
        self.layers = ModuleList([
            init_hc(
                dim = dim_hidden,
                layer_index = ind,
                branch = nn.Sequential(
                    nn.RMSNorm(dim_hidden),
                    nn.Linear(dim_hidden, dim_inner),
                    ReluSquared(),
                    nn.Linear(dim_inner, dim_hidden),
                )
            )
            for ind in range(depth)
        ])
        self.final_norm = nn.RMSNorm(dim_hidden)

    def forward(self, x):
        x, unpack_batch = pack_with_inverse(x, '* d')
        x = self.expand_stream(self.proj_in(x))
        for layer in self.layers:
            x = layer(x)
        return unpack_batch(self.final_norm(self.reduce_stream(x)))

# networks

class RandomFourierEmbed(Module):
    def __init__(self, dim):
        super().__init__()
        assert divisible_by(dim, 2)
        self.register_buffer('weights', torch.randn(dim // 2))

    def forward(self, x):
        freqs = einx.multiply('b, d -> b d', x, self.weights) * 2 * torch.pi
        embed, _ = pack((x, freqs.sin(), freqs.cos()), 'b *')
        return embed

class FlowActor(Module):
    def __init__(
        self,
        state_dim,
        hidden_dim,
        num_actions,
        *,
        flow_type: Literal['clean', 'velocity', 'beta'] = 'clean',
        bounds = (-1., 1.),
        init_std: float | torch.Tensor = 0.6,
        init_conc = 2.,
        unimodal = True,
        dim_time = 16,
        mlp_depth = 3,
        hidden_mult = 2,
        init_weight_std = 0.01,
    ):
        super().__init__()
        assert flow_type in ('clean', 'velocity', 'beta')
        self.flow_type = flow_type
        self.num_actions = num_actions
        dim_hidden = hidden_dim * hidden_mult

        low, high = (torch.as_tensor(b, dtype = torch.float32) for b in bounds)
        self.register_buffer('prior_center', 0.5 * (low + high), persistent = False)
        self.register_buffer('init_std_sq', torch.as_tensor(init_std, dtype = torch.float32).square(), persistent = False)

        self.to_time_emb = nn.Sequential(RandomFourierEmbed(dim_time), nn.Linear(dim_time + 1, dim_time), nn.SiLU())
        self.net = SimBa(state_dim + dim_time + num_actions, dim_hidden = dim_hidden, depth = mlp_depth)

        out_dim = num_actions * 2 if flow_type == 'beta' else num_actions
        self.to_out = nn.Linear(dim_hidden, out_dim)
        nn.init.normal_(self.to_out.weight, std = init_weight_std)
        nn.init.zeros_(self.to_out.bias)

        beta_bounds = torch.stack((low, high), dim = -1) if low.ndim > 0 else bounds
        self.beta = Beta(bounds = beta_bounds, init_conc = init_conc, unimodal = unimodal) if flow_type == 'beta' else None

    def forward(self, noised_actions, *, state, time):
        hidden = self.net(cat((noised_actions, state, self.to_time_emb(time)), dim = -1))
        out = self.to_out(hidden)

        if self.flow_type == 'beta':
            return self.beta(rearrange(out, 'b (a d) -> b a d', d = 2))

        # exact Bayes-optimal prior skip for N(center, diag(init_std^2)):
        # clean:    center + (t * s2 / denom) * (x_t - t * center)
        # velocity: center + ((t * s2 - (1 - t)) / denom) * (x_t - t * center)
        t = rearrange(time, 'b -> b 1')
        s2 = self.init_std_sq
        center = self.prior_center
        denom = (1. - t).square() + t.square() * s2
        prior_coeff = (t * s2) / denom if self.flow_type == 'clean' else (t * s2 - (1. - t)) / denom
        return center + prior_coeff * (noised_actions - t * center) + out

class ActorFlow(Module):
    def __init__(
        self,
        model: FlowActor,
        *,
        max_time = 0.75,
        bounds = (-1., 1.),
        bc_reflow_weight = 0.5,
        eps = 1e-5,
        weight_eps = 1e-8,
    ):
        super().__init__()
        self.model = model
        self.flow_type = model.flow_type
        self.data_shape = (model.num_actions,)
        self.times_cond_kwarg = 'time'
        self.predict_clean = model.flow_type != 'velocity'
        self.max_time = max_time if self.predict_clean else 1.
        self.bc_reflow_weight = bc_reflow_weight
        self.eps = eps
        self.weight_eps = weight_eps

        low, high = bounds
        self.register_buffer('low', torch.as_tensor(low, dtype = torch.float32), persistent = False)
        self.register_buffer('high', torch.as_tensor(high, dtype = torch.float32), persistent = False)

    def _clamp_actions(self, x, margin = 0.):
        return torch.clamp(x, self.low.to(x) + margin, self.high.to(x) - margin)

    @torch.no_grad()
    def sample(self, steps = 4, batch_size = 1, noise = None, deterministic = False, **kwargs):
        device = module_device(self.model)
        if exists(noise):
            x = noise
        elif deterministic and self.flow_type != 'beta':
            x = torch.zeros((batch_size, *self.data_shape), device = device)
        else:
            x = torch.randn((batch_size, *self.data_shape), device = device)

        delta = 1. / steps
        for time in torch.arange(steps, device = device, dtype = x.dtype) / steps:
            out = self.model(x, time = repeat(time, '-> b', b = batch_size), **kwargs)
            if self.flow_type == 'beta':
                pred_clean = out.mean if deterministic else out.sample()
                vel = (pred_clean - x) / (1. - time).clamp(min = self.eps)
            elif self.predict_clean:
                vel = (out - x) / (1. - time).clamp(min = self.eps)
            else:
                vel = out
            x = x + delta * vel

        return self._clamp_actions(x, margin = self.eps if self.flow_type == 'beta' else 0.)

    def eval_beta_flow(self, action, *, noise = None, times = None, **kwargs):
        action = self._clamp_actions(action, margin = self.eps)
        batch, device = action.shape[0], action.device
        times = default(times, torch.rand(batch, device = device, dtype = action.dtype) * self.max_time)
        noise = default(noise, torch.randn_like(action))

        noised = noise.lerp(action, rearrange(times, 'b -> b 1'))
        dist = self.model(noised, time = times, **kwargs)
        return dist.log_prob(action), dist, F.mse_loss(dist.mean, action, reduction = 'none')

    def forward(self, action, *, noise = None, times = None, weights = None, **kwargs):
        if self.flow_type == 'beta':
            log_prob, _, reflow = self.eval_beta_flow(action, noise = noise, times = times, **kwargs)
            loss = -reduce(log_prob, 'b a -> b', 'mean') + self.bc_reflow_weight * reduce(reflow, 'b a -> b', 'mean')
            return weighted_loss(loss, weights = weights, eps = self.weight_eps)

        batch, device = action.shape[0], action.device
        times = default(times, torch.rand(batch, device = device, dtype = action.dtype) * self.max_time)
        noise = default(noise, torch.randn_like(action))

        noised = noise.lerp(action, rearrange(times, 'b -> b 1'))
        pred = self.model(noised, time = times, **kwargs)
        target = action if self.predict_clean else (action - noise)
        loss = reduce(F.mse_loss(pred, target, reduction = 'none'), 'b a -> b', 'mean')
        return weighted_loss(loss, weights = weights, eps = self.weight_eps)

class Critic(Module):
    def __init__(self, state_dim, num_actions, hidden_dim, dim_pred = 1, mlp_depth = 3):
        super().__init__()
        self.net = SimBa(state_dim + num_actions, dim_hidden = hidden_dim, depth = mlp_depth)
        self.value_head = nn.Linear(hidden_dim, dim_pred)

    def forward(self, x):
        return self.value_head(self.net(x))

# PPO / SPO surrogate

def compute_ppo_surrogate(
    log_prob,
    old_log_prob,
    advantages,
    *,
    eps_clip = 0.2,
    dual_clip = True,
    dual_clip_threshold = 3.,
    use_spo = False,
    log_ratio_clamp = 4.
):
    ratios = clamp(log_prob - old_log_prob, -log_ratio_clamp, log_ratio_clamp).exp()
    ppo_surr = torch.min(ratios * advantages, clamp(ratios, 1. - eps_clip, 1. + eps_clip) * advantages)

    surr = ppo_surr
    if use_spo:
        spo_surr = ratios * advantages - (ratios - 1.).square() * advantages.abs() / (2. * eps_clip)
        surr = torch.where(advantages > 0., ppo_surr, spo_surr)

    if dual_clip:
        surr = torch.where(advantages < 0., torch.max(surr, dual_clip_threshold * advantages), surr)

    return -surr

# agent

class HybridReadoutFPO(Module):
    def __init__(
        self,
        state_dim,
        num_actions,
        *,
        actor_hidden_dim = 32,
        critic_hidden_dim = 64,
        critic_mlp_depth = 3,
        critic_pred_num_bins = 250,
        epochs = 6,
        minibatch_size = 256,
        optimizer: Literal['adam', 'adopt'] = 'adam',
        lr = 1e-3,
        betas = (0.9, 0.99),
        cautious_factor = 0.1,
        lam = 0.95,
        gamma = 0.99,
        eps_clip = 0.2,
        dual_clip = True,
        dual_clip_threshold = 3.,
        use_spo = False,
        log_ratio_clamp = 4.,
        max_grad_norm = 1.,
        ema_decay = 0.9,
        ema_update_every = 1000,
        bounds = (-1., 1.),
        actor_flow_timesteps = 4,
        flow_type: Literal['clean', 'velocity', 'beta'] = 'clean',
        rollout_policy: Literal['readout', 'flow'] = 'readout',
        readout_dist: Literal['gaussian', 'beta'] = 'beta',
        analytical = True,
        lock_analytical_scale: bool | None = None,
        probe_time = 0.75,
        probe_delta: float | None = None,
        param_hidden_dim = 64,
        # gaussian readout knobs
        init_std = 0.6,
        min_std: float | None = None,
        max_std = 1.5,
        # mean-conc-beta readout knobs
        init_conc: float | None = None,
        min_conc = 0.,
        max_conc: float | None = None,
        beta_unimodal = True,
        oob_mean_weight = 0.05,
        awr_flow_weight: float | None = None,
        awr_temp = 1.,
        awr_adv_clip = 2.,
        awr_max_weight = 10.,
        fpo_weight: float | None = None,
        reflow_weight: float | None = None,
        readout_distill_weight = 1.,
        readout_entropy_coef = 0.001,
        flow_entropy_coef = 0.01,
        kl_threshold = 0.05,
        num_noise_monte_carlo = 8,
        xm_temperature: float | None = 0.5,
        bc_reg_weight = 0.,
        reward_range = (-300., 300.),
        save_path = './readout_fpo.pt',
    ):
        super().__init__()
        assert rollout_policy in ('readout', 'flow')
        assert readout_dist in ('gaussian', 'beta')
        assert actor_flow_timesteps >= 2
        assert not (flow_type != 'beta' and rollout_policy == 'flow'), 'rollout_policy="flow" requires flow_type="beta"'

        self.flow_type = flow_type
        self.rollout_policy = rollout_policy
        self.readout_dist = readout_dist
        # end-to-end implicit-diff through analytical Beta concentration lets PPO + entropy actively regulate exploration instead of letting AWR collapse concentration (Neon et al.)
        resolved_lock = default(lock_analytical_scale, readout_dist != 'beta')
        self.lock_analytical_scale = resolved_lock and analytical
        init_conc = default(init_conc, 2.5 if analytical else 4.)
        self.awr_flow_weight = default(awr_flow_weight, DEFAULT_AWR_FLOW_WEIGHT if rollout_policy == 'readout' else 0.)
        self.fpo_weight = default(fpo_weight, 0. if rollout_policy == 'readout' else 1.)
        self.reflow_weight = default(reflow_weight, 0. if rollout_policy == 'readout' else DEFAULT_REFLOW_WEIGHT)

        low, high = bounds
        self.register_buffer('action_low', torch.as_tensor(low, dtype = torch.float32), persistent = False)
        self.register_buffer('action_high', torch.as_tensor(high, dtype = torch.float32), persistent = False)

        # match the flow's Bayes-optimal prior skip to the target initial readout distribution
        prior_init_std = (
            beta_init_prior_std(init_conc, bounds = bounds, probe_time = probe_time, probe_delta = probe_delta, unimodal = beta_unimodal)
            if readout_dist == 'beta' else
            init_std
        )

        actor_net = FlowActor(state_dim, actor_hidden_dim, num_actions, flow_type = flow_type, bounds = bounds, init_std = prior_init_std)
        flow_actor = ActorFlow(actor_net, max_time = max(1. - 1. / actor_flow_timesteps, probe_time), bounds = bounds)

        resolved_min_std = default(min_std, DEFAULT_ANALYTICAL_MIN_STD if analytical else DEFAULT_LEARNED_MIN_STD)
        resolved_max_conc = default(max_conc, DEFAULT_ANALYTICAL_MAX_CONC if analytical else DEFAULT_LEARNED_MAX_CONC)
        self.actor = DistReadoutWrapper(
            flow_actor,
            dist_type = readout_dist,
            data_shape = (num_actions,),
            share_flow_mean = True,
            analytical = analytical,
            probe_time = probe_time,
            probe_delta = probe_delta,
            bounds = bounds,
            param_hidden_dim = param_hidden_dim,
            init_std = init_std,
            min_std = resolved_min_std,
            max_std = max_std,
            init_conc = init_conc,
            min_conc = min_conc,
            max_conc = resolved_max_conc,
            beta_unimodal = beta_unimodal,
        )

        self.critic = Critic(state_dim, num_actions, critic_hidden_dim, dim_pred = critic_pred_num_bins, mlp_depth = critic_mlp_depth)
        self.critic_hl_gauss = HLGaussLoss(min_value = reward_range[0], max_value = reward_range[1], num_bins = critic_pred_num_bins, clamp_to_range = True)

        ema_kwargs = dict(beta = ema_decay, include_online_model = False, update_model_with_ema_every = ema_update_every)
        self.ema_actor = EMA(self.actor, forward_method_names = ('sample', 'sample_dist', 'dist'), **ema_kwargs)
        self.ema_critic = EMA(self.critic, **ema_kwargs)
        self.ema_actor.eval()
        self.ema_critic.eval()

        opt_cls = torch.optim.Adam if optimizer == 'adam' else AdoptAtan2
        opt_kwargs = dict(lr = lr, betas = betas) if optimizer == 'adam' else dict(lr = lr, betas = betas, cautious_factor = cautious_factor)
        self.opt_actor = opt_cls(self.actor.parameters(), **opt_kwargs)
        self.opt_critic = opt_cls(self.critic.parameters(), **opt_kwargs)
        self.ema_actor.add_to_optimizer_post_step_hook(self.opt_actor)
        self.ema_critic.add_to_optimizer_post_step_hook(self.opt_critic)

        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.lam = lam
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.dual_clip = dual_clip
        self.dual_clip_threshold = dual_clip_threshold
        self.use_spo = use_spo
        self.log_ratio_clamp = log_ratio_clamp
        self.max_grad_norm = max_grad_norm
        self.actor_flow_timesteps = actor_flow_timesteps
        self.oob_mean_weight = oob_mean_weight
        self.awr_temp = awr_temp
        self.awr_adv_clip = awr_adv_clip
        self.awr_max_weight = awr_max_weight
        self.readout_distill_weight = readout_distill_weight
        self.readout_entropy_coef = readout_entropy_coef
        self.flow_entropy_coef = flow_entropy_coef
        self.kl_threshold = kl_threshold
        self.num_noise_monte_carlo = num_noise_monte_carlo
        self.xm_temperature = xm_temperature
        self.bc_reg_weight = bc_reg_weight
        self.save_path = Path(save_path)

    @property
    def device(self):
        return module_device(self)

    def save(self):
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'ema_actor': self.ema_actor.state_dict(),
            'ema_critic': self.ema_critic.state_dict(),
        }, str(self.save_path))

    def load(self):
        if not self.save_path.exists():
            return
        data = torch.load(str(self.save_path), weights_only = True)
        self.actor.load_state_dict(data['actor'])
        self.critic.load_state_dict(data['critic'])
        self.ema_actor.load_state_dict(data['ema_actor']) if 'ema_actor' in data else self.ema_actor.copy_params_from_model_to_ema()
        self.ema_critic.load_state_dict(data['ema_critic']) if 'ema_critic' in data else self.ema_critic.copy_params_from_model_to_ema()

    @torch.no_grad()
    def act(self, states, *, use_readout: bool | None = None, deterministic: bool = False):
        states, unpack_batch = pack_with_inverse(states, '* d')
        use_readout = default(use_readout, self.rollout_policy == 'readout')

        if use_readout:
            raw = self.ema_actor.sample_dist(state = states, deterministic = deterministic)
        else:
            raw = self.ema_actor.sample(steps = self.actor_flow_timesteps, batch_size = states.shape[0], state = states, deterministic = deterministic)

        return unpack_batch(torch.clamp(raw, self.action_low, self.action_high))

    def _clip_actor_grads(self):
        torch.nn.utils.clip_grad_norm_(self.actor.flow_model.parameters(), self.max_grad_norm)
        if exists(self.actor.readout_head):
            torch.nn.utils.clip_grad_norm_(self.actor.readout_head.parameters(), self.max_grad_norm)

    def learn_bc(self, bc_dataset: TensorDataset, *, steps = 500, batch_size = 128, log_every = 100):
        dl = cycle_dl(DataLoader(bc_dataset, batch_size = min(batch_size, len(bc_dataset)), shuffle = True))
        self.actor.train()

        for step in range(1, steps + 1):
            states, actions = (t.to(self.device) for t in next(dl))
            loss, bd = self.actor(actions, state = states, return_loss_breakdown = True)

            loss.backward()
            self._clip_actor_grads()
            self.opt_actor.step()
            self.opt_actor.zero_grad()

            if log_every > 0 and divisible_by(step, log_every):
                print(f'[BC step {step}/{steps}] flow_loss: {bd.flow_loss.item():.3f} | readout_loss: {bd.readout_loss.item():.3f}')

        self.ema_actor.copy_params_from_model_to_ema()
        self.opt_actor.state.clear()

    def _readout_rl_loss(self, states, actions, advs, old_r_lp, old_r_l, old_r_s):
        if self.rollout_policy == 'flow':
            if not exists(self.actor.readout_head) or self.readout_distill_weight <= 0.:
                zero = states.new_zeros(())
                return zero, zero, zero
            r_dist = self.actor.dist(state = states, detach_features = True)
            _, r_scale = self.actor.extract_params(r_dist)
            return self.readout_distill_weight * (-r_dist.log_prob(actions).mean()), states.new_zeros(()), r_scale.mean()

        r_dist = self.actor.dist(state = states, detach_features = False, fixed_scale = old_r_s if self.lock_analytical_scale else None)
        r_lp = reduce(r_dist.log_prob(actions), 'b a -> b', 'sum')
        _, r_scale = self.actor.extract_params(r_dist)

        with torch.no_grad():
            r_kl = reduce(kl_divergence(self.actor.build_dist(old_r_l, old_r_s), r_dist), 'b a -> b', 'sum')
            keep = ~(((advs * (r_lp - old_r_lp)) > 0.) & (r_kl > self.kl_threshold))

        r_surr = compute_ppo_surrogate(
            r_lp, old_r_lp, advs,
            eps_clip = self.eps_clip, dual_clip = self.dual_clip, dual_clip_threshold = self.dual_clip_threshold,
            use_spo = self.use_spo, log_ratio_clamp = self.log_ratio_clamp,
        )
        r_loss = masked_mean(r_surr, keep)

        if self.readout_entropy_coef > 0.:
            r_loss = r_loss - self.readout_entropy_coef * reduce(r_dist.entropy(), 'b a -> b', 'sum').mean()

        if self.oob_mean_weight > 0.:
            oob = reduce(self.actor.oob_mean_loss(r_dist), 'b a -> b', 'sum')
            r_loss = r_loss + self.oob_mean_weight * oob.mean()

        return r_loss, r_kl.mean(), r_scale.mean()

    @torch.no_grad()
    def _prepare_fpo_tensors(self, states, actions):
        batch, n_mc = actions.shape[0], self.num_noise_monte_carlo
        mc_noise, mc_times = sample_antithetic_noise(
            batch, n_mc, actions.shape[1:], device = actions.device, return_times = True, max_time = self.actor.flow_model.max_time
        )
        old_lp, old_dist, _ = self.actor.flow_model.eval_beta_flow(
            repeat(actions, 'b a -> (b n) a', n = n_mc),
            state = repeat(states, 'b d -> (b n) d', n = n_mc),
            noise = rearrange(mc_noise, 'b n a -> (b n) a'),
            times = rearrange(mc_times, 'b n -> (b n)'),
        )
        return [
            mc_times,
            mc_noise,
            rearrange(reduce(old_lp, 'bn a -> bn', 'sum'), '(b n) -> b n', n = n_mc),
            rearrange(old_dist.base_dist.concentration1, '(b n) a -> b n a', n = n_mc),
            rearrange(old_dist.base_dist.concentration0, '(b n) a -> b n a', n = n_mc),
        ]

    def _fpo_loss(self, states, actions, advs, times, noise, old_lp, old_c1, old_c0):
        batch, n_mc = states.shape[0], self.num_noise_monte_carlo
        exp_advs = repeat(advs, 'b -> (b n)', n = n_mc)
        flat_old_lp = rearrange(old_lp, 'b n -> (b n)')
        old_beta = TorchBeta(rearrange(old_c1, 'b n a -> (b n) a'), rearrange(old_c0, 'b n a -> (b n) a'))

        f_lp_dim, f_dist, reflow_dim = self.actor.flow_model.eval_beta_flow(
            repeat(actions, 'b a -> (b n) a', n = n_mc),
            state = repeat(states, 'b d -> (b n) d', n = n_mc),
            noise = rearrange(noise, 'b n a -> (b n) a'),
            times = rearrange(times, 'b n -> (b n)'),
        )
        f_lp = reduce(f_lp_dim, 'bn a -> bn', 'sum')
        total = states.new_zeros(())

        if self.fpo_weight > 0.:
            with torch.no_grad():
                step_kl = reduce(kl_divergence(old_beta, f_dist.base_dist), 'bn a -> bn', 'sum')
                keep = ~(((exp_advs * (f_lp - flat_old_lp)) > 0.) & (step_kl > self.kl_threshold))

            f_surr = compute_ppo_surrogate(
                f_lp, flat_old_lp, exp_advs,
                eps_clip = self.eps_clip, dual_clip = self.dual_clip, dual_clip_threshold = self.dual_clip_threshold,
                use_spo = self.use_spo, log_ratio_clamp = self.log_ratio_clamp,
            ).masked_fill(~keep, 0.)

            if self.flow_entropy_coef > 0.:
                f_surr = f_surr - self.flow_entropy_coef * reduce(f_dist.entropy(), 'bn a -> bn', 'sum')

            cand_losses = rearrange(f_surr, '(b n) -> b n', b = batch, n = n_mc)
            if not exists(self.xm_temperature):
                policy_loss = cand_losses.mean()
            else:
                cand_nll = rearrange(-f_lp, '(b n) -> b n', b = batch, n = n_mc)
                if self.xm_temperature > 0.:
                    policy_loss = einsum(F.softmin(cand_nll / self.xm_temperature, dim = -1).detach(), cand_losses, 'b n, b n -> b').mean()
                else:
                    policy_loss = batched_index_select(cand_losses, cand_nll.argmin(dim = -1)).mean()

            total = total + self.fpo_weight * policy_loss

        if self.reflow_weight > 0.:
            total = total + self.reflow_weight * reduce(reflow_dim, 'bn a -> bn', 'sum').mean()

        return total

    def learn(self, states, past_actions, actions, rewards, masks, done_masks, values, next_values, *, bc_dataset = None, update_actor = True):
        with torch.no_grad():
            returns, gae = calc_gae(
                rewards = rearrange(rewards, 't e -> e t'),
                values = self.critic_hl_gauss(rearrange(values, 't e b -> e t b')),
                next_values = self.critic_hl_gauss(rearrange(next_values, 't e b -> e t b')),
                masks = rearrange(masks, 't e -> e t'),
                done_masks = rearrange(done_masks, 't e -> e t'),
                gamma = self.gamma, lam = self.lam, use_accelerated = False, return_advantages = True
            )
            flat_advs = z_score(rearrange(gae, 'e t -> (t e)'))
            flat_returns = rearrange(returns, 'e t -> (t e)')

        flat_states = rearrange(states, 't e d -> (t e) d')
        flat_past = rearrange(past_actions, 't e a -> (t e) a')
        flat_actions = rearrange(actions, 't e a -> (t e) a')

        critic_dl = DataLoader(TensorDataset(flat_states, flat_past, flat_returns), batch_size = min(self.minibatch_size, flat_states.shape[0]), shuffle = True)

        use_fpo = self.fpo_weight > 0. or self.reflow_weight > 0.
        with torch.no_grad():
            if self.lock_analytical_scale:
                _, ema_scale = self.actor.extract_params(self.ema_actor.dist(state = flat_states, detach_features = True))
                old_r = self.actor.dist(state = flat_states, detach_features = True, fixed_scale = ema_scale)
            else:
                old_r = self.actor.dist(state = flat_states, detach_features = True)
            old_r_lp = reduce(old_r.log_prob(flat_actions), 'b a -> b', 'sum')
            old_r_l, old_r_s = self.actor.extract_params(old_r)
            actor_tensors = [flat_states, flat_actions, flat_advs, old_r_lp, old_r_l, old_r_s]
            if use_fpo:
                actor_tensors.extend(self._prepare_fpo_tensors(flat_states, flat_actions))

        actor_dl = DataLoader(TensorDataset(*actor_tensors), batch_size = min(self.minibatch_size, flat_states.shape[0]), shuffle = True)
        use_bc_reg = exists(bc_dataset) and len(bc_dataset) > 0 and self.bc_reg_weight > 0.
        bc_iter = cycle_dl(DataLoader(bc_dataset, batch_size = min(self.minibatch_size, len(bc_dataset)), shuffle = True)) if use_bc_reg else None

        stats = dict(r_loss = 0., flow_loss = 0., r_kl = 0., r_scale = 0.)
        n_steps = 0

        self.actor.train()
        self.critic.train()

        for _ in range(self.epochs):
            for c_states, c_past, c_returns in critic_dl:
                critic_loss = self.critic_hl_gauss(self.critic(cat((c_states, c_past), dim = -1)), c_returns).mean()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.opt_critic.step()
                self.opt_critic.zero_grad()

            if not update_actor:
                continue

            for s, a, adv, old_lp, old_l, old_s, *fpo_batch in actor_dl:
                r_loss, r_kl, r_scale = self._readout_rl_loss(s, a, adv, old_lp, old_l, old_s)

                flow_loss = s.new_zeros(())
                if self.awr_flow_weight > 0.:
                    adv_clipped = clamp(adv, -self.awr_adv_clip, self.awr_adv_clip)
                    awr_w = clamp((adv_clipped / self.awr_temp).exp(), hi = self.awr_max_weight)
                    flow_loss = flow_loss + self.awr_flow_weight * self.actor.sync_flow(a, state = s, weights = awr_w.detach())

                if use_fpo:
                    flow_loss = flow_loss + self._fpo_loss(s, a, adv, *fpo_batch)

                bc_loss = s.new_zeros(())
                if use_bc_reg:
                    bc_s, bc_a = (t.to(self.device) for t in next(bc_iter))
                    bc_loss = self.bc_reg_weight * self.actor(bc_a, state = bc_s)

                (r_loss + flow_loss + bc_loss).backward()
                self._clip_actor_grads()
                self.opt_actor.step()
                self.opt_actor.zero_grad()

                stats['r_loss'] += r_loss.item()
                stats['flow_loss'] += flow_loss.item()
                stats['r_kl'] += r_kl.item()
                stats['r_scale'] += r_scale.item()
                n_steps += 1

        if n_steps > 0:
            stats = {k: v / n_steps for k, v in stats.items()}
        return stats

# demos & evaluation

def collect_lunar_heuristic_demos(env_name = 'LunarLander-v3', num_episodes = 50, max_timesteps = 500, action_noise_std = 0., seed = 0):
    from gymnasium.envs.box2d.lunar_lander import heuristic

    env = gym.make(env_name, **make_env_kwargs(env_name))
    act_low, act_high = env.action_space.low, env.action_space.high
    rng = np.random.default_rng(seed)
    states, actions, ep_rewards = [], [], []

    for eps in range(num_episodes):
        state, _ = env.reset(seed = seed + eps if exists(seed) else None)
        total_r = 0.
        for _ in range(max_timesteps):
            action = heuristic(env, state).astype(np.float32)
            if action_noise_std > 0.:
                action = np.clip(action + rng.normal(0., action_noise_std, size = action.shape), act_low, act_high).astype(np.float32)
            states.append(state.astype(np.float32))
            actions.append(action)
            state, reward, terminated, truncated, _ = env.step(action)
            total_r += float(reward)
            if terminated or truncated:
                break
        ep_rewards.append(total_r)

    env.close()
    ds = TensorDataset(torch.from_numpy(np.stack(states)), torch.from_numpy(np.stack(actions)))
    return ds, float(np.mean(ep_rewards))

@torch.no_grad()
def evaluate_policy(agent: HybridReadoutFPO, env_name = 'LunarLander-v3', num_episodes = 10, max_timesteps = 500, use_readout = True, deterministic = False, seed = 1000):
    env = gym.make(env_name, **make_env_kwargs(env_name))
    rewards = []

    for eps in range(num_episodes):
        state, _ = env.reset(seed = seed + eps if exists(seed) else None)
        cum_r = 0.
        for _ in range(max_timesteps):
            action = agent.act(torch.from_numpy(state).float().to(agent.device), use_readout = use_readout, deterministic = deterministic)
            state, reward, terminated, truncated, _ = env.step(action.cpu().numpy())
            cum_r += float(reward)
            if terminated or truncated:
                break
        rewards.append(cum_r)

    env.close()
    return float(np.mean(rewards))

# main

def main(
    env_name = 'LunarLander-v3',
    num_envs = 8,
    max_env_steps = 245760,
    update_timesteps = 4096,
    max_timesteps = 500,
    actor_hidden_dim = 32,
    actor_flow_timesteps = 4,
    critic_hidden_dim = 64,
    critic_mlp_depth = 3,
    critic_pred_num_bins = 250,
    epochs = 6,
    minibatch_size = 256,
    optimizer: Literal['adam', 'adopt'] = 'adam',
    lr = 1e-3,
    eps_clip = 0.2,
    use_spo = False,
    flow_type: Literal['clean', 'velocity', 'beta'] = 'clean',
    rollout_policy: Literal['readout', 'flow'] = 'readout',
    readout_dist: Literal['gaussian', 'beta'] = 'beta',
    analytical = True,
    lock_analytical_scale: bool | None = None,
    probe_time = 0.75,
    param_hidden_dim = 64,
    init_std = 0.6,
    min_std: float | None = None,
    max_std = 1.5,
    init_conc: float | None = None,
    min_conc = 0.,
    max_conc: float | None = None,
    beta_unimodal = True,
    awr_flow_weight: float | None = None,
    awr_temp = 1.0,
    awr_adv_clip = 2.0,
    awr_max_weight = 10.0,
    readout_entropy_coef = 0.001,
    bc_demo_episodes = 0,
    bc_demo_noise = 0.,
    bc_steps = 500,
    bc_reg_weight = 0.,
    critic_warmup_updates: int | None = None,
    eval_episodes = 10,
    eval_every_updates = 10,
    eval_deterministic = False,
    seed = 0,
    cpu = False,
    save_every = 100,
    save_path = './readout_fpo.pt',
    metrics_path: str | None = None,
    load = False,
):
    device = torch.device('cpu' if cpu or not torch.cuda.is_available() else 'cuda:0')
    if exists(seed):
        torch.manual_seed(seed)
        np.random.seed(seed)

    env_kwargs = make_env_kwargs(env_name)
    envs = gym.vector.SyncVectorEnv(
        [lambda: gym.make(env_name, **env_kwargs) for _ in range(num_envs)],
        autoreset_mode = gym.vector.AutoresetMode.SAME_STEP,
    )
    state_dim = envs.single_observation_space.shape[0]
    num_actions = envs.single_action_space.shape[0]
    bounds = (torch.from_numpy(envs.single_action_space.low).float(), torch.from_numpy(envs.single_action_space.high).float())

    agent = HybridReadoutFPO(
        state_dim, num_actions,
        actor_hidden_dim = actor_hidden_dim, critic_hidden_dim = critic_hidden_dim,
        critic_mlp_depth = critic_mlp_depth, critic_pred_num_bins = critic_pred_num_bins,
        epochs = epochs, minibatch_size = minibatch_size, optimizer = optimizer, lr = lr,
        eps_clip = eps_clip, use_spo = use_spo, bounds = bounds,
        actor_flow_timesteps = actor_flow_timesteps, flow_type = flow_type, rollout_policy = rollout_policy,
        readout_dist = readout_dist, analytical = analytical, lock_analytical_scale = lock_analytical_scale,
        probe_time = probe_time, param_hidden_dim = param_hidden_dim,
        init_std = init_std, min_std = min_std, max_std = max_std,
        init_conc = init_conc, min_conc = min_conc, max_conc = max_conc, beta_unimodal = beta_unimodal,
        awr_flow_weight = awr_flow_weight, awr_temp = awr_temp, awr_adv_clip = awr_adv_clip, awr_max_weight = awr_max_weight,
        readout_entropy_coef = readout_entropy_coef, bc_reg_weight = bc_reg_weight, save_path = save_path,
    ).to(device)

    if load:
        agent.load()

    bc_dataset = None
    if bc_demo_episodes > 0:
        bc_dataset, demo_r = collect_lunar_heuristic_demos(env_name, bc_demo_episodes, max_timesteps, bc_demo_noise, default(seed, 0))
        print(f'collected {len(bc_dataset)} BC transitions from {bc_demo_episodes} episodes (mean reward: {demo_r:.1f})')
        if bc_steps > 0:
            agent.learn_bc(bc_dataset, steps = bc_steps)

    critic_warmup_updates = default(critic_warmup_updates, DEFAULT_BC_CRITIC_WARMUP_UPDATES if (exists(bc_dataset) and bc_steps > 0) else 0)
    horizon = max(1, update_timesteps // num_envs)
    num_updates = max(1, max_env_steps // (num_envs * horizon))

    obs, _ = envs.reset(seed = seed)
    past_actions = torch.zeros((num_envs, num_actions), device = device)
    ep_ret = np.zeros(num_envs, dtype = np.float64)
    total_env_steps, metrics_log = 0, []
    scale_label = 'conc' if readout_dist == 'beta' else 'std'

    for upd in tqdm(range(1, num_updates + 1), desc = 'updates'):
        states_buf = torch.zeros((horizon, num_envs, state_dim), device = device)
        past_actions_buf = torch.zeros((horizon, num_envs, num_actions), device = device)
        actions_buf = torch.zeros((horizon, num_envs, num_actions), device = device)
        rewards_buf = torch.zeros((horizon, num_envs), device = device)
        masks_buf = torch.zeros((horizon, num_envs), device = device)
        done_masks_buf = torch.zeros((horizon, num_envs), device = device)
        values_buf = torch.zeros((horizon, num_envs, critic_pred_num_bins), device = device)
        next_values_buf = torch.zeros((horizon, num_envs, critic_pred_num_bins), device = device)
        finished_rewards = []

        for t_step in range(horizon):
            states_t = torch.from_numpy(obs).float().to(device)
            with torch.no_grad():
                values_t = agent.ema_critic.forward_eval(cat((states_t, past_actions), dim = -1))
                acts_t = agent.act(states_t)

            next_obs, rewards_np, terminated, truncated, infos = envs.step(acts_t.cpu().numpy())
            done = np.logical_or(terminated, truncated)
            ep_ret += rewards_np
            total_env_steps += num_envs

            bootstrap_obs = next_obs.copy()
            if 'final_obs' in infos:
                for e_idx in np.flatnonzero(truncated):
                    if exists(infos['final_obs'][e_idx]):
                        bootstrap_obs[e_idx] = infos['final_obs'][e_idx]

            next_states_t = torch.from_numpy(bootstrap_obs).float().to(device)
            with torch.no_grad():
                next_values_t = agent.ema_critic.forward_eval(cat((next_states_t, acts_t), dim = -1))
            next_values_t[torch.from_numpy(terminated).to(device)] = 0.

            states_buf[t_step], past_actions_buf[t_step], actions_buf[t_step] = states_t, past_actions, acts_t
            rewards_buf[t_step] = torch.from_numpy(rewards_np).float().to(device)
            masks_buf[t_step] = torch.from_numpy((~terminated).astype(np.float32)).to(device)
            done_masks_buf[t_step] = torch.from_numpy((~done).astype(np.float32)).to(device)
            values_buf[t_step], next_values_buf[t_step] = values_t, next_values_t

            past_actions = acts_t.clone()
            for e_idx in np.flatnonzero(done):
                finished_rewards.append(float(ep_ret[e_idx]))
                ep_ret[e_idx] = 0.
                past_actions[e_idx] = 0.

            obs = next_obs

        update_actor = (upd - 1) >= critic_warmup_updates
        stats = agent.learn(
            states_buf, past_actions_buf, actions_buf, rewards_buf,
            masks_buf, done_masks_buf, values_buf, next_values_buf,
            bc_dataset = bc_dataset, update_actor = update_actor,
        )

        record = dict(update = upd, env_steps = total_env_steps, **stats)
        if finished_rewards:
            mean_r, max_r = float(np.mean(finished_rewards)), float(np.max(finished_rewards))
            record['mean_reward'], record['max_reward'] = mean_r, max_r
            tag = 'critic-warmup' if not update_actor else f'kl: {stats["r_kl"]:.4f} | {scale_label}: {stats["r_scale"]:.2f}'
            print(f'[update {upd} | {total_env_steps} steps] mean: {mean_r:.1f} | max: {max_r:.1f} | r_loss: {stats["r_loss"]:.3f} | flow: {stats["flow_loss"]:.3f} | {tag}', flush = True)

        if eval_episodes > 0 and eval_every_updates > 0 and divisible_by(upd, eval_every_updates):
            eval_r = evaluate_policy(agent, env_name, eval_episodes, max_timesteps, use_readout = True, deterministic = eval_deterministic)
            eval_f = evaluate_policy(agent, env_name, eval_episodes, max_timesteps, use_readout = False, deterministic = eval_deterministic)
            record['eval_readout'], record['eval_flow'] = eval_r, eval_f
            print(f'[eval @ {total_env_steps} steps] {readout_dist}: {eval_r:.1f} | flow ({actor_flow_timesteps} steps): {eval_f:.1f}', flush = True)

        metrics_log.append(record)
        if exists(metrics_path):
            Path(metrics_path).parent.mkdir(parents = True, exist_ok = True)
            Path(metrics_path).write_text(json.dumps(metrics_log, indent = 2))

        if save_every > 0 and divisible_by(upd, save_every):
            agent.save()

    if save_every > 0:
        agent.save()
    envs.close()

if __name__ == '__main__':
    fire.Fire(main)
