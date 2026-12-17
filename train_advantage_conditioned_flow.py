# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "einops",
#   "ema-pytorch",
#   "fire",
#   "gymnasium[box2d]",
#   "hl-gauss-pytorch",
#   "memmap-replay-buffer>=0.3.1",
#   "moviepy>=1.0.3",
#   "numpy",
#   "rectified-flow-pytorch",
#   "torch",
#   "torch-einops-utils>=0.2.10",
#   "tqdm",
# ]
# ///

# pi*0.6 - https://arxiv.org/abs/2511.14759
# pi1    - https://www.pi.website/blog/pi1
# qgf    - https://arxiv.org/abs/2606.11087

from __future__ import annotations

import math
import random
from contextlib import nullcontext
from functools import partial
from shutil import rmtree

import fire
import gymnasium as gym
import numpy as np
from tqdm import tqdm

import torch
from torch import Tensor, cat, nn
from torch.autograd import grad as torch_grad
from torch.nn import Module, ModuleList
from torch.optim import AdamW

from einops import rearrange, repeat
from ema_pytorch import EMA
from hl_gauss_pytorch import HLGaussLoss
from memmap_replay_buffer import StreamReplayBuffer
from torch_einops_utils import (
    cast_tensor,
    clamp,
    device_dtype as dd,
    format_table,
    frozen,
    log_table,
    maybe,
    pack_with_inverse,
    pad_right_ndim,
    temp_eval,
)
from torch_einops_utils.device import module_device

from rectified_flow_pytorch.nano_flow import NanoFlow

# helpers

def exists(v):
    return v is not None

def divisible_by(num, den):
    return (num % den) == 0

def cast_tuple(t):
    return tuple(t) if isinstance(t, (tuple, list)) else (t,)

# networks

class FourierEmbed(Module):
    def __init__(self, dim: int):
        super().__init__()
        assert divisible_by(dim, 2), f'cond_dim must be even, got {dim}'
        self.register_buffer('freqs', torch.randn(dim // 2) * (2. * math.pi))

    def forward(self, x: Tensor) -> Tensor:
        x = rearrange(x, '... -> ... 1')
        freqs = x * self.freqs
        return cat((x, freqs.sin(), freqs.cos()), dim = -1)

def scalar_embed(dim: int) -> Module:
    return nn.Sequential(FourierEmbed(dim), nn.Linear(dim + 1, dim), nn.SiLU(), nn.Linear(dim, dim))

class MLP(Module):
    def __init__(self, dim_in: int, dim_out: int, dim: int = 128, depth: int = 2, ff_mult: int = 2, dim_cond: int | None = None):
        super().__init__()
        self.proj_in = nn.Linear(dim_in, dim)

        self.layers = ModuleList([])
        for _ in range(depth):
            norm = nn.RMSNorm(dim)
            ff = nn.Sequential(nn.Linear(dim, dim * ff_mult), nn.SiLU(), nn.Linear(dim * ff_mult, dim))
            film = nn.Sequential(nn.SiLU(), nn.Linear(dim_cond, dim * 2)) if exists(dim_cond) else None

            if exists(film):
                nn.init.zeros_(film[-1].weight)
                nn.init.zeros_(film[-1].bias)

            self.layers.append(ModuleList([norm, ff, film]))

        self.proj_out = nn.Sequential(nn.RMSNorm(dim), nn.Linear(dim, dim_out))

    def forward(self, x: Tensor, cond: Tensor | None = None) -> Tensor:
        h = self.proj_in(x)

        for norm, ff, film in self.layers:
            u = norm(h)
            if exists(film) and exists(cond):
                scale, shift = film(cond).chunk(2, dim = -1)
                u = u * (1. + scale) + shift
            h = h + ff(u)

        return self.proj_out(h)

class Critic(Module):
    def __init__(self, state_dim: int, action_dim: int, num_bins: int = 151, **mlp_kwargs):
        super().__init__()
        self.v = MLP(state_dim, num_bins, **mlp_kwargs)
        self.q_net = MLP(state_dim + action_dim, num_bins, **mlp_kwargs)

    def q(self, state: Tensor, action: Tensor) -> Tensor:
        return self.q_net(cat((state, action), dim = -1))

class Actor(Module):
    def __init__(self, state_dim: int, action_dim: int, dim_cond: int = 32, **mlp_kwargs):
        super().__init__()
        self.time_emb = scalar_embed(dim_cond)
        self.q_emb = scalar_embed(dim_cond)
        self.null_q = nn.Parameter(torch.zeros(dim_cond))
        self.net = MLP(state_dim + action_dim, action_dim, dim_cond = dim_cond, **mlp_kwargs)

    def velocity(self, x: Tensor, times: Tensor, state: Tensor, quantile: Tensor | None, drop_mask: Tensor | None = None) -> Tensor:
        null = repeat(self.null_q, 'd -> b d', b = x.shape[0])
        q_emb = maybe(self.q_emb, default = null)(quantile)

        if exists(drop_mask):
            q_emb = torch.where(pad_right_ndim(drop_mask, 1), null, q_emb)

        return self.net(cat((state, x), dim = -1), cond = self.time_emb(times) + q_emb)

    def forward(
        self,
        x: Tensor,
        *,
        times: Tensor,
        state: Tensor,
        quantile: Tensor | None = None,
        drop_mask: Tensor | None = None,
        cfg_scale: float = 1.0,
    ) -> Tensor:
        if cfg_scale == 1.0 or not exists(quantile):
            return self.velocity(x, times, state, quantile, drop_mask)

        batch, device = x.shape[0], x.device
        drop = cat((
            torch.zeros(batch, dtype = torch.bool, device = device),
            torch.ones(batch, dtype = torch.bool, device = device),
        ))

        v_cond, v_uncond = self.velocity(
            cat((x, x)), cat((times, times)), cat((state, state)), cat((quantile, quantile)), drop
        ).chunk(2)

        return v_uncond + cfg_scale * (v_cond - v_uncond)

# agent

class Agent(Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        *,
        chunk_size: int = 2,
        n_step: int = 6,
        gamma: float = 0.99,
        hidden_dim: int = 128,
        depth: int = 2,
        ff_mult: int = 2,
        cond_dim: int = 32,
        hl_min_value: float = -250.,
        hl_max_value: float = 300.,
        num_bins: int = 151,
        sigma_to_bin_ratio: float = 0.75,
        critic_lr: float = 5e-4,
        actor_lr: float = 3e-4,
        weight_decay: float = 1e-4,
        ema_beta: float = 0.99,
        max_grad_norm: float = 1.0,
        expectile_v: float = 0.75,
        cond_drop_prob: float = 0.15,
        uncertainty_norm: bool = True,
        uncertainty_eps: float = 1e-6,
        flow_steps: int = 6,
        device: torch.device = torch.device('cpu'),
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.chunk_dim = chunk_size * action_dim
        self.horizon = max(n_step, chunk_size)
        self.gamma = gamma
        self.max_grad_norm = max_grad_norm
        self.expectile_v = expectile_v
        self.cond_drop_prob = cond_drop_prob
        self.uncertainty_norm = uncertainty_norm
        self.uncertainty_eps = uncertainty_eps
        self.flow_steps = flow_steps

        self.register_buffer('gammas', gamma ** torch.arange(self.horizon, dtype = torch.float32))

        self.hl_gauss = HLGaussLoss(
            min_value = hl_min_value,
            max_value = hl_max_value,
            num_bins = num_bins,
            sigma_to_bin_ratio = sigma_to_bin_ratio,
            clamp_to_range = True,
        )

        mlp_kwargs = dict(dim = hidden_dim, depth = depth, ff_mult = ff_mult)
        self.critic = Critic(state_dim, self.chunk_dim, num_bins = num_bins, **mlp_kwargs)
        self.flow = NanoFlow(Actor(state_dim, self.chunk_dim, dim_cond = cond_dim, **mlp_kwargs), data_shape = (self.chunk_dim,), times_cond_kwarg = 'times')

        ema_kwargs = dict(beta = ema_beta, include_online_model = False, update_every = 1, update_after_step = 0)
        self.ema_critic = EMA(self.critic, **ema_kwargs)
        self.ema_flow = EMA(self.flow, **ema_kwargs)

        self.to(device)

        self.opt_critic = AdamW(self.critic.parameters(), lr = critic_lr, weight_decay = weight_decay)
        self.opt_actor = AdamW(self.flow.parameters(), lr = actor_lr, weight_decay = weight_decay)

        self.ema_critic.add_to_optimizer_post_step_hook(self.opt_critic)
        self.ema_flow.add_to_optimizer_post_step_hook(self.opt_actor)

    @property
    def device(self) -> torch.device:
        return module_device(self)

    def learn(self, batch):
        states = batch.first_state
        actions = rearrange(batch.action[:, :self.chunk_size], 'b c a -> b (c a)')
        n_returns = (batch.reward * self.gammas).sum(dim = -1)
        next_states = batch.last_next_state
        dones = batch.last_done
        discounts = self.gamma ** batch.lens.float()

        # 1. distributional Q -> n-step TD

        with torch.no_grad():
            next_v = self.hl_gauss(self.ema_critic.ema_model.v(next_states))
            target_q = n_returns + (1. - dones) * discounts * next_v

        q_logits = self.critic.q(states, actions)
        q_loss = self.hl_gauss(q_logits, target_q)

        # 2. upper-expectile distributional V -> Q

        q_mean = self.hl_gauss(q_logits).detach()
        v_logits = self.critic.v(states)
        v_mean = self.hl_gauss(v_logits).detach()
        v_weight = torch.where(q_mean >= v_mean, self.expectile_v, 1. - self.expectile_v) * 2.
        v_loss = (self.hl_gauss(v_logits, q_mean, reduction = 'none') * v_weight).mean()

        self.opt_critic.zero_grad()
        (q_loss + v_loss).backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.opt_critic.step()

        # 3. uncertainty-normalized rank advantage quantile (Gemini Neon et al.) + CFG flow matching

        with torch.no_grad():
            advantage = q_mean - v_mean

            if self.uncertainty_norm:
                v_probs = v_logits.softmax(dim = -1)
                v_var = (v_probs * (self.hl_gauss.centers - pad_right_ndim(v_mean, 1)).square()).sum(dim = -1)
                advantage = advantage / v_var.clamp(min = self.uncertainty_eps).sqrt()

            quantiles = (advantage.argsort().argsort().float() + 0.5) / advantage.shape[0]

        drop_mask = torch.rand_like(quantiles) < self.cond_drop_prob
        flow_loss = self.flow(actions, state = states, quantile = quantiles, drop_mask = drop_mask)

        self.opt_actor.zero_grad()
        flow_loss.backward()
        nn.utils.clip_grad_norm_(self.flow.parameters(), self.max_grad_norm)
        self.opt_actor.step()

    def sample(
        self,
        state: Tensor | np.ndarray,
        quantile: float | None = 0.95,
        cfg_scale: float = 2.5,
        qgf_scale: float = 0.0,
    ) -> Tensor:
        state = cast_tensor(state, dtype = torch.float32, device = self.device)
        state, unpack = pack_with_inverse(state, '* d')

        batch = state.shape[0]
        action = torch.randn((batch, self.chunk_dim), **dd(state))
        q = torch.full((batch,), quantile, **dd(state)) if exists(quantile) else None

        times = torch.linspace(0., 1., self.flow_steps + 1, **dd(state))[:-1]
        dt = 1. / self.flow_steps

        critic_ctx = frozen(self.ema_critic, eval = True) if qgf_scale > 0. else nullcontext()

        with temp_eval(self.ema_flow), critic_ctx:
            for t in times:
                with torch.no_grad():
                    velocity = self.ema_flow.ema_model.model(
                        action, times = t.expand(batch), state = state, quantile = q, cfg_scale = cfg_scale
                    )

                # test-time Q-Guided Flow (QGF Algorithm 1, https://arxiv.org/abs/2606.11087)

                if qgf_scale > 0.:
                    clean_action = (action + (1. - t) * velocity).requires_grad_(True)
                    q_val = self.hl_gauss(self.ema_critic.ema_model.q(state, clean_action))
                    velocity = velocity + qgf_scale * torch_grad(q_val.sum(), clean_action)[0]

                action = action + dt * velocity

        chunks = rearrange(clamp(action, -1., 1.), 'b (c a) -> b c a', c = self.chunk_size)
        return unpack(chunks, '* c a')

# evaluation

def evaluate(
    agent: Agent,
    env_name: str,
    num_episodes: int = 20,
    max_episode_steps: int = 1_000,
    eval_seed: int = 1_000,
    **sample_kwargs,
) -> tuple[float, float, float, float]:
    envs = gym.vector.SyncVectorEnv([
        partial(gym.make, env_name, continuous = True, max_episode_steps = max_episode_steps)
        for _ in range(num_episodes)
    ])

    states, _ = envs.reset(seed = [eval_seed + i for i in range(num_episodes)])
    returns = np.zeros(num_episodes)
    lengths = np.zeros(num_episodes, int)
    active = np.ones(num_episodes, bool)

    for step in range(max_episode_steps):
        if not active.any():
            break
        if divisible_by(step, agent.chunk_size):
            chunks = agent.sample(states, **sample_kwargs).cpu().numpy()

        states, rewards, term, trunc, _ = envs.step(chunks[:, step % agent.chunk_size])
        returns += rewards * active
        lengths += active
        active &= ~(term | trunc)

    envs.close()
    return float(returns.mean()), float(returns.std()), float(returns.max()), float(lengths.mean())

def record_episode(
    agent: Agent,
    env_name: str,
    video_folder: str,
    video_prefix: str,
    max_episode_steps: int = 1_000,
    eval_seed: int = 1_000,
    **sample_kwargs,
):
    env = gym.wrappers.RecordVideo(
        gym.make(env_name, continuous = True, render_mode = 'rgb_array', max_episode_steps = max_episode_steps),
        video_folder = video_folder,
        name_prefix = video_prefix,
        episode_trigger = lambda _: True,
        disable_logger = True,
    )

    state, _ = env.reset(seed = eval_seed)
    for step in range(max_episode_steps):
        if divisible_by(step, agent.chunk_size):
            chunk = agent.sample(state, **sample_kwargs).cpu().numpy()

        state, _, term, trunc, _ = env.step(chunk[step % agent.chunk_size])
        if term or trunc:
            break

    env.close()

# main

def main(
    env_name: str = 'LunarLander-v3',
    total_steps: int = 100_000,
    num_envs: int = 8,
    train_max_episode_steps: int = 500,
    eval_max_episode_steps: int = 1_000,
    buffer_size: int = 35_000,
    buffer_folder: str | None = None,
    warmup_steps: int = 5_000,
    chunk_size: int = 2,
    n_step: int = 6,
    gamma: float = 0.99,
    batch_size: int = 256,
    update_every: int = 1_000,
    updates_per_train: int = 150,
    hidden_dim: int = 128,
    depth: int = 2,
    ff_mult: int = 2,
    cond_dim: int = 32,
    hl_min_value: float = -250.,
    hl_max_value: float = 300.,
    num_bins: int = 151,
    sigma_to_bin_ratio: float = 0.75,
    critic_lr: float = 5e-4,
    actor_lr: float = 3e-4,
    weight_decay: float = 1e-4,
    ema_beta: float = 0.99,
    max_grad_norm: float = 1.0,
    expectile_v: float = 0.75,
    cond_drop_prob: float = 0.15,
    uncertainty_norm: bool = True,
    uncertainty_eps: float = 1e-6,
    quantile: float = 0.95,
    cfg_scale: float = 2.5,
    eval_cfg_scale: float = 2.0,
    bc_qgf_scale: float = 0.10,
    cfg_qgf_scale: float = 0.03,
    qgf_sweep: tuple[float, ...] = (0.0, 0.01, 0.03, 0.05, 0.10),
    flow_steps: int = 6,
    explore_noise: float = 0.08,
    explore_noise_mults: tuple[float, ...] = (2.5, 2.0),
    explore_quantile_min: float = 0.1,
    explore_quantile_max: float = 1.0,
    prob_rand_action: float = 0.02,
    eval_every: int = 10_000,
    eval_episodes: int = 20,
    final_eval_episodes: int = 30,
    eval_seed: int = 1_000,
    render: bool = True,
    video_folder: str = './lunar-adv-flow-recording',
    clear_videos: bool = True,
    save_path: str | None = None,
    num_cpu_threads: int = 1,
    seed: int = 42,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu' and num_cpu_threads > 0:
        torch.set_num_threads(num_cpu_threads)

    if render and clear_videos:
        rmtree(video_folder, ignore_errors = True)

    envs = gym.vector.SyncVectorEnv([
        partial(gym.make, env_name, continuous = True, max_episode_steps = train_max_episode_steps)
        for _ in range(num_envs)
    ])

    state_dim = envs.single_observation_space.shape[0]
    action_dim = envs.single_action_space.shape[0]

    agent = Agent(
        state_dim, action_dim,
        chunk_size = chunk_size,
        n_step = n_step,
        gamma = gamma,
        hidden_dim = hidden_dim,
        depth = depth,
        ff_mult = ff_mult,
        cond_dim = cond_dim,
        hl_min_value = hl_min_value,
        hl_max_value = hl_max_value,
        num_bins = num_bins,
        sigma_to_bin_ratio = sigma_to_bin_ratio,
        critic_lr = critic_lr,
        actor_lr = actor_lr,
        weight_decay = weight_decay,
        ema_beta = ema_beta,
        max_grad_norm = max_grad_norm,
        expectile_v = expectile_v,
        cond_drop_prob = cond_drop_prob,
        uncertainty_norm = uncertainty_norm,
        uncertainty_eps = uncertainty_eps,
        flow_steps = flow_steps,
        device = device,
    )

    buffer = StreamReplayBuffer(
        folder = buffer_folder,
        num_streams = num_envs,
        capacity = max(buffer_size // num_envs, 1),
        fields = dict(
            state = ('float', state_dim),
            action = ('float', action_dim),
            reward = 'float',
            next_state = ('float', state_dim),
            done = 'float',
        ),
    )

    eval_kwargs = dict(max_episode_steps = eval_max_episode_steps, eval_seed = eval_seed)

    states, _ = envs.reset(seed = [seed + i for i in range(num_envs)])
    needs_reset = np.zeros(num_envs, bool)
    chunk_buf = np.zeros((num_envs, chunk_size, action_dim), np.float32)
    chunk_idx = np.full(num_envs, chunk_size, int)

    noise_scales = np.full((num_envs, 1), explore_noise, np.float32)
    for offset, mult in enumerate(reversed(cast_tuple(explore_noise_mults)), start = 1):
        if offset <= num_envs:
            noise_scales[-offset] = explore_noise * mult

    explore_quantile = random.uniform(explore_quantile_min, explore_quantile_max)

    steps = 0
    next_train = warmup_steps
    next_eval = eval_every
    best = -float('inf')

    pbar = tqdm(total = total_steps, desc = 'steps')

    # continual learning loop

    while steps < total_steps:
        if steps < warmup_steps:
            actions = envs.action_space.sample()
        else:
            replan = np.where((chunk_idx >= chunk_size) & ~needs_reset)[0]

            if len(replan) > 0:
                chunks = agent.sample(states[replan], quantile = quantile, cfg_scale = cfg_scale)
                if num_envs >= 2 and replan[-1] == num_envs - 1:
                    chunks[-1] = agent.sample(states[-1], quantile = explore_quantile, cfg_scale = 1.0)

                chunk_buf[replan] = chunks.cpu().numpy()
                chunk_idx[replan] = 0

            actions = chunk_buf[np.arange(num_envs), np.minimum(chunk_idx, chunk_size - 1)]
            actions = clamp(actions + np.random.randn(*actions.shape).astype(np.float32) * noise_scales, -1., 1.)

            rand_mask = np.random.rand(num_envs) < prob_rand_action
            if rand_mask.any():
                actions[rand_mask] = np.random.uniform(-1., 1., size = (rand_mask.sum(), action_dim))

            chunk_idx += 1

        next_states, rewards, terminated, truncated, _ = envs.step(actions)
        done = terminated | truncated
        active = ~needs_reset

        if active.any():
            buffer.store_steps(
                active,
                end_episodes = done[active],
                state = states[active],
                action = actions[active],
                reward = rewards[active].astype(np.float32),
                next_state = next_states[active],
                done = terminated[active].astype(np.float32),
            )

            n_added = int(active.sum())
            steps += n_added
            pbar.update(n_added)

        ended = active & done
        needs_reset = ended
        chunk_idx[ended | ~active] = chunk_size

        if num_envs >= 2 and ended[-1]:
            explore_quantile = random.uniform(explore_quantile_min, explore_quantile_max)

        states = next_states

        if steps >= next_train and len(buffer) >= batch_size:
            next_train += update_every
            for _ in range(updates_per_train):
                batch = buffer.sample(
                    batch_size,
                    horizon = agent.horizon,
                    strict_horizon = False,
                    first_fields = ('state',),
                    fields = ('action', 'reward'),
                    last_fields = ('next_state', 'done'),
                    to_named_tuple = True,
                    device = device,
                )
                agent.learn(batch)

        if steps >= next_eval:
            eval_step = next_eval
            next_eval += eval_every

            cfg_mean, cfg_std, cfg_max, cfg_len = evaluate(agent, env_name, num_episodes = eval_episodes, quantile = quantile, cfg_scale = cfg_scale, **eval_kwargs)
            bc_mean, *_ = evaluate(agent, env_name, num_episodes = eval_episodes, quantile = None, cfg_scale = 1.0, **eval_kwargs)

            if render:
                record_episode(agent, env_name, video_folder, f'step-{eval_step}', quantile = quantile, cfg_scale = cfg_scale, **eval_kwargs)

            if cfg_mean > best and exists(save_path):
                torch.save(agent.state_dict(), save_path)

            best = max(best, cfg_mean)

            tqdm.write(format_table(
                step = eval_step,
                bc = bc_mean,
                cfg = f'{cfg_mean:6.1f} ± {cfg_std:5.1f}',
                max = cfg_max,
                len = cfg_len,
                best = best,
                formatters = dict(bc = '6.1f', max = '5.1f', len = '3.0f', best = '6.1f'),
            ))

    pbar.close()
    envs.close()

    # final test-time QGF sweep

    qgf_scales = sorted({*cast_tuple(qgf_sweep), bc_qgf_scale, cfg_qgf_scale})
    eval_modes = [('BC', None, 1.0)] + [
        (f'CFG({w})', quantile, w) for w in dict.fromkeys((eval_cfg_scale, cfg_scale))
    ]

    sweep_rows = []
    for label, q_val, w_val in eval_modes:
        for g in qgf_scales:
            mean, std, max_ret, avg_len = evaluate(agent, env_name, num_episodes = final_eval_episodes, quantile = q_val, cfg_scale = w_val, qgf_scale = g, **eval_kwargs)
            sweep_rows.append(dict(mode = label, qgf = g, mean = mean, std = std, max = max_ret, len = avg_len))

    log_table(
        sweep_rows,
        title = f'\nTest-Time QGF Sweep ({final_eval_episodes} eval seeds)',
        formatters = dict(qgf = '.2f', mean = '.1f', std = '.1f', max = '.1f', len = '.0f'),
    )

    if render:
        record_episode(agent, env_name, video_folder, 'final-bc-qgf', quantile = None, cfg_scale = 1.0, qgf_scale = bc_qgf_scale, **eval_kwargs)
        record_episode(agent, env_name, video_folder, 'final-cfg-qgf', quantile = quantile, cfg_scale = eval_cfg_scale, qgf_scale = cfg_qgf_scale, **eval_kwargs)

if __name__ == '__main__':
    fire.Fire(main)
