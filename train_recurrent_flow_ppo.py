# /// script
# dependencies = [
#   "adam-atan2-pytorch",
#   "einops",
#   "einx",
#   "ema-pytorch",
#   "fire",
#   "gymnasium[box2d]",
#   "hl-gauss-pytorch",
#   "mean-conc-beta",
#   "moviepy",
#   "numpy",
#   "torch",
#   "tqdm",
#   "x-ppo"
# ]
# ///

# Unrolled Recurrent Flow PPO - weight-tied ODE policy differentiated end-to-end

from __future__ import annotations

from pathlib import Path
from shutil import rmtree
from collections import deque, namedtuple

import fire
import numpy as np
from tqdm import tqdm

import torch
from torch import nn, tensor, cat, stack
import torch.nn.functional as F
from torch.nn import Module, ModuleList
from torch.utils.data import TensorDataset, DataLoader

import einx
from einops import rearrange, reduce, pack, unpack

from mean_conc_beta import Beta
from ema_pytorch import EMA
from hl_gauss_pytorch import HLGaussLoss
from adam_atan2_pytorch.adopt_atan2 import AdoptAtan2
from x_ppo import calc_gae, ppo_actor_loss

import gymnasium as gym

# constants

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# memory

Memory = namedtuple('Memory', [
    'state',
    'action',
    'noise',
    'action_log_prob',
    'past_action',
    'reward',
    'is_boundary',
    'value'
])

# helpers

def exists(val):
    return val is not None

def default(v, d):
    return v if exists(v) else (d() if callable(d) else d)

def divisible_by(num, den):
    return (num % den) == 0

def normalize(t, eps = 1e-5):
    return (t - t.mean()) / (t.std() + eps)

# SimBa - https://arxiv.org/abs/2410.09754

class ReluSquared(Module):
    def forward(self, x):
        return F.relu(x).square()

class SimBa(Module):
    def __init__(
        self,
        dim,
        dim_hidden = None,
        depth = 3,
        expansion_factor = 2
    ):
        super().__init__()
        dim_hidden = default(dim_hidden, dim * expansion_factor)
        dim_inner = dim_hidden * expansion_factor

        self.proj_in = nn.Linear(dim, dim_hidden)

        self.layers = ModuleList([
            nn.Sequential(
                nn.RMSNorm(dim_hidden),
                nn.Linear(dim_hidden, dim_inner),
                ReluSquared(),
                nn.Linear(dim_inner, dim_hidden)
            )
            for _ in range(depth)
        ])

        self.final_norm = nn.RMSNorm(dim_hidden)

    def forward(self, x):
        x, ps = pack([x], '* d')

        x = self.proj_in(x)

        for layer in self.layers:
            x = x + layer(x)

        out = self.final_norm(x)
        out, = unpack(out, ps, '* d')
        return out

class ModulatedSimBaBlock(Module):
    def __init__(
        self,
        dim,
        dim_cond,
        dim_step_in,
        expansion_factor = 2
    ):
        super().__init__()
        dim_inner = dim * expansion_factor

        self.norm = nn.RMSNorm(dim)
        self.step_in_proj = nn.Linear(dim_step_in, dim)

        self.to_film = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim_cond, dim * 2)
        )
        nn.init.zeros_(self.to_film[-1].weight)
        nn.init.zeros_(self.to_film[-1].bias)

        self.ff = nn.Sequential(
            nn.Linear(dim, dim_inner),
            ReluSquared(),
            nn.Linear(dim_inner, dim)
        )

    def forward(self, x, cond, step_in):
        scale, shift = self.to_film(cond).chunk(2, dim = -1)
        h = self.norm(x) * (1. + scale) + shift + self.step_in_proj(step_in)
        return self.ff(h)

# networks

class RandomFourierEmbed(Module):
    def __init__(self, dim):
        super().__init__()
        assert divisible_by(dim, 2)
        self.register_buffer('weights', torch.randn(dim // 2))

    def forward(self, x):
        freqs = einx.multiply('i, j -> i j', x, self.weights) * 2 * torch.pi
        fourier_embed, _ = pack((x, freqs.sin(), freqs.cos()), 'b *')
        return fourier_embed

class RecurrentFlowActor(Module):
    def __init__(
        self,
        state_dim,
        hidden_dim,
        num_actions,
        expansion_factor = 2,
        dim_time = 16,
        dim_cond = 32,
        init_step_scale = 4.
    ):
        super().__init__()

        self.to_time_emb = nn.Sequential(
            RandomFourierEmbed(dim_time),
            nn.Linear(dim_time + 1, dim_time),
            nn.SiLU()
        )

        self.state_proj = nn.Linear(state_dim, hidden_dim)

        self.to_step_cond = nn.Sequential(
            nn.Linear(state_dim + num_actions + dim_time, dim_cond),
            nn.SiLU()
        )

        self.cell = ModulatedSimBaBlock(
            dim = hidden_dim,
            dim_cond = dim_cond,
            dim_step_in = num_actions + dim_time,
            expansion_factor = expansion_factor
        )

        self.step_scale = nn.Parameter(torch.full((hidden_dim,), float(init_step_scale)))
        self.final_norm = nn.RMSNorm(hidden_dim)

        self.to_params = nn.Linear(hidden_dim, num_actions * 2)
        nn.init.normal_(self.to_params.weight, std = 0.01)
        nn.init.zeros_(self.to_params.bias)

    def init_state(self, state):
        return self.state_proj(state)

    def forward(self, denoised, *, state, time, h, delta):
        time_emb = self.to_time_emb(time)
        step_in = cat((denoised, time_emb), dim = -1)
        cond = self.to_step_cond(cat((state, step_in), dim = -1))

        # readout before delta step

        dh = self.cell(h, cond, step_in)
        readout = self.final_norm(h + dh)
        h = h + delta * self.step_scale * dh

        params = rearrange(self.to_params(readout), '... (a d) -> ... a d', d = 2)
        velocity, conc_logit = params.unbind(dim = -1)

        return velocity, conc_logit, h

class UnrolledFlow(Module):
    def __init__(
        self,
        model: RecurrentFlowActor,
        num_actions: int,
        steps: int = 4,
        bounds = (-1., 1.),
        init_conc = 2.,
        unimodal = True,
        eps: float = 1e-5
    ):
        super().__init__()
        self.model = model
        self.num_actions = num_actions
        self.steps = steps
        self.eps = eps

        self.beta = Beta(bounds = bounds, init_conc = init_conc, unimodal = unimodal)

    def clamp_to_support(self, x):
        return x.clamp(self.beta.low + self.eps, self.beta.high - self.eps)

    def unroll(self, state, noise, steps = None):
        state, _ = pack([state], '* d')
        noise, _ = pack([noise], '* d')

        steps = default(steps, self.steps)
        batch, device, dtype = state.shape[0], state.device, state.dtype

        denoised = noise
        h = self.model.init_state(state)

        times = torch.linspace(0., 1., steps + 1, device = device, dtype = dtype)[:-1]
        delta = 1. / steps

        velocities = []

        for time in times:
            velocity, conc_logit, h = self.model(
                denoised,
                state = state,
                time = time.expand(batch),
                h = h,
                delta = delta
            )

            velocities.append(velocity)
            denoised = denoised + delta * velocity

        dist = self.beta(stack((denoised, conc_logit), dim = -1))
        return dist, stack(velocities, dim = 1)

    @torch.no_grad()
    def sample(
        self,
        state,
        steps = None,
        noise = None,
        deterministic = False,
        return_noise_and_log_prob = False
    ):
        state, ps = pack([state], '* d')
        batch, device, dtype = state.shape[0], state.device, state.dtype

        noise = default(noise, lambda: torch.randn((batch, self.num_actions), device = device, dtype = dtype))
        noise, _ = pack([noise], '* d')

        dist, _ = self.unroll(state, noise, steps = steps)
        action = self.clamp_to_support(dist.mean if deterministic else dist.sample())

        if not return_noise_and_log_prob:
            action, = unpack(action, ps, '* d')
            return action

        log_prob = dist.log_prob(action)
        action, noise, log_prob = (unpack(t, ps, '* d')[0] for t in (action, noise, log_prob))

        return action, noise, log_prob

    def forward(self, action, *, state, noise, steps = None):
        action = self.clamp_to_support(action)
        dist, velocities = self.unroll(state, noise, steps = steps)
        return dist.log_prob(action), velocities

class Critic(Module):
    def __init__(
        self,
        state_dim,
        num_actions,
        hidden_dim,
        dim_pred = 1,
        mlp_depth = 6
    ):
        super().__init__()

        self.net = SimBa(
            state_dim + num_actions,
            dim_hidden = hidden_dim,
            depth = mlp_depth
        )

        self.value_head = nn.Linear(hidden_dim, dim_pred)

    def forward(self, x):
        return self.value_head(self.net(x))

# agent

class RecurrentFlowPPO(Module):
    def __init__(
        self,
        state_dim,
        num_actions,
        actor_hidden_dim,
        critic_hidden_dim,
        critic_pred_num_bins,
        epochs,
        minibatch_size,
        lr,
        betas,
        lam,
        gamma,
        cautious_factor,
        eps_clip,
        ema_decay,
        bounds = (-1., 1.),
        init_conc = 2.,
        actor_flow_timesteps: int | tuple[int, int] = (2, 5),
        velocity_loss_weight = 0.1,
        straight_loss_weight = 2.0,
        ema_kwargs: dict = dict(
            update_model_with_ema_every = 1000
        ),
        reward_range = (-300., 300.),
        save_path = './recurrent_flow_ppo.pt'
    ):
        super().__init__()

        self.has_step_range = isinstance(actor_flow_timesteps, (tuple, list))
        default_steps = (sum(actor_flow_timesteps) + 1) // 2 if self.has_step_range else actor_flow_timesteps
        self.actor_flow_timesteps = actor_flow_timesteps

        actor_network = RecurrentFlowActor(
            state_dim,
            actor_hidden_dim,
            num_actions,
            init_step_scale = float(default_steps)
        )

        self.actor = UnrolledFlow(
            actor_network,
            num_actions = num_actions,
            steps = default_steps,
            bounds = bounds,
            init_conc = init_conc
        )

        self.critic = Critic(state_dim, num_actions, critic_hidden_dim, dim_pred = critic_pred_num_bins)

        self.velocity_loss_weight = velocity_loss_weight
        self.has_velocity_loss = velocity_loss_weight > 0.

        self.straight_loss_weight = straight_loss_weight
        self.has_straight_loss = straight_loss_weight > 0.

        self.register_buffer('zero', tensor(0.), persistent = False)

        # HL-Gauss categorical critic - https://arxiv.org/abs/2403.03950

        self.critic_hl_gauss_loss = HLGaussLoss(
            min_value = reward_range[0],
            max_value = reward_range[1],
            num_bins = critic_pred_num_bins,
            clamp_to_range = True
        )

        self.ema_actor = EMA(self.actor, beta = ema_decay, include_online_model = False, forward_method_names = ('sample',), **ema_kwargs)
        self.ema_critic = EMA(self.critic, beta = ema_decay, include_online_model = False, **ema_kwargs)

        self.ema_actor.eval()
        self.ema_critic.eval()

        self.opt_actor = AdoptAtan2(self.actor.parameters(), lr = lr, betas = betas, cautious_factor = cautious_factor)
        self.opt_critic = AdoptAtan2(self.critic.parameters(), lr = lr, betas = betas, cautious_factor = cautious_factor)

        self.ema_actor.add_to_optimizer_post_step_hook(self.opt_actor)
        self.ema_critic.add_to_optimizer_post_step_hook(self.opt_critic)

        self.minibatch_size = minibatch_size
        self.epochs = epochs
        self.lam = lam
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.save_path = Path(save_path)

    def sample_cycle_steps(self):
        if not self.has_step_range:
            return self.actor_flow_timesteps

        low, high = self.actor_flow_timesteps
        return int(torch.randint(low, high + 1, ()).item())

    def save(self):
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
        }, str(self.save_path))

    def load(self):
        if not self.save_path.exists():
            return

        data = torch.load(str(self.save_path), weights_only = True)

        self.actor.load_state_dict(data['actor'])
        self.critic.load_state_dict(data['critic'])

        self.ema_actor.copy_params_from_model_to_ema()
        self.ema_critic.copy_params_from_model_to_ema()

    def learn(self, memories, steps = None):
        eps_clip = self.eps_clip
        hl_gauss = self.critic_hl_gauss_loss

        states, actions, noises, old_log_probs, past_actions, rewards, is_boundaries, values = zip(*memories)
        masks = [1. - float(b) for b in is_boundaries]

        with torch.no_grad():
            scalar_values = hl_gauss(stack(values))

            returns, gae = calc_gae(
                rewards = tensor(rewards, dtype = torch.float32, device = device),
                values = scalar_values,
                masks = tensor(masks, dtype = torch.float32, device = device),
                lam = self.lam,
                gamma = self.gamma,
                use_accelerated = False,
                return_advantages = True
            )

            advantages = normalize(gae)

        states = stack(states).to(device).detach()
        actions = self.actor.clamp_to_support(stack(actions).to(device).detach())
        noises = stack(noises).to(device).detach()
        old_log_probs = stack(old_log_probs).to(device).detach()
        past_actions = stack(past_actions).to(device).detach()

        dataset = TensorDataset(states, actions, noises, old_log_probs, past_actions, returns, advantages)
        dl = DataLoader(dataset, batch_size = self.minibatch_size, shuffle = True)

        for _ in range(self.epochs):
            for states, actions, noises, old_log_probs, past_actions, returns, advantages in dl:
                log_prob, velocities = self.actor(
                    actions,
                    state = states,
                    noise = noises,
                    steps = steps
                )

                # actor loss

                policy_loss = ppo_actor_loss(
                    action_log_probs = log_prob,
                    old_action_log_probs = old_log_probs,
                    advantages = advantages,
                    eps_clip = eps_clip,
                    dual_clip = True
                ).mean()

                # flow matching loss

                velocity_loss = self.zero

                if self.has_velocity_loss:
                    target_v = rearrange(actions - noises, 'b a -> b 1 a')
                    vel_mse = reduce(F.mse_loss(velocities, target_v.expand_as(velocities), reduction = 'none'), 'b k a -> b', 'mean')
                    velocity_loss = (F.relu(advantages) * vel_mse).mean()

                # velocity straightening

                straight_loss = self.zero
                batch, depth = velocities.shape[:2]

                if self.has_straight_loss and depth > 1:
                    i = torch.randint(0, depth, (batch,), device = device)
                    j = (i + torch.randint(1, depth, (batch,), device = device)) % depth

                    v_i, v_j = (einx.get_at('b [k] a, b -> b a', velocities, idx) for idx in (i, j))
                    straight_loss = F.mse_loss(v_i, v_j)

                total_actor_loss = (
                    policy_loss +
                    velocity_loss * self.velocity_loss_weight +
                    straight_loss * self.straight_loss_weight
                )

                total_actor_loss.backward()
                self.opt_actor.step()
                self.opt_actor.zero_grad()

                # critic loss

                values = self.critic(cat((states, past_actions), dim = -1))
                critic_loss = hl_gauss(values, returns).mean()

                critic_loss.backward()
                self.opt_critic.step()
                self.opt_critic.zero_grad()

# main

def main(
    env_name = 'LunarLander-v3',
    num_episodes = 2000,
    num_envs = 8,
    max_timesteps = 500,
    actor_hidden_dim = 64,
    actor_flow_timesteps = (2, 5),
    critic_hidden_dim = 64,
    critic_pred_num_bins = 500,
    minibatch_size = 128,
    lr = 0.0003,
    betas = (0.9, 0.99),
    lam = 0.95,
    gamma = 0.99,
    eps_clip = 0.2,
    cautious_factor = 0.1,
    ema_decay = 0.9,
    init_conc = 2.,
    update_timesteps = 2048,
    velocity_loss_weight = 0.1,
    straight_loss_weight = 2.0,
    epochs = 4,
    seed = None,
    render = True,
    render_every_eps = 100,
    save_every = 500,
    clear_videos = True,
    video_folder = './lunar-recording-recurrent-flow',
    save_path = './recurrent_flow_ppo.pt',
    load = False
):
    if exists(seed):
        torch.manual_seed(seed)
        np.random.seed(seed)

    def make_env(idx):
        env = gym.make(
            env_name,
            render_mode = 'rgb_array' if (render and idx == 0) else None,
            continuous = True,
            max_episode_steps = max_timesteps
        )

        if render and idx == 0:
            if clear_videos:
                rmtree(video_folder, ignore_errors = True)

            env = gym.wrappers.RecordVideo(
                env = env,
                video_folder = video_folder,
                name_prefix = 'lunar-video',
                episode_trigger = lambda eps_num: divisible_by(eps_num, render_every_eps),
                disable_logger = True
            )

        return env

    envs = [make_env(i) for i in range(num_envs)]

    state_dim = envs[0].observation_space.shape[0]
    num_actions = envs[0].action_space.shape[0]
    bounds = (torch.from_numpy(envs[0].action_space.low), torch.from_numpy(envs[0].action_space.high))

    agent = RecurrentFlowPPO(
        state_dim,
        num_actions,
        actor_hidden_dim,
        critic_hidden_dim,
        critic_pred_num_bins,
        epochs,
        minibatch_size,
        lr,
        betas,
        lam,
        gamma,
        cautious_factor,
        eps_clip,
        ema_decay,
        bounds = bounds,
        init_conc = init_conc,
        actor_flow_timesteps = actor_flow_timesteps,
        velocity_loss_weight = velocity_loss_weight,
        straight_loss_weight = straight_loss_weight,
        save_path = save_path
    ).to(device)

    if load:
        agent.load()

    states = np.stack([
        env.reset(seed = (seed + i) if exists(seed) else None)[0]
        for i, env in enumerate(envs)
    ])

    past_actions = np.zeros((num_envs, num_actions), dtype = np.float32)
    episode_returns = np.zeros(num_envs, dtype = np.float64)

    all_rewards = []
    recent_rewards = deque(maxlen = 20)
    steps_per_env = max(1, update_timesteps // num_envs)
    episodes_done = 0
    next_save_ep = save_every

    pbar = tqdm(total = num_episodes, desc = 'episodes')

    while episodes_done < num_episodes:
        env_memories = [[] for _ in range(num_envs)]
        cycle_steps = agent.sample_cycle_steps()

        for step in range(steps_per_env):
            state_tensor = torch.from_numpy(states).float().to(device)
            past_action_tensor = torch.from_numpy(past_actions).float().to(device)

            with torch.no_grad():
                actions, noises, log_probs = agent.ema_actor.sample(
                    state_tensor,
                    steps = cycle_steps,
                    return_noise_and_log_prob = True
                )
                values = agent.ema_critic.forward_eval(cat((state_tensor, past_action_tensor), dim = -1))

            actions_np = actions.cpu().numpy()
            next_states, rewards, terminated, truncated, _ = zip(*(
                env.step(action) for env, action in zip(envs, actions_np)
            ))

            next_states = np.stack(next_states)
            rewards = np.asarray(rewards, dtype = np.float32)
            terminated = np.asarray(terminated, dtype = bool)
            truncated = np.asarray(truncated, dtype = bool)
            episode_returns += rewards

            is_last_step = (step == steps_per_env - 1)
            episode_dones = terminated | truncated
            is_boundaries = episode_dones | is_last_step
            needs_bootstrap = is_boundaries & (~terminated)

            if needs_bootstrap.any():
                idx = np.where(needs_bootstrap)[0]
                bootstrap_in = cat((
                    torch.from_numpy(next_states[idx]).float().to(device),
                    actions[idx]
                ), dim = -1)

                with torch.no_grad():
                    next_values = agent.ema_critic.forward_eval(bootstrap_in)
                    rewards[idx] += agent.gamma * agent.critic_hl_gauss_loss(next_values).cpu().numpy()

            for i, env in enumerate(envs):
                env_memories[i].append(Memory(
                    state_tensor[i],
                    actions[i],
                    noises[i],
                    log_probs[i],
                    past_action_tensor[i],
                    float(rewards[i]),
                    bool(is_boundaries[i]),
                    values[i]
                ))

                if episode_dones[i]:
                    all_rewards.append(episode_returns[i])
                    recent_rewards.append(episode_returns[i])
                    episode_returns[i] = 0.0
                    next_states[i], _ = env.reset()
                    past_actions[i] = 0.0
                    episodes_done += 1
                    pbar.update(1)
                else:
                    past_actions[i] = actions_np[i]

            states = next_states

        memories = [memory for buffer in env_memories for memory in buffer]

        if len(all_rewards) > 0:
            rewards_tensor = tensor(all_rewards)
            tqdm.write(f'ep {episodes_done:4d} | mean reward: {rewards_tensor.mean().item():7.2f} | max reward: {rewards_tensor.amax().item():7.2f}')
            all_rewards.clear()

        if len(recent_rewards) > 0:
            pbar.set_postfix(avg20 = f'{sum(recent_rewards) / len(recent_rewards):.1f}')

        agent.learn(memories, steps = cycle_steps)

        if episodes_done >= next_save_ep:
            agent.save()
            next_save_ep += save_every

    pbar.close()
    agent.save()

    for env in envs:
        env.close()

if __name__ == '__main__':
    fire.Fire(main)
