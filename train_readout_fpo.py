# /// script
# dependencies = [
#   "einops",
#   "ema-pytorch",
#   "fire",
#   "gymnasium[box2d]",
#   "hl-gauss-pytorch",
#   "hyper-connections",
#   "mean-conc-beta>=0.2.0",
#   "numpy",
#   "rectified-flow-pytorch",
#   "torch",
#   "torch-einops-utils",
#   "tqdm",
#   "x-ppo"
# ]
# ///

# Gaussian Distillation of Flow Policies
# Saied, Sheebaelhamd, Vernade, Fleuret - https://arxiv.org/abs/2610.40271

from collections import namedtuple
from functools import partial
from pathlib import Path

import fire
import gymnasium as gym
import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch import as_tensor, cat, nn, stack, zeros
from torch.distributions import kl_divergence
from torch.nn import Module, ModuleList
from torch.utils.data import DataLoader, TensorDataset

from einops import einsum, pack, rearrange, reduce
from ema_pytorch import EMA
from hl_gauss_pytorch import HLGaussLoss
from hyper_connections import HyperConnections
from torch_einops_utils import clamp, pack_with_inverse, z_score
from torch_einops_utils.device import module_device
from x_ppo import calc_gae, ppo_actor_loss, spo_actor_loss

from rectified_flow_pytorch import BetaReadout, DistReadoutWrapper, GaussianReadout, NanoFlow

# rollout record

RolloutStep = namedtuple('RolloutStep', [
    'states', 'past_actions', 'actions', 'rewards',
    'masks', 'done_masks', 'values', 'next_values',
])

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def divisible_by(num, den):
    return (num % den) == 0

def uniform_time_schedule(shape, device = None, max_time = 1.):
    return torch.rand(shape, device = device) * max_time

def make_env_kwargs(env_name):
    is_continuous = 'lunar' in env_name.lower() or 'continuous' in env_name.lower()
    return dict(continuous = True) if is_continuous else dict()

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
        freqs = einsum(x, self.weights, 'b, d -> b d') * 2 * torch.pi
        embed, _ = pack((x, freqs.sin(), freqs.cos()), 'b *')
        return embed

class FlowActor(Module):
    def __init__(self, state_dim, hidden_dim, num_actions, *, predict_clean = True, bounds = (-1., 1.), init_std = 0.6, dim_time = 16, mlp_depth = 3):
        super().__init__()
        self.predict_clean = predict_clean
        self.num_actions = num_actions
        dim_hidden = hidden_dim * 2

        low, high = (as_tensor(b, dtype = torch.float32) for b in bounds)
        self.register_buffer('prior_center', 0.5 * (low + high), persistent = False)
        self.register_buffer('prior_var', as_tensor(init_std, dtype = torch.float32).square(), persistent = False)

        self.to_time_emb = nn.Sequential(
            RandomFourierEmbed(dim_time),
            nn.Linear(dim_time + 1, dim_time),
            nn.SiLU()
        )
        self.net = SimBa(state_dim + dim_time + num_actions, dim_hidden = dim_hidden, depth = mlp_depth)
        self.to_out = nn.Linear(dim_hidden, num_actions)

        nn.init.normal_(self.to_out.weight, std = 0.01)
        nn.init.zeros_(self.to_out.bias)

    def forward(self, noised_actions, *, state, time):
        inp = cat((noised_actions, state, self.to_time_emb(time)), dim = -1)
        residual = self.to_out(self.net(inp))

        # Bayes-optimal Gaussian prior skip so step-0 analytical readout starts at init_std / init_conc

        t = rearrange(time, 'b -> b 1')
        denom = (1. - t).square() + t.square() * self.prior_var
        coeff = (t * self.prior_var) / denom if self.predict_clean else (t * self.prior_var - (1. - t)) / denom
        return self.prior_center + coeff * (noised_actions - t * self.prior_center) + residual

class Critic(Module):
    def __init__(self, state_dim, num_actions, hidden_dim, dim_pred = 1, mlp_depth = 3):
        super().__init__()
        self.net = SimBa(state_dim + num_actions, dim_hidden = hidden_dim, depth = mlp_depth)
        self.value_head = nn.Linear(hidden_dim, dim_pred)

    def forward(self, x):
        return self.value_head(self.net(x))

# agent

class ReadoutPPO(Module):
    def __init__(
        self,
        state_dim,
        num_actions,
        *,
        actor_hidden_dim = 32,
        critic_hidden_dim = 64,
        critic_pred_num_bins = 250,
        epochs = 6,
        minibatch_size = 256,
        lr = 1e-3,
        betas = (0.9, 0.99),
        lam = 0.95,
        gamma = 0.99,
        eps_clip = 0.2,
        use_spo = False,
        max_grad_norm = 1.,
        ema_decay = 0.9,
        bounds = (-1., 1.),
        actor_flow_timesteps = 4,
        predict_clean = True,
        readout_dist = 'beta',
        analytical = True,
        lock_analytical_scale = None,
        probe_time = 0.75,
        param_hidden_dim = 64,
        init_std = 0.6,
        init_conc = None,
        awr_flow_weight = 0.1,
        entropy_coef = 0.001,
        kl_threshold = 0.05,
        oob_mean_weight = 0.05,
        reward_range = (-300., 300.),
        save_path = './readout_fpo.pt'
    ):
        super().__init__()
        assert readout_dist in ('gaussian', 'beta') and actor_flow_timesteps >= 2
        self.num_actions = num_actions

        # keep analytical Beta concentration differentiable so PPO + entropy regulate exploration

        self.lock_analytical_scale = default(lock_analytical_scale, readout_dist != 'beta') and analytical

        low, high = bounds
        self.register_buffer('action_low', as_tensor(low, dtype = torch.float32), persistent = False)
        self.register_buffer('action_high', as_tensor(high, dtype = torch.float32), persistent = False)

        # build readout distribution first so its matched prior std initializes the flow skip

        if readout_dist == 'beta':
            readout = BetaReadout(
                bounds = bounds,
                init_conc = default(init_conc, 2.5 if analytical else 4.),
                max_conc = 100. if analytical else 200.
            )
        else:
            readout = GaussianReadout(
                bounds = bounds,
                init_std = init_std,
                min_std = 0.08 if analytical else 1e-2,
                max_std = 1.5
            )

        prior_init_std = readout.init_prior_std(probe_time = probe_time)
        max_time = max(1. - 1. / actor_flow_timesteps, probe_time) if predict_clean else 1.

        actor_net = FlowActor(state_dim, actor_hidden_dim, num_actions, predict_clean = predict_clean, bounds = bounds, init_std = prior_init_std)
        flow_actor = NanoFlow(
            actor_net,
            times_cond_kwarg = 'time',
            data_shape = (num_actions,),
            predict_clean = predict_clean,
            clean_loss_in_flow_space = False,
            schedule_fn = partial(uniform_time_schedule, max_time = max_time)
        )
        self.actor = DistReadoutWrapper(
            flow_actor,
            readout,
            data_shape = (num_actions,),
            analytical = analytical,
            probe_time = probe_time,
            param_hidden_dim = param_hidden_dim
        )

        # HL-Gauss categorical critic - https://arxiv.org/abs/2403.03950

        self.critic = Critic(state_dim, num_actions, critic_hidden_dim, dim_pred = critic_pred_num_bins)
        self.critic_hl_gauss = HLGaussLoss(min_value = reward_range[0], max_value = reward_range[1], num_bins = critic_pred_num_bins, clamp_to_range = True)

        ema_kwargs = dict(beta = ema_decay, include_online_model = False, update_model_with_ema_every = 1000)
        self.ema_actor = EMA(self.actor, forward_method_names = ('sample', 'sample_dist', 'dist'), **ema_kwargs)
        self.ema_critic = EMA(self.critic, **ema_kwargs)
        self.ema_actor.eval()
        self.ema_critic.eval()

        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr = lr, betas = betas)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr = lr, betas = betas)
        self.ema_actor.add_to_optimizer_post_step_hook(self.opt_actor)
        self.ema_critic.add_to_optimizer_post_step_hook(self.opt_critic)

        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.lam = lam
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.use_spo = use_spo
        self.max_grad_norm = max_grad_norm
        self.actor_flow_timesteps = actor_flow_timesteps
        self.oob_mean_weight = oob_mean_weight
        self.awr_flow_weight = awr_flow_weight
        self.entropy_coef = entropy_coef
        self.kl_threshold = kl_threshold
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

        if 'ema_actor' in data:
            self.ema_actor.load_state_dict(data['ema_actor'])
        else:
            self.ema_actor.copy_params_from_model_to_ema()

        if 'ema_critic' in data:
            self.ema_critic.load_state_dict(data['ema_critic'])
        else:
            self.ema_critic.copy_params_from_model_to_ema()

    @torch.no_grad()
    def act(self, states, *, use_readout = True, deterministic = False):
        states, unpack_batch = pack_with_inverse(states, '* d')

        if use_readout:
            raw = self.ema_actor.sample_dist(state = states, deterministic = deterministic)
        else:
            noise = zeros((states.shape[0], self.num_actions), device = states.device) if deterministic else None
            raw = self.ema_actor.sample(steps = self.actor_flow_timesteps, batch_size = states.shape[0], noise = noise, state = states)

        return unpack_batch(raw.clamp(self.action_low, self.action_high))

    def _readout_rl_loss(self, states, actions, advantages, old_log_probs, old_loc, old_scale):
        fixed_scale = old_scale if self.lock_analytical_scale else None
        dist = self.actor.dist(state = states, detach_features = False, fixed_scale = fixed_scale)

        log_probs = reduce(dist.log_prob(actions), 'b a -> b', 'sum')
        _, scale = self.actor.extract_params(dist)

        with torch.no_grad():
            kl = reduce(kl_divergence(self.actor.build_dist(old_loc, old_scale), dist), 'b a -> b', 'sum')
            keep_mask = ~(((advantages * (log_probs - old_log_probs)) > 0.) & (kl > self.kl_threshold))

        loss_fn = partial(spo_actor_loss, asymmetric = True) if self.use_spo else ppo_actor_loss
        loss = loss_fn(
            action_log_probs = log_probs,
            old_action_log_probs = old_log_probs,
            advantages = advantages,
            eps_clip = self.eps_clip,
            dual_clip = True,
            dual_clip_threshold = 3.,
            log_ratio_clamp = (-4., 4.),
            mask = keep_mask
        )

        if self.entropy_coef > 0.:
            loss = loss - self.entropy_coef * reduce(dist.entropy(), 'b a -> b', 'sum').mean()

        if self.oob_mean_weight > 0.:
            loss = loss + self.oob_mean_weight * reduce(self.actor.oob_mean_loss(dist), 'b a -> b', 'sum').mean()

        return loss, kl.mean(), scale.mean()

    def learn(self, rollout):
        batch = RolloutStep(*(stack(field) for field in zip(*rollout, strict = True)))

        # gae and returns

        with torch.no_grad():
            returns, gae = calc_gae(
                rewards = rearrange(batch.rewards, 't e -> e t'),
                values = self.critic_hl_gauss(rearrange(batch.values, 't e b -> e t b')),
                next_values = self.critic_hl_gauss(rearrange(batch.next_values, 't e b -> e t b')),
                masks = rearrange(batch.masks, 't e -> e t'),
                done_masks = rearrange(batch.done_masks, 't e -> e t'),
                gamma = self.gamma,
                lam = self.lam,
                use_accelerated = False,
                return_advantages = True
            )

            flat_advantages = z_score(rearrange(gae, 'e t -> (t e)'))
            flat_returns = rearrange(returns, 'e t -> (t e)')

        flat_states = rearrange(batch.states, 't e d -> (t e) d')
        flat_past = rearrange(batch.past_actions, 't e a -> (t e) a')
        flat_actions = rearrange(batch.actions, 't e a -> (t e) a')
        mb_size = min(self.minibatch_size, flat_states.shape[0])

        critic_dl = DataLoader(TensorDataset(flat_states, flat_past, flat_returns), batch_size = mb_size, shuffle = True)

        # snapshot old readout policy once before PPO epochs

        with torch.no_grad():
            if self.lock_analytical_scale:
                _, ema_scale = self.actor.extract_params(self.ema_actor.dist(state = flat_states, detach_features = True))
                old_dist = self.actor.dist(state = flat_states, detach_features = True, fixed_scale = ema_scale)
            else:
                old_dist = self.actor.dist(state = flat_states, detach_features = True)

            old_log_probs = reduce(old_dist.log_prob(flat_actions), 'b a -> b', 'sum')
            old_loc, old_scale = self.actor.extract_params(old_dist)

        actor_dl = DataLoader(
            TensorDataset(flat_states, flat_actions, flat_advantages, old_log_probs, old_loc, old_scale),
            batch_size = mb_size,
            shuffle = True
        )

        stats = dict(readout_loss = 0., flow_loss = 0., readout_kl = 0., readout_scale = 0.)
        num_steps = 0

        self.actor.train()
        self.critic.train()

        for _ in range(self.epochs):
            for c_states, c_past, c_returns in critic_dl:
                critic_loss = self.critic_hl_gauss(self.critic(cat((c_states, c_past), dim = -1)), c_returns).mean()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.opt_critic.step()
                self.opt_critic.zero_grad()

            for states, actions, advantages, old_lp, old_l, old_s in actor_dl:
                r_loss, r_kl, r_scale = self._readout_rl_loss(states, actions, advantages, old_lp, old_l, old_s)

                flow_loss = states.new_zeros(())
                if self.awr_flow_weight > 0.:
                    awr_w = clamp(clamp(advantages, -2., 2.).exp(), hi = 10.)
                    flow_loss = self.awr_flow_weight * self.actor.sync_flow(actions, state = states, weights = awr_w.detach())

                (r_loss + flow_loss).backward()
                torch.nn.utils.clip_grad_norm_(self.actor.flow_model.parameters(), self.max_grad_norm)
                if exists(self.actor.readout_head):
                    torch.nn.utils.clip_grad_norm_(self.actor.readout_head.parameters(), self.max_grad_norm)

                self.opt_actor.step()
                self.opt_actor.zero_grad()

                stats['readout_loss'] += r_loss.item()
                stats['flow_loss'] += flow_loss.item()
                stats['readout_kl'] += r_kl.item()
                stats['readout_scale'] += r_scale.item()
                num_steps += 1

        return {k: v / max(num_steps, 1) for k, v in stats.items()}

# evaluation

@torch.no_grad()
def evaluate_policy(agent, env_name = 'LunarLander-v3', num_episodes = 10, max_timesteps = 500, use_readout = True, seed = 1000):
    env = gym.make(env_name, **make_env_kwargs(env_name))
    rewards = []

    for eps in range(num_episodes):
        state, _ = env.reset(seed = seed + eps if exists(seed) else None)
        cum_r = 0.

        for _ in range(max_timesteps):
            action = agent.act(torch.from_numpy(state).float().to(agent.device), use_readout = use_readout)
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
    actor_flow_timesteps = 4,
    epochs = 6,
    minibatch_size = 256,
    lr = 1e-3,
    eps_clip = 0.2,
    use_spo = False,
    predict_clean = True,
    readout_dist = 'beta',
    analytical = True,
    lock_analytical_scale = None,
    probe_time = 0.75,
    init_std = 0.6,
    init_conc = None,
    awr_flow_weight = 0.1,
    entropy_coef = 0.001,
    eval_episodes = 10,
    eval_every_updates = 10,
    seed = 0,
    cpu = False,
    save_every = 100,
    save_path = './readout_fpo.pt',
    load = False
):
    device = torch.device('cpu' if cpu or not torch.cuda.is_available() else 'cuda:0')
    if exists(seed):
        torch.manual_seed(seed)
        np.random.seed(seed)

    env_kwargs = make_env_kwargs(env_name)
    envs = gym.vector.SyncVectorEnv(
        [lambda: gym.make(env_name, **env_kwargs) for _ in range(num_envs)],
        autoreset_mode = gym.vector.AutoresetMode.SAME_STEP
    )

    state_dim = envs.single_observation_space.shape[0]
    num_actions = envs.single_action_space.shape[0]
    bounds = (
        torch.from_numpy(envs.single_action_space.low).float(),
        torch.from_numpy(envs.single_action_space.high).float()
    )

    agent = ReadoutPPO(
        state_dim, num_actions,
        epochs = epochs,
        minibatch_size = minibatch_size,
        lr = lr,
        eps_clip = eps_clip,
        use_spo = use_spo,
        bounds = bounds,
        actor_flow_timesteps = actor_flow_timesteps,
        predict_clean = predict_clean,
        readout_dist = readout_dist,
        analytical = analytical,
        lock_analytical_scale = lock_analytical_scale,
        probe_time = probe_time,
        init_std = init_std,
        init_conc = init_conc,
        awr_flow_weight = awr_flow_weight,
        entropy_coef = entropy_coef,
        save_path = save_path
    ).to(device)

    if load:
        agent.load()

    horizon = max(1, update_timesteps // num_envs)
    num_updates = max(1, max_env_steps // (num_envs * horizon))

    obs, _ = envs.reset(seed = seed)
    past_actions = zeros((num_envs, num_actions), device = device)
    ep_returns = np.zeros(num_envs, dtype = np.float64)
    total_env_steps = 0
    scale_label = 'conc' if readout_dist == 'beta' else 'std'

    for update in tqdm(range(1, num_updates + 1), desc = 'updates'):
        rollout = []
        finished_rewards = []

        for _ in range(horizon):
            states = torch.from_numpy(obs).float().to(device)
            with torch.no_grad():
                values = agent.ema_critic.forward_eval(cat((states, past_actions), dim = -1))
                actions = agent.act(states)

            next_obs, rewards_np, terminated, truncated, infos = envs.step(actions.cpu().numpy())
            done = np.logical_or(terminated, truncated)
            ep_returns += rewards_np
            total_env_steps += num_envs

            bootstrap_obs = next_obs.copy()
            if 'final_obs' in infos:
                for idx in np.flatnonzero(truncated):
                    if exists(infos['final_obs'][idx]):
                        bootstrap_obs[idx] = infos['final_obs'][idx]

            next_states = torch.from_numpy(bootstrap_obs).float().to(device)
            with torch.no_grad():
                next_values = agent.ema_critic.forward_eval(cat((next_states, actions), dim = -1))
            next_values[torch.from_numpy(terminated).to(device)] = 0.

            rollout.append(RolloutStep(
                states = states,
                past_actions = past_actions,
                actions = actions,
                rewards = torch.from_numpy(rewards_np).float().to(device),
                masks = torch.from_numpy((~terminated).astype(np.float32)).to(device),
                done_masks = torch.from_numpy((~done).astype(np.float32)).to(device),
                values = values,
                next_values = next_values
            ))

            past_actions = actions.clone()
            for idx in np.flatnonzero(done):
                finished_rewards.append(float(ep_returns[idx]))
                ep_returns[idx] = 0.
                past_actions[idx] = 0.

            obs = next_obs

        stats = agent.learn(rollout)

        if finished_rewards:
            mean_r, max_r = float(np.mean(finished_rewards)), float(np.max(finished_rewards))
            print(
                f'[update {update} | {total_env_steps} steps] '
                f'mean: {mean_r:.1f} | max: {max_r:.1f} | '
                f'r_loss: {stats["readout_loss"]:.3f} | flow: {stats["flow_loss"]:.3f} | '
                f'kl: {stats["readout_kl"]:.4f} | {scale_label}: {stats["readout_scale"]:.2f}',
                flush = True
            )

        if eval_episodes > 0 and eval_every_updates > 0 and divisible_by(update, eval_every_updates):
            eval_r = evaluate_policy(agent, env_name, eval_episodes, max_timesteps, use_readout = True)
            eval_f = evaluate_policy(agent, env_name, eval_episodes, max_timesteps, use_readout = False)
            print(f'[eval @ {total_env_steps} steps] {readout_dist}: {eval_r:.1f} | flow ({actor_flow_timesteps} steps): {eval_f:.1f}', flush = True)

        if save_every > 0 and divisible_by(update, save_every):
            agent.save()

    if save_every > 0:
        agent.save()
    envs.close()

if __name__ == '__main__':
    fire.Fire(main)
