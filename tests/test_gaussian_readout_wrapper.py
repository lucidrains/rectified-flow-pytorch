from copy import deepcopy

import pytest
import torch
from einops import einsum, rearrange
from ema_pytorch import EMA
from torch import nn
from torch.distributions import MultivariateNormal, kl_divergence
from torch.nn import Module

from rectified_flow_pytorch import (
    CensoredNormal,
    GaussianReadoutWrapper,
    NanoFlow,
    RectifiedFlow,
    Unet,
    XMWrapper,
)

param = pytest.mark.parametrize

class CondMLP(Module):
    def __init__(self, state_dim = 4, data_dim = 2, hidden_dim = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(data_dim + state_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.to_out = nn.Linear(hidden_dim, data_dim)

    def forward(self, x, times, state):
        h = self.net(torch.cat((x, state, rearrange(times, 'b -> b 1')), dim = -1))
        return self.to_out(h)

def test_censored_normal_exact_probability_entropy_and_grads():
    torch.manual_seed(0)

    loc = torch.tensor([-0.7, 0.85, 0.0])
    scale = torch.tensor([0.6, 0.5, 1.2])
    low = torch.tensor([-1., -2., -1.])
    high = torch.tensor([1., 1.5, 1.])

    p = CensoredNormal(loc, scale, low = low, high = high)
    q = CensoredNormal(loc + 0.3, scale * 0.8, low = low, high = high)

    # interior density + boundary point masses must integrate to 1
    eps = 1e-4
    for d in range(3):
        p_1d = CensoredNormal(loc[d], scale[d], low = low[d], high = high[d])
        grid = torch.linspace(low[d].item() + eps, high[d].item() - eps, 20000)
        total_mass = (torch.trapezoid(p_1d.log_prob(grid).exp(), grid) + p_1d.log_prob(low[d]).exp() + p_1d.log_prob(high[d]).exp()).item()
        assert abs(total_mass - 1.0) < 2e-3

    # closed-form mixed entropy matches Monte Carlo -E[log p(a)]
    samples = p.sample((100000,))
    assert (samples >= low).all() and (samples <= high).all()
    torch.testing.assert_close(p.entropy(), (-p.log_prob(samples)).mean(dim = 0), atol = 0.02, rtol = 0.04)

    # extreme wall case stays finite with entropy -> 0
    extreme = CensoredNormal(torch.tensor([20.]), torch.tensor([0.5]), low = -1., high = 1.)
    assert abs(extreme.entropy().item()) < 1e-4
    assert torch.isfinite(extreme.log_prob(torch.tensor([-1., 0., 1.]))).all()

    # KL upper bound >= MC censored KL
    assert (kl_divergence(p, q) >= (p.log_prob(samples) - q.log_prob(samples)).mean(dim = 0) - 0.02).all()

    # interior, boundary, and entropy gradients are finite
    loc_g, scale_g = loc.clone().requires_grad_(True), scale.clone().requires_grad_(True)
    pg = CensoredNormal(loc_g, scale_g, low = low, high = high)
    vals = torch.stack((low, 0.5 * (low + high), high), dim = 0)
    (-pg.log_prob(vals).mean() - 0.1 * pg.entropy().mean()).backward()
    assert torch.isfinite(loc_g.grad).all() and torch.isfinite(scale_g.grad).all()

@param('share_flow_mean', (True, False))
@param('detach_features', (True, False))
@param('bounds', (None, (-1., 1.)))
def test_joint_training_gradient_routing_and_sync_flow(share_flow_mean, detach_features, bounds):
    torch.manual_seed(0)

    model = CondMLP(state_dim = 4, data_dim = 2, hidden_dim = 32)
    flow = NanoFlow(model, times_cond_kwarg = 'times', data_shape = (2,))
    wrapped = GaussianReadoutWrapper(
        flow,
        share_flow_mean = share_flow_mean,
        detach_features = detach_features,
        bounds = bounds,
        var_hidden_dim = 16,
    )

    assert not any(k.startswith('backbone.') for k in wrapped.state_dict())
    assert (wrapped.gaussian_head.to_mean is None) == share_flow_mean

    state = torch.randn(8, 4)
    data = torch.randn(8, 2).clamp(-1., 1.) if bounds else torch.randn(8, 2)

    if share_flow_mean:
        with torch.no_grad():
            flow_t0 = model(torch.zeros_like(data), times = torch.zeros(8), state = state)
            expected = flow_t0.clamp(-1., 1.) if bounds else flow_t0
            torch.testing.assert_close(wrapped.gaussian_dist(state = state).mean, expected, atol = 1e-5, rtol = 1e-5)

    loss, bd = wrapped(data, state = state, return_loss_breakdown = True)
    torch.testing.assert_close(bd.total, bd.flow_loss + bd.gaussian_loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in wrapped.parameters())

    # detach_features gates gradients into the backbone when training Gaussian alone
    wrapped.zero_grad()
    wrapped(data, state = state, train_flow = False, train_gaussian = True).backward()
    backbone_has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.net.parameters())
    assert backbone_has_grad == (not detach_features)

    # symmetric Gaussian PPO + weighted sync_flow updates both heads cleanly
    wrapped.zero_grad()
    ppo_loss = -wrapped.log_prob(data, state = state, detach_features = False).mean()
    sync_loss = wrapped.sync_flow(data, weights = torch.rand(8) + 0.1, state = state)
    (ppo_loss + 0.1 * sync_loss).backward()
    assert model.to_out.weight.grad is not None and model.to_out.weight.grad.abs().sum() > 0

    g_samples = wrapped.sample(batch_size = 8, state = state, use_gaussian = True)
    assert g_samples.shape == data.shape
    if bounds:
        assert (g_samples >= -1.).all() and (g_samples <= 1.).all()

def test_conv_unet_welford_and_xm_ema_compatibility():
    torch.manual_seed(0)

    # Conv2d + Unet + WelfordNormalizer
    unet = Unet(dim = 8, dim_mults = (1, 2), channels = 3)
    rf = RectifiedFlow(unet, data_shape = (3, 8, 8), auto_normalize = True)
    wrapped_rf = GaussianReadoutWrapper(rf, var_hidden_dim = 8)
    imgs = torch.randn(4, 3, 8, 8) * 5. + 10.
    wrapped_rf(imgs).backward()
    assert wrapped_rf.sample_gaussian(batch_size = 4).shape == imgs.shape
    assert wrapped_rf.log_prob(imgs).shape == (4,)

    # nested XMWrapper + EMA + deepcopy + masked NLL
    model = CondMLP(state_dim = 4, data_dim = 2, hidden_dim = 24)
    flow = XMWrapper(NanoFlow(model, times_cond_kwarg = 'times', data_shape = (2,)), candidates = 2)
    wrapped = GaussianReadoutWrapper(flow, data_shape = (2,), share_flow_mean = True, var_hidden_dim = 16)
    ema = EMA(wrapped, beta = 0.9, include_online_model = False, forward_method_names = ('sample', 'sample_gaussian', 'gaussian_dist'))

    state, data = torch.randn(4, 4), torch.randn(4, 2)
    mask = torch.tensor([True, True, False, False])
    corrupted = data.clone()
    corrupted[~mask] = 999.
    torch.testing.assert_close(wrapped.gaussian_nll(data, state = state, mask = mask), wrapped.gaussian_nll(corrupted, state = state, mask = mask))

    with torch.no_grad():
        before = ema.gaussian_dist(state = state).mean.clone()
        for p in wrapped.parameters():
            p.add_(10.)
        torch.testing.assert_close(before, ema.gaussian_dist(state = state).mean)

    copied = deepcopy(wrapped)
    assert copied.backbone is not wrapped.backbone
    assert copied.sample_gaussian(state = state).shape == data.shape

def test_joint_training_and_gar_distillation_recover_conditional_gaussian():
    torch.manual_seed(42)

    def true_params(s):
        mu = torch.stack((0.8 * s[:, 0] - 0.5 * s[:, 1], -0.4 * s[:, 0] + 0.9 * s[:, 1]), dim = -1)
        sigma = torch.stack((0.15 + 0.35 * torch.sigmoid(s[:, 0]), 0.20 + 0.30 * torch.sigmoid(-s[:, 1])), dim = -1)
        return mu, sigma

    model = CondMLP(state_dim = 2, data_dim = 2, hidden_dim = 64)
    flow = NanoFlow(model, times_cond_kwarg = 'times', data_shape = (2,))
    wrapped = GaussianReadoutWrapper(flow, share_flow_mean = True, detach_features = True, var_hidden_dim = 64)

    opt = torch.optim.Adam(wrapped.parameters(), lr = 3e-3)
    for _ in range(400):
        s = torch.randn(128, 2)
        mu, sigma = true_params(s)
        loss = wrapped(mu + sigma * torch.randn_like(mu), state = s)
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        s_eval = torch.randn(512, 2)
        true_mu, true_sigma = true_params(s_eval)
        pred = wrapped.gaussian_dist(state = s_eval)
        assert (pred.mean - true_mu).abs().mean().item() < 0.12
        assert (pred.stddev - true_sigma).abs().mean().item() < 0.10

    # post-hoc frozen-backbone GAR distillation (forward-KL NLL)
    fresh = GaussianReadoutWrapper(flow, share_flow_mean = True, detach_features = True, var_hidden_dim = 64)
    opt_gar = torch.optim.Adam(fresh.gaussian_head.parameters(), lr = 5e-3)
    before = [p.detach().clone() for p in flow.parameters()]

    for _ in range(150):
        loss = fresh.distill_gaussian(num_teacher_samples = 16, sample_kwargs = dict(steps = 8), state = torch.randn(32, 2))
        opt_gar.zero_grad()
        loss.backward()
        opt_gar.step()

    for p0, p1 in zip(before, flow.parameters()):
        torch.testing.assert_close(p0, p1)

    with torch.no_grad():
        pred_gar = fresh.gaussian_dist(state = s_eval)
        assert (pred_gar.stddev - true_sigma).abs().mean().item() < 0.15

@param('var_probe_mode', ('basis', 'rademacher'))
@param('bounds', (None, (-1., 1.)))
def test_analytical_variance_zero_params_grads_and_fixed_std(var_probe_mode, bounds):
    torch.manual_seed(0)

    model = CondMLP(state_dim = 4, data_dim = 2, hidden_dim = 32)
    flow = NanoFlow(model, times_cond_kwarg = 'times', data_shape = (2,))
    wrapped = GaussianReadoutWrapper(
        flow,
        analytical_variance = True,
        var_probe_time = 0.75,
        var_probe_mode = var_probe_mode,
        var_probe_samples = 2,
        bounds = bounds,
    )

    assert wrapped.gaussian_head is None
    assert sum(p.numel() for p in wrapped.parameters()) == sum(p.numel() for p in flow.parameters())

    state = torch.randn(8, 4)
    data = torch.randn(8, 2).clamp(-1., 1.) if bounds else torch.randn(8, 2)

    loss, bd = wrapped(data, state = state, return_loss_breakdown = True)
    assert bd.gaussian_loss.item() == 0.
    loss.backward()

    wrapped.zero_grad()
    (-wrapped.log_prob(data, state = state, detach_features = False).mean()).backward()
    assert model.to_out.weight.grad is not None and model.to_out.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    ema = EMA(wrapped, beta = 0.9, include_online_model = False, forward_method_names = ('sample', 'sample_gaussian', 'gaussian_dist'))
    assert ema.sample_gaussian(state = state).shape == data.shape
    assert deepcopy(wrapped).sample_gaussian(state = state).shape == data.shape

    # fixed_std skips finite-difference probes (1 backbone call at t = 0)
    with torch.no_grad():
        ref = wrapped.gaussian_dist(state = state, detach_features = True)

    calls, orig_fwd = 0, model.forward
    def counted_fwd(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_fwd(*args, **kwargs)
    model.forward = counted_fwd
    try:
        fast = wrapped.gaussian_dist(state = state, fixed_std = ref.scale)
    finally:
        model.forward = orig_fwd

    assert calls == 1
    torch.testing.assert_close(fast.loc, ref.loc)
    torch.testing.assert_close(fast.scale, ref.scale)

def test_analytical_variance_recovers_heteroskedastic_and_full_covariance():
    torch.manual_seed(42)

    def true_params(s):
        mu = torch.stack((0.8 * s[:, 0] - 0.5 * s[:, 1], -0.4 * s[:, 0] + 0.9 * s[:, 1]), dim = -1)
        sigma = torch.stack((0.15 + 0.55 * torch.sigmoid(s[:, 0]), 0.15 + 0.55 * torch.sigmoid(-s[:, 1])), dim = -1)
        return mu, sigma

    model = CondMLP(state_dim = 2, data_dim = 2, hidden_dim = 128)
    flow = NanoFlow(model, times_cond_kwarg = 'times', data_shape = (2,))
    wrapped_diag = GaussianReadoutWrapper(flow, analytical_variance = True, var_probe_time = 0.5, var_probe_delta = 0.25)
    wrapped_full = GaussianReadoutWrapper(flow, analytical_variance = True, var_probe_time = 0.5, var_probe_delta = 0.25, full_covariance = True)

    rho = 0.7
    opt = torch.optim.Adam(flow.parameters(), lr = 3e-3)
    for _ in range(1500):
        s = torch.randn(256, 2)
        mu, sigma = true_params(s)
        e1 = torch.randn(256)
        e2 = rho * e1 + (1. - rho ** 2) ** 0.5 * torch.randn(256)
        loss = wrapped_diag(mu + sigma * torch.stack((e1, e2), dim = -1), state = s)
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        s_eval = torch.randn(512, 2)
        true_mu, true_sigma = true_params(s_eval)

        d_diag = wrapped_diag.gaussian_dist(state = s_eval)
        assert (d_diag.mean - true_mu).abs().mean().item() < 0.12
        assert (d_diag.stddev - true_sigma).abs().mean().item() < 0.08

        d_full = wrapped_full.gaussian_dist(state = s_eval)
        assert isinstance(d_full, MultivariateNormal)
        cov = d_full.covariance_matrix
        pred_std = einsum(cov, 'b i i -> b i').sqrt()
        pred_rho = cov[:, 0, 1] / (pred_std[:, 0] * pred_std[:, 1])
        assert (pred_std - true_sigma).abs().mean().item() < 0.06
        assert abs(pred_rho.mean().item() - rho) < 0.12
        assert wrapped_full.sample_gaussian(state = s_eval).shape == (512, 2)
        assert wrapped_full.log_prob(true_mu, state = s_eval).shape == (512,)
