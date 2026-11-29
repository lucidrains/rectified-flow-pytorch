from copy import deepcopy

import pytest
import torch
from torch import nn

from rectified_flow_pytorch import (
    RectifiedFlow,
    NanoFlow,
    Unet,
    FiT,
    PatchZScore,
    PatchZScoreFlow,
)
from rectified_flow_pytorch.welford_normalizer import WelfordNormalizer

param = pytest.mark.parametrize


@param('shape, patch_size, channels_last', [
    ((4, 3, 32, 32), 4, False),
    ((4, 3, 32, 48), (4, 8), False),
    ((4, 32, 32, 3), 4, True),
    ((4, 7, 32), 4, False),
    ((4, 32, 7), 4, True),
    ((4, 7, 32), (8,), False),
    ((2, 3, 8, 16, 16), 2, False),
    ((2, 3, 8, 16, 16), (2, 4, 4), False),
    ((2, 3, 8, 16, 16), (1, 4, 4), False),
    ((2, 8, 16, 16, 3), (2, 4, 4), True),
])
@param('log_std', (False, True))
@param('shared_std', (False, True))
def test_patch_zscore_roundtrip(shape, patch_size, channels_last, log_std, shared_std):
    torch.manual_seed(0)

    pz = PatchZScore(
        patch_size = patch_size,
        log_std = log_std,
        shared_std = shared_std,
        channels_last = channels_last
    )
    x = torch.randn(shape) * 3. + 2.

    encoded = pz.encode(x)
    assert encoded.shape[1:] == pz.encoded_shape(x.shape[1:])

    decoded = pz.decode(encoded)
    assert decoded.shape == x.shape
    torch.testing.assert_close(decoded, x, rtol = 1e-4, atol = 1e-4)


@param('channels_last', (False, True))
@param('log_std', (False, True))
def test_channel_groups_1d_robot_actions(channels_last, log_std):
    # 7-DoF robot arm: (x, y, z) + (rx, ry, rz) + (gripper)

    torch.manual_seed(0)
    pz = PatchZScore(patch_size = 8, channel_groups = (3, 3, 1), log_std = log_std, channels_last = channels_last)

    x = torch.randn(4, 32, 7) if channels_last else torch.randn(4, 7, 32)
    encoded = pz.encode(x)

    # 7 * 8 (z) + 7 (mean) + 3 (grouped stds) = 66

    expected_dim = 7 * 8 + 7 + 3
    assert encoded.shape[1:] == ((4, expected_dim) if channels_last else (expected_dim, 4))
    assert encoded.shape[1:] == pz.encoded_shape(x.shape[1:])

    decoded = pz.decode(encoded)
    torch.testing.assert_close(decoded, x, rtol = 1e-4, atol = 1e-4)

    # straight motion along +x with tiny jitter on y/z should NOT blow up y/z under isotropic (3, 3, 1)

    t = torch.linspace(0., 1., 32).view(1, 1, 32)
    straight = torch.zeros(2, 7, 32)
    straight[:, 0:1] = t * 1.0
    straight[:, 1:3] = torch.randn(2, 2, 32) * 1e-4
    if channels_last:
        straight = straight.transpose(1, 2)

    z, _, _ = pz.split(pz.encode(straight))
    assert z[:, 1:3].abs().max() < 0.05


@param('log_std', (False, True))
@param('shared_std', (False, True))
def test_flat_patches_exact_and_finite_grad(log_std, shared_std):
    pz = PatchZScore(patch_size = 4, log_std = log_std, shared_std = shared_std)

    for shape in ((2, 4, 16), (2, 3, 16, 16), (2, 3, 8, 8, 8)):
        x = torch.full(shape, 0.75, requires_grad = True)
        encoded = pz.encode(x)
        decoded = pz.decode(encoded)

        assert torch.isfinite(encoded).all()
        assert torch.isfinite(decoded).all()
        torch.testing.assert_close(decoded, x, rtol = 1e-5, atol = 1e-5)

        decoded.sum().backward()
        assert torch.isfinite(x.grad).all()


def test_multiscale_1d_actions_equal_z_variance():
    torch.manual_seed(0)
    gross = torch.randn(8, 3, 16) * 5.0 + 10.0
    fine = torch.randn(8, 3, 16) * 1e-3 - 2.0
    actions = torch.cat((gross, fine), dim = -1)

    pz = PatchZScore(patch_size = 8, eps = 1e-5, log_std = True)
    encoded = pz.encode(actions)

    z, mean, log_std = pz.split(encoded)

    gross_z_std = z[:, :, :2].std()
    fine_z_std = z[:, :, 2:].std()

    torch.testing.assert_close(gross_z_std, torch.tensor(1.0), atol = 0.05, rtol = 0.05)
    torch.testing.assert_close(fine_z_std, torch.tensor(1.0), atol = 0.05, rtol = 0.05)

    recovered = pz.decode(encoded)
    torch.testing.assert_close(recovered, actions, rtol = 1e-4, atol = 1e-5)


def test_dsd_small_scale_z_loss_weight():
    pz = PatchZScore(patch_size = 2, shared_std = True)

    # half flat patches (std ~ 0), half high-contrast patches (std ~ 0.5)

    flat = torch.full((2, 3, 8, 8), 0.5)
    textured = torch.randn(2, 3, 8, 8) * 0.5 + 0.5
    imgs = torch.cat((flat, textured), dim = 0)

    encoded, w = pz.encode(imgs, loss_weight_threshold = 0.05, min_z_loss_weight = 0.1)

    assert w.shape == encoded.shape
    z_w, mean_w, scale_w = pz.split(w)

    # flat patches down-weighted to min_weight on z, full 1.0 on mean & scale

    torch.testing.assert_close(z_w[:2], torch.full_like(z_w[:2], 0.1))
    torch.testing.assert_close(mean_w, torch.ones_like(mean_w))
    torch.testing.assert_close(scale_w, torch.ones_like(scale_w))

    # high-contrast patches get full 1.0 on z

    assert z_w[2:].mean() > 0.95


@param('log_std', (False, True))
@param('shared_std', (False, True))
@param('small_scale_threshold', (None, 0.02))
def test_patch_zscore_flow_2d_unet_and_fit(log_std, shared_std, small_scale_threshold):
    torch.manual_seed(0)
    patch_size = 4
    pz = PatchZScore(patch_size = patch_size, shared_std = shared_std)
    enc_channels = pz.encoded_channels(3, spatial_ndim = 2)
    assert enc_channels == (3 * 17 + 1 if shared_std else 3 * 18)

    images = torch.rand(4, 3, 32, 32)

    unet = Unet(dim = 16, dim_mults = (1, 2), channels = enc_channels)
    rf = RectifiedFlow(unet, predict = 'clean', auto_normalize = True)
    pf = PatchZScoreFlow(
        rf,
        patch_size = patch_size,
        log_std = log_std,
        shared_std = shared_std,
        small_scale_threshold = small_scale_threshold
    )

    loss = pf(images)
    loss.backward()
    assert torch.isfinite(loss)

    sampled = pf.sample(batch_size = 2, steps = 4)
    assert sampled.shape == (2, 3, 32, 32)
    assert torch.isfinite(sampled).all()

    sampled_explicit = pf.sample(batch_size = 2, data_shape = (3, 32, 32), steps = 4)
    assert sampled_explicit.shape == (2, 3, 32, 32)

    fit = FiT(dim = 32, patch_size = 1, channels = enc_channels, depth = 2, heads = 2, dim_head = 16)
    rf_fit = RectifiedFlow(fit, predict = 'flow', data_normalize_fn = None, data_unnormalize_fn = None)
    pf_fit = PatchZScoreFlow(
        rf_fit,
        patch_size = patch_size,
        log_std = log_std,
        shared_std = shared_std,
        small_scale_threshold = small_scale_threshold
    )

    loss_fit = pf_fit(images)
    loss_fit.backward()
    assert pf_fit.sample(batch_size = 2, steps = 4).shape == (2, 3, 32, 32)


@param('channels_last', (False, True))
@param('log_std', (False, True))
@param('small_scale_threshold', (None, 0.05))
def test_patch_zscore_flow_1d_actions(channels_last, log_std, small_scale_threshold):
    torch.manual_seed(0)
    action_dim, seq_len, patch_size = 7, 32, 8
    groups = (3, 3, 1)
    enc_dim = action_dim * (patch_size + 1) + len(groups)

    if channels_last:
        actions = torch.randn(4, seq_len, action_dim)
        model = nn.Linear(enc_dim, enc_dim)
        norm_dim = -1
    else:
        actions = torch.randn(4, action_dim, seq_len)
        model = nn.Conv1d(enc_dim, enc_dim, 3, padding = 1)
        norm_dim = 1

    flow = NanoFlow(
        model,
        normalizer = WelfordNormalizer(dim = norm_dim),
        predict_clean = True
    )
    pf = PatchZScoreFlow(
        flow,
        patch_size = patch_size,
        log_std = log_std,
        channel_groups = groups,
        channels_last = channels_last,
        small_scale_threshold = small_scale_threshold
    )

    loss = pf(actions)
    loss.backward()
    assert torch.isfinite(loss)

    sampled = pf.sample(batch_size = 3, steps = 4)
    assert sampled.shape == (3, *actions.shape[1:])
    assert torch.isfinite(sampled).all()

    latent = pf.sample(batch_size = 4, image = actions, steps = 4, reverse = True)
    assert latent.shape[1:] == pf.patch_zscore.encoded_shape(actions.shape[1:])


def test_ema_shared_normalizer_respects_live_stats():
    torch.manual_seed(0)
    enc_channels = 3 * 5 + 1
    rf = RectifiedFlow(nn.Conv2d(enc_channels, enc_channels, 1), time_cond_kwarg = None, auto_normalize = True)
    pf = PatchZScoreFlow(rf, patch_size = 2, shared_std = True)

    pf_ema = deepcopy(pf)
    pf_ema.normalizer = pf.normalizer

    data = torch.randn(8, 3, 8, 8) * 5. + 10.
    pf(data)

    assert pf_ema.flow.normalizer.count.item() > 0
    sampled = pf_ema.sample(batch_size = 2, data_shape = (3, 8, 8), steps = 2)
    assert sampled.shape == (2, 3, 8, 8)
    assert sampled.mean().abs().item() > 1.0


def test_guard_against_default_neg_one_to_one():
    rf = RectifiedFlow(nn.Conv2d(18, 18, 1), time_cond_kwarg = None)
    with pytest.raises(AssertionError):
        PatchZScoreFlow(rf, patch_size = 2)


@param('log_std', (False, True))
@param('shared_std', (False, True))
@param('small_scale_threshold', (None, 0.02))
def test_patch_zscore_flow_3d_video_and_volumes(log_std, shared_std, small_scale_threshold):
    torch.manual_seed(0)
    patch_size = (2, 4, 4)
    pz = PatchZScore(patch_size = patch_size, shared_std = shared_std)
    enc_channels = pz.encoded_channels(3, spatial_ndim = 3)
    assert enc_channels == (3 * 33 + 1 if shared_std else 3 * 34)

    videos = torch.rand(2, 3, 8, 16, 16)
    model = nn.Conv3d(enc_channels, enc_channels, 3, padding = 1)

    rf = RectifiedFlow(model, time_cond_kwarg = None, predict = 'clean', auto_normalize = True)
    pf = PatchZScoreFlow(
        rf,
        patch_size = patch_size,
        log_std = log_std,
        shared_std = shared_std,
        small_scale_threshold = small_scale_threshold
    )

    loss = pf(videos)
    loss.backward()
    assert torch.isfinite(loss)

    sampled = pf.sample(batch_size = 2, steps = 4)
    assert sampled.shape == videos.shape
    assert torch.isfinite(sampled).all()

    latent = pf.sample(batch_size = 2, image = videos, steps = 4, reverse = True)
    assert latent.shape[1:] == pz.encoded_shape(videos.shape[1:])
