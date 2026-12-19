import math

import pytest
import torch
from torch import nn

from rectified_flow_pytorch import NanoFlow, RectifiedFlow
from rectified_flow_pytorch.welford_normalizer import WelfordNormalizer


@pytest.mark.parametrize('side, amplitude', [(2, 1000.), (256, 0.5), (256, 1.)])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize('operation', ['normalize', 'denormalize'])
def test_moments_are_computed_before_casting_to_input_dtype(side, amplitude, dtype, operation):
    data = torch.tensor([-amplitude, amplitude]).repeat(side * side // 2).reshape(1, 1, side, side)
    normalizer = WelfordNormalizer()
    normalizer.update(data)
    expected_std = math.sqrt(amplitude ** 2 + normalizer.eps)

    if operation == 'normalize':
        inputs = data.to(dtype)
        expected = data.double() / expected_std
    else:
        inputs = data.sign().to(dtype)
        expected = data.sign().double() * expected_std

    output = getattr(normalizer, operation)(inputs)
    assert output.dtype == dtype
    torch.testing.assert_close(output, expected.to(dtype), rtol = 1e-3, atol = 1e-5)


class ZeroVelocity(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros((), dtype = dtype))

    def forward(self, state, times = None):
        return torch.zeros_like(state) + self.anchor


@pytest.mark.parametrize('flow_type', [RectifiedFlow, NanoFlow])
@pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
def test_sampling_with_large_running_count_stays_finite(flow_type, dtype):
    normalizer = WelfordNormalizer()
    data = torch.tensor([-1., 1.]).repeat(256 * 256 // 2).reshape(1, 1, 256, 256)
    normalizer.update(data)
    kwargs = {'auto_normalize': normalizer} if flow_type is RectifiedFlow else {'normalizer': normalizer}
    flow = flow_type(ZeroVelocity(dtype), data_shape = (1, 256, 256), **kwargs)
    noise = torch.zeros_like(data, dtype = dtype)

    sampled = flow.sample(noise = noise, steps = 2)

    assert sampled.dtype == dtype
    torch.testing.assert_close(sampled, noise, rtol = 0., atol = 0.)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_half_precision_centering_uses_unrounded_mean(dtype):
    data = torch.tensor([[1.], [1. + torch.finfo(dtype).eps]], dtype = dtype, requires_grad = True)
    normalizer = WelfordNormalizer()
    normalizer.update(data)

    var, mean = torch.var_mean(data.detach().double(), dim = 0, correction = 0)
    centered = ((data.double() - mean) / (var + normalizer.eps).sqrt()).to(dtype)

    normalized = normalizer.normalize(data)
    torch.testing.assert_close(normalized, centered)
    torch.testing.assert_close(normalizer.denormalize(centered), data, atol = 0., rtol = 0.)

    normalized.sum().backward()
    expected_grad = (var + normalizer.eps).rsqrt().expand_as(data).to(dtype)
    torch.testing.assert_close(data.grad, expected_grad)


def test_half_precision_subtraction_does_not_overflow():
    data = torch.tensor([[-60000.], [60000.], [60000.], [60000.]], dtype = torch.float16)
    normalizer = WelfordNormalizer()
    normalizer.update(data)

    expected = data.new_tensor([[-3.], [1.], [1.], [1.]]) / math.sqrt(3.)
    torch.testing.assert_close(normalizer.normalize(data), expected)
