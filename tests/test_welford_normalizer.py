import math
import os
import tempfile

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import Module

from rectified_flow_pytorch import (
    NanoFlow,
    RectifiedFlow,
    Trainer,
    WelfordNormalizer,
)

param = pytest.mark.parametrize

class ConstantVelocity(Module):
    def __init__(self, velocity):
        super().__init__()
        self.velocity = nn.Parameter(velocity.clone())

    def forward(self, state, times = None):
        return self.velocity.expand_as(state)

def test_welford_update_matches_concatenated_batches():
    torch.manual_seed(0)

    batches = [torch.randn(4, 3, 8, 8) * 2. + 5. for _ in range(5)]
    data = torch.cat(batches)

    normalizer = WelfordNormalizer(data_shape = (3, 8, 8), dim = 1)

    for batch in batches:
        normalizer.update(batch)

    expected_mean = data.mean(dim = (0, 2, 3))
    expected_var = data.var(dim = (0, 2, 3), unbiased = False)
    actual_var = normalizer.m2 / normalizer.count

    torch.testing.assert_close(normalizer.mean.reshape(-1), expected_mean, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(actual_var.reshape(-1), expected_var, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(normalizer.count, data.new_tensor(data.shape[0] * data.shape[2] * data.shape[3]))

def test_welford_global_stats():
    torch.manual_seed(0)

    data = torch.randn(32, 3, 4, 4) * 3. + 2.
    normalizer = WelfordNormalizer(data_shape = (3, 4, 4), dim = None)
    normalizer.update(data)

    torch.testing.assert_close(normalizer.mean.reshape(()), data.mean(), rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close((normalizer.m2 / normalizer.count).reshape(()), data.var(unbiased = False), rtol = 1e-5, atol = 1e-5)

def test_normalize_denormalize_roundtrip():
    torch.manual_seed(0)

    data = torch.randn(16, 3, 8, 8) * 4. + 10.
    normalizer = WelfordNormalizer(data_shape = (3, 8, 8))
    normalizer.update(data)

    normalized = normalizer(data)
    torch.testing.assert_close(normalized.mean(dim = (0, 2, 3)), torch.zeros(3), rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(normalized.var(dim = (0, 2, 3), unbiased = False), torch.ones(3), rtol = 1e-5, atol = 1e-5)

    recovered = normalizer.denormalize(normalized)
    torch.testing.assert_close(recovered, data, rtol = 1e-5, atol = 1e-5)

def test_freeze_unfreeze_and_eval_do_not_update():
    torch.manual_seed(0)

    normalizer = WelfordNormalizer(data_shape = (3, 4, 4))
    normalizer.update(torch.randn(8, 3, 4, 4))

    count = normalizer.count.clone()
    mean = normalizer.mean.clone()

    normalizer.freeze()
    normalizer(torch.randn(8, 3, 4, 4) * 2. + 10.)
    torch.testing.assert_close(normalizer.count, count)
    torch.testing.assert_close(normalizer.mean, mean)

    normalizer.unfreeze()
    normalizer(torch.randn(8, 3, 4, 4) * 2. + 10.)
    assert normalizer.count > count

    count = normalizer.count.clone()
    mean = normalizer.mean.clone()

    normalizer.eval()
    normalizer(torch.randn(8, 3, 4, 4) * 3. + 20.)
    torch.testing.assert_close(normalizer.count, count)
    torch.testing.assert_close(normalizer.mean, mean)

    # explicit override beats the training mode flag

    normalizer(torch.randn(8, 3, 4, 4) * 3. + 20., update = True)
    assert normalizer.count > count
    count = normalizer.count.clone()

    normalizer.train()
    normalizer(torch.randn(8, 3, 4, 4) * 4. + 30., update = False)
    torch.testing.assert_close(normalizer.count, count)

    normalizer(torch.randn(8, 3, 4, 4) * 3. + 20.)
    assert normalizer.count > count

def test_rectified_flow_auto_normalize_end_to_end():
    data = torch.tensor([
        [6., -5.],
        [14., -3.],
        [10., -4.],
        [10., -4.]
    ])

    velocity = torch.tensor([0.5, -0.25])
    flow = RectifiedFlow(ConstantVelocity(velocity), data_shape = (2,), auto_normalize = True)

    for _ in range(4):
        flow(data)

    expected_mean = data.mean(dim = 0)
    expected_var = data.var(dim = 0, unbiased = False)

    torch.testing.assert_close(flow.normalizer.mean.reshape(-1), expected_mean, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close((flow.normalizer.m2 / flow.normalizer.count).reshape(-1), expected_var, rtol = 1e-5, atol = 1e-5)

    noise = torch.tensor([[1., -1.], [0.5, 0.25]])
    generated = flow.sample(noise = noise, batch_size = 2, steps = 2)

    expected = flow.normalizer.denormalize(noise + velocity)
    torch.testing.assert_close(generated, expected, rtol = 1e-4, atol = 1e-4)

    recovered = flow.sample(image = generated, batch_size = 2, steps = 2, reverse = True)
    torch.testing.assert_close(recovered, noise, rtol = 1e-4, atol = 1e-4)

    # eval and frozen stats must not move

    count = flow.normalizer.count.clone()
    flow.eval()
    flow(data * 2.)
    torch.testing.assert_close(flow.normalizer.count, count)
    flow.train()

    flow.normalizer.freeze()
    flow(data * 3.)
    torch.testing.assert_close(flow.normalizer.count, count)

    flow.normalizer.unfreeze()
    flow(data * 3.)
    assert flow.normalizer.count > count

def test_trainer_freezes_detected_normalizer(tmp_path):
    class VectorDataset:
        def __init__(self, data):
            self.data = data

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            return self.data[index]

    data = torch.randn(8, 2)
    flow = RectifiedFlow(ConstantVelocity(torch.tensor([0.5, -0.25])), auto_normalize = True)

    trainer = Trainer(
        flow,
        dataset = VectorDataset(data),
        batch_size = 2,
        num_train_steps = 2,
        checkpoints_folder = str(tmp_path / 'checkpoints'),
        results_folder = str(tmp_path / 'results'),
        save_results_every = 10 ** 6,
        freeze_normalizer_after_steps = 1,
        use_ema = True,
        accelerate_kwargs = dict(cpu = True)
    )

    trainer()

    normalizer = trainer.accelerator.unwrap_model(trainer.model).normalizer
    assert normalizer.frozen
    assert trainer.ema_model.ema_model.normalizer is normalizer
    torch.testing.assert_close(normalizer.count, torch.tensor(2.))

@param('side, amplitude', [(2, 1000.), (256, 0.5), (256, 1.)])
@param('dtype', (torch.float16, torch.bfloat16, torch.float32, torch.float64))
@param('operation', ('normalize', 'denormalize'))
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

@param('flow_type', (RectifiedFlow, NanoFlow))
@param('dtype', (torch.float16, torch.float32))
def test_sampling_with_large_running_count_stays_finite(flow_type, dtype):
    normalizer = WelfordNormalizer()
    data = torch.tensor([-1., 1.]).repeat(256 * 256 // 2).reshape(1, 1, 256, 256)
    normalizer.update(data)

    kwargs = dict(auto_normalize = normalizer) if flow_type is RectifiedFlow else dict(normalizer = normalizer)
    flow = flow_type(ConstantVelocity(torch.zeros((), dtype = dtype)), data_shape = (1, 256, 256), **kwargs)
    noise = torch.zeros_like(data, dtype = dtype)

    sampled = flow.sample(noise = noise, steps = 2)

    assert sampled.dtype == dtype
    torch.testing.assert_close(sampled, noise, rtol = 0., atol = 0.)

@param('dtype', (torch.float16, torch.bfloat16))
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

def test_half_precision_subtraction_and_broadcasting():
    data = torch.tensor([[-60000.], [60000.], [60000.], [60000.]], dtype = torch.float16)
    normalizer = WelfordNormalizer()
    normalizer.update(data)

    expected = data.new_tensor([[-3.], [1.], [1.], [1.]]) / math.sqrt(3.)
    torch.testing.assert_close(normalizer.normalize(data), expected)

    # functional casting also supports broadcasting inputs against multi-channel stats

    channel_normalizer = WelfordNormalizer(data_shape = (3, 4, 4))
    channel_normalizer.update(torch.randn(4, 3, 4, 4))

    single_channel = torch.randn(2, 1, 4, 4, dtype = torch.float16)
    normalized = channel_normalizer.normalize(single_channel)
    assert normalized.shape == (2, 3, 4, 4)
    assert normalized.dtype == torch.float16

    denormalized = channel_normalizer.denormalize(single_channel)
    assert denormalized.shape == (2, 3, 4, 4)
    assert denormalized.dtype == torch.float16

def _distributed_worker(rank, world_size, init_file):
    dist.init_process_group(
        backend = 'gloo',
        init_method = f'file://{init_file}',
        rank = rank,
        world_size = world_size
    )

    normalizer = WelfordNormalizer(data_shape = (2,))

    local_data = torch.tensor([[1., 2.], [3., 4.], [3., 4.]]) if rank == 0 else torch.tensor([[5., 6.]])
    normalizer.update(local_data)

    # unequal per-rank counts, combined exactly

    torch.testing.assert_close(normalizer.mean.reshape(-1), torch.tensor([3., 4.]), rtol = 1e-6, atol = 1e-6)
    torch.testing.assert_close((normalizer.m2 / normalizer.count).reshape(-1), torch.tensor([2., 2.]), rtol = 1e-6, atol = 1e-6)
    torch.testing.assert_close(normalizer.count, torch.tensor(4.))

    dist.destroy_process_group()

def test_welford_distributed_all_reduce():
    if not dist.is_available():
        pytest.skip('torch.distributed is unavailable')

    world_size = 2

    with tempfile.TemporaryDirectory() as folder:
        init_file = os.path.join(folder, 'init')

        torch.multiprocessing.spawn(
            _distributed_worker,
            args = (world_size, init_file),
            nprocs = world_size,
            join = True
        )
