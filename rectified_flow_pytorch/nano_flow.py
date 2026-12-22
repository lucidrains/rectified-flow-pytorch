import torch
from torch.nn import Module
import torch.nn.functional as F

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def identity(t):
    return t

def append_dims(t, dims):
    shape = t.shape
    ones = ((1,) * dims)
    return t.reshape(*shape, *ones)

def jit_logit_normal_schedule(shape, device = None, mean = -0.8, std = 0.8):
    # JiT shifted logit-normal timestep schedule (https://arxiv.org/abs/2511.13720)
    return (torch.randn(shape, device = device) * std + mean).sigmoid()

def clean_to_flow(pred_clean, noised, times, eps = 5e-2):
    return (pred_clean - noised) / (1. - times).clamp_min(eps)

class NanoFlow(Module):
    def __init__(
        self,
        model: Module,
        times_cond_kwarg = None,
        data_shape = None,
        normalize_data_fn = identity,
        unnormalize_data_fn = identity,
        normalizer: Module | None = None,
        predict_clean = False,
        clean_loss_in_flow_space = True,
        schedule_fn = None,
        eps = 5e-2,
        max_timesteps = 100,
        loss_fn = F.mse_loss
    ):
        super().__init__()
        self.model = model
        self.times_cond_kwarg = times_cond_kwarg
        self.data_shape = data_shape

        # optional running normalizer, e.g. WelfordNormalizer, takes over the normalize fns

        self.normalizer = normalizer

        if exists(normalizer):
            assert normalize_data_fn in (None, identity), 'normalizer manages normalize_data_fn'
            assert unnormalize_data_fn in (None, identity), 'normalizer manages unnormalize_data_fn'

            normalize_data_fn = normalizer.normalize
            unnormalize_data_fn = normalizer.denormalize

        self.normalize_data_fn = default(normalize_data_fn, identity)
        self.unnormalize_data_fn = default(unnormalize_data_fn, identity)

        self.predict_clean = predict_clean # predicting x0
        self.clean_loss_in_flow_space = clean_loss_in_flow_space
        self.schedule_fn = default(schedule_fn, jit_logit_normal_schedule if predict_clean else torch.rand)
        self.eps = eps
        self.max_timesteps = max_timesteps

        self.loss_fn = loss_fn

    def sample_times(self, batch, device = None):
        return self.schedule_fn((batch,), device = device)

    def predict_flow(self, state, time, /, eps = 1e-5, **kwargs):
        model_output = self.model(state, **kwargs)

        if not self.predict_clean:
            return model_output

        padded_time = append_dims(time, state.ndim - 1)
        return clean_to_flow(model_output, state, padded_time, eps)

    @torch.no_grad()
    def sample(
        self,
        steps = 16,
        batch_size = 1,
        data_shape = None,
        return_noise = False,
        noise = None,
        image = None,
        reverse = False,
        reverse_fixed_point_steps = 1,
        eps = 1e-5,
        **kwargs
    ):
        assert exists(image) == reverse
        assert not (exists(image) and exists(noise))
        assert reverse_fixed_point_steps >= 1

        assert 1 <= steps <= self.max_timesteps

        data_shape = default(data_shape, self.data_shape)
        assert exists(data_shape), 'shape of the data must be passed in, or set at init or during training'
        device = next(self.model.parameters()).device

        init = image if reverse else default(noise, torch.randn((batch_size, *data_shape), device = device))

        times = torch.linspace(0., 1., steps + 1, device = device)[:-1]

        if reverse:
            times = times.flip(0)

        delta = (1. / steps) * (-1. if reverse else 1.)

        normalize_fn = self.normalizer.normalize if exists(self.normalizer) else self.normalize_data_fn
        unnormalize_fn = self.normalizer.denormalize if exists(self.normalizer) else self.unnormalize_data_fn

        state = normalize_fn(init) if reverse else init

        for time in times:
            time = time.expand(batch_size).clone()
            time_kwarg = {self.times_cond_kwarg: time} if exists(self.times_cond_kwarg) else dict()

            if not reverse:
                state = state + delta * self.predict_flow(state, time, eps = eps, **time_kwarg, **kwargs)
                continue

            # reverse - implicit backward euler via fixed point iteration - AIDI https://arxiv.org/abs/2309.04907, SelFix https://arxiv.org/abs/2606.17584 for rectified flow

            target = state

            for _ in range(reverse_fixed_point_steps):
                state = target + delta * self.predict_flow(state, time, eps = eps, **time_kwarg, **kwargs)

        out = state if reverse else unnormalize_fn(state)

        if not return_noise:
            return out

        return out, init

    def forward(self, data, noise = None, times = None, loss_reduction = 'mean', return_pred_flow = False, **kwargs):
        data = self.normalizer(data) if exists(self.normalizer) else self.normalize_data_fn(data)

        # shapes and variables

        shape, ndim = data.shape, data.ndim
        self.data_shape = default(self.data_shape, shape[1:]) # store last data shape for inference
        batch, device = shape[0], data.device

        # flow logic

        times = default(times, self.sample_times(batch, device = device))

        noise = default(noise, torch.randn_like(data))
        flow = data - noise # flow is the velocity from noise to data, also what the model is trained to predict

        padded_times = append_dims(times, ndim - 1)
        noised_data = noise.lerp(data, padded_times) # noise the data with random amounts of noise (time) - lerp is read as noise -> data from 0. to 1.

        time_kwarg = {self.times_cond_kwarg: times} if exists(self.times_cond_kwarg) else dict() # maybe time conditioning, could work without it (https://arxiv.org/abs/2502.13129v1)
        model_output = self.model(noised_data, **time_kwarg, **kwargs)

        use_clean_loss = self.predict_clean and not self.clean_loss_in_flow_space

        pred_flow = (
            clean_to_flow(model_output, noised_data, padded_times, self.eps)
            if self.predict_clean and (not use_clean_loss or return_pred_flow) else
            model_output
        )

        target, pred = (data, model_output) if use_clean_loss else (flow, pred_flow)

        loss = self.loss_fn(target, pred, reduction = loss_reduction)

        return (loss, pred_flow) if return_pred_flow else loss

# quick test

if __name__ == '__main__':
    model = torch.nn.Conv2d(3, 3, 1)

    nano_flow = NanoFlow(model)
    data = torch.randn(16, 3, 16, 16)

    loss = nano_flow(data)
    loss.backward()

    sampled = nano_flow.sample(batch_size = 16)
    assert sampled.shape == data.shape

    reversed_noise = nano_flow.sample(batch_size = 16, image = sampled, reverse = True)
    assert reversed_noise.shape == data.shape
