from __future__ import annotations

from collections import namedtuple

import torch
from torch import nn, tensor
from torch.nn import Module
import torch.nn.functional as F

from einops import rearrange, repeat

from ema_pytorch import EMA
from torch_einops_utils import clamp, temp_eval, pad_right_ndim_to
from torch_einops_utils.device import module_device

from rectified_flow_pytorch.fit import FiT
from rectified_flow_pytorch.nano_flow import jit_logit_normal_schedule, clean_to_flow

# constants

LossBreakdown = namedtuple('LossBreakdown', ['total', 'flow_loss', 'repr_loss'])

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def identity(t):
    return t

# logit normal for sampling timesteps

def logit_normal_schedule(shape, device = None, loc = 0.0, scale = 1.0):
    normal = torch.randn(shape, device = device)
    return 1. - torch.sigmoid(normal * scale + loc) # sticking with 0 -> 1 convention of noise to data

# default representation loss

def cosine_sim_loss(x, y):
    return 1. - F.cosine_similarity(x, y, dim = -1).mean()

# main class

class SelfFlow(Module):
    """
    Chefer et al. from Black Forest Labs
    https://bfl.ai/research/self-flow
    """

    def __init__(
        self,
        model: Module,
        teacher_model: Module | None = None,
        times_cond_kwarg = 'times',
        data_shape: tuple[int, ...] | None = None,
        normalize_data_fn = identity,
        unnormalize_data_fn = identity,
        predict_clean = False,
        clean_loss_in_flow_space = True,
        max_timesteps = 100,
        loss_fn = F.mse_loss,
        repr_loss_fn = cosine_sim_loss,
        repr_loss_weight = 0.8,
        mask_ratio = 0.25,
        num_patches: int | None = None,
        student_align_layer: float = 0.3,
        teacher_align_layer: float = 0.7,
        schedule_fn = None,
        eps = None,
        ema_kwargs: dict = dict()
    ):
        super().__init__()
        assert isinstance(model, FiT), "SelfFlow must receive a FiT instance for now."
        self.model = model

        if not exists(teacher_model):
            ema_kwargs = dict(
                beta = 0.999,
                update_every = 1,
                include_online_model = False
            ) | ema_kwargs

            teacher_model = EMA(model, **ema_kwargs)

        self.teacher_model = teacher_model
        assert isinstance(self.teacher_model, EMA), 'teacher model must be an instance of EMA'

        self.times_cond_kwarg = times_cond_kwarg
        self.data_shape = data_shape

        self.normalize_data_fn = normalize_data_fn
        self.unnormalize_data_fn = unnormalize_data_fn

        self.predict_clean = predict_clean
        self.clean_loss_in_flow_space = clean_loss_in_flow_space
        self.max_timesteps = max_timesteps

        assert 0. <= mask_ratio <= 1.
        self.mask_ratio = mask_ratio
        self.num_patches = num_patches

        self.schedule_fn = default(schedule_fn, jit_logit_normal_schedule if predict_clean else logit_normal_schedule)

        self.eps = default(eps, 5e-2 if predict_clean else 1e-5)

        assert 0. < student_align_layer < teacher_align_layer <= 1.

        depth = model.depth
        assert depth >= 2, 'model depth must be at least 2'

        self.student_align_layer = clamp(round(student_align_layer * depth) - 1, 0, depth - 2)
        self.teacher_align_layer = clamp(round(teacher_align_layer * depth) - 1, self.student_align_layer + 1, depth - 1)

        # prediction head for representation alignment

        dim = model.dim
        self.projector = nn.Sequential(
            nn.RMSNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

        self.has_repr_loss = repr_loss_weight > 0.

        self.loss_fn = loss_fn
        self.repr_loss_fn = repr_loss_fn
        self.repr_loss_weight = repr_loss_weight

        self.register_buffer('zero', tensor(0.), persistent = False)

    def post_training_step_update(self):
        self.teacher_model.update()

    @torch.no_grad()
    @temp_eval
    def sample(
        self,
        steps = 16,
        batch_size = 1,
        data_shape = None,
        return_noise = False,
        model = None,
        known_data = None,
        known_mask = None,
        **kwargs
    ):
        model = default(model, 'teacher')
        assert model in ('student', 'teacher')

        selected_model = self.teacher_model if model == 'teacher' else self.model

        assert 1 <= steps <= self.max_timesteps
        assert exists(known_data) == exists(known_mask), 'both `known_data` and `known_mask` must be provided together'

        device = module_device(self.model)
        inpaint = exists(known_data)

        if inpaint:
            known = self.normalize_data_fn(known_data.to(device))
            batch_size, data_shape = known.shape[0], tuple(known.shape[1:])
            patch_size = self.model.patch_size
            grid_h, grid_w = known.shape[-2] // patch_size, known.shape[-1] // patch_size

            patch_mask = known_mask.to(device = device, dtype = torch.bool)
            if patch_mask.ndim == 2:
                patch_mask = repeat(patch_mask, 'h w -> b h w', b = batch_size)
            assert patch_mask.shape == (batch_size, grid_h, grid_w), f'known_mask shape {patch_mask.shape} must match ({batch_size}, {grid_h}, {grid_w})'

            pixel_mask = repeat(patch_mask, 'b h w -> b 1 (h p1) (w p2)', p1 = patch_size, p2 = patch_size)

        data_shape = default(data_shape, self.data_shape)
        assert exists(data_shape), 'shape of the data must be passed in, or set at init or during training'

        noise = torch.randn((batch_size, *data_shape), device = device)
        times = torch.linspace(0., 1., steps + 1, device = device)[:-1]

        delta_time = 1. / steps
        x = torch.where(pixel_mask, known, noise) if inpaint else noise

        for t in times:
            t_model = torch.where(patch_mask, 1., t) if inpaint else repeat(t, '-> b', b = batch_size)
            time_kwarg = {self.times_cond_kwarg: t_model} if exists(self.times_cond_kwarg) else dict()

            model_output = selected_model(x, **time_kwarg, **kwargs)
            pred = model_output[0] if isinstance(model_output, tuple) else model_output

            if self.predict_clean:
                padded_t = repeat(t_model, 'b h w -> b 1 (h p1) (w p2)', p1 = patch_size, p2 = patch_size) if inpaint else pad_right_ndim_to(t_model, x.ndim)
                pred = (pred - x) / (1. - padded_t).clamp(min = self.eps)

            if inpaint:
                pred = pred.masked_fill(pixel_mask, 0.)

            x = x + delta_time * pred

        out = self.unnormalize_data_fn(x)
        return out if not return_noise else (out, noise)

    def forward(
        self,
        data,
        noise = None,
        return_loss_breakdown = False,
        **kwargs
    ):

        # variables

        shape, ndim, device = data.shape, data.ndim, data.device
        self.data_shape = default(self.data_shape, shape[1:])

        patch_size = self.model.patch_size
        batch, *_, height, width = shape
        grid_height, grid_width = height // patch_size, width // patch_size

        # normalize

        data = self.normalize_data_fn(data)

        # times

        teacher_time = self.schedule_fn((batch,), device = device)
        student_time = self.schedule_fn((batch,), device = device)

        # Because t=1 is clean data and t=0 is noise in this codebase (inverted from the paper),
        # torch.maximum correctly identifies the cleaner timestep of the two for the teacher.

        times_clean_teacher = torch.maximum(teacher_time, student_time)

        # noise and derive flow

        noise = default(noise, torch.randn_like(data))
        flow = data - noise

        # Dual-Timestep Scheduling (Eq. 4 & 5) adapted for 0=noise, 1=data.

        teacher_time_patch = repeat(teacher_time, 'b -> b h w', h = grid_height, w = grid_width)
        student_time_patch = repeat(student_time, 'b -> b h w', h = grid_height, w = grid_width)

        # random mask for student

        mask = torch.rand((batch, grid_height, grid_width), device = device) < self.mask_ratio

        times_clean_student_patch = torch.where(mask, student_time_patch, teacher_time_patch)

        # upsample times for pixel-wise lerp

        times_student_pixel = repeat(times_clean_student_patch, 'b h w -> b 1 (h p1) (w p2)', p1 = patch_size, p2 = patch_size)

        student_input = noise.lerp(data, times_student_pixel)

        # pass per-patch times to student model

        times_student_model = rearrange(times_clean_student_patch, 'b h w -> b (h w)')

        time_kwarg = {self.times_cond_kwarg: times_student_model} if exists(self.times_cond_kwarg) else dict()

        pred, student_hiddens = self.model(
            student_input,
            return_hiddens = True,
            **time_kwarg,
            **kwargs
        )

        if self.predict_clean and self.clean_loss_in_flow_space:
            pred = clean_to_flow(pred, student_input, times_student_pixel, self.eps)

        target = data if (self.predict_clean and not self.clean_loss_in_flow_space) else flow
        flow_loss = self.loss_fn(target, pred)

        # representation alignment loss

        repr_loss = self.zero

        if self.has_repr_loss:
            with torch.no_grad(), temp_eval(self.teacher_model.ema_model):

                time_kwarg_teacher = {self.times_cond_kwarg: times_clean_teacher} if exists(self.times_cond_kwarg) else dict()

                times_clean_teacher_padded = pad_right_ndim_to(times_clean_teacher, data.ndim)

                teacher_input = noise.lerp(data, times_clean_teacher_padded)

                _, teacher_hiddens = self.teacher_model(
                    teacher_input,
                    return_hiddens = True,
                    **time_kwarg_teacher,
                    **kwargs
                )

            student_repr = student_hiddens[self.student_align_layer]
            student_pred_teacher = self.projector(student_repr)

            teacher_repr = teacher_hiddens[self.teacher_align_layer]

            # repr align loss

            repr_loss = self.repr_loss_fn(student_pred_teacher, teacher_repr)

        total_loss = (
            flow_loss +
            repr_loss * self.repr_loss_weight
        )

        if not return_loss_breakdown:
            return total_loss

        return total_loss, LossBreakdown(total_loss, flow_loss, repr_loss)
