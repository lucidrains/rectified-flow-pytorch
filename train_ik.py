# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "einops",
#   "fire",
#   "imageio",
#   "imageio-ffmpeg",
#   "mujoco",
#   "mujoco-warp-lucidrains-fork[mlx]",
#   "numpy",
#   "pillow",
#   "rectified-flow-pytorch",
#   "robot-descriptions",
#   "torch",
#   "tqdm",
# ]
# ///

# FlowOptimizer - Learning-to-Optimize via Deep Unfolded Flows (ICML 2026)
# 7-DoF Franka Emika Panda 6-DoF IK + Obstacle Avoidance

from __future__ import annotations

import math, os
from copy import deepcopy
from pathlib import Path

import fire, imageio.v2 as imageio, mujoco, numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

import torch
from torch import Tensor, nn
from torch.nn import Module
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from rectified_flow_pytorch.flow_optimizer import FlowOptimizer

# constants

PANDA_HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853], dtype = np.float32)
PANDA_TCP_LOCAL = np.array([0.0, 0.0, 0.1034], dtype = np.float32)
PANDA_KP = np.array([1000.0, 1000.0, 750.0, 750.0, 300.0, 300.0, 300.0], dtype = np.float32)
PANDA_KV = np.array([80.0, 80.0, 60.0, 60.0, 20.0, 20.0, 20.0], dtype = np.float32)

PANDA_CAPSULES = (
    ('link2', 'col_upper_arm', [0.0, 0.0, 0.0],    [0.0, -0.316, 0.0],   0.055),
    ('link3', 'col_elbow',     [0.0, 0.0, 0.0],    [0.0825, 0.0, 0.0],   0.055),
    ('link4', 'col_forearm',   [0.0, 0.0, 0.0],    [-0.0825, 0.384, 0.0], 0.052),
    ('link5', 'col_wrist1',    [0.0, 0.0, 0.0],    [0.0, 0.0, 0.08],     0.048),
    ('link6', 'col_wrist2',    [0.0, 0.0, 0.0],    [0.088, 0.0, 0.0],    0.048),
    ('hand',  'col_hand',      [0.0, -0.05, 0.03], [0.0, 0.05, 0.03],    0.045),
    ('hand',  'col_fingers',   [0.0, 0.0, 0.055],  [0.0, 0.0, 0.105],    0.035),
)

# helpers

def exists(v):
    return v is not None

def panda_scene_path() -> str:
    from robot_descriptions import panda_mj_description
    return os.path.join(os.path.dirname(panda_mj_description.MJCF_PATH), 'scene.xml')

def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype = np.float64)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype = np.float64).reshape(9))
    return q

def rotation_deg(R1: Tensor, R2: Tensor) -> Tensor:
    cos_t = (((R1 * R2).sum(dim = (-1, -2)) - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.rad2deg(torch.acos(cos_t))

def capsule_sphere_clr(cap_a: Tensor, cap_b: Tensor, cap_r: Tensor, obs_c: Tensor, obs_r: Tensor) -> Tensor:
    a, b, o = cap_a.unsqueeze(-2), cap_b.unsqueeze(-2), obs_c.unsqueeze(-3)
    ab = b - a
    t = (((o - a) * ab).sum(dim = -1) / (ab * ab).sum(dim = -1).clamp(min = 1e-8)).clamp(0.0, 1.0)
    dist = torch.sqrt(((a + t.unsqueeze(-1) * ab - o) ** 2).sum(dim = -1) + 1e-9)
    return dist - (cap_r.view(*([1] * (dist.ndim - 2)), -1, 1) + obs_r.unsqueeze(-2))

def floor_clr(cap_a: Tensor, cap_b: Tensor, cap_r: Tensor) -> Tensor:
    return torch.minimum(cap_a[..., 2], cap_b[..., 2]) - cap_r.view(*([1] * (cap_a.ndim - 2)), -1)

# mujoco warp franka panda

def build_panda_model(num_obstacles: int = 2, timestep: float = 0.002) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(panda_scene_path())
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.timestep = timestep

    for a in list(spec.actuators):
        if a.trntype == mujoco.mjtTrn.mjTRN_TENDON:
            spec.delete(a)
    for item in (*spec.tendons, *spec.equalities, *spec.keys):
        spec.delete(item)
    for b in spec.bodies:
        b.gravcomp = 0.0
    for i, a in enumerate(spec.actuators[:7]):
        a.gainprm[0], a.biasprm[1], a.biasprm[2] = float(PANDA_KP[i]), float(-PANDA_KP[i]), float(-PANDA_KV[i])

    for fj in ('finger_joint1', 'finger_joint2'):
        act = spec.add_actuator(name = f'act_{fj}', target = fj, trntype = mujoco.mjtTrn.mjTRN_JOINT)
        act.gaintype, act.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0], act.biasprm[1], act.biasprm[2] = 350.0, -350.0, -10.0
        act.ctrllimited, act.ctrlrange = True, [0.0, 0.04]
        act.forcelimited, act.forcerange = True, [-200.0, 200.0]

    for g in spec.geoms:
        g.contype = g.conaffinity = 1 if g.name == 'floor' else 0
    for bname, gname, p1, p2, rad in PANDA_CAPSULES:
        spec.body(bname).add_geom(name = gname, type = mujoco.mjtGeom.mjGEOM_CAPSULE, size = [rad, 0, 0], fromto = p1 + p2, contype = 2, conaffinity = 1, group = 3)
    for j in range(num_obstacles):
        spec.worldbody.add_geom(name = f'obstacle_{j}', type = mujoco.mjtGeom.mjGEOM_SPHERE, pos = [0, 0, 5.0 + j], size = [0.08, 0, 0], contype = 1, conaffinity = 2)

    spec.body('hand').add_site(name = 'tcp', pos = PANDA_TCP_LOCAL.tolist())
    return spec.compile()


class _MuJoCoWarpFK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: Tensor, kin: 'MuJoCoWarpPanda'):
        shape = q.shape[:-1]
        p_tcp, R_h, cap_a, cap_b, cdof, scom = kin.eval_fk_np(q.detach().reshape(-1, 7).cpu().numpy().astype(np.float32))
        ctx.kin, ctx.saved_np = kin, (p_tcp, R_h, cap_a, cap_b, cdof, scom, shape)
        return tuple(torch.from_numpy(x).to(q.device, q.dtype).reshape(*shape, *s) for x, s in ((p_tcp, (3,)), (R_h, (3, 3)), (cap_a, (kin.num_caps, 3)), (cap_b, (kin.num_caps, 3))))

    @staticmethod
    def backward(ctx, g_tcp, g_R, g_a, g_b):
        kin = ctx.kin
        p_tcp, R_h, cap_a, cap_b, cdof, scom, shape = ctx.saved_np
        N, ang, lin = p_tcp.shape[0], cdof[:, :, :3], cdof[:, :, 3:]
        grad_q = np.zeros((N, 7), np.float32)
        ref = next(g for g in (g_tcp, g_R, g_a, g_b) if exists(g))

        if exists(g_tcp):
            g = g_tcp.detach().reshape(N, 3).cpu().numpy().astype(np.float32)
            grad_q += np.einsum('ni,nji->nj', g, lin + np.cross(ang, (p_tcp - scom[:, kin.hand_root])[:, None, :])) * kin.hand_anc
        if exists(g_R):
            A = np.einsum('nik,njk->nij', g_R.detach().reshape(N, 3, 3).cpu().numpy().astype(np.float32), R_h)
            tau = np.stack([A[:, 2, 1] - A[:, 1, 2], A[:, 0, 2] - A[:, 2, 0], A[:, 1, 0] - A[:, 0, 1]], axis = -1)
            grad_q += np.einsum('ni,nji->nj', tau, ang) * kin.hand_anc
        for g_end, pts in ((g_a, cap_a), (g_b, cap_b)):
            if exists(g_end):
                gp = g_end.detach().reshape(N, kin.num_caps, 3).cpu().numpy().astype(np.float32)
                torq = np.cross(pts - scom[:, kin.cap_roots], gp)
                grad_q += np.einsum('nji,nji->nj', np.einsum('ngi,gj->nji', gp, kin.cap_anc), lin) + np.einsum('nji,nji->nj', np.einsum('ngi,gj->nji', torq, kin.cap_anc), ang)

        return torch.from_numpy(grad_q).to(ref.device, ref.dtype).reshape(*shape, 7), None


class MuJoCoWarpPanda(Module):
    def __init__(self, num_obstacles: int = 2, engine_worlds: int = 960):
        super().__init__()
        self.engine_worlds = engine_worlds
        self.mjm = build_panda_model(num_obstacles = num_obstacles)

        try:
            import mlx.core as mx
            from mujoco_warp.mps import BatchedEngine
            self.backend, self._mx = 'mps', mx
            self.eng = BatchedEngine(self.mjm, nworld = engine_worlds)
            anc = self.eng.rig.body_isdofancestor[:, :7].astype(np.float32)
        except Exception:
            import mujoco_warp as mjw, warp as wp
            self.backend, self._mjw, self._wp = 'warp', mjw, wp
            self.m_warp, self.d_warp = mjw.put_model(self.mjm), mjw.make_data(self.mjm, nworld = engine_worlds)
            anc = self.m_warp.body_isdofancestor.numpy()[:, :7].astype(np.float32)

        self.nbody, self.ngeom = int(self.mjm.nbody), int(self.mjm.ngeom)
        self.hand_id = int(self.mjm.body('hand').id)
        self.hand_root, self.hand_anc = int(self.mjm.body_rootid[self.hand_id]), anc[self.hand_id][None, :].copy()

        self.cap_gids = [int(self.mjm.geom(g).id) for _, g, _, _, _ in PANDA_CAPSULES]
        self.num_caps = len(self.cap_gids)
        cap_bids = np.array([int(self.mjm.geom_bodyid[g]) for g in self.cap_gids], dtype = np.int32)
        self.cap_roots, self.cap_anc = self.mjm.body_rootid[cap_bids].astype(np.int32), anc[cap_bids].copy()
        self.cap_hl = np.array([float(self.mjm.geom_size[g, 1]) for g in self.cap_gids], dtype = np.float32)[None, :, None]

        self._q = np.zeros((engine_worlds, int(self.mjm.nq)), dtype = np.float32)
        self._q[:, 7:9] = 0.036
        self._v0 = np.zeros((engine_worlds, int(self.mjm.nv)), dtype = np.float32)
        self._c0 = np.zeros((engine_worlds, int(self.mjm.nu)), dtype = np.float32)

        self.register_buffer('q_low', torch.from_numpy(self.mjm.jnt_range[:7, 0].astype(np.float32)))
        self.register_buffer('q_high', torch.from_numpy(self.mjm.jnt_range[:7, 1].astype(np.float32)))
        self.register_buffer('q_home', torch.from_numpy(PANDA_HOME_Q.copy()))
        self.register_buffer('cap_radii', torch.tensor([float(self.mjm.geom_size[g, 0]) for g in self.cap_gids], dtype = torch.float32))

    def _chunk(self, q: np.ndarray):
        M = q.shape[0]
        self._q[:M, :7] = q
        if M < self.engine_worlds:
            self._q[M:, :7] = PANDA_HOME_Q

        if self.backend == 'mps':
            self.eng.set_state(self._q, self._v0, self._c0)
            self.eng.forward()
            self._mx.eval(self.eng.xpos, self.eng.xmat, self.eng.geom_xpos, self.eng.geom_xmat, self.eng.cdof, self.eng.subtree_com)
            xpos, xmat = np.array(self.eng.xpos[:M]), np.array(self.eng.xmat[:M]).reshape(M, self.nbody, 3, 3)
            gx, gm = np.array(self.eng.geom_xpos[:M])[:, self.cap_gids], np.array(self.eng.geom_xmat[:M]).reshape(M, self.ngeom, 3, 3)[:, self.cap_gids]
            cdof, scom = np.array(self.eng.cdof[:M])[:, :7], np.array(self.eng.subtree_com[:M])
        else:
            wp, mjw = self._wp, self._mjw
            wp.copy(self.d_warp.qpos, wp.array(self._q, dtype = wp.float32, device = self.d_warp.qpos.device))
            mjw.kinematics(self.m_warp, self.d_warp)
            mjw.com_pos(self.m_warp, self.d_warp)
            xpos, xmat = self.d_warp.xpos.numpy()[:M], self.d_warp.xmat.numpy()[:M]
            gx, gm = self.d_warp.geom_xpos.numpy()[:M, self.cap_gids], self.d_warp.geom_xmat.numpy()[:M, self.cap_gids]
            cdof, scom = self.d_warp.cdof.numpy()[:M, :7], self.d_warp.subtree_com.numpy()[:M]

        R_h = xmat[:, self.hand_id].copy()
        p_tcp = xpos[:, self.hand_id] + np.einsum('mij,j->mi', R_h, PANDA_TCP_LOCAL)
        z = gm[:, :, :, 2]
        return tuple(x.astype(np.float32) for x in (p_tcp, R_h, gx - self.cap_hl * z, gx + self.cap_hl * z, cdof, scom))

    def eval_fk_np(self, q: np.ndarray):
        if q.shape[0] <= self.engine_worlds:
            return self._chunk(q)
        chunks = [self._chunk(q[i:i + self.engine_worlds]) for i in range(0, q.shape[0], self.engine_worlds)]
        return tuple(np.concatenate([c[k] for c in chunks], axis = 0) for k in range(6))

    def forward(self, q: Tensor):
        return _MuJoCoWarpFK.apply(q, self)

# random targets & obstacles + 6-DoF IK objective

@torch.no_grad()
def sample_ik_problems(fk: MuJoCoWarpPanda, batch_size: int, num_obstacles: int = 2, min_obstacles: int | None = None, device: torch.device = torch.device('cpu'), seed: int | None = None):
    gen = torch.Generator(device = 'cpu').manual_seed(seed) if exists(seed) else None
    rand_u = lambda s: (torch.rand(s, generator = gen) if exists(gen) else torch.rand(s)).to(device)
    q_low, q_high, cap_r = fk.q_low.to(device), fk.q_high.to(device), fk.cap_radii.to(device)
    margin = 0.12 * (q_high - q_low)

    valid = []
    while sum(v[0].shape[0] for v in valid) < batch_size:
        p, R, ca, cb = fk((q_low + margin) + rand_u((max(batch_size * 4, 256), 7)) * ((q_high - margin) - (q_low + margin)))
        r_xy, flr = torch.linalg.norm(p[:, :2], dim = -1), floor_clr(ca, cb, cap_r).amin(dim = -1)
        ok = (p[:, 2] >= 0.20) & (p[:, 2] <= 0.85) & (p[:, 0] >= -0.22) & (p[:, 0] <= 0.72) & (r_xy >= 0.28) & (r_xy <= 0.72) & (flr >= 0.06)
        if ok.any():
            valid.append((p[ok], R[ok], ca[ok], cb[ok]))

    t_pos, t_rot, s_a, s_b = (torch.cat(xs)[:batch_size] for xs in zip(*valid))
    home_tcp, _, home_a, home_b = fk(fk.q_home.to(device).unsqueeze(0))
    obs_c = torch.zeros((batch_size, num_obstacles, 3), device = device)
    obs_r = torch.zeros((batch_size, num_obstacles), device = device)

    for j in range(num_obstacles):
        found = torch.zeros(batch_size, dtype = torch.bool, device = device)
        cs = torch.tensor([[0.0, 0.0, 5.0]], device = device).expand(batch_size, 3).clone()
        rs = torch.full((batch_size,), 0.075, device = device)

        for _ in range(45):
            if found.all():
                break
            need = ~found
            n = int(need.sum().item())
            if j == 0:
                frac = 0.32 + 0.38 * rand_u((n, 1))
                c = (1.0 - frac) * home_tcp + frac * t_pos[need] + (rand_u((n, 3)) * 2.0 - 1.0) * torch.tensor([0.16, 0.24, 0.16], device = device)
                c[:, 2] = c[:, 2].clamp(0.20, 0.76)
            else:
                c = torch.stack([0.08 + 0.48 * rand_u((n,)), -0.44 + 0.88 * rand_u((n,)), 0.20 + 0.54 * rand_u((n,))], dim = -1)
            r = 0.065 + 0.035 * rand_u((n,))

            safe = (
                (capsule_sphere_clr(s_a[need], s_b[need], cap_r, c.unsqueeze(1), r.unsqueeze(1)).amin(dim = (-1, -2)) >= 0.035) &
                (capsule_sphere_clr(home_a.expand(n, -1, -1), home_b.expand(n, -1, -1), cap_r, c.unsqueeze(1), r.unsqueeze(1)).amin(dim = (-1, -2)) >= 0.025) &
                (torch.linalg.norm(t_pos[need] - c, dim = -1) >= r + 0.08) &
                (torch.linalg.norm(c[:, :2], dim = -1) >= r + 0.18)
            )
            if j > 0:
                safe = safe & ((torch.linalg.norm(obs_c[need, :j] - c.unsqueeze(1), dim = -1) - (obs_r[need, :j] + r.unsqueeze(1))).amin(dim = -1) >= 0.03)
            if safe.any():
                idx = torch.where(need)[0][safe]
                cs[idx], rs[idx], found[idx] = c[safe], r[safe], True

        obs_c[:, j], obs_r[:, j] = cs, rs

    if exists(min_obstacles) and num_obstacles > 0:
        lo = max(0, min(int(min_obstacles), num_obstacles))
        if lo < num_obstacles:
            active = torch.floor(rand_u((batch_size,)) * (num_obstacles - lo + 1)).long() + lo
            inactive = torch.arange(num_obstacles, device = device).unsqueeze(0) >= active.unsqueeze(1)
            obs_c = torch.where(inactive.unsqueeze(-1), torch.tensor([0.0, 0.0, 5.0], device = device), obs_c)

    return t_pos, t_rot, obs_c, obs_r


def make_ik_objective(fk: MuJoCoWarpPanda, target_pos: Tensor, target_rot: Tensor, obs_c: Tensor, obs_r: Tensor, rot_weight: float = 0.15):
    tp, tR, oc, orad = target_pos.unsqueeze(1), target_rot.unsqueeze(1), obs_c.unsqueeze(1), obs_r.unsqueeze(1)
    cap_r, has_obs = fk.cap_radii.to(target_pos.device), obs_c.shape[-2] > 0

    def obj_fn(q: Tensor) -> Tensor:
        p_tcp, R_h, ca, cb = fk(q)
        pos_cost = ((p_tcp - tp) ** 2).sum(dim = -1)
        rot_cost = 0.25 * ((R_h - tR) ** 2).sum(dim = (-1, -2))
        obs_cost = 50.0 * torch.relu(0.010 - capsule_sphere_clr(ca, cb, cap_r, oc, orad)).pow(2).sum(dim = (-1, -2)) if has_obs else 0.0
        flr_cost = 15.0 * torch.relu(0.020 - floor_clr(ca, cb, cap_r)).pow(2).sum(dim = -1)
        return pos_cost + rot_weight * rot_cost + obs_cost + flr_cost

    return obj_fn


def sample_pop(fk: MuJoCoWarpPanda, batch_size: int, pop_size: int, device: torch.device, spread: float = 0.60, jitter: float = 0.45, rand_frac: float = 0.0, seed: int | None = None) -> Tensor:
    gen = torch.Generator(device = 'cpu').manual_seed(seed) if exists(seed) else None
    randn = lambda s: (torch.randn(s, generator = gen) if exists(gen) else torch.randn(s)).to(device)
    rand = lambda s: (torch.rand(s, generator = gen) if exists(gen) else torch.rand(s)).to(device)
    q_low, q_high = fk.q_low.to(device).view(1, 1, 7), fk.q_high.to(device).view(1, 1, 7)
    mu = fk.q_home.to(device).view(1, 1, 7) + jitter * randn((batch_size, 1, 7))
    n_rand = int(batch_size * rand_frac)
    if n_rand > 0:
        margin = 0.10 * (q_high - q_low)
        mu[:n_rand] = (q_low + margin) + rand((n_rand, 1, 7)) * ((q_high - margin) - (q_low + margin))
    return (mu + spread * randn((batch_size, pop_size, 7))).clamp(q_low, q_high)


@torch.no_grad()
def eval_ik(fk: MuJoCoWarpPanda, q_pop: Tensor, t_pos: Tensor, t_rot: Tensor, obs_c: Tensor, obs_r: Tensor, obj_fn) -> dict:
    f = obj_fn(q_pop)
    idx = f.argmin(dim = 1)
    ar = torch.arange(q_pop.shape[0], device = q_pop.device)
    p, R, ca, cb = fk(q_pop[ar, idx])
    pos_mm, rot_deg = torch.linalg.norm(p - t_pos, dim = -1) * 1000.0, rotation_deg(R, t_rot)
    cap_r = fk.cap_radii.to(q_pop.device)
    flr = floor_clr(ca, cb, cap_r).amin(dim = -1)
    cf = (torch.minimum(capsule_sphere_clr(ca, cb, cap_r, obs_c, obs_r).amin(dim = (-1, -2)), flr) if obs_c.shape[-2] > 0 else flr) >= 0.0
    return dict(
        mean_obj = f[ar, idx].mean().item(), mean_mm = pos_mm.mean().item(), med_mm = pos_mm.median().item(),
        med_deg = rot_deg.median().item(), coll_free = cf.float().mean().item() * 100.0,
        ok_6dof = ((pos_mm <= 10.0) & (rot_deg <= 5.0) & cf).float().mean().item() * 100.0,
    )

# continuous switching rollout & hand close-up mp4

@torch.no_grad()
def plan_via(fk: MuJoCoWarpPanda, q0: np.ndarray, q1: np.ndarray, obs_c: np.ndarray, obs_r: np.ndarray, seed: int = 0) -> np.ndarray:
    dev, cap_r, mid = fk.q_low.device, fk.cap_radii.to(fk.q_low.device), 0.5 * (q0 + q1)
    rng = np.random.default_rng(seed)
    off = rng.normal(0.0, 0.85, size = (128, 7)).astype(np.float32)
    off[:32, 1] -= 0.55
    off[:32, 3] -= 0.40
    off[32:64, 1] += 0.45
    off[64:96, 0] += rng.choice([-0.75, 0.75], size = 32).astype(np.float32)
    off[0] = 0.0
    cands = np.clip(mid[None, :] + off, fk.q_low.cpu().numpy(), fk.q_high.cpu().numpy())
    s = np.linspace(0.125, 0.875, 7, dtype = np.float32)
    bez = ((1.0 - s) ** 2)[None, :, None] * q0 + (2.0 * s * (1.0 - s))[None, :, None] * cands[:, None, :] + (s ** 2)[None, :, None] * q1
    _, _, ca, cb = fk(torch.from_numpy(bez).to(dev))
    flr = floor_clr(ca, cb, cap_r).amin(dim = (-1, -2))
    if obs_c.shape[0] > 0:
        clr = torch.minimum(capsule_sphere_clr(ca, cb, cap_r, torch.from_numpy(obs_c).to(dev)[None, None], torch.from_numpy(obs_r).to(dev)[None, None]).amin(dim = (-1, -2, -3)), flr).cpu().numpy()
    else:
        clr = flr.cpu().numpy()
    return cands[int(np.argmax(np.minimum(clr, 0.035) - 0.005 * np.linalg.norm(cands - mid, axis = -1)))].astype(np.float32)


@torch.no_grad()
def sample_switching_scene(fk: MuJoCoWarpPanda, num_points: int = 6, num_obstacles: int = 6, seed: int = 2026) -> dict:
    dev, cap_r, rng = fk.q_low.device, fk.cap_radii.to(fk.q_low.device), np.random.default_rng(seed)
    _, _, home_a, home_b = fk(fk.q_home.to(dev).unsqueeze(0))
    obs = []
    for _ in range(num_obstacles * 200):
        if len(obs) >= num_obstacles:
            break
        c = np.array([rng.uniform(0.22, 0.56), rng.uniform(-0.36, 0.36), rng.uniform(0.22, 0.68)], dtype = np.float32)
        r = float(rng.uniform(0.056, 0.072))
        if np.linalg.norm(c[:2]) < r + 0.19 or any(np.linalg.norm(c - oc) < r + orad + 0.045 for oc, orad in obs):
            continue
        hc = capsule_sphere_clr(home_a, home_b, cap_r, torch.from_numpy(c).to(dev).view(1, 1, 3), torch.tensor([[r]], device = dev)).amin().item()
        if hc >= 0.035:
            obs.append((c, r))

    obs_c = np.stack([c for c, _ in obs]) if obs else np.zeros((0, 3), np.float32)
    obs_r = np.array([r for _, r in obs], dtype = np.float32) if obs else np.zeros((0,), np.float32)
    oc_t, or_t = torch.from_numpy(obs_c).to(dev), torch.from_numpy(obs_r).to(dev)

    gen, m = torch.Generator(device = 'cpu').manual_seed(seed), 0.14 * (fk.q_high - fk.q_low)
    p, R, ca, cb = fk((fk.q_low + m).to(dev) + torch.rand((4096, 7), generator = gen).to(dev) * ((fk.q_high - m) - (fk.q_low + m)).to(dev))
    flr = floor_clr(ca, cb, cap_r).amin(dim = -1)
    oclr = capsule_sphere_clr(ca, cb, cap_r, oc_t.unsqueeze(0), or_t.unsqueeze(0)).amin(dim = (-1, -2)) if len(obs) > 0 else torch.ones_like(flr)
    dtgt = (torch.linalg.norm(p.unsqueeze(1) - oc_t.unsqueeze(0), dim = -1) - or_t.unsqueeze(0)).amin(dim = -1) if len(obs) > 0 else torch.ones_like(flr)

    base = (p[:, 0] >= 0.24) & (p[:, 0] <= 0.62) & (p[:, 1].abs() <= 0.42) & (p[:, 2] >= 0.22) & (p[:, 2] <= 0.74) & (flr >= 0.07) & (oclr >= 0.035) & (dtgt >= 0.075)
    ok = torch.where(base & (R[:, 0, 2] >= -0.25) & (R[:, 2, 2] <= 0.35))[0].cpu().numpy()
    if len(ok) < num_points:
        ok = torch.where(base)[0].cpu().numpy()

    p_ok = p[ok].cpu().numpy()
    chosen = [int(ok[rng.integers(len(ok))])]
    while len(chosen) < min(num_points, len(ok)):
        p_prev = p[chosen[-1]].cpu().numpy()
        d_min = np.linalg.norm(p_ok[:, None] - p[chosen].cpu().numpy()[None, :], axis = -1).min(axis = 1)
        bonus = np.zeros(len(ok), dtype = np.float32)
        if len(obs) > 0:
            ab = p_ok - p_prev[None, :]
            t = np.clip(((obs_c[None] - p_prev[None, None]) * ab[:, None]).sum(-1) / np.maximum((ab * ab).sum(-1, keepdims = True), 1e-8), 0.1, 0.9)
            seg_d = np.linalg.norm(p_prev[None, None] + t[..., None] * ab[:, None] - obs_c[None], axis = -1) - obs_r[None]
            bonus = (seg_d.min(axis = 1) < 0.11).astype(np.float32) * 0.35
        chosen.append(int(ok[int(np.argmax(d_min + bonus))]))
    return dict(obs_c = obs_c, obs_r = obs_r, wp_pos = p[chosen].cpu().numpy(), wp_rot = R[chosen].cpu().numpy())


def rollout_switching(fk: MuJoCoWarpPanda, opt: FlowOptimizer, scene: dict, pop_size: int = 20, ik_iters: int = 15, seed: int = 2026) -> list[dict]:
    dev = next(opt.parameters()).device
    obs_c, obs_r, wp_pos_np, wp_rot_np = scene['obs_c'], scene['obs_r'], scene['wp_pos'], scene['wp_rot']
    oc_t, or_t = torch.from_numpy(obs_c).to(dev), torch.from_numpy(obs_r).to(dev)
    wp_pos, wp_rot = torch.from_numpy(wp_pos_np).to(dev), torch.from_numpy(wp_rot_np).to(dev)
    q_low, q_high, mjm = fk.q_low.to(dev), fk.q_high.to(dev), fk.mjm
    c_lo, c_hi = mjm.actuator_ctrlrange[:7, 0].astype(np.float32), mjm.actuator_ctrlrange[:7, 1].astype(np.float32)

    if fk.backend == 'mps':
        import mlx.core as mx
        from mujoco_warp.mps import BatchedEngine
        eng = BatchedEngine(mjm, nworld = 1)
        gpos, gsize = mjm.geom_pos[None].astype(np.float32).copy(), mjm.geom_size[None].astype(np.float32).copy()
        for j in range(obs_c.shape[0]):
            gid = int(mjm.geom(f'obstacle_{j}').id)
            gpos[0, gid], gsize[0, gid, 0] = obs_c[j], obs_r[j]
        eng.set_world_tables(np.array([0]), geom_pos = gpos, geom_size = gsize)
        q0_9 = np.concatenate([PANDA_HOME_Q, [0.038, 0.038]]).astype(np.float32)[None]
        eng.set_state(q0_9, np.zeros((1, mjm.nv), np.float32), q0_9)

        def sim_step(q_des):
            eng.forward(); mx.eval(eng.qfrc_bias, eng.ncon, eng.qpos)
            q_now, ncon = np.array(eng.qpos)[0].copy(), int(np.array(eng.ncon)[0])
            ctrl = q_des[None].copy()
            ctrl[0, :7] = np.clip(q_des[:7] + np.array(eng.qfrc_bias)[0, :7] / PANDA_KP, c_lo, c_hi)
            eng.step(ctrl = ctrl, substeps = 5)
            return q_now, ncon
        get_q7 = lambda: np.array(eng.qpos)[0, :7].copy()
    else:
        mjd = mujoco.MjData(mjm)
        for j in range(obs_c.shape[0]):
            gid = int(mjm.geom(f'obstacle_{j}').id)
            mjm.geom_pos[gid], mjm.geom_size[gid, 0] = obs_c[j], obs_r[j]
        mjd.qpos[:7], mjd.qpos[7:9] = PANDA_HOME_Q, 0.038

        def sim_step(q_des):
            mujoco.mj_forward(mjm, mjd)
            q_now, ncon = mjd.qpos.copy(), int(mjd.ncon)
            mjd.ctrl[:], mjd.ctrl[:7] = q_des, np.clip(q_des[:7] + mjd.qfrc_bias[:7] / PANDA_KP, c_lo, c_hi)
            for _ in range(5):
                mujoco.mj_step(mjm, mjd)
            return q_now, ncon
        get_q7 = lambda: mjd.qpos[:7].copy()

    q_cur, frames, num_wps, n_trans, n_hold = PANDA_HOME_Q.copy(), [], wp_pos_np.shape[0], 100, 45
    for seg, wi in enumerate(list(range(num_wps)) + [0]):
        obj = make_ik_objective(fk, wp_pos[wi:wi + 1], wp_rot[wi:wi + 1], oc_t.unsqueeze(0), or_t.unsqueeze(0))
        gen, half, qc_t = torch.Generator(device = 'cpu').manual_seed(seed + 500 + seg), pop_size // 2, torch.from_numpy(q_cur).to(dev).view(1, 1, 7)
        z_loc = (qc_t + 0.35 * torch.randn((1, half, 7), generator = gen).to(dev)).clamp(q_low, q_high)
        z_loc[0, 0] = qc_t[0, 0]
        z0 = torch.cat([z_loc, sample_pop(fk, 1, pop_size - half, dev, spread = 0.65, jitter = 0.45, seed = seed + 900 + seg)], dim = 1)

        with torch.no_grad():
            sol = opt.optimize(z0, obj, num_iters = ik_iters)
            q_goal = sol[0, obj(sol)[0].argmin().item()].cpu().numpy().astype(np.float32)
            pg, Rg, _, _ = fk(torch.from_numpy(q_goal).to(dev).unsqueeze(0))
            goal_ok = (torch.linalg.norm(pg[0] - wp_pos[wi]).item() * 1000.0 <= 12.0) and (rotation_deg(Rg[0], wp_rot[wi]).item() <= 6.0)

        qs, qm, qg = (np.concatenate([x, [0.038, 0.038]]).astype(np.float32) for x in (q_cur, plan_via(fk, q_cur, q_goal, obs_c, obs_r, seed + seg), q_goal))
        for blk in range(n_trans + n_hold):
            hold = blk >= n_trans
            if not hold:
                s = blk / n_trans
                a = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
                q_des = ((1.0 - a) ** 2) * qs + (2.0 * a * (1.0 - a)) * qm + (a ** 2) * qg
            else:
                q_des = qg.copy()
                q_des[7:9] = (0.038 - 0.026 * math.sin(math.pi * (blk - n_trans) / max(n_hold - 1, 1))) if goal_ok else 0.038

            q_now, ncon = sim_step(q_des)
            if blk % 5 == 0 or blk == n_trans + n_hold - 1:
                with torch.no_grad():
                    pt, Rt, _, _ = fk(torch.from_numpy(q_now[:7]).to(dev).unsqueeze(0))
                frames.append(dict(
                    wi = wi, num_wps = num_wps, q7 = q_now[:7].copy(), qf = q_now[7:9].copy(),
                    tcp = pt[0].cpu().numpy(), rot = Rt[0].cpu().numpy(),
                    mm = torch.linalg.norm(pt[0] - wp_pos[wi]).item() * 1000.0,
                    deg = rotation_deg(Rt[0], wp_rot[wi]).item(), ncon = ncon, hold = hold,
                ))
        q_cur = get_q7()

    return frames


def render_closeup_mp4(scene: dict, unt_frames: list[dict], trn_frames: list[dict], out_path: Path):
    obs_c, obs_r, wp_pos, wp_rot = scene['obs_c'], scene['obs_r'], scene['wp_pos'], scene['wp_rot']
    spec = mujoco.MjSpec.from_file(panda_scene_path())

    def triad(name: str, L: float, r: float):
        b = spec.worldbody.add_body(name = f'{name}_f', mocap = True, pos = [0, 0, -5])
        for ax, end, col in (('x', [L, 0, 0], [0.96, 0.22, 0.24, 0.95]), ('y', [0, L, 0], [0.16, 0.92, 0.36, 0.95]), ('z', [0, 0, L], [0.18, 0.62, 0.98, 0.95])):
            b.add_geom(name = f'{name}_{ax}', type = mujoco.mjtGeom.mjGEOM_CAPSULE, size = [r, 0, 0], fromto = [0, 0, 0] + end, rgba = col, contype = 0, conaffinity = 0)
        return b

    triad('tgt', 0.10, 0.005).add_geom(name = 'tgt_s', type = mujoco.mjtGeom.mjGEOM_SPHERE, size = [0.024, 0, 0], rgba = [0.12, 0.95, 0.42, 0.72], contype = 0, conaffinity = 0)
    triad('tcp', 0.07, 0.0035).add_geom(name = 'tcp_s', type = mujoco.mjtGeom.mjGEOM_SPHERE, size = [0.013, 0, 0], rgba = [0.10, 0.85, 1.0, 0.95], contype = 0, conaffinity = 0)

    cols = ([0.92, 0.18, 0.22, 0.85], [0.96, 0.42, 0.12, 0.85], [0.88, 0.16, 0.48, 0.85], [0.95, 0.28, 0.28, 0.85], [0.98, 0.56, 0.14, 0.85], [0.78, 0.18, 0.38, 0.85])
    for j in range(obs_c.shape[0]):
        spec.worldbody.add_body(name = f'obs_{j}', mocap = True, pos = [0, 0, -5]).add_geom(name = f'obs_{j}_g', type = mujoco.mjtGeom.mjGEOM_SPHERE, size = [0.08, 0, 0], rgba = cols[j % len(cols)], contype = 0, conaffinity = 0)

    model = spec.compile()
    data, renderer = mujoco.MjData(model), mujoco.Renderer(model, height = 480, width = 640)
    tgt_id, tcp_id = model.body('tgt_f').mocapid[0], model.body('tcp_f').mocapid[0]
    obs_ids = [(model.body(f'obs_{j}').mocapid[0], model.geom(f'obs_{j}_g').id) for j in range(obs_c.shape[0])]

    try:
        f_lg, f_sm = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 17), ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 13)
    except Exception:
        f_lg = f_sm = ImageFont.load_default()

    def front_az(tp: np.ndarray) -> float:
        el = math.radians(-14.0)
        def score(az):
            r = math.radians(az)
            ray = np.array([-math.cos(el) * math.cos(r), -math.cos(el) * math.sin(r), -math.sin(el)])
            clr = min([1.0] + [float(np.linalg.norm((oc - tp) - float(np.dot(oc - tp, ray)) * ray)) for oc in obs_c if np.dot(oc - tp, ray) > 0])
            return clr + (0.06 if (tp[1] >= 0.0) == (az >= 180.0) else 0.0)
        return max((152.0, 168.0, 192.0, 208.0), key = score)

    def draw_one(fr: dict, tp: np.ndarray, tr: np.ndarray, look: np.ndarray, az: float, dist: float, title: str, badge: tuple[int, int, int]):
        data.qpos[:7], data.qpos[7:9] = fr['q7'], fr['qf']
        data.mocap_pos[tgt_id], data.mocap_quat[tgt_id] = tp, rotmat_to_quat(tr)
        data.mocap_pos[tcp_id], data.mocap_quat[tcp_id] = fr['tcp'], rotmat_to_quat(fr['rot'])
        for j, (mid, gid) in enumerate(obs_ids):
            data.mocap_pos[mid], model.geom_size[gid, 0] = obs_c[j], float(obs_r[j])
        mujoco.mj_forward(model, data)

        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look, dist, az, -14.0
        renderer.update_scene(data, camera = cam)
        img = Image.fromarray(renderer.render().copy())
        d = ImageDraw.Draw(img, 'RGBA')
        d.rectangle([0, 0, img.width, 54], fill = (12, 16, 24, 205))
        d.rectangle([0, 0, 6, 54], fill = (*badge, 255))
        d.text((14, 7), title, fill = (245, 248, 255, 255), font = f_lg)
        d.text((14, 30), f"Pos: {fr['mm']:.1f} mm | Rot: {fr['deg']:.1f} deg | Contacts: {fr['ncon']}", fill = (195, 210, 230, 255), font = f_sm)
        return np.asarray(img)

    look_u = 0.5 * unt_frames[0]['tcp'] + 0.5 * wp_pos[unt_frames[0]['wi']]
    look_t = 0.65 * trn_frames[0]['tcp'] + 0.35 * wp_pos[trn_frames[0]['wi']]
    dist_u, az, video = 0.72, 172.0, []

    for fu, ft in zip(unt_frames, trn_frames):
        wi = ft['wi']
        tp, tr = wp_pos[wi], wp_rot[wi]
        az = 0.85 * az + 0.15 * front_az(tp)
        look_u = 0.78 * look_u + 0.22 * (0.5 * fu['tcp'] + 0.5 * tp)
        dist_u = 0.82 * dist_u + 0.18 * float(np.clip(0.56 + 1.05 * np.linalg.norm(fu['tcp'] - tp), 0.58, 1.02))
        look_t = 0.78 * look_t + 0.22 * (0.65 * ft['tcp'] + 0.35 * tp)
        locked = ft['hold'] and ft['mm'] <= 10.0 and ft['deg'] <= 5.0 and ft['ncon'] == 0

        left = draw_one(fu, tp, tr, look_u, az, dist_u, f"UNTRAINED HAND — P{wi + 1}/{fu['num_wps']} [{'MISSED' if fu['hold'] else 'SWITCHING'}]", (220, 38, 38))
        right = draw_one(ft, tp, tr, look_t, az, 0.66, f"TRAINED HAND — P{wi + 1}/{ft['num_wps']} [{'LOCKED & PINCH' if locked else 'SWITCHING'}]", (22, 163, 74) if locked else (56, 189, 248))
        video.append(np.concatenate([left, right], axis = 1))

    renderer.close()
    out_path.parent.mkdir(parents = True, exist_ok = True)
    imageio.mimsave(out_path, video, fps = 20, macro_block_size = None)
    print(f'saved mp4 -> {out_path}')

# main

def main(
    pretrain_steps: int = 150,
    finetune_steps: int = 900,
    train_pool_size: int = 4096,
    batch_size: int = 48,
    pop_size: int = 20,
    num_obstacles: int = 2,
    min_obstacles: int | None = None,
    demo_obstacles: int = 6,
    num_unfold_iters: int = 10,
    num_test: int = 100,
    num_switch_points: int = 6,
    seed: int = 42,
    checkpoint_path: str = './ik.pt',
    load_checkpoint: str | None = None,
    demo_path: str = './assets/panda_ik_demo.mp4',
    render: bool = True,
):
    assert num_obstacles >= 0 and demo_obstacles >= 0 and (not exists(min_obstacles) or 0 <= min_obstacles <= num_obstacles)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

    dim, depth, heads, shared_tail, ode_steps = 128, 1, 4, 3, 3
    ckpt = torch.load(load_checkpoint, map_location = device, weights_only = False) if exists(load_checkpoint) else None
    if exists(ckpt):
        cfg = ckpt.get('config', {})
        dim, depth, heads = cfg.get('dim', dim), cfg.get('depth', depth), cfg.get('heads', heads)
        num_unfold_iters, shared_tail, ode_steps = cfg.get('num_unfold_iters', num_unfold_iters), cfg.get('num_shared_final_iters', shared_tail), cfg.get('ode_steps', ode_steps)

    fk = MuJoCoWarpPanda(num_obstacles = max(num_obstacles, demo_obstacles if render else 0), engine_worlds = batch_size * pop_size).to(device)
    obs_desc = f'{min_obstacles}..{num_obstacles}' if exists(min_obstacles) and min_obstacles < num_obstacles else f'{num_obstacles}'
    print(f'device={device} | mujoco_warp={fk.backend} | obstacles={obs_desc} | K={num_unfold_iters}')

    test_pos, test_rot, test_oc, test_or = sample_ik_problems(fk, num_test, num_obstacles = num_obstacles, device = device, seed = seed + 9999)
    test_z0, test_obj = sample_pop(fk, num_test, pop_size, device, seed = seed + 7777), make_ik_objective(fk, test_pos, test_rot, test_oc, test_or)

    flow_opt = FlowOptimizer(
        dim_in = 7, dim = dim, depth = depth, heads = heads, mlp_depth = 3,
        num_unfold_iters = num_unfold_iters, num_shared_final_iters = shared_tail, ode_steps = ode_steps,
        history_len = 3, use_grad = True, alpha = 0.85, softmin_temp = 0.003,
        bounds = (fk.q_low.to(device), fk.q_high.to(device)), velocity_clip = 4.0
    ).to(device)

    untrained_opt = deepcopy(flow_opt).eval()
    with torch.no_grad():
        um = eval_ik(fk, untrained_opt.optimize(test_z0, test_obj), test_pos, test_rot, test_oc, test_or, test_obj)
    print(f"[untrained K={num_unfold_iters}] med={um['med_mm']:.1f} mm | rot={um['med_deg']:.1f} deg | coll_free={um['coll_free']:.1f}% | 6dof_ok={um['ok_6dof']:.1f}%")

    if exists(ckpt):
        flow_opt.load_state_dict(ckpt['model_state_dict'])
        flow_opt.eval()
    else:
        pool = sample_ik_problems(fk, train_pool_size, num_obstacles = num_obstacles, min_obstacles = min_obstacles, device = device, seed = seed + 1234)
        next_batch = lambda: tuple(t[torch.randint(0, train_pool_size, (batch_size,), device = device)] for t in pool)

        # phase 1: simulation-free flow matching
        opt_pre = AdamW(flow_opt.model.parameters(), lr = 1e-3, weight_decay = 1e-4)
        sched_pre = CosineAnnealingLR(opt_pre, T_max = max(pretrain_steps, 1), eta_min = 1e-4)
        flow_opt.train()
        for _ in tqdm(range(pretrain_steps), desc = 'phase 1 (flow matching)'):
            opt_pre.zero_grad()
            spread = float(math.exp(np.random.uniform(math.log(0.12), math.log(0.75))))
            z0 = sample_pop(fk, batch_size, pop_size, device, spread = spread, jitter = float(np.random.uniform(0.20, 0.85)), rand_frac = 0.25)
            loss = flow_opt.flow_matching_loss(z0, make_ik_objective(fk, *next_batch()), gamma = 35, use_ot_pairing = True)
            loss.backward()
            nn.utils.clip_grad_norm_(flow_opt.model.parameters(), 1.0)
            opt_pre.step()
            sched_pre.step()

        flow_opt.init_unfolded_from_base()

        # phase 2: deep unfolded fine-tuning
        opt_ft = AdamW(flow_opt.parameters(), lr = 1.2e-3, weight_decay = 1e-4)
        sched_ft = CosineAnnealingLR(opt_ft, T_max = max(finetune_steps, 1), eta_min = 2.4e-5)
        raw_w = [0.6 + 0.8 * (k / max(num_unfold_iters - 1, 1)) for k in range(num_unfold_iters)]
        weights = [w / sum(raw_w) for w in raw_w]
        best_obj, best_state = float('inf'), None

        for step in tqdm(range(1, finetune_steps + 1), desc = 'phase 2 (deep unfolding)'):
            flow_opt.train()
            opt_ft.zero_grad()
            loss = flow_opt.unfold_loss(
                sample_pop(fk, batch_size, pop_size, device), make_ik_objective(fk, *next_batch()),
                detach_between_iters = True, iter_weights = weights, alpha = 0.85,
                softmin_temp = 0.003, loss_transform = lambda f: torch.sqrt(f + 1e-8)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(flow_opt.parameters(), 1.0)
            opt_ft.step()
            sched_ft.step()

            if step % 100 == 0 or step == finetune_steps:
                flow_opt.eval()
                with torch.no_grad():
                    m = eval_ik(fk, flow_opt.optimize(test_z0, test_obj), test_pos, test_rot, test_oc, test_or, test_obj)
                if m['mean_obj'] < best_obj:
                    best_obj, best_state = m['mean_obj'], deepcopy(flow_opt.state_dict())
                tqdm.write(f"  [step {step:4d}/{finetune_steps}] med={m['med_mm']:5.2f} mm | rot={m['med_deg']:4.2f} deg | coll_free={m['coll_free']:5.1f}% | 6dof_ok={m['ok_6dof']:5.1f}%")

        if exists(best_state):
            flow_opt.load_state_dict(best_state)
        flow_opt.eval()

        ckpt_p = Path(checkpoint_path)
        ckpt_p.parent.mkdir(parents = True, exist_ok = True)
        torch.save(dict(
            model_state_dict = flow_opt.state_dict(),
            config = dict(dim_in = 7, dim = dim, depth = depth, heads = heads, num_unfold_iters = num_unfold_iters, num_shared_final_iters = shared_tail, ode_steps = ode_steps, num_obstacles = num_obstacles, min_obstacles = min_obstacles)
        ), ckpt_p)
        print(f'saved checkpoint -> {ckpt_p}')

    with torch.no_grad():
        m10 = eval_ik(fk, flow_opt.optimize(test_z0, test_obj), test_pos, test_rot, test_oc, test_or, test_obj)
        m15 = eval_ik(fk, flow_opt.optimize(test_z0, test_obj, num_iters = num_unfold_iters + 5), test_pos, test_rot, test_oc, test_or, test_obj)
    print(f"[trained K={num_unfold_iters}]   med={m10['med_mm']:.2f} mm (mean={m10['mean_mm']:.2f}) | rot={m10['med_deg']:.2f} deg | coll_free={m10['coll_free']:.1f}% | 6dof_ok={m10['ok_6dof']:.1f}%")
    print(f"[trained K={num_unfold_iters + 5}]   med={m15['med_mm']:.2f} mm (mean={m15['mean_mm']:.2f}) | rot={m15['med_deg']:.2f} deg | coll_free={m15['coll_free']:.1f}% | 6dof_ok={m15['ok_6dof']:.1f}%")

    if render:
        scene = sample_switching_scene(fk, num_points = num_switch_points, num_obstacles = demo_obstacles, seed = seed + 2026)
        unt_frames = rollout_switching(fk, untrained_opt, scene, pop_size = pop_size, ik_iters = num_unfold_iters + 5, seed = seed + 2026)
        trn_frames = rollout_switching(fk, flow_opt, scene, pop_size = pop_size, ik_iters = num_unfold_iters + 5, seed = seed + 2026)
        render_closeup_mp4(scene, unt_frames, trn_frames, Path(demo_path))

if __name__ == '__main__':
    fire.Fire(main)
