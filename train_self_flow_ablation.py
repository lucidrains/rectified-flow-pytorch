# /// script
# dependencies = [
#   "einops",
#   "fire",
#   "rectified-flow-pytorch>=0.16.4",
#   "torch",
#   "torchvision",
# ]
# ///
"""
Self-Flow vs Vanilla Flow Matching ablation on unconditional Fashion-MNIST (zero labels).

The only difference between the two runs is two kwargs on `SelfFlow`:
  - baseline:  SelfFlow(model, mask_ratio = 0.0,  repr_loss_weight = 0.0)
  - self_flow: SelfFlow(model, mask_ratio = 0.25, repr_loss_weight = 0.8)

Usage:
  python train_self_flow_ablation.py
"""

from __future__ import annotations

import time
from pathlib import Path

from einops import rearrange
import fire
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor
from torchvision.utils import save_image

from rectified_flow_pytorch import FiT, SelfFlow

# reference evaluator cnn for ffd (mini-fid) & inpainting class preservation

class EvalCNN(nn.Module):
    def __init__(self, feat_dim = 128, num_classes = 10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding = 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride = 2, padding = 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride = 2, padding = 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, feat_dim, 3, padding = 1), nn.BatchNorm2d(feat_dim), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        self.head = nn.Linear(feat_dim, num_classes)

    def features(self, x: Tensor) -> Tensor:
        return self.conv(x)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.conv(x))

def load_or_train_eval_cnn(data_dir: Path, ckpt_path: Path, device: torch.device) -> EvalCNN:
    cnn = EvalCNN().to(device)
    if ckpt_path.exists():
        cnn.load_state_dict(torch.load(ckpt_path, map_location = device, weights_only = True))
        return cnn.eval()

    torch.manual_seed(0)
    ds = FashionMNIST(str(data_dir), train = True, download = True, transform = ToTensor())
    opt = AdamW(cnn.parameters(), lr = 2e-3, weight_decay = 1e-4)

    for _ in range(4):
        for x, y in DataLoader(ds, batch_size = 256, shuffle = True):
            opt.zero_grad()
            F.cross_entropy(cnn(x.to(device)), y.to(device)).backward()
            opt.step()

    ckpt_path.parent.mkdir(parents = True, exist_ok = True)
    torch.save(cnn.state_dict(), ckpt_path)
    return cnn.eval()

# metrics

def frechet_distance(real: Tensor, gen: Tensor) -> float:
    r, g = real.double().cpu(), gen.double().cpu()
    mu_r, mu_g = r.mean(0), g.mean(0)
    eye = 1e-6 * torch.eye(r.shape[1], dtype = torch.float64)
    cov_r = (r - mu_r).T.cov() + eye
    cov_g = (g - mu_g).T.cov() + eye
    er, vr = torch.linalg.eigh(cov_r)
    sqrt_r = vr @ torch.diag(er.clamp_min(0.).sqrt()) @ vr.T
    mid = sqrt_r @ cov_g @ sqrt_r
    em = torch.linalg.eigvalsh(0.5 * (mid + mid.T)).clamp_min(0.)
    return float(((mu_r - mu_g).square().sum() + cov_r.trace() + cov_g.trace() - 2. * em.sqrt().sum()).clamp_min(0.))

def linear_probe(x_tr: Tensor, y_tr: Tensor, x_te: Tensor, y_te: Tensor, lam = 1e-1) -> float:
    x_tr, x_te = x_tr.float().cpu(), x_te.float().cpu()
    mu, std = x_tr.mean(0, keepdim = True), x_tr.std(0, keepdim = True).clamp_min(1e-5)
    add_bias = lambda x: torch.cat(((x - mu) / std, torch.ones(x.shape[0], 1)), dim = 1)
    x_tr, x_te = add_bias(x_tr), add_bias(x_te)
    reg = lam * torch.eye(x_tr.shape[1])
    reg[-1, -1] = 0.
    w = torch.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ F.one_hot(y_tr.cpu(), 10).float())
    return float(((x_te @ w).argmax(-1) == y_te.cpu()).float().mean() * 100.)

@torch.no_grad()
def evaluate(
    sf: SelfFlow,
    cnn: EvalCNN,
    real_feats: Tensor,
    tr_imgs: Tensor,
    tr_lbls: Tensor,
    te_imgs: Tensor,
    te_lbls: Tensor,
    val_t: Tensor,
    val_noise: Tensor,
    device: torch.device,
    save_prefix: Path | None = None
) -> dict:
    ema = sf.teacher_model.ema_model.eval()

    # 1. held-out uniform-t flow mse

    val_x = sf.normalize_data_fn(te_imgs[:256].to(device))
    t_b, eps = val_t.to(device), val_noise.to(device)
    val_mse = float(F.mse_loss(ema(eps.lerp(val_x, rearrange(t_b, 'b -> b 1 1 1')), times = t_b), val_x - eps))

    # 2. label-free intermediate representation probe at t = 0.5

    def reps(imgs: Tensor):
        s_list, t_list = [], []
        g = torch.Generator().manual_seed(123)
        for chunk in imgs.split(250):
            x = sf.normalize_data_fn(chunk.to(device))
            e = torch.randn(x.shape, generator = g).to(device)
            t = torch.full((x.shape[0],), 0.5, device = device)
            _, hiddens = ema(e.lerp(x, 0.5), times = t, return_hiddens = True)
            s_list.append(hiddens[sf.student_align_layer].mean(dim = 1).cpu())
            t_list.append(hiddens[sf.teacher_align_layer].mean(dim = 1).cpu())
        return torch.cat(s_list), torch.cat(t_list)

    tr_s, tr_t = reps(tr_imgs[:1000])
    te_s, te_t = reps(te_imgs[:1000])
    probe_s = linear_probe(tr_s, tr_lbls[:1000], te_s, te_lbls[:1000])
    probe_t = linear_probe(tr_t, tr_lbls[:1000], te_t, te_lbls[:1000])

    # 3. unconditional generation ffd (mini-fid)

    torch.manual_seed(999)
    gen = sf.sample(steps = 16, batch_size = 256).clamp(0., 1.)
    ffd = frechet_distance(real_feats, cnn.features(gen).cpu())

    # 4. zero-shot top-half -> bottom-half inpainting

    torch.manual_seed(777)
    known_mask = torch.zeros(7, 7, dtype = torch.bool, device = device)
    known_mask[:3, :] = True
    inp_x, inp_y = te_imgs[256:384].to(device), te_lbls[256:384].to(device)
    inp_out = sf.sample(steps = 16, known_data = inp_x, known_mask = known_mask).clamp(0., 1.)
    inp_mse = float(F.mse_loss(inp_out[:, :, 12:, :], inp_x[:, :, 12:, :]))
    inp_acc = float((cnn(inp_out).argmax(-1) == inp_y).float().mean() * 100.)

    if save_prefix is not None:
        save_prefix.parent.mkdir(parents = True, exist_ok = True)
        save_image(gen[:64].cpu(), f'{save_prefix}_samples.png', nrow = 8)
        masked = inp_x[:16].cpu().clone()
        masked[:, :, 12:, :] = 0.5
        save_image(torch.cat((inp_x[:16].cpu(), masked, inp_out[:16].cpu())), f'{save_prefix}_inpaint.png', nrow = 16)

    return dict(val_mse = val_mse, probe_s = probe_s, probe_t = probe_t, ffd = ffd, inp_mse = inp_mse, inp_acc = inp_acc)

# main

def train(
    steps = 800,
    eval_every = 400,
    batch_size = 64,
    lr = 1.5e-3,
    dim = 128,
    depth = 6,
    heads = 4,
    mask_ratio = 0.25,
    repr_loss_weight = 0.8,
    seed = 42,
    data_dir = './data/fashion_mnist',
    out_dir = './results_self_flow_ablation'
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    data_path, out_path = Path(data_dir), Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)

    cnn = load_or_train_eval_cnn(data_path, out_path / 'eval_cnn.pt', device)
    ds_tr = FashionMNIST(str(data_path), train = True, download = True)
    ds_te = FashionMNIST(str(data_path), train = False, download = True)

    tr_imgs, tr_lbls = ds_tr.data.float().unsqueeze(1) / 255., ds_tr.targets.long()
    te_imgs, te_lbls = ds_te.data.float().unsqueeze(1) / 255., ds_te.targets.long()

    with torch.no_grad():
        real_feats = torch.cat([cnn.features(c.to(device)).cpu() for c in te_imgs[:2000].split(256)])

    g_dl = torch.Generator().manual_seed(seed)
    batches = [torch.randint(0, len(ds_tr), (batch_size,), generator = g_dl) for _ in range(steps)]
    val_t = torch.linspace(0.08, 0.92, 256)
    val_noise = torch.randn((256, 1, 28, 28), generator = torch.Generator().manual_seed(2026))

    runs = (
        ('baseline_fm', dict(mask_ratio = 0.0,        repr_loss_weight = 0.0)),
        ('self_flow',   dict(mask_ratio = mask_ratio, repr_loss_weight = repr_loss_weight))
    )

    finals = {}
    print(f'=== Self-Flow A/B (Fashion-MNIST, FiT dim={dim} depth={depth}, steps={steps}, dev={device}) ===', flush = True)

    for name, sf_kwargs in runs:
        torch.manual_seed(seed)

        model = FiT(
            dim = dim,
            patch_size = 4,
            channels = 1,
            depth = depth,
            heads = heads,
            dim_head = dim // heads,
            conv_pos_emb_depth = 0
        ).to(device)

        sf = SelfFlow(
            model = model,
            data_shape = (1, 28, 28),
            schedule_fn = torch.rand,
            normalize_data_fn = lambda t: (t - 0.2860) / 0.3530,
            unnormalize_data_fn = lambda t: t * 0.3530 + 0.2860,
            ema_kwargs = dict(beta = 0.99, update_after_step = 0, update_every = 1),
            **sf_kwargs
        ).to(device)

        opt = AdamW(sf.parameters(), lr = lr, weight_decay = 1e-4)
        sched = CosineAnnealingLR(opt, T_max = steps, eta_min = 5e-5)

        t0 = time.perf_counter()
        print(f'\n--- {name} ({sf_kwargs}) ---', flush = True)

        for step in range(1, steps + 1):
            sf.train()
            opt.zero_grad()
            sf(tr_imgs[batches[step - 1]].to(device)).backward()
            nn.utils.clip_grad_norm_(sf.parameters(), 1.0)
            opt.step()
            sched.step()
            sf.post_training_step_update()

            if step % eval_every == 0 or step == steps:
                m = evaluate(sf, cnn, real_feats, tr_imgs, tr_lbls, te_imgs, te_lbls, val_t, val_noise, device, out_path / name if step == steps else None)
                print(
                    f'step {step:4d} ({time.perf_counter() - t0:5.1f}s) | '
                    f'val_mse={m["val_mse"]:.4f} | probe(L2={m["probe_s"]:4.1f}% L4={m["probe_t"]:4.1f}%) | '
                    f'FFD={m["ffd"]:5.2f} | inpaint={m["inp_mse"]:.4f} ({m["inp_acc"]:4.1f}%)',
                    flush = True
                )
                finals[name] = m

    b, s = finals['baseline_fm'], finals['self_flow']
    rows = (
        ('Val Flow MSE (↓)',     b['val_mse'], s['val_mse'], '.4f', ''),
        ('Linear Probe L2 (↑)',  b['probe_s'], s['probe_s'], '.1f', '%'),
        ('Linear Probe L4 (↑)',  b['probe_t'], s['probe_t'], '.1f', '%'),
        ('Uncond FFD / FID (↓)', b['ffd'],     s['ffd'],     '.2f', ''),
        ('Zero-Shot Inpaint (↓)',b['inp_mse'], s['inp_mse'], '.4f', ''),
        ('Inpaint Class Acc (↑)',b['inp_acc'], s['inp_acc'], '.1f', '%')
    )
    print(f'\n{"metric":24s} | {"baseline":>10s} | {"self_flow":>10s} | {"delta":>10s}')
    print('-' * 63)
    for label, bv, sv, fmt, suf in rows:
        print(f'{label:24s} | {bv:>{10 - len(suf)}{fmt}}{suf} | {sv:>{10 - len(suf)}{fmt}}{suf} | {sv - bv:>+{10 - len(suf)}{fmt}}{suf}')

if __name__ == '__main__':
    fire.Fire(train)
