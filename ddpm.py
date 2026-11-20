"""Denoising diffusion probabilistic model (Ho et al., 2020): U-Net noise predictor and the Gaussian diffusion.

The U-Net follows the DDPM architecture: residual blocks with GroupNorm and SiLU, the timestep added to every
block as a sinusoidal embedding, self-attention at 16x16, and skip connections between the down and up paths.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim, dropout):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(tdim, cout)
        self.norm2 = nn.GroupNorm(32, cout)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return self.skip(x) + h


class Attention(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(32, ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).transpose(-1, -2).unbind(1)
        out = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        return x + self.proj(out.transpose(-1, -2).reshape(b, c, h, w))


class UNet(nn.Module):
    def __init__(self, ch=128, ch_mult=(1, 2, 2, 2), num_res=2, attn_res=(16,), dropout=0.1, image_size=64):
        super().__init__()
        tdim = ch * 4
        self.ch = ch
        self.temb = nn.Sequential(nn.Linear(ch, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.conv_in = nn.Conv2d(3, ch, 3, padding=1)
        self.down = nn.ModuleList()
        chans, cur, res = [ch], ch, image_size
        for i, mult in enumerate(ch_mult):
            for _ in range(num_res):
                blocks = [ResBlock(cur, ch * mult, tdim, dropout)]
                cur = ch * mult
                if res in attn_res:
                    blocks.append(Attention(cur))
                self.down.append(nn.ModuleList(blocks))
                chans.append(cur)
            if i < len(ch_mult) - 1:
                self.down.append(nn.Conv2d(cur, cur, 3, stride=2, padding=1))
                chans.append(cur)
                res //= 2
        self.mid = nn.ModuleList([ResBlock(cur, cur, tdim, dropout), Attention(cur), ResBlock(cur, cur, tdim, dropout)])
        self.up = nn.ModuleList()
        for i, mult in reversed(list(enumerate(ch_mult))):
            for _ in range(num_res + 1):
                blocks = [ResBlock(cur + chans.pop(), ch * mult, tdim, dropout)]
                cur = ch * mult
                if res in attn_res:
                    blocks.append(Attention(cur))
                self.up.append(nn.ModuleList(blocks))
            if i > 0:
                self.up.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(cur, cur, 3, padding=1)))
                res *= 2
        self.out = nn.Sequential(nn.GroupNorm(32, cur), nn.SiLU(), nn.Conv2d(cur, 3, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t):
        temb = self.temb(timestep_embedding(t, self.ch))
        h = self.conv_in(x)
        hs = [h]
        for layer in self.down:
            if isinstance(layer, nn.ModuleList):
                h = layer[0](h, temb)
                for blk in layer[1:]:
                    h = blk(h)
            else:
                h = layer(h)
            hs.append(h)
        h = self.mid[2](self.mid[1](self.mid[0](h, temb)), temb)
        for layer in self.up:
            if isinstance(layer, nn.ModuleList):
                h = layer[0](torch.cat([h, hs.pop()], 1), temb)
                for blk in layer[1:]:
                    h = blk(h)
            else:
                h = layer(h)
        return self.out(h)


def beta_schedule(name, T):
    if name == "linear":
        return torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    if name == "cosine":  # Nichol & Dhariwal, 2021
        s = 0.008
        f = torch.cos((torch.arange(T + 1, dtype=torch.float64) / T + s) / (1 + s) * math.pi / 2) ** 2
        return (1 - f[1:] / f[:-1]).clamp(max=0.999)
    raise ValueError(name)


class Diffusion:
    """q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I); the network predicts the added noise."""

    def __init__(self, T=1000, schedule="linear", device="cuda"):
        self.T = T
        betas = beta_schedule(schedule, T)
        alphas = 1 - betas
        abar = torch.cumprod(alphas, 0)
        abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        f = lambda x: x.float().to(device)
        self.betas, self.abar = f(betas), f(abar)
        self.sqrt_abar, self.sqrt_1m_abar = f(abar.sqrt()), f((1 - abar).sqrt())
        self.coef_eps = f(betas / (1 - abar).sqrt())          # posterior mean: (x_t - coef_eps * eps) / sqrt(alpha_t)
        self.sqrt_recip_alpha = f(1 / alphas.sqrt())
        self.sigma = f((betas * (1 - abar_prev) / (1 - abar)).sqrt())  # posterior std (beta tilde)

    def loss(self, model, x0):
        t = torch.randint(0, self.T, (len(x0),), device=x0.device)
        eps = torch.randn_like(x0)
        xt = self.sqrt_abar[t, None, None, None] * x0 + self.sqrt_1m_abar[t, None, None, None] * eps
        return F.mse_loss(model(xt, t), eps)

    @torch.no_grad()
    def sample(self, model, n, size, device="cuda", steps=None):
        """Ancestral DDPM sampling over all T steps, or DDIM (eta 0) over `steps` evenly spaced steps."""
        x = torch.randn(n, 3, size, size, device=device)
        if steps is None:
            for i in reversed(range(self.T)):
                t = torch.full((n,), i, device=device, dtype=torch.long)
                eps = model(x, t)
                x = self.sqrt_recip_alpha[i] * (x - self.coef_eps[i] * eps)
                if i > 0:
                    x = x + self.sigma[i] * torch.randn_like(x)
            return x.clamp(-1, 1)
        seq = torch.linspace(self.T - 1, 0, steps).round().long().tolist()
        for k, i in enumerate(seq):
            t = torch.full((n,), i, device=device, dtype=torch.long)
            eps = model(x, t)
            x0 = ((x - self.sqrt_1m_abar[i] * eps) / self.sqrt_abar[i]).clamp(-1, 1)
            a_prev = self.abar[seq[k + 1]] if k + 1 < len(seq) else torch.tensor(1.0, device=device)
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        return x.clamp(-1, 1)
