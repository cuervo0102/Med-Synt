
import math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

IMG, NUM_CLASSES, NULL = 64, 7, 7      


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * freqs[None]
    return torch.cat([a.sin(), a.cos()], -1)


class ResBlock(nn.Module):
    def __init__(self, i, o, emb, p=0.1):
        super().__init__()
        self.n1 = nn.GroupNorm(8, i); self.c1 = nn.Conv2d(i, o, 3, padding=1)
        self.e = nn.Linear(emb, o)
        self.n2 = nn.GroupNorm(8, o); self.d = nn.Dropout(p); self.c2 = nn.Conv2d(o, o, 3, padding=1)
        self.sk = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.e(F.silu(e))[:, :, None, None]
        h = self.c2(self.d(F.silu(self.n2(h))))
        return h + self.sk(x)


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n = nn.GroupNorm(8, c); self.qkv = nn.Conv2d(c, 3 * c, 1); self.o = nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, C, H * W).unbind(1)         
        q, k, v = [t.transpose(1, 2)[:, None] for t in (q, k, v)]                   
        h = F.scaled_dot_product_attention(q, k, v)[:, 0]                           
        return x + self.o(h.transpose(1, 2).reshape(B, C, H, W))


class Block(nn.Module):
    def __init__(self, i, o, emb, p, attn):
        super().__init__()
        self.r = ResBlock(i, o, emb, p); self.a = Attn(o) if attn else nn.Identity()

    def forward(self, x, e):
        return self.a(self.r(x, e))


class Down(nn.Module):
    def __init__(self, c):
        super().__init__(); self.c = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.c(x)


class Up(nn.Module):
    def __init__(self, c):
        super().__init__(); self.c = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.c(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    def __init__(self, base=64, mults=(1, 2, 2, 2), num_res=2, attn_levels=(2, 3), dropout=0.1, num_classes=NUM_CLASSES):
        super().__init__()
        self.base = base; ed = base * 4
        self.t_mlp = nn.Sequential(nn.Linear(base, ed), nn.SiLU(), nn.Linear(ed, ed))
        self.cls_emb = nn.Embedding(num_classes + 1, ed)                         
        self.inp = nn.Conv2d(3, base, 3, padding=1)
        self.down = nn.ModuleList(); skips = [base]; ch = base
        for lvl, m in enumerate(mults):
            for _ in range(num_res):
                self.down.append(Block(ch, base * m, ed, dropout, lvl in attn_levels)); ch = base * m; skips.append(ch)
            if lvl < len(mults) - 1:
                self.down.append(Down(ch)); skips.append(ch)
        self.mid1 = Block(ch, ch, ed, dropout, True); self.mid2 = Block(ch, ch, ed, dropout, False)
        self.up = nn.ModuleList()
        for lvl, m in reversed(list(enumerate(mults))):
            for _ in range(num_res + 1):
                self.up.append(Block(ch + skips.pop(), base * m, ed, dropout, lvl in attn_levels)); ch = base * m
            if lvl > 0:
                self.up.append(Up(ch))
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 3, 3, padding=1))

    def forward(self, x, t, y):
        e = self.t_mlp(timestep_embedding(t, self.base)) + self.cls_emb(y)
        h = self.inp(x); hs = [h]
        for l in self.down:
            h = l(h, e) if isinstance(l, Block) else l(h)
            hs.append(h)
        h = self.mid2(self.mid1(h, e), e)
        for l in self.up:
            h = l(h) if isinstance(l, Up) else l(torch.cat([h, hs.pop()], 1), e)
        return self.out(h)


class Diffusion:
    def __init__(self, T=1000, device="cpu"):
        self.T = T; self.device = torch.device(device)
        self.betas = torch.linspace(1e-4, 0.02, T, device=self.device)
        self.abar = torch.cumprod(1 - self.betas, 0)

    def loss(self, model, x0, y, p_uncond):
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device); eps = torch.randn_like(x0)
        ab = self.abar[t][:, None, None, None]
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        y = torch.where(torch.rand(B, device=x0.device) < p_uncond, torch.full_like(y, NULL), y)   # label dropout
        return F.mse_loss(model(xt, t, y).float(), eps)

    @torch.no_grad()
    def ddim(self, model, y, w, steps=50, generator=None):
       
        n = y.shape[0]; dev = self.device
        ts = torch.linspace(self.T - 1, 0, steps).long().tolist()
        x = torch.randn(n, 3, IMG, IMG, generator=generator, device=dev)
        for i, t in enumerate(ts):
            tt = torch.full((n,), t, device=dev, dtype=torch.long)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda", dtype=torch.float16):
                e = model(x, tt, y).float()
                if w != 0:
                    e_u = model(x, tt, torch.full_like(y, NULL)).float()
                    e = (1 + w) * e - w * e_u
            ab = self.abar[t]
            ab_prev = self.abar[ts[i + 1]] if i + 1 < len(ts) else torch.ones((), device=dev)
            x0 = ((x - (1 - ab).sqrt() * e) / ab.sqrt()).clamp(-1, 1)
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * e
        return x


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


@torch.no_grad()
def sample_with(model, diff, label, n, w, seed=0, steps=50, batch=256):
    model.eval(); out = []
    for i in range(0, n, batch):
        m = min(batch, n - i)
        g = torch.Generator(device=diff.device).manual_seed(int(seed) * 100003 + i)
        y = torch.full((m,), int(label), device=diff.device, dtype=torch.long)
        out.append(to_uint8(diff.ddim(model, y, w, steps, g)))
    return np.concatenate(out)


class Generator:
    def __init__(self, path, device=None, ddim_steps=50):
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.cfg = ck["config"]; self.step = ck.get("step"); self.dev = dev; self.ddim_steps = ddim_steps
        self.model = UNet(**self.cfg["arch"], num_classes=self.cfg["num_classes"]).to(dev)
        self.model.load_state_dict(ck["ema"]); self.model.eval()
        self.diff = Diffusion(self.cfg["T"], dev)

    def sample(self, label, n, w, seed=0):
        return sample_with(self.model, self.diff, label, n, w, seed, self.ddim_steps)


def make_sample_fn(path, **kw):
    gen = Generator(path, **kw)

    def sample_fn(label, n, w, seed=0):
        return gen.sample(label, n, w, seed)
    return sample_fn
