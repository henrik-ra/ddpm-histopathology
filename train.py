"""Train a DDPM on the histopathology images (resumable: rerun the same command after an interruption).

    python train.py --run base                        # 64x64, linear schedule, 100k steps
    python train.py --run cosine --schedule cosine

runs/<run>/ holds ckpt.pt (model, EMA, optimizer, step; overwritten), ema_<step>.pt snapshots (fp16, for the FID
curve), loss.jsonl (mean loss every 100 steps) and samples_<step>.png (64 DDIM samples of the EMA model).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image

from ddpm import Diffusion, UNet

DATA = Path(__file__).parent / "data" / "Histopathology"


def load_images(size):
    """All images as uint8 (N, 3, size, size), cached next to the data."""
    cache = DATA.parent / f"histo_{size}.pt"
    if cache.exists():
        return torch.load(cache)
    files = sorted(DATA.glob("*.png"))
    arr = np.stack([np.asarray(Image.open(f).convert("RGB").resize((size, size), Image.BICUBIC)) for f in files])
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    torch.save(x, cache)
    return x


def augment(x):
    """Random horizontal flip and rotation by a multiple of 90 degrees (tissue has no orientation)."""
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    k = int(torch.randint(4, (1,)))
    return torch.rot90(x, k, (2, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.9999)
    ap.add_argument("--schedule", default="linear", choices=("linear", "cosine"))
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--ch", type=int, default=128)
    ap.add_argument("--ch-mult", default="1,2,2,2")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--snap-every", type=int, default=10_000)
    ap.add_argument("--ckpt-every", type=int, default=2_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(__file__).parent / "runs" / args.run
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.manual_seed(args.seed)
    data = load_images(args.size).to(device)
    model = UNet(args.ch, tuple(int(m) for m in args.ch_mult.split(",")), dropout=args.dropout,
                 image_size=args.size).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    diffusion = Diffusion(args.T, args.schedule, device)
    step = 0
    if (out / "ckpt.pt").exists():
        ck = torch.load(out / "ckpt.pt", map_location=device)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        step = ck["step"]
        torch.set_rng_state(ck["rng"].cpu()); torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        print(f"resumed at step {step}")
        if (out / "loss.jsonl").exists():  # drop log lines written after the checkpoint
            lines = [l for l in (out / "loss.jsonl").read_text().splitlines() if json.loads(l)["step"] <= step]
            (out / "loss.jsonl").write_text("".join(l + "\n" for l in lines))
    else:
        (out / "config.json").write_text(json.dumps(vars(args), indent=2))
        (out / "loss.jsonl").unlink(missing_ok=True)
        print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, {len(data)} images")

    def save():
        tmp = out / "ckpt.tmp"
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                    "args": vars(args), "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, tmp)
        os.replace(tmp, out / "ckpt.pt")

    losses, t0 = [], time.time()
    model.train()
    while step < args.steps:
        idx = torch.randint(len(data), (args.batch,), device=device)
        x0 = augment(data[idx].float() / 127.5 - 1)
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, (step + 1) / args.warmup)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
            loss = diffusion.loss(model, x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            decay = min(args.ema, (1 + step) / (10 + step))  # EMA warmup: short averaging window early on
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - decay)
        step += 1
        losses.append(loss.item())
        if step % 100 == 0:
            with open(out / "loss.jsonl", "a") as f:
                f.write(json.dumps({"step": step, "loss": float(np.mean(losses))}) + "\n")
            losses = []
            if step % 1000 == 0:
                print(f"step {step}: loss {json.loads((out / 'loss.jsonl').read_text().splitlines()[-1])['loss']:.4f} "
                      f"({(time.time() - t0) / 1000:.3f} s/step)", flush=True)
                t0 = time.time()
        if step % args.ckpt_every == 0 or step == args.steps:
            save()
        if step % args.snap_every == 0 or step == args.steps:
            torch.save({"ema": {k: v.half() for k, v in ema.state_dict().items()}, "step": step, "args": vars(args)},
                       out / f"ema_{step:06d}.pt")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                imgs = diffusion.sample(ema, 64, args.size, device, steps=100)
            save_image(imgs.float() * 0.5 + 0.5, out / f"samples_{step:06d}.png", nrow=8)


if __name__ == "__main__":
    main()
