"""Generate images with a trained DDPM and score them: Inception Score and FID with pytorch-ignite.

Follows https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/ : generated and real images are resized
to 299x299 (PIL, bilinear) and passed through ignite's FID and InceptionScore metrics in an ignite Engine. The
FID uses the 2048-d pool3 features of the pytorch-fid Inception network, computed against all real images.

    python evaluate.py --run base                         # final EMA snapshot, DDPM sampling, 5179 images
    python evaluate.py --run base --all --n 1000 --ddim 100   # every snapshot (FID curve), faster sampling

Generated images are cached in runs/<run>/gen_<snapshot>_<sampler>_<n>.pt, results appended to eval.jsonl.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

from ddpm import Diffusion, UNet
from train import load_images


def interpolate(batch, device):
    arr = [transforms.ToTensor()(transforms.ToPILImage()(img).resize((299, 299), Image.BILINEAR)) for img in batch.cpu()]
    return torch.stack(arr).to(device)


class WrapperInceptionV3(nn.Module):
    """pool3 features (2048-d) of the pytorch-fid Inception network."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    @torch.no_grad()
    def forward(self, x):
        return self.net(x)[0][:, :, 0, 0]


def score(fake, real, device, batch=100):
    """IS of fake (and real) and FID between them; uint8 tensors (N, 3, H, W), equal N."""
    from ignite.engine import Engine
    from ignite.metrics import FID, InceptionScore
    from pytorch_fid.inception import InceptionV3

    pool3 = WrapperInceptionV3(InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device)).eval()
    step = lambda e, b: (interpolate(b[0].float() / 255, device), interpolate(b[1].float() / 255, device))
    ev = Engine(step)
    FID(num_features=2048, feature_extractor=pool3, device=device).attach(ev, "fid")
    InceptionScore(device=device, output_transform=lambda o: o[0]).attach(ev, "is")
    InceptionScore(device=device, output_transform=lambda o: o[1]).attach(ev, "is_real")
    return ev.run(DataLoader(TensorDataset(fake, real), batch), max_epochs=1).metrics


@torch.no_grad()
def generate(snapshot, n, ddim, device, partial, batch=256):
    """n images from the EMA weights; batches are appended to `partial` so an interrupted run continues."""
    ck = torch.load(snapshot, map_location=device)
    a = ck["args"]
    model = UNet(a["ch"], tuple(int(m) for m in a["ch_mult"].split(",")), dropout=a["dropout"],
                 image_size=a["size"]).to(device).eval()
    model.load_state_dict({k: v.float() for k, v in ck["ema"].items()})
    diffusion = Diffusion(a["T"], a["schedule"], device)
    out = list(torch.load(partial)) if partial.exists() else []
    for i in range(sum(len(o) for o in out), n, batch):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
            x = diffusion.sample(model, min(batch, n - i), a["size"], device, steps=ddim)
        out.append(((x.float() + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu())
        torch.save(out, partial)
        print(f"  {snapshot.name}: {i + len(out[-1])}/{n}", flush=True)
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--all", action="store_true", help="every EMA snapshot, not only the last")
    ap.add_argument("--n", type=int, default=None, help="images (default: all real images)")
    ap.add_argument("--ddim", type=int, default=None, help="DDIM steps instead of 1000-step DDPM sampling")
    args = ap.parse_args()
    device = "cuda"
    run = Path(__file__).parent / "runs" / args.run
    snaps = sorted(run.glob("ema_*.pt"))
    snaps = snaps if args.all else snaps[-1:]
    cfg = json.loads((run / "config.json").read_text())
    real = load_images(cfg["size"])
    n = args.n or len(real)
    real = real[torch.randperm(len(real), generator=torch.Generator().manual_seed(0))[:n]]
    done = set()
    if (run / "eval.jsonl").exists():
        done = {(r["snapshot"], r["sampler"], r["n"]) for r in map(json.loads, (run / "eval.jsonl").read_text().splitlines())}
    sampler = f"ddim{args.ddim}" if args.ddim else "ddpm1000"
    for snap in snaps:
        if (snap.name, sampler, n) in done:
            continue
        cache = run / f"gen_{snap.stem}_{sampler}_{n}.pt"
        t0 = time.time()
        if not cache.exists():
            partial = cache.with_suffix(".partial")
            torch.save(generate(snap, n, args.ddim, device, partial), cache)
            partial.unlink(missing_ok=True)
        fake = torch.load(cache)
        t1 = time.time()
        m = score(fake, real, device)
        res = {"snapshot": snap.name, "step": int(snap.stem.split("_")[1]), "sampler": sampler, "n": n, **m,
               "gen_s": round(t1 - t0), "eval_s": round(time.time() - t1)}
        print(json.dumps(res), flush=True)
        with open(run / "eval.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
