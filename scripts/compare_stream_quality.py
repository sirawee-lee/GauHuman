#!/usr/bin/env python3
"""
Compare two directories of PNG frames (source vs. streamed-and-recaptured)
using this repo's own PSNR/SSIM/LPIPS implementations (same code metrics.py
uses), so streaming-quality numbers are directly comparable to render-quality
numbers elsewhere in the project.

Must run under an env with torch + lpips + this repo on PYTHONPATH
(the 'gauhuman' conda env, from the GauHuman repo root) -- see metrics.py.

Frames are matched by sorted filename order (not by name), since the RTSP
client re-numbers captured frames independently of the source frame names.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for utils/ and lpipsPyTorch/

import torch
import torchvision.transforms.functional as tf
from PIL import Image

from utils.loss_utils import ssim
from utils.image_utils import psnr
from lpipsPyTorch import lpips


def load(path):
    img = Image.open(path).convert("RGB")
    return tf.to_tensor(img).unsqueeze(0)[:, :3, :, :].cuda()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, type=Path, help="Source (ground-truth) frames dir")
    ap.add_argument("--b", required=True, type=Path, help="Streamed/recaptured frames dir")
    ap.add_argument("--out", required=True, type=Path, help="Where to write quality.json")
    args = ap.parse_args()

    torch.cuda.set_device(torch.device("cuda:0"))

    a_files = sorted(p for p in args.a.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    b_files = sorted(p for p in args.b.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))

    n = min(len(a_files), len(b_files))
    if n == 0:
        json.dump({"error": "no frame pairs to compare",
                   "source_frames": len(a_files), "streamed_frames": len(b_files)},
                  open(args.out, "w"), indent=2)
        print("No frame pairs to compare.")
        sys.exit(1)

    psnrs, ssims, lpipss = [], [], []
    with torch.no_grad():
        for i in range(n):
            img_a = load(a_files[i])
            img_b = load(b_files[i])
            if img_a.shape != img_b.shape:
                img_b = torch.nn.functional.interpolate(img_b, size=img_a.shape[-2:], mode="bilinear")
            psnrs.append(psnr(img_a, img_b).item())
            ssims.append(ssim(img_a, img_b).item())
            lpipss.append(lpips(img_a, img_b, net_type="vgg").item())

    result = {
        "source_frames": len(a_files),
        "streamed_frames": len(b_files),
        "compared_pairs": n,
        "dropped_frames": len(a_files) - len(b_files),
        "psnr_mean": sum(psnrs) / n,
        "ssim_mean": sum(ssims) / n,
        "lpips_mean": sum(lpipss) / n,
        "psnr_min": min(psnrs),
        "ssim_min": min(ssims),
        "lpips_max": max(lpipss),
    }
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
