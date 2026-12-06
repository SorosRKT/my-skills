#!/usr/bin/env python3
"""Phóng to ảnh nhỏ bằng AI (Real-ESRGAN x4plus) cho nét trước khi dựng video. Tuỳ chọn, chạy bằng CPU.

Cần:  pip install torch --index-url https://download.pytorch.org/whl/cpu ; pip install spandrel
Model: RealESRGAN_x4plus.pth (https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth)
Dùng:  python3 upscale.py anh_vao.png anh_ra.png --model RealESRGAN_x4plus.pth [--max 1600]
"""
import argparse

import numpy as np
import torch
from PIL import Image
from spandrel import ModelLoader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--model", required=True)
    ap.add_argument("--max", type=int, default=1600, help="cạnh dài tối đa của ảnh ra (px)")
    ap.add_argument("--tile", type=int, default=256, help="chia ô để đỡ tốn RAM")
    a = ap.parse_args()
    model = ModelLoader().load_from_file(a.model).eval()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    im = Image.open(a.src).convert("RGB")
    x = torch.from_numpy(np.asarray(im, np.float32) / 255).permute(2, 0, 1)[None]
    sc = model.scale
    _, _, h, w = x.shape
    out = torch.zeros(1, 3, h * sc, w * sc)
    t, pad = a.tile, 16
    with torch.no_grad():
        for y0 in range(0, h, t):
            for x0 in range(0, w, t):
                ya, xa = max(0, y0 - pad), max(0, x0 - pad)
                yb, xb = min(h, y0 + t + pad), min(w, x0 + t + pad)
                o = model(x[:, :, ya:yb, xa:xb])
                oy, ox = (y0 - ya) * sc, (x0 - xa) * sc
                hh, ww = (min(h, y0 + t) - y0) * sc, (min(w, x0 + t) - x0) * sc
                out[:, :, y0 * sc:y0 * sc + hh, x0 * sc:x0 * sc + ww] = o[:, :, oy:oy + hh, ox:ox + ww]
    arr = (out[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
    res = Image.fromarray(arr)
    if max(res.size) > a.max:
        k = a.max / max(res.size)
        res = res.resize((int(res.width * k), int(res.height * k)), Image.LANCZOS)
    res.save(a.dst)
    print("xong:", a.dst, res.size)


if __name__ == "__main__":
    main()
