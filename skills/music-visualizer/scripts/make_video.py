#!/usr/bin/env python3
"""Dựng video nhạc kiểu lyric/visualizer: nền đỏ vân + lưới, ảnh bìa, tiêu đề phát sáng,
lời bài, hạt sáng bay lên, cột sóng nhạc ở đáy.

Dùng:  python3 make_video.py config.json
Cần:   ffmpeg, Pillow, numpy. Font đặt trong thư mục fonts/ cạnh script (hoặc chỉ định trong config).
"""
import json, math, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageChops

HERE = os.path.dirname(os.path.abspath(__file__))


def font(path, size, weight=None):
    f = ImageFont.truetype(path, size)
    if weight:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ---------- nền ----------
def background(W, H, base, stripe, seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    # vân sọc uốn lượn (kiểu da hổ/ngựa vằn)
    ph = rng.uniform(0, 6.3, 6)
    warp = (2.6 * np.sin(y / 120 + ph[0]) + 1.8 * np.sin(x / 170 + y / 260 + ph[1])
            + 0.9 * np.sin(x / 61 - y / 83 + ph[2]) + 0.5 * np.sin(x / 23 + y / 37 + ph[3]))
    field = np.sin((x * 0.8 + y * 0.6) / 30 + warp)
    # cắt vân thành đốm/khúc như da hổ
    breaker = np.sin(x / 47 + 2 * np.sin(y / 71 + ph[4])) * np.sin(y / 53 + ph[5])
    mask = np.clip((field - 0.35 + 0.35 * breaker) * 2.5, 0, 1)
    b, s = np.array(base, np.float32), np.array(stripe, np.float32)
    img = b + (s - b) * mask[..., None]
    # hạt lấp lánh trong vân
    spark = (rng.random((H, W)) > 0.97) * mask * rng.random((H, W)) * 170
    img += spark[..., None] * np.array([1.0, 0.75, 0.75])
    # vignette
    cx, cy = W / 2, H / 2
    d = np.sqrt(((x - cx) / cx) ** 2 + ((y - cy) / cy) ** 2)
    img *= np.clip(1.15 - 0.55 * d, 0.25, 1)[..., None]
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
    im = im.filter(ImageFilter.GaussianBlur(1.2))
    # lưới
    grid = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    g = ImageDraw.Draw(grid)
    step = 64
    for gx in range(0, W, step):
        g.line([(gx, 0), (gx, H)], fill=(255, 255, 255, 22), width=1)
    for gy in range(0, H, step):
        g.line([(0, gy), (W, gy)], fill=(255, 255, 255, 22), width=1)
    return Image.alpha_composite(im.convert("RGBA"), grid)


# ---------- chữ ----------
def glow_text(canvas, xy, text, fnt, fill_top, fill_bot, glow, glow_r=14, stroke=0, anchor="la", glow_k=1.6):
    W, H = canvas.size
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).text(xy, text, font=fnt, fill=255, anchor=anchor, stroke_width=stroke, stroke_fill=255)
    bbox = m.getbbox()
    if not bbox:
        return
    # quầng sáng
    g = m.filter(ImageFilter.GaussianBlur(glow_r))
    glow_layer = Image.new("RGBA", (W, H), glow + (0,))
    glow_layer.putalpha(g.point(lambda v: min(255, int(v * glow_k))))
    canvas.alpha_composite(glow_layer)
    # chữ tô gradient dọc
    top, bot = np.array(fill_top, np.float32), np.array(fill_bot, np.float32)
    y0, y1 = bbox[1], bbox[3]
    t = np.clip((np.arange(H, dtype=np.float32) - y0) / max(1, y1 - y0), 0, 1)
    col = top + (bot - top) * t[:, None]
    grad = np.repeat(col[:, None, :], W, axis=1).astype(np.uint8)
    layer = Image.fromarray(grad, "RGB").convert("RGBA")
    layer.putalpha(m)
    canvas.alpha_composite(layer)


def rotated_text(canvas, center, text, fnt, fill, angle, glow=(255, 60, 80)):
    tmp = Image.new("RGBA", (1200, 400), (0, 0, 0, 0))
    glow_text(tmp, (600, 200), text, fnt, fill, fill, glow, glow_r=8, anchor="mm")
    tmp = tmp.rotate(angle, resample=Image.BICUBIC, expand=False)
    canvas.alpha_composite(tmp, (int(center[0] - 600), int(center[1] - 200)))


# ---------- ảnh bìa ----------
def cover_card(path, size, radius=26):
    if path and os.path.exists(path):
        im = Image.open(path).convert("RGB")
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((size, size), Image.LANCZOS)
    else:  # ảnh tạm khi chưa có bìa
        arr = np.zeros((size, size, 3), np.float32)
        yy, xx = np.mgrid[0:size, 0:size] / size
        arr[..., 0] = 120 + 100 * (1 - yy)
        arr[..., 1] = 30 + 40 * xx
        arr[..., 2] = 50 + 60 * yy
        im = Image.fromarray(arr.astype(np.uint8))
        ImageDraw.Draw(im).text((size // 2, size // 2), "COVER", fill=(255, 255, 255), anchor="mm",
                                font=ImageFont.load_default(size // 8))
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size - 1, size - 1], radius, fill=255)
    card = im.convert("RGBA")
    card.putalpha(mask)
    return card, mask


def paste_card(canvas, card, mask, pos):
    x, y = pos
    sh = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    shadow = Image.new("RGBA", card.size, (0, 0, 0, 200))
    shadow.putalpha(mask.point(lambda v: v * 200 // 255))
    sh.alpha_composite(shadow, (x + 14, y + 22))
    sh = sh.filter(ImageFilter.GaussianBlur(22))
    canvas.alpha_composite(sh)
    # viền sáng mờ
    edge = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(edge).rounded_rectangle([x - 3, y - 3, x + card.width + 2, y + card.height + 2], 28,
                                          outline=(255, 210, 215, 90), width=3)
    canvas.alpha_composite(edge.filter(ImageFilter.GaussianBlur(1.5)))
    canvas.alpha_composite(card, (x, y))


# ---------- hạt sáng ----------
def particles(W, H, n, seed, color):
    """Lớp hạt sáng lặp liền theo chiều dọc (cao 2H) để cuộn vô tận."""
    rng = np.random.default_rng(seed)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for _ in range(n):
        r = int(rng.choice([3, 4, 6, 9, 13, 18], p=[.25, .25, .2, .14, .1, .06]))
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        a = int(rng.uniform(80, 230))
        dot = Image.new("RGBA", (r * 8, r * 8), (0, 0, 0, 0))
        d = ImageDraw.Draw(dot)
        d.ellipse([r * 2.6, r * 2.6, r * 5.4, r * 5.4], fill=color + (a,))
        dot = dot.filter(ImageFilter.GaussianBlur(r * 0.8))
        core = Image.new("RGBA", dot.size, (0, 0, 0, 0))
        ImageDraw.Draw(core).ellipse([r * 3.6, r * 3.6, r * 4.4, r * 4.4], fill=(255, 150, 160, min(255, a)))
        dot.alpha_composite(core)
        px = int(x - r * 4)
        for dy in (0, -H, H):  # vẽ lặp ở mép trên/dưới để cuộn không lộ đường nối
            py = int(y - r * 4 + dy)
            if -dot.height < py < H and -dot.width < px < W:
                tmp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                tmp.paste(dot, (px, py), dot)
                layer = Image.alpha_composite(layer, tmp)
    tall = Image.new("RGBA", (W, 2 * H), (0, 0, 0, 0))
    tall.paste(layer, (0, 0))
    tall.paste(layer, (0, H))
    return tall


def build_static(cfg, W, H, out_png):
    F = cfg["fonts"]
    canvas = background(W, H, hex_rgb(cfg.get("base_color", "#1a0406")),
                        hex_rgb(cfg.get("stripe_color", "#8a1220")), cfg.get("seed", 7))
    s = W / 1920
    card, mask = cover_card(cfg.get("cover"), int(640 * s))
    paste_card(canvas, card, mask, (int(190 * s), int(190 * s)))

    tx = int(905 * s)
    bold = lambda px: font(F["bold"], int(px * s), 800)
    titles = [t.upper() for t in cfg["title"][:2]]
    max_w = W - tx - int(70 * s)
    size = 104
    while size > 40 and max(bold(size).getlength(t) for t in titles) > max_w:
        size -= 2
    tf = bold(size)
    pink_top, pink_bot, glow = (255, 205, 210), (255, 70, 95), (255, 40, 70)
    line_h = int(size * 1.08 * s)
    for i, t in enumerate(titles):
        glow_text(canvas, (tx, int(215 * s) + i * line_h), t, tf, pink_top, pink_bot, glow, 14, glow_k=1.3)
    if cfg.get("tag"):
        last_w = tf.getlength(titles[-1])
        rotated_text(canvas, (tx + int(last_w * 0.82), int(215 * s) + (len(titles) - 1) * line_h - int(4 * s)),
                     cfg["tag"], font(F["script"], int(64 * s), 700), (255, 255, 255), 12)
    if cfg.get("subtitle"):
        glow_text(canvas, (tx, int(452 * s)), cfg["subtitle"].upper(), font(F["bold"], int(48 * s), 600),
                  (240, 230, 232), (225, 205, 210), (60, 0, 8), 6, glow_k=1.0)
    if cfg.get("lyrics"):
        glow_text(canvas, (tx, int(520 * s)), cfg.get("lyrics_label", "Lyrics :"),
                  font(F["script"], int(64 * s), 700), (255, 240, 242), (255, 225, 230), (255, 60, 80), 8, glow_k=0.9)
        lf = font(F["bold"], int(46 * s), 750)
        for i, line in enumerate(cfg["lyrics"]):
            glow_text(canvas, (tx, int((640 + i * 58) * s)), line.upper(), lf,
                      (250, 244, 245), (238, 226, 229), (255, 40, 60), 10, glow_k=0.55)
    if cfg.get("logo"):
        glow_text(canvas, (W - int(50 * s), int(55 * s)), cfg["logo"], font(F["bold"], int(44 * s), 800),
                  (255, 255, 255), (255, 255, 255), (0, 0, 0), 6, anchor="ra")
    if cfg.get("watermark"):
        rotated_text(canvas, (int(190 * s) + card.width // 2, int(190 * s) + int(card.height * 0.86)),
                     cfg["watermark"], font(F["script"], int(46 * s), 600), (255, 255, 255), 4, glow=(0, 0, 0))
    canvas.convert("RGB").save(out_png)


def render(cfg_path):
    cfg = json.load(open(cfg_path))
    base = os.path.dirname(os.path.abspath(cfg_path))
    for k in ("cover", "audio", "output"):
        if cfg.get(k) and not os.path.isabs(cfg[k]):
            cfg[k] = os.path.join(base, cfg[k])
    fonts = cfg.setdefault("fonts", {})
    fonts.setdefault("bold", os.path.join(HERE, "fonts", "Montserrat-VF.ttf"))
    fonts.setdefault("script", os.path.join(HERE, "fonts", "DancingScript-VF.ttf"))
    W, H = cfg.get("size", [1920, 1080])
    work = cfg["output"] + ".parts"
    os.makedirs(work, exist_ok=True)
    static_png, part_png = os.path.join(work, "static.png"), os.path.join(work, "particles.png")
    build_static(cfg, W, H, static_png)
    particles(W, H, cfg.get("particles", 70), 3, (255, 50, 70)).save(part_png)
    fps = cfg.get("fps", 30)
    speed = cfg.get("particle_speed", 28)  # px/giây bay lên
    bars_h = int(H * 0.13)
    fc = (
        f"[1:v]format=rgba,crop={W}:{H}:0:'mod({H}-mod(t*{speed},{H}),{H})'[p];"
        f"[2:a]showfreqs=s={W}x{bars_h}:mode=bar:ascale=log:fscale=log:win_size=4096:"
        f"averaging=2:colors=0xFFD8DD,format=rgba,colorchannelmixer=aa=0.35[b];"
        f"[0:v][p]overlay=0:0[v1];[v1][b]overlay=0:{H - bars_h}:shortest=1,format=yuv420p[v]"
    )
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-stats",
           "-loop", "1", "-framerate", str(fps), "-i", static_png,
           "-loop", "1", "-framerate", str(fps), "-i", part_png,
           "-i", cfg["audio"],
           "-filter_complex", fc, "-map", "[v]", "-map", "2:a",
           "-c:v", "libx264", "-preset", cfg.get("preset", "veryfast"), "-crf", str(cfg.get("crf", 20)),
           "-tune", "stillimage", "-c:a", "aac", "-b:a", "320k", "-r", str(fps), "-shortest"]
    if cfg.get("duration"):
        cmd += ["-t", str(cfg["duration"])]
    cmd += [cfg["output"]]
    subprocess.run(cmd, check=True)
    print("xong:", cfg["output"])


if __name__ == "__main__":
    render(sys.argv[1])
