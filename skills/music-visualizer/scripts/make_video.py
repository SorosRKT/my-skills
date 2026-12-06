#!/usr/bin/env python3
"""Dựng video nhạc kiểu lyric/visualizer (bản 2: dựng từng khung hình).

Hiệu ứng: nền vân đỏ trôi chậm + sáng theo nhạc, quầng đỏ hắt từ đáy, lưới mờ, hạt sáng bokeh bay lên,
ảnh bìa rung/nảy theo phách + vệt sáng lướt qua, tiêu đề phát sáng, lời hiện dần từng dòng theo khối,
cột sóng nhạc dạng khối chia đoạn.

Dùng:  python3 make_video.py config.json
Cần:   ffmpeg, Pillow, numpy. Font trong thư mục fonts/ cạnh script (hoặc chỉ định trong config).
"""
import json, math, multiprocessing as mp, os, re, shutil, subprocess, sys, tempfile
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))


# =====================================================================
# tiện ích
# =====================================================================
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


def scale_alpha(im, k):
    """Nhân kênh alpha của ảnh RGBA với k (0..1)."""
    if k >= 0.999:
        return im
    out = im.copy()
    out.putalpha(im.getchannel("A").point(lambda v: int(v * k)))
    return out


# =====================================================================
# nền
# =====================================================================
def background(W, H, base, stripe, seed, haze=0.0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    ph = rng.uniform(0, 6.3, 6)
    warp = (2.6 * np.sin(y / 120 + ph[0]) + 1.8 * np.sin(x / 170 + y / 260 + ph[1])
            + 0.9 * np.sin(x / 61 - y / 83 + ph[2]) + 0.5 * np.sin(x / 23 + y / 37 + ph[3]))
    field = np.sin((x * 0.8 + y * 0.6) / 30 + warp)
    breaker = np.sin(x / 47 + 2 * np.sin(y / 71 + ph[4])) * np.sin(y / 53 + ph[5])
    mask = np.clip((field - 0.35 + 0.35 * breaker) * 2.5, 0, 1)
    b, s = np.array(base, np.float32), np.array(stripe, np.float32)
    img = b + (s - b) * mask[..., None]
    srng = np.random.default_rng(seed + 1)
    spark = (srng.random((H, W)) > 0.97) * mask * srng.random((H, W)) * 170
    img += spark[..., None] * np.array([1.0, 0.75, 0.75])
    cx, cy = W / 2, H / 2
    d = np.sqrt(((x - cx) / cx) ** 2 + ((y - cy) / cy) ** 2)
    img *= np.clip(1.15 - 0.55 * d, 0.25, 1)[..., None]
    if haze:  # quầng đỏ hắt lên từ đáy
        hz = np.clip((y / H - 0.45) / 0.55, 0, 1) ** 1.6 * haze
        img += hz[..., None] * np.array([150.0, 18.0, 28.0])
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
    return im.filter(ImageFilter.GaussianBlur(1.2))


def grid_layer(W, H, step=64, alpha=22):
    grid = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    g = ImageDraw.Draw(grid)
    for gx in range(0, W, step):
        g.line([(gx, 0), (gx, H)], fill=(255, 255, 255, alpha), width=1)
    for gy in range(0, H, step):
        g.line([(0, gy), (W, gy)], fill=(255, 255, 255, alpha), width=1)
    return grid


# =====================================================================
# chữ
# =====================================================================
def glow_text(canvas, xy, text, fnt, fill_top, fill_bot, glow, glow_r=14, anchor="la", glow_k=1.6):
    W, H = canvas.size
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).text(xy, text, font=fnt, fill=255, anchor=anchor)
    bbox = m.getbbox()
    if not bbox:
        return None
    g = m.filter(ImageFilter.GaussianBlur(glow_r))
    glow_layer = Image.new("RGBA", (W, H), glow + (0,))
    glow_layer.putalpha(g.point(lambda v: min(255, int(v * glow_k))))
    canvas.alpha_composite(glow_layer)
    top, bot = np.array(fill_top, np.float32), np.array(fill_bot, np.float32)
    y0, y1 = bbox[1], bbox[3]
    t = np.clip((np.arange(H, dtype=np.float32) - y0) / max(1, y1 - y0), 0, 1)
    col = top + (bot - top) * t[:, None]
    grad = np.repeat(col[:, None, :], W, axis=1).astype(np.uint8)
    layer = Image.fromarray(grad, "RGB").convert("RGBA")
    layer.putalpha(m)
    canvas.alpha_composite(layer)
    return bbox


def text_tile(text, fnt, fill_top, fill_bot, glow, glow_r, glow_k):
    """Dựng một dòng chữ phát sáng thành ảnh nhỏ (cắt sát), trả về (ảnh, độ lệch x, độ lệch y)."""
    pad = glow_r * 3
    w = int(fnt.getlength(text)) + 2 * pad
    asc, desc = fnt.getmetrics()
    h = asc + desc + 2 * pad
    tile = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    glow_text(tile, (pad, pad), text, fnt, fill_top, fill_bot, glow, glow_r, glow_k=glow_k)
    return tile, -pad, -pad


def rotated_text(canvas, center, text, fnt, fill, angle, glow=(255, 60, 80)):
    tmp = Image.new("RGBA", (1200, 400), (0, 0, 0, 0))
    glow_text(tmp, (600, 200), text, fnt, fill, fill, glow, glow_r=8, anchor="mm")
    tmp = tmp.rotate(angle, resample=Image.BICUBIC, expand=False)
    canvas.alpha_composite(tmp, (int(center[0] - 600), int(center[1] - 200)))


# =====================================================================
# ảnh bìa
# =====================================================================
def cover_image(path, size, radius):
    if path and os.path.exists(path):
        im = Image.open(path).convert("RGB")
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((size, size), Image.LANCZOS)
    else:  # ảnh tạm khi chưa có bìa
        yy, xx = np.mgrid[0:size, 0:size] / size
        arr = np.stack([120 + 100 * (1 - yy), 30 + 40 * xx, 50 + 60 * yy], -1)
        im = Image.fromarray(arr.astype(np.uint8))
        ImageDraw.Draw(im).text((size // 2, size // 2), "COVER", fill=(255, 255, 255), anchor="mm",
                                font=ImageFont.load_default(size // 8))
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size - 1, size - 1], radius, fill=255)
    card = im.convert("RGBA")
    card.putalpha(mask)
    return card, mask


def card_shadow(size, mask, radius):
    """Bóng đổ + viền sáng, vẽ trên khung lớn hơn bìa (lề = P)."""
    P = 70
    sh = Image.new("RGBA", (size + 2 * P, size + 2 * P), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    shadow.putalpha(mask.point(lambda v: v * 210 // 255))
    sh.alpha_composite(shadow, (P + 14, P + 22))
    sh = sh.filter(ImageFilter.GaussianBlur(22))
    edge = Image.new("RGBA", sh.size, (0, 0, 0, 0))
    ImageDraw.Draw(edge).rounded_rectangle([P - 3, P - 3, P + size + 2, P + size + 2], radius + 2,
                                          outline=(255, 210, 215, 90), width=3)
    sh.alpha_composite(edge.filter(ImageFilter.GaussianBlur(1.5)))
    return sh, P


def sweep_streak(size):
    """Vệt sáng chéo (rộng 2×size) để lướt qua ảnh bìa."""
    w, h = size * 3, size
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
    d = (x - w / 2) - (y - h / 2) * 0.55  # nghiêng
    core = np.exp(-(d / (size * 0.06)) ** 2) * 0.45 + np.exp(-(d / (size * 0.2)) ** 2) * 0.28
    a = np.clip(core * 255, 0, 255).astype(np.uint8)
    im = Image.new("RGBA", (w, h), (255, 245, 245, 0))
    im.putalpha(Image.fromarray(a, "L"))
    return im


# =====================================================================
# hạt sáng
# =====================================================================
def particles(W, H, n, seed, color):
    """Lớp hạt bokeh lặp liền theo chiều dọc (cao 2H) để cuộn vô tận; dày hơn ở nửa dưới."""
    rng = np.random.default_rng(seed)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for _ in range(n):
        r = int(rng.choice([3, 5, 7, 10, 14, 20], p=[.22, .24, .2, .16, .11, .07]))
        x = rng.uniform(0, W)
        y = H * (1 - rng.beta(1.0, 1.6))  # nghiêng về phía dưới
        a = int(rng.uniform(70, 220))
        dot = Image.new("RGBA", (r * 8, r * 8), (0, 0, 0, 0))
        ImageDraw.Draw(dot).ellipse([r * 2.6, r * 2.6, r * 5.4, r * 5.4], fill=color + (a,))
        dot = dot.filter(ImageFilter.GaussianBlur(r * 0.85))
        core = Image.new("RGBA", dot.size, (0, 0, 0, 0))
        ImageDraw.Draw(core).ellipse([r * 3.5, r * 3.5, r * 4.5, r * 4.5], fill=(255, 140, 150, min(255, a)))
        dot.alpha_composite(core.filter(ImageFilter.GaussianBlur(max(1, r * 0.25))))
        px = int(x - r * 4)
        for dy in (0, -H, H):
            py = int(y - r * 4 + dy)
            if -dot.height < py < H and -dot.width < px < W:
                tmp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                tmp.paste(dot, (px, py), dot)
                layer = Image.alpha_composite(layer, tmp)
    tall = Image.new("RGBA", (W, 2 * H), (0, 0, 0, 0))
    tall.paste(layer, (0, 0))
    tall.paste(layer, (0, H))
    return tall


# =====================================================================
# âm thanh
# =====================================================================
def analyze_audio(path, fps, n_frames, n_bars):
    sr = 22050
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    x = np.frombuffer(raw, np.float32)
    N = 2048
    win = np.hanning(N).astype(np.float32)
    freqs = np.fft.rfftfreq(N, 1 / sr)
    edges = np.geomspace(40, 11000, n_bars + 1)
    band_idx = [(np.searchsorted(freqs, edges[i]), max(np.searchsorted(freqs, edges[i + 1]), np.searchsorted(freqs, edges[i]) + 1))
                for i in range(n_bars)]
    low = (np.searchsorted(freqs, 35), np.searchsorted(freqs, 160))
    bars = np.zeros((n_frames, n_bars), np.float32)
    energy = np.zeros(n_frames, np.float32)
    xp = np.pad(x, (N, N))
    for k in range(n_frames):
        c = int(k / fps * sr) + N
        seg = xp[c - N // 2:c + N // 2]
        if len(seg) < N:
            break
        mag = np.abs(np.fft.rfft(seg * win))
        for i, (a, b) in enumerate(band_idx):
            bars[k, i] = mag[a:b].mean()
        energy[k] = mag[low[0]:low[1]].mean()
    # cột sóng: đổi sang dB, chuẩn hoá theo phân vị
    db = 20 * np.log10(bars + 1e-6)
    hi = np.percentile(db, 99.5)
    bars = np.clip((db - (hi - 55)) / 55, 0, 1)
    sm = np.zeros_like(bars)  # lên nhanh, xuống chậm
    for k in range(n_frames):
        prev = sm[k - 1] if k else bars[0]
        sm[k] = np.where(bars[k] > prev, bars[k], prev * 0.86 + bars[k] * 0.14)
    # năng lượng âm trầm + phát hiện phách
    e = energy / (np.percentile(energy, 95) + 1e-9)
    e = np.clip(e, 0, 1.5)
    env = np.zeros_like(e)
    for k in range(n_frames):
        prev = env[k - 1] if k else e[0]
        env[k] = e[k] if e[k] > prev else prev * 0.9 + e[k] * 0.1
    avg_w = max(1, int(fps * 0.6))
    avg = np.convolve(e, np.ones(avg_w) / avg_w, mode="same")
    pulse = np.zeros_like(e)
    last = -999
    decay = math.exp(-1 / (fps * 0.13))
    for k in range(n_frames):
        p = pulse[k - 1] * decay if k else 0
        if k > 0 and e[k] > avg[k] * 1.25 and e[k] > 0.45 and e[k] >= e[k - 1] and k - last > fps * 0.22:
            p = 1.0
            last = k
        pulse[k] = p
    return sm, np.clip(env, 0, 1), pulse


# =====================================================================
# lời bài
# =====================================================================
def parse_lrc(path):
    out = []
    for line in open(path, encoding="utf-8-sig"):
        tags = re.findall(r"\[(\d+):(\d+(?:\.\d+)?)\]", line)
        text = re.sub(r"\[[^\]]*\]", "", line).strip()
        for m, s in tags:
            if text:
                out.append((int(m) * 60 + float(s), text))
    return sorted(out)


def lyric_schedule(cfg, duration):
    """Trả về danh sách khối: {start, end, lines:[(text, t_reveal)], dots_t}."""
    per = cfg.get("lines_per_block", 4)
    reveal = cfg.get("line_reveal", 0.35)
    blocks = []
    if cfg.get("lrc"):
        items = parse_lrc(cfg["lrc"])
        for i in range(0, len(items), per):
            grp = items[i:i + per]
            start = grp[0][0]
            end = items[i + per][0] if i + per < len(items) else duration
            lines = [(t, max(start, tt)) for tt, t in grp]
            blocks.append({"start": start, "end": end, "lines": lines,
                           "dots_t": lines[-1][1] + reveal})
    elif cfg.get("lyrics"):
        lines = [l for l in cfg["lyrics"] if l.strip(". ")]
        groups = [lines[i:i + per] for i in range(0, len(lines), per)] or [[]]
        bs = cfg.get("block_seconds", 8.0)
        t = cfg.get("lyrics_start", 0.4)
        gi = 0
        while t < duration and groups[0]:
            grp = groups[gi % len(groups)]
            ls = [(txt, t + j * reveal) for j, txt in enumerate(grp)]
            blocks.append({"start": t, "end": min(duration, t + bs), "lines": ls,
                           "dots_t": t + len(grp) * reveal})
            t += bs
            gi += 1
            if not cfg.get("lyrics_loop", True) and gi >= len(groups):
                break
    return blocks


# =====================================================================
# dựng các lớp tĩnh
# =====================================================================
class Scene:
    pass


def build_scene(cfg, W, H, fps, n_frames):
    F = cfg["fonts"]
    s = W / 1920
    sc = Scene()
    sc.W, sc.H, sc.fps, sc.s = W, H, fps, s
    m = int(40 * s)
    sc.margin = m
    base, stripe = hex_rgb(cfg.get("base_color", "#1a0406")), hex_rgb(cfg.get("stripe_color", "#8a1220"))
    seed = cfg.get("seed", 7)
    sc.bg_dark = background(W + 2 * m, H + 2 * m, base, stripe, seed, haze=0.25)
    sc.bg_bright = background(W + 2 * m, H + 2 * m, tuple(int(c * 1.15) for c in base),
                              tuple(min(255, int(c * 1.2)) for c in stripe), seed, haze=0.6)
    sc.grid = grid_layer(W, H, int(64 * s))
    sc.particles = particles(W, H, cfg.get("particles", 110), 3, (255, 45, 65))
    sc.particle_speed = cfg.get("particle_speed", 30) * s

    # ảnh bìa
    size = int(640 * s)
    radius = int(26 * s)
    sc.card, sc.card_mask = cover_image(cfg.get("cover"), size, radius)
    sc.card_white = Image.new("RGBA", (size, size), (255, 235, 238, 0))
    sc.card_white.putalpha(sc.card_mask)
    sc.shadow, sc.shadow_pad = card_shadow(size, sc.card_mask, radius)
    sc.card_pos = (int(190 * s), int(190 * s))
    sc.streak = sweep_streak(size)
    sc.sweep_every = cfg.get("sweep_every", 4.0)
    sc.sweep_dur = cfg.get("sweep_duration", 1.1)
    if cfg.get("watermark"):  # chữ ký nằm trên bìa
        wm = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        rotated_text(wm, (size // 2, int(size * 0.86)), cfg["watermark"], font(F["script"], int(46 * s), 600),
                     (255, 255, 255), 4, glow=(0, 0, 0))
        sc.card = Image.alpha_composite(sc.card, wm)
        sc.card.putalpha(ImageChops.multiply(sc.card.getchannel("A"), sc.card_mask))

    # chữ tĩnh
    over = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    tx = int(905 * s)
    bold = lambda px: font(F["bold"], int(px * s), 800)
    titles = [t.upper() for t in cfg["title"][:2]]
    max_w = W - tx - int(70 * s)
    tsize = 104
    while tsize > 40 and max(bold(tsize).getlength(t) for t in titles) > max_w:
        tsize -= 2
    tf = bold(tsize)
    line_h = int(tsize * 1.08 * s)
    for i, t in enumerate(titles):
        glow_text(over, (tx, int(215 * s) + i * line_h), t, tf, (255, 205, 210), (255, 70, 95), (255, 40, 70), 14,
                  glow_k=1.3)
    if cfg.get("tag"):
        last_w = tf.getlength(titles[-1])
        rotated_text(over, (tx + int(last_w * 0.82), int(215 * s) + (len(titles) - 1) * line_h - int(4 * s)),
                     cfg["tag"], font(F["script"], int(64 * s), 700), (255, 255, 255), 12)
    y = int(215 * s) + len(titles) * line_h + int(14 * s)
    if cfg.get("subtitle"):
        glow_text(over, (tx, y), cfg["subtitle"].upper(), font(F["bold"], int(48 * s), 600),
                  (240, 230, 232), (225, 205, 210), (60, 0, 8), 6, glow_k=1.0)
        y += int(66 * s)
    sc.has_lyrics = bool(cfg.get("lyrics") or cfg.get("lrc"))
    if sc.has_lyrics:
        glow_text(over, (tx, y), cfg.get("lyrics_label", "Lyrics :"), font(F["script"], int(64 * s), 700),
                  (255, 240, 242), (255, 225, 230), (255, 60, 80), 8, glow_k=0.9)
        y += int(118 * s)
    if cfg.get("logo"):
        glow_text(over, (W - int(50 * s), int(55 * s)), cfg["logo"], font(F["bold"], int(44 * s), 800),
                  (255, 255, 255), (255, 255, 255), (0, 0, 0), 6, anchor="ra")
    sc.over = over
    sc.over_box = over.getbbox()

    # lời
    sc.lyric_x, sc.lyric_y, sc.lyric_step = tx, y, int(58 * s)
    sc.lyric_font = font(F["bold"], int(46 * s), 750)
    sc.reveal = cfg.get("line_reveal", 0.35)
    sc.blocks = lyric_schedule(cfg, n_frames / fps)
    sc.tiles = {}
    for b in sc.blocks:
        for text, _ in b["lines"]:
            if text not in sc.tiles:
                sc.tiles[text] = text_tile(text.upper(), sc.lyric_font, (250, 244, 245), (238, 226, 229),
                                           (255, 40, 60), 10, 0.55)
    sc.dots = text_tile(".....", sc.lyric_font, (250, 244, 245), (238, 226, 229), (255, 40, 60), 10, 0.55)

    # cột sóng
    sc.n_bars = cfg.get("bars", 72)
    sc.bars_h = int(H * 0.12)
    sc.seg_h, sc.seg_gap = max(3, int(9 * s)), max(2, int(4 * s))
    return sc


# =====================================================================
# dựng một khung hình
# =====================================================================
def wipe(tile, r, edge):
    """Hiện dần ảnh từ trái sang phải (r: 0..1), mép mờ rộng edge px."""
    if r >= 1:
        return tile
    if r <= 0:
        return None
    w = tile.width
    front = r * (w + edge)
    xs = np.arange(w, dtype=np.float32)
    mul = np.clip((front - xs) / edge, 0, 1)
    a = np.asarray(tile.getchannel("A"), np.float32) * mul[None, :]
    out = tile.copy()
    out.putalpha(Image.fromarray(a.astype(np.uint8), "L"))
    return out


def render_frame(sc, k, bars, env, pulse):
    W, H, fps, s = sc.W, sc.H, sc.fps, sc.s
    t = k / fps
    e, b = float(env[k]), float(pulse[k])
    m = sc.margin
    # nền trôi chậm + sáng theo nhạc
    ox = m + m * 0.75 * math.sin(2 * math.pi * t / 19)
    oy = m + m * 0.75 * math.sin(2 * math.pi * t / 27 + 1.1)
    box = (int(ox), int(oy), int(ox) + W, int(oy) + H)
    mix = min(1.0, 0.05 + 0.4 * e + 0.35 * b)
    frame = Image.blend(sc.bg_dark.crop(box), sc.bg_bright.crop(box), mix).convert("RGBA")
    frame.alpha_composite(sc.grid)
    # hạt sáng bay lên
    off = int((t * sc.particle_speed) % H)
    frame.alpha_composite(sc.particles.crop((0, H - off, W, 2 * H - off)))
    # ảnh bìa: rung + nảy theo phách, loé sáng, vệt sáng lướt
    card = sc.card
    if b > 0.03:
        card = Image.blend(card, sc.card_white, 0.16 * b)
    ph = (t % sc.sweep_every) / sc.sweep_dur
    if ph < 1:
        size = card.width
        sx = int(-size * 2 + ph * size * 2.2)
        layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        if sx <= 0:
            layer.alpha_composite(sc.streak.crop((-sx, 0, -sx + size, size)))
        elif sx < size:
            layer.alpha_composite(sc.streak.crop((0, 0, size - sx, size)), (sx, 0))
        layer.putalpha(ImageChops.multiply(layer.getchannel("A"), sc.card_mask))
        card = Image.alpha_composite(card, layer)
    zoom = 1 + 0.03 * b
    dx = int(round(6 * s * b * math.sin(k * 2.3)))
    dy = int(round(5 * s * b * math.cos(k * 1.7)))
    cx, cy = sc.card_pos
    if zoom > 1.002:
        ns = int(card.width * zoom)
        card = card.resize((ns, ns), Image.BILINEAR)
        cx -= (ns - sc.card.width) // 2
        cy -= (ns - sc.card.height) // 2
    P = sc.shadow_pad
    frame.alpha_composite(sc.shadow, (sc.card_pos[0] - P + dx, sc.card_pos[1] - P + dy))
    frame.alpha_composite(card, (cx + dx, cy + dy))
    # chữ tĩnh
    bx0, by0, bx1, by1 = sc.over_box
    frame.alpha_composite(sc.over.crop(sc.over_box), (bx0, by0))
    # lời: hiện dần từng dòng theo khối
    for blk in sc.blocks:
        if blk["start"] <= t < blk["end"]:
            fade = min(1.0, (blk["end"] - t) / 0.25)
            for i, (text, tr) in enumerate(blk["lines"]):
                tile, ox_, oy_ = sc.tiles[text]
                img = wipe(tile, (t - tr) / sc.reveal, 90 * s)
                if img is not None:
                    frame.alpha_composite(scale_alpha(img, fade),
                                          (sc.lyric_x + ox_, sc.lyric_y + i * sc.lyric_step + oy_))
            dt, dox, doy = sc.dots
            img = wipe(dt, (t - blk["dots_t"]) / sc.reveal, 40 * s)
            if img is not None:
                frame.alpha_composite(scale_alpha(img, fade),
                                      (sc.lyric_x + dox, sc.lyric_y + len(blk["lines"]) * sc.lyric_step + doy))
            break
    # cột sóng dạng khối chia đoạn
    bl = Image.new("RGBA", (W, sc.bars_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(bl)
    n = sc.n_bars
    slot = W / n
    bw = max(2, int(slot * 0.62))
    unit = sc.seg_h + sc.seg_gap
    for i in range(n):
        segs = int(bars[k, i] * (sc.bars_h // unit))
        x0 = int(i * slot + (slot - bw) / 2)
        for j in range(segs):
            y1 = sc.bars_h - j * unit
            d.rectangle([x0, y1 - sc.seg_h, x0 + bw, y1 - 1], fill=(225, 210, 215, 95))
    frame.alpha_composite(bl, (0, H - sc.bars_h))
    return frame.convert("RGB")


# =====================================================================
# chạy song song
# =====================================================================
_G = {}


def _init(cfg, W, H, fps, n_frames, bars, env, pulse, enc):
    """Mỗi tiến trình tự dựng lớp tĩnh (chạy được cả Windows, nơi không có fork)."""
    if "sc" not in _G:
        _G.update(sc=build_scene(cfg, W, H, fps, n_frames))
    _G.update(bars=bars, env=env, pulse=pulse, enc=enc)


def _worker(args):
    idx, k0, k1, out_path = args
    sc, bars, env, pulse, enc = _G["sc"], _G["bars"], _G["env"], _G["pulse"], _G["enc"]
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{sc.W}x{sc.H}",
           "-r", str(sc.fps), "-i", "-", "-c:v", "libx264", "-preset", enc["preset"], "-crf", str(enc["crf"]),
           "-pix_fmt", "yuv420p", "-threads", "1", out_path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k in range(k0, k1):
        p.stdin.write(render_frame(sc, k, bars, env, pulse).tobytes())
        if idx == 0 and (k - k0) % max(1, (k1 - k0) // 20) == 0:
            print(f"  ~{100 * (k - k0) // max(1, k1 - k0)}%", flush=True)
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg lỗi ở đoạn {idx}")
    return out_path


def audio_duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         check=True, capture_output=True, text=True).stdout
    return float(out.strip())


def render(cfg_path):
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(cfg_path))
    for key in ("cover", "audio", "output", "lrc"):
        if cfg.get(key) and not os.path.isabs(cfg[key]):
            cfg[key] = os.path.join(base, cfg[key])
    fonts = cfg.setdefault("fonts", {})
    fonts.setdefault("bold", os.path.join(HERE, "fonts", "Montserrat-VF.ttf"))
    fonts.setdefault("script", os.path.join(HERE, "fonts", "DancingScript-VF.ttf"))
    W, H = cfg.get("size", [1920, 1080])
    fps = cfg.get("fps", 30)
    dur = audio_duration(cfg["audio"])
    start = float(cfg.get("start", 0))
    if cfg.get("duration"):
        dur = min(dur, start + float(cfg["duration"]))
    n_frames = int(dur * fps)
    print(f"phân tích nhạc ({dur:.1f}s, {n_frames} khung)...", flush=True)
    sc = build_scene(cfg, W, H, fps, n_frames)
    bars, env, pulse = analyze_audio(cfg["audio"], fps, n_frames, sc.n_bars)
    enc = {"preset": cfg.get("preset", "veryfast"), "crf": cfg.get("crf", 20)}
    _G.update(sc=sc, bars=bars, env=env, pulse=pulse, enc=enc)
    if cfg.get("preview_frame") is not None:  # chỉ xuất 1 khung hình để xem nhanh
        k = int(float(cfg["preview_frame"]) * fps)
        out = os.path.splitext(cfg["output"])[0] + f"_t{cfg['preview_frame']}.png"
        render_frame(sc, k, bars, env, pulse).save(out)
        print("xong:", out)
        return
    workers = cfg.get("workers") or os.cpu_count() or 2
    k_first = int(start * fps)
    tmp = tempfile.mkdtemp(prefix="mviz_", dir=os.path.dirname(cfg["output"]) or ".")
    try:
        cuts = np.linspace(k_first, n_frames, workers + 1).astype(int)
        jobs = [(i, cuts[i], cuts[i + 1], os.path.join(tmp, f"part{i:02d}.mp4")) for i in range(workers)
                if cuts[i + 1] > cuts[i]]
        print(f"dựng hình bằng {len(jobs)} tiến trình...", flush=True)
        method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        if method == "spawn":
            _G.clear()
        with mp.get_context(method).Pool(len(jobs), initializer=_init,
                                          initargs=(cfg, W, H, fps, n_frames, bars, env, pulse, _G.get("enc") or enc)) as pool:
            parts = pool.map(_worker, jobs)
        lst = os.path.join(tmp, "list.txt")
        with open(lst, "w") as f:
            f.writelines("file '%s'\n" % p.replace("\\", "/") for p in parts)
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst,
               "-ss", str(start), "-i", cfg["audio"], "-map", "0:v", "-map", "1:a", "-c:v", "copy",
               "-c:a", "aac", "-b:a", "320k", "-shortest", "-movflags", "+faststart", cfg["output"]]
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("xong:", cfg["output"])


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    render(sys.argv[1])
