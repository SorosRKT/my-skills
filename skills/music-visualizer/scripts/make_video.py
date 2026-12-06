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
        if s < size * 0.9:  # ảnh gốc nhỏ hơn khung: làm nét nhẹ bù lại
            im = im.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2))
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
def particles(W, H, n, seed, color, sizes=(3, 5, 7, 10, 14, 20), probs=(.22, .24, .2, .16, .11, .07),
              bottom_bias=True):
    """Lớp hạt bokeh lặp liền theo chiều dọc (cao 2H) để cuộn vô tận; mặc định dày hơn ở nửa dưới."""
    rng = np.random.default_rng(seed)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for _ in range(n):
        r = int(rng.choice(list(sizes), p=list(probs)))
        x = rng.uniform(0, W)
        y = H * (1 - rng.beta(1.0, 1.6)) if bottom_bias else rng.uniform(0, H)
        a = int(rng.uniform(70, 220))
        dot = Image.new("RGBA", (r * 8, r * 8), (0, 0, 0, 0))
        ImageDraw.Draw(dot).ellipse([r * 2.6, r * 2.6, r * 5.4, r * 5.4], fill=color + (a,))
        dot = dot.filter(ImageFilter.GaussianBlur(r * 0.85))
        core = Image.new("RGBA", dot.size, (0, 0, 0, 0))
        ImageDraw.Draw(core).ellipse([r * 3.5, r * 3.5, r * 4.5, r * 4.5], fill=tuple(int(c + (255 - c) * 0.6) for c in color) + (min(255, a),))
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
    high = (np.searchsorted(freqs, 5000), np.searchsorted(freqs, 10500))
    bars = np.zeros((n_frames, n_bars), np.float32)
    energy = np.zeros(n_frames, np.float32)
    hi_e = np.zeros(n_frames, np.float32)
    total = np.zeros(n_frames, np.float32)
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
        hi_e[k] = mag[high[0]:high[1]].mean()
        total[k] = np.sqrt((seg ** 2).mean())
    # cột sóng: đổi sang dB, chuẩn hoá theo phân vị
    db = 20 * np.log10(bars + 1e-6)
    hi = np.percentile(db, 99.5)
    bars = np.clip((db - (hi - 55)) / 55, 0, 1)
    # làm mượt theo chiều ngang (giữa các cột) cho sóng đỡ lởm chởm
    bars[:, 1:-1] = 0.25 * bars[:, :-2] + 0.5 * bars[:, 1:-1] + 0.25 * bars[:, 2:]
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
    aux = section_info(e, hi_e, total, fps, pulse)
    return sm, np.clip(env, 0, 1), pulse, aux


def section_info(bass, hi_e, total, fps, pulse=None):
    """Thông tin theo đoạn: độ căng (lắng ≈ 0, drop ≈ 1), âm cao, thời điểm vào drop."""
    n = len(total)
    # âm cao: lên tức thì, xuống nhanh
    h = hi_e / (np.percentile(hi_e, 95) + 1e-9)
    hs = np.zeros(n, np.float32)
    for k in range(n):
        hs[k] = h[k] if (k == 0 or h[k] > hs[k - 1]) else hs[k - 1] * 0.8 + h[k] * 0.2
    # độ căng: năng lượng trầm + tổng, trung bình trượt ~1.5 s
    w = max(1, int(fps * 1.5))
    mix = 0.6 * bass / (np.percentile(bass, 90) + 1e-9) + 0.4 * total / (np.percentile(total, 90) + 1e-9)
    sec = np.convolve(mix, np.ones(w) / w, mode="same")
    lo, hi = np.percentile(sec, 8), np.percentile(sec, 92)
    sec = np.clip((sec - lo) / max(1e-6, hi - lo), 0, 1)
    # vào drop: độ căng vượt 0.65 sau khi đã ở dưới 0.3 trong 4 s trước đó
    drops, last = [], -10 ** 9
    look = int(fps * 4)
    for k in range(int(fps * 3), n):
        if sec[k] >= 0.65 > sec[k - 1] and sec[max(0, k - look):k].min() < 0.3 and k - last > fps * 10:
            # khớp vào phách trầm đầu tiên quanh điểm vượt ngưỡng
            kk = k
            if pulse is not None:
                lo_k, hi_k = max(0, k - int(fps * 0.3)), min(n, k + int(fps * 1.5))
                hits = lo_k + np.where(pulse[lo_k:hi_k] >= 0.999)[0]
                if len(hits):
                    strong = [h for h in hits if bass[h] >= 0.8 * bass[hits].max()]
                    kk = int(strong[0])
            drops.append(kk)
            last = k
    drop_set = set(drops)
    flash = np.zeros(n, np.float32)
    dec = math.exp(-1 / (fps * 0.35))
    for k in range(n):
        f = flash[k - 1] * dec if k else 0
        if k in drop_set:
            f = 1.0
        flash[k] = f
    return {"highs": np.clip(hs, 0, 1.5), "section": sec.astype(np.float32), "flash": flash, "drops": drops}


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


def build_red_scene(cfg, W, H, fps, n_frames):
    F = cfg["fonts"]
    s = W / 1920
    sc = Scene()
    sc.style = "red-lyrics"
    sc.accent = (255, 120, 120)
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


def render_red_frame(sc, k, bars, env, pulse):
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
    inten = intensity(sc, k)
    zoom = (1 + 0.03 * b * inten) * (0.9 + 0.1 * intro_ease(sc, k))
    dx, dy = shake_xy(t, 7 * s * b * inten)
    cx, cy = sc.card_pos
    if abs(zoom - 1) > 0.002:
        ns = int(card.width * zoom)
        card = card.resize((ns, ns), Image.BICUBIC)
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
# KIỂU 2: "center-card" — thẻ bìa ở giữa, viền mảnh vỡ nhảy theo nhạc,
# sóng nhạc đối xứng hai bên, nền ảnh mờ, chấm sáng + vòng sáng
# =====================================================================
def fit_cover(im, W, H):
    """Cắt ảnh cho phủ kín khung W×H (giữ tỉ lệ)."""
    w, h = im.size
    k = max(W / w, H / h)
    im = im.resize((max(W, int(w * k + 0.5)), max(H, int(h * k + 0.5))), Image.LANCZOS)
    x, y = (im.width - W) // 2, (im.height - H) // 2
    return im.crop((x, y, x + W, y + H))


def load_logo(path, height):
    if not path or not os.path.exists(path):
        return None
    im = Image.open(path).convert("RGBA")
    return im.resize((max(1, int(im.width * height / im.height)), height), Image.LANCZOS)


def card_panel(size, s, F, title, artist, edit_label, edit_name, color_top, color_bot):
    """Dải sóng cong ở đáy thẻ bìa + chữ (tên bài, ca sĩ, Edit By)."""
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    xs = np.arange(size, dtype=np.float32)
    # mép trên của dải: cao bên trái, võng xuống bên phải (đường cong chữ S)
    top = size * (0.735 + 0.075 * (1 - np.cos(np.pi * xs / size)) / 2
                  - 0.025 * np.sin(2 * np.pi * xs / size))
    yy = np.arange(size, dtype=np.float32)[:, None]
    inside = np.clip((yy - top[None, :]) / 2.0, 0, 1)
    tcol = np.clip((yy - size * 0.72) / (size * 0.28), 0, 1)
    ct, cb = np.array(color_top, np.float32), np.array(color_bot, np.float32)
    rgb = ct + (cb - ct) * tcol[..., None]
    rgb = np.broadcast_to(rgb, (size, size, 3))
    a = (inside * 255).astype(np.uint8)
    layer = Image.fromarray(np.dstack([rgb.astype(np.uint8), a]), "RGBA")
    # bóng mờ ngay trên mép cong cho có chiều sâu
    sh = np.clip(1 - np.abs(yy - top[None, :] + 6 * s) / (12 * s), 0, 1) * (yy < top[None, :]) * 120
    shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    shadow.putalpha(Image.fromarray(sh.astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(4 * s)))
    out = Image.alpha_composite(shadow, layer)
    d = ImageDraw.Draw(out)
    pad = int(size * 0.028)
    tf = font(F["bold"], int(size * 0.042), 700)
    af = font(F["bold"], int(size * 0.027), 500)
    ef = font(F["bold"], int(size * 0.03), 300)
    if title:
        d.text((pad, int(size * 0.895)), title, font=tf, fill=(255, 255, 255, 255), anchor="lm")
    if artist:
        d.text((pad + 2, int(size * 0.948)), artist, font=af, fill=(235, 240, 245, 235), anchor="lm")
    if edit_name:
        ex = size - pad - int(size * 0.02)
        d.text((ex, int(size * 0.905)), edit_label, font=ef, fill=(225, 232, 238, 230), anchor="rm")
        d.text((ex, int(size * 0.95)), edit_name, font=ef, fill=(225, 232, 238, 230), anchor="rm")
    return out


def ring_events(duration, seed, W, H, s, every=0.55):
    """Vòng sáng rỗng hiện lên rồi tắt quanh thẻ bìa (có thêm vệt sáng mảnh)."""
    rng = np.random.default_rng(seed)
    ev, t = [], 0.3
    while t < duration:
        ang = rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(380, 640) * s
        ev.append({"t": t, "life": rng.uniform(1.1, 1.9),
                   "x": W / 2 + math.cos(ang) * rad * 1.25, "y": H / 2 + math.sin(ang) * rad * 0.8,
                   "r": rng.uniform(12, 26) * s, "streak": rng.random() < 0.45,
                   "sa": rng.uniform(-0.9, -0.4)})
        t += rng.uniform(every * 0.5, every * 1.5)
    return ev


def ring_sprite(r, s):
    R = int(r * 2.6)
    im = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    wdt = max(2, int(r * 0.22))
    d.ellipse([R - r, R - r, R + r, R + r], outline=(255, 255, 255, 255), width=wdt)
    glow = im.filter(ImageFilter.GaussianBlur(r * 0.35))
    return Image.alpha_composite(glow, im), R


def build_card_scene(cfg, W, H, fps, n_frames):
    F = cfg["fonts"]
    s = W / 1920
    sc = Scene()
    sc.style = "center-card"
    sc.W, sc.H, sc.fps, sc.s = W, H, fps, s
    # nền: ảnh nền riêng, không có thì làm mờ ảnh bìa
    m = int(50 * s)
    sc.margin = m
    src = cfg.get("background") or cfg.get("cover")
    if src and os.path.exists(src):
        bg = fit_cover(Image.open(src).convert("RGB"), W + 2 * m, H + 2 * m)
    else:
        bg = background(W + 2 * m, H + 2 * m, (10, 25, 40), (30, 70, 90), cfg.get("seed", 7))
    blur = cfg.get("background_blur", 14 if cfg.get("background") else 28)
    bg = bg.filter(ImageFilter.GaussianBlur(blur * s))
    dark = np.asarray(bg, np.float32)
    yy, xx = np.mgrid[0:bg.height, 0:bg.width].astype(np.float32)
    vig = np.sqrt(((xx - bg.width / 2) / (bg.width / 2)) ** 2 + ((yy - bg.height / 2) / (bg.height / 2)) ** 2)
    vig = np.clip(1.08 - 0.45 * vig, 0.35, 1)[..., None]
    k_dark = cfg.get("background_dim", 0.78)
    sc.bg_dark = Image.fromarray(np.clip(dark * vig * k_dark, 0, 255).astype(np.uint8))
    sc.bg_bright = Image.fromarray(np.clip(dark * vig * min(1.25, k_dark * 1.22) + 6, 0, 255).astype(np.uint8))
    sc.zoom_amp = cfg.get("background_zoom", 0.03)
    base_col, bright_col = palette_from(bg)
    sc.accent = tuple(min(255, int(c * 0.6 + 255 * 0.4)) for c in bright_col)
    import colorsys
    hh, ss_, vv = colorsys.rgb_to_hsv(*[c / 255 for c in base_col])
    auto_top = tuple(int(c * 255) for c in colorsys.hsv_to_rgb(hh, min(ss_, 0.6), 0.3))
    auto_bot = tuple(int(c * 255) for c in colorsys.hsv_to_rgb(hh, min(ss_, 0.65), 0.15))
    pt, pb = cfg.get("panel_top", "auto"), cfg.get("panel_bottom", "auto")
    panel_top = auto_top if pt == "auto" else hex_rgb(pt)
    panel_bot = auto_bot if pb == "auto" else hex_rgb(pb)

    # thẻ bìa
    size = int(cfg.get("card_size", 695) * s)
    radius = int(22 * s)
    card, mask = cover_image(cfg.get("cover"), size, radius)
    panel = card_panel(size, s, F, cfg["title"][0] if isinstance(cfg.get("title"), list) else cfg.get("title", ""),
                       cfg.get("subtitle", ""), cfg.get("edit_label", "Edit By"), cfg.get("edit_by", ""),
                       panel_top, panel_bot)
    card = Image.alpha_composite(card, panel)
    card.putalpha(ImageChops.multiply(card.getchannel("A"), mask))
    sc.card, sc.card_mask = card, mask
    sc.card_white = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    sc.card_white.putalpha(mask)
    sc.shadow, sc.shadow_pad = card_shadow(size, mask, radius)
    sc.card_center = (W // 2, H // 2)

    # viền mảnh vỡ: chọn sẵn vị trí mảnh trên 4 cạnh
    rng = np.random.default_rng(cfg.get("seed", 7) + 5)
    shards = []
    gap = 4 * s
    half = size / 2 + gap
    per_side = cfg.get("shards_per_side", 26)
    for side in range(4):
        for j in range(per_side):
            u = (j + rng.uniform(0.1, 0.9)) / per_side  # 0..1 dọc cạnh
            dc = abs(u - 0.5) * 2  # 0 ở giữa cạnh, 1 ở góc
            if rng.random() < dc ** 1.4 * 0.95:  # thưa dần về phía góc
                continue
            shards.append({"side": side, "u": u, "dc": dc, "w": rng.uniform(16, 34) * s,
                           "skew": rng.choice([-1, 1]) * rng.uniform(0.5, 1.1), "gain": rng.uniform(0.6, 1.2),
                           "seed": int(rng.integers(1 << 30))})
    sc.shards, sc.shard_half = shards, half

    # sóng nhạc hai bên
    sc.side_n = cfg.get("side_lines", 30)
    sc.side_gap = 11 * s
    sc.side_w = max(2, int(4 * s))
    sc.side_hmax = 200 * s
    sc.side_cx = (int(W / 2 - size / 2 - 60 * s - sc.side_n * sc.side_gap / 2),
                  int(W / 2 + size / 2 + 60 * s + sc.side_n * sc.side_gap / 2))

    # chấm sáng + vòng sáng
    sc.stars = particles(W, H, cfg.get("particles", 55), 11, (255, 255, 255), sizes=[2, 3, 4, 5],
                         probs=[.35, .35, .2, .1], bottom_bias=False)
    sc.star_speed = cfg.get("particle_speed", 12) * s
    sc.rings = ring_events(n_frames / fps + 2, cfg.get("seed", 7) + 9, W, H, s)
    sc.ring_cache = {}

    # logo 2 góc
    lh = int(cfg.get("logo_height", 110) * s)
    sc.logo_l = load_logo(cfg.get("logo_left"), lh)
    sc.logo_r = load_logo(cfg.get("logo_right"), lh)
    sc.logo_text = None
    if cfg.get("logo") and not (sc.logo_l or sc.logo_r):
        lt = Image.new("RGBA", (W, int(160 * s)), (0, 0, 0, 0))
        glow_text(lt, (int(45 * s), int(50 * s)), cfg["logo"], font(F["bold"], int(64 * s), 800),
                  (255, 255, 255), (255, 255, 255), (0, 0, 0), 6)
        sc.logo_text = lt
    sc.n_bars = 48
    return sc


def draw_shards(sc, k, bars, zoom):
    size = sc.card.width * zoom
    half = sc.shard_half * zoom
    R = int(half + 90 * sc.s)
    layer = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    nb = bars.shape[1]
    frame_seed = k // 2  # đổi hình mỗi 2 khung, nhìn như mảnh vỡ lấp lánh
    for sh in sc.shards:
        band = int(sh["dc"] * (nb - 1) * 0.75)
        v = float(bars[k, band])
        L = (9 + 34 * v ** 1.2) * sc.s * sh["gain"] * (1 - 0.45 * sh["dc"])
        if L < 10 * sc.s:
            continue
        r2 = np.random.default_rng(sh["seed"] + frame_seed)
        jl = r2.uniform(0.7, 1.15)
        w = sh["w"] * r2.uniform(0.75, 1.2)
        u = (sh["u"] - 0.5) * 2 * (half - 10 * sc.s)
        side = sh["side"]
        if side == 0:   px, py, nx, ny, tx, ty = u, -half, 0, -1, 1, 0
        elif side == 1: px, py, nx, ny, tx, ty = half, u, 1, 0, 0, 1
        elif side == 2: px, py, nx, ny, tx, ty = -u, half, 0, 1, -1, 0
        else:           px, py, nx, ny, tx, ty = -half, -u, -1, 0, 0, -1
        Lj = L * jl
        sk = (sh["skew"] + r2.uniform(-0.25, 0.25)) * w
        a1, a2 = r2.uniform(0.75, 1.0), r2.uniform(0.45, 0.8)
        pts = [(px - tx * w / 2, py - ty * w / 2),
               (px + tx * w / 2, py + ty * w / 2),
               (px + tx * (w / 2 + sk) + nx * Lj * a1, py + ty * (w / 2 + sk) + ny * Lj * a1),
               (px + tx * (-w / 2 + sk * 0.8) + nx * Lj * a2, py + ty * (-w / 2 + sk * 0.8) + ny * Lj * a2)]
        pts = [(R + x, R + y) for x, y in pts]
        d.polygon([(x + 2 * sc.s, y + 3 * sc.s) for x, y in pts], fill=(0, 0, 0, 70))
        d.polygon(pts, fill=(250, 252, 255, 240))
    return layer, R


def render_card_frame(sc, k, bars, env, pulse):
    W, H, fps, s = sc.W, sc.H, sc.fps, sc.s
    t = k / fps
    e, b = float(env[k]), float(pulse[k])
    m = sc.margin
    # nền: trôi + zoom chậm, sáng nhẹ theo nhạc
    z = 1 + sc.zoom_amp * (0.5 + 0.5 * math.sin(2 * math.pi * t / 23)) + 0.012 * b * intensity(sc, k)
    cw, ch = int(W / z), int(H / z)
    ox = m + (sc.bg_dark.width - 2 * m - cw) / 2 + m * 0.6 * math.sin(2 * math.pi * t / 31)
    oy = m + (sc.bg_dark.height - 2 * m - ch) / 2 + m * 0.6 * math.sin(2 * math.pi * t / 37 + 0.8)
    box = (int(ox), int(oy), int(ox) + cw, int(oy) + ch)
    mix = min(1.0, 0.1 + 0.3 * e + 0.3 * b)
    frame = Image.blend(sc.bg_dark.crop(box), sc.bg_bright.crop(box), mix)
    if (cw, ch) != (W, H):
        frame = frame.resize((W, H), Image.BILINEAR)
    frame = frame.convert("RGBA")
    # chấm sáng trôi lên chậm
    off = int((t * sc.star_speed) % H)
    hi = float(sc.aux["highs"][k]) if getattr(sc, "aux", None) else 0.5
    frame.alpha_composite(scale_alpha(sc.stars.crop((0, H - off, W, 2 * H - off)), 0.5 + 0.5 * min(1.0, hi)))
    # vòng sáng + vệt sáng
    for ev in sc.rings:
        age = t - ev["t"]
        if 0 <= age < ev["life"]:
            a = math.sin(math.pi * age / ev["life"])
            key = int(ev["r"])
            if key not in sc.ring_cache:
                sc.ring_cache[key] = ring_sprite(ev["r"], s)
            spr, R = sc.ring_cache[key]
            frame.alpha_composite(scale_alpha(spr, a), (int(ev["x"] - R), int(ev["y"] - R)))
            if ev["streak"]:
                ln = Image.new("RGBA", (int(260 * s), int(260 * s)), (0, 0, 0, 0))
                L2 = ln.width / 2
                dx, dy = math.cos(math.atan(ev["sa"])) * L2 * 0.9, math.sin(math.atan(ev["sa"])) * L2 * 0.9
                ImageDraw.Draw(ln).line([(L2 - dx, L2 - dy), (L2 + dx, L2 + dy)], fill=(255, 255, 255, int(110 * a)),
                                        width=max(1, int(2 * s)))
                frame.alpha_composite(ln.filter(ImageFilter.GaussianBlur(0.8)),
                                      (int(ev["x"] - L2 + 40 * s), int(ev["y"] - L2 - 40 * s)))
    # sóng nhạc hai bên (đối xứng)
    n = sc.side_n
    nb = bars.shape[1]
    lay = Image.new("RGBA", (W, int(sc.side_hmax * 2.2)), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    cy = lay.height // 2
    for j in range(n):
        c = (n - 1) / 2
        bell = math.exp(-((j - c) / (n * 0.3)) ** 2) * 0.88 + 0.12
        band = min(nb - 1, int(abs(j - c) / (c + 1) * nb * 0.6))
        v = float(bars[k, band])
        h = (10 * s + sc.side_hmax * (0.18 + 0.82 * v ** 1.2)) * bell
        for side, cx in ((0, sc.side_cx[0]), (1, sc.side_cx[1])):
            jj = j if side == 0 else (n - 1 - j)
            x = cx + (jj - c) * sc.side_gap
            d.rounded_rectangle([x - sc.side_w / 2, cy - h / 2, x + sc.side_w / 2, cy + h / 2],
                                radius=sc.side_w / 2, fill=(255, 255, 255, 235))
    frame.alpha_composite(lay, (0, H // 2 - cy))
    # thẻ bìa: nảy + rung theo phách, viền mảnh vỡ theo nhạc
    inten = intensity(sc, k)
    zoom = (1 + (0.035 * b + 0.012 * e) * inten) * (0.85 + 0.15 * intro_ease(sc, k))
    dx, dy = shake_xy(t, 10 * s * b * inten)
    cx, cy = sc.card_center[0] + dx, sc.card_center[1] + dy
    shards, R = draw_shards(sc, k, bars, zoom)
    frame.alpha_composite(shards, (cx - R, cy - R))
    card = sc.card
    if b > 0.03:
        card = Image.blend(card, sc.card_white, 0.1 * b)
    sh, P = sc.shadow, sc.shadow_pad
    if abs(zoom - 1) > 0.002:
        ns = int(card.width * zoom)
        card = card.resize((ns, ns), Image.BICUBIC)
    frame.alpha_composite(sh, (cx - sc.card.width // 2 - P, cy - sc.card.height // 2 - P))
    frame.alpha_composite(card, (cx - card.width // 2, cy - card.height // 2))
    # logo
    if sc.logo_l:
        frame.alpha_composite(sc.logo_l, (int(40 * s), int(40 * s)))
    if sc.logo_r:
        frame.alpha_composite(sc.logo_r, (W - sc.logo_r.width - int(40 * s), int(35 * s)))
    if sc.logo_text:
        frame.alpha_composite(sc.logo_text)
    return frame.convert("RGB")


# =====================================================================
# chuyển động mượt + hậu kỳ dùng chung cho mọi kiểu
# =====================================================================
FX_DEFAULT = {"bloom": 0.35, "rgb_split": 4, "leaks": 0.35, "flash": 0.55, "vignette": 0.35, "grain": 0.05,
              "intro": 1.2, "outro": 1.5, "calm": 0.4}


def shake_xy(t, amount):
    """Rung mượt (tổng vài sóng sin lệch pha) thay vì giật ngẫu nhiên từng khung."""
    if amount <= 0.01:
        return 0, 0
    x = (math.sin(2 * math.pi * 7.3 * t) + 0.6 * math.sin(2 * math.pi * 12.1 * t + 1.0)) / 1.6
    y = (math.cos(2 * math.pi * 6.1 * t + 0.5) + 0.6 * math.sin(2 * math.pi * 10.7 * t + 2.0)) / 1.6
    return int(round(x * amount)), int(round(y * amount))


def intensity(sc, k):
    """0..1 theo đoạn nhạc: đoạn lắng nhẹ tay, drop mạnh tay."""
    aux = getattr(sc, "aux", None)
    if not aux:
        return 1.0
    calm = sc.fx["calm"]
    return calm + (1 - calm) * float(aux["section"][min(k, len(aux["section"]) - 1)])


def intro_ease(sc, k):
    """0→1 trong `intro` giây đầu đoạn dựng (ease-out)."""
    d = sc.fx["intro"] * sc.fps
    if d <= 0:
        return 1.0
    x = min(1.0, max(0.0, (k - getattr(sc, "k_first", 0)) / d))
    return 1 - (1 - x) ** 3


def palette_from(im):
    """Màu chủ đạo (đậm, bão hoà) và màu sáng nổi bật của ảnh, để tô dải/viền/vệt sáng cho hợp tông."""
    small = np.asarray(im.convert("RGB").resize((64, 36)), np.float32) / 255
    mx, mn = small.max(-1), small.min(-1)
    sat = (mx - mn) / (mx + 1e-6)
    wgt = (sat * (0.2 + mx)).reshape(-1) + 1e-6
    flat = small.reshape(-1, 3)
    mean = (flat * wgt[:, None]).sum(0) / wgt.sum()
    bright = flat[np.argsort(-(sat.reshape(-1) * mx.reshape(-1)))[:40]].mean(0)
    return tuple(int(c * 255) for c in mean), tuple(int(c * 255) for c in bright)


def build_fx(sc, cfg, accent=(255, 170, 110)):
    fx = dict(FX_DEFAULT)
    fx.update(cfg.get("fx", {}))
    sc.fx = fx
    W, H, s = sc.W, sc.H, sc.s
    # tối viền
    if fx["vignette"] > 0:
        yy, xx = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32)
        r = np.sqrt(((xx - W / 8) / (W / 8)) ** 2 + ((yy - H / 8) / (H / 8)) ** 2)
        v = np.clip(1 - fx["vignette"] * np.clip(r - 0.45, 0, None) ** 1.6, 0, 1)
        sc.fx_vig = Image.fromarray((v * 255).astype(np.uint8), "L").resize((W, H), Image.BILINEAR).convert("RGB")
    # hạt phim: vài khung nhiễu xám quanh 128 để overlay
    sc.fx_grain = []
    if fx["grain"] > 0:
        rng = np.random.default_rng(3)
        for _ in range(6):
            nse = 128 + rng.normal(0, 255 * fx["grain"], (H // 2, W // 2))
            g = Image.fromarray(np.clip(nse, 0, 255).astype(np.uint8), "L").resize((W, H), Image.BILINEAR)
            sc.fx_grain.append(g.convert("RGB"))
    # vệt sáng ấm (light leak): dải mờ màu nhấn, rộng 2W để trượt ngang
    if fx["leaks"] > 0:
        rng = np.random.default_rng(8)
        lw, lh = W // 4, H // 4
        yy, xx = np.mgrid[0:lh, 0:2 * lw].astype(np.float32)
        acc = np.zeros((lh, 2 * lw), np.float32)
        for _ in range(5):
            cx, cy = rng.uniform(0, 2 * lw), rng.uniform(-0.2, 1.2) * lh
            rx, ry = rng.uniform(0.25, 0.5) * lw, rng.uniform(0.5, 1.0) * lh
            acc += np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
        acc = np.clip(acc / acc.max(), 0, 1)
        col = np.array(accent, np.float32)
        leak = (acc[..., None] * col).astype(np.uint8)
        sc.fx_leak = Image.fromarray(leak, "RGB").filter(ImageFilter.GaussianBlur(6)).resize((2 * W, H), Image.BILINEAR)
    sc.fx_white = Image.new("RGB", (W, H), (255, 255, 255))
    sc.fx_black = Image.new("RGB", (W, H), (0, 0, 0))


def post_fx(sc, im, k, pulse):
    fx = sc.fx
    W, H, s, fps = sc.W, sc.H, sc.s, sc.fps
    t = k / fps
    aux = getattr(sc, "aux", None) or {}
    b = float(pulse[k])
    inten = intensity(sc, k)
    # glow/bloom: lấy phần sáng ở độ phân giải 1/4, làm nhoè, cộng kiểu screen
    if fx["bloom"] > 0:
        small = im.resize((W // 4, H // 4), Image.BILINEAR)
        arr = np.asarray(small, np.float32)
        lum = arr.max(-1, keepdims=True)
        br = arr * np.clip((lum - 150) / 105, 0, 1)
        k_b = fx["bloom"] * (0.7 + 0.6 * b * inten)
        glow = Image.fromarray(np.clip(br * k_b, 0, 255).astype(np.uint8), "RGB").filter(ImageFilter.GaussianBlur(5))
        im = ImageChops.screen(im, glow.resize((W, H), Image.BILINEAR))
    # tách màu RGB theo phách mạnh
    d = int(round(fx["rgb_split"] * s * max(0.0, b - 0.35) / 0.65 * inten))
    if d >= 1:
        r, g, bl = im.split()
        im = Image.merge("RGB", (ImageChops.offset(r, d, 0), g, ImageChops.offset(bl, -d, 0)))
    # vệt sáng ấm: hiện quanh lúc vào drop + định kỳ trong đoạn căng
    if fx["leaks"] > 0 and hasattr(sc, "fx_leak"):
        a = 0.0
        for dk in aux.get("drops", []):
            if 0 <= k - dk < fps * 3:
                a = max(a, math.sin(math.pi * (k - dk) / (fps * 3)))
        per = (t % 16) / 3.0  # mỗi 16 s lướt một vệt 3 s
        if per < 1:
            a = max(a, math.sin(math.pi * per) * 0.7 * max(0.0, inten - fx["calm"]) / (1 - fx["calm"] + 1e-6))
        if a > 0.03:
            off = int((t * 60 * s) % W)
            leak = sc.fx_leak.crop((off, 0, off + W, H))
            lv = a * fx["leaks"] * 2
            leak = leak.point(lambda v: min(255, int(v * lv)))
            im = ImageChops.screen(im, leak)
    # loé trắng khi vào drop
    fl = float(aux["flash"][k]) if aux else 0.0
    if fl > 0.02 and fx["flash"] > 0:
        im = Image.blend(im, sc.fx_white, fl * fx["flash"])
    if fx["vignette"] > 0:
        im = ImageChops.multiply(im, sc.fx_vig)
    if sc.fx_grain:
        im = ImageChops.overlay(im, sc.fx_grain[(k // 2) % len(sc.fx_grain)])
    # mở đầu / kết thúc mờ dần
    k0, k1 = getattr(sc, "k_first", 0), getattr(sc, "k_last", None)
    fade = 1.0
    if fx["intro"] > 0:
        fade = min(fade, (k - k0) / (fx["intro"] * fps))
    if fx["outro"] > 0 and k1:
        fade = min(fade, (k1 - 1 - k) / (fx["outro"] * fps))
    if fade < 1:
        im = Image.blend(sc.fx_black, im, max(0.0, fade))
    return im


STYLES = {"red-lyrics": (build_red_scene, render_red_frame),
          "center-card": (build_card_scene, render_card_frame)}


def build_scene(cfg, W, H, fps, n_frames):
    style = cfg.get("style", "red-lyrics")
    if style not in STYLES:
        raise SystemExit(f"Không có kiểu '{style}'. Chọn một trong: {', '.join(STYLES)}")
    sc = STYLES[style][0](cfg, W, H, fps, n_frames)
    build_fx(sc, cfg, getattr(sc, "accent", (255, 150, 120)))
    return sc


def render_frame(sc, k, bars, env, pulse):
    im = STYLES[sc.style][1](sc, k, bars, env, pulse)
    return post_fx(sc, im, k, pulse)


# =====================================================================
# chạy song song
# =====================================================================
_G = {}


def _init(cfg, W, H, fps, n_frames, bars, env, pulse, enc, aux=None, k_first=0):
    """Mỗi tiến trình tự dựng lớp tĩnh (chạy được cả Windows, nơi không có fork)."""
    if "sc" not in _G:
        _G.update(sc=build_scene(cfg, W, H, fps, n_frames))
    _G["sc"].aux, _G["sc"].k_first, _G["sc"].k_last = aux, k_first, n_frames
    _G.update(bars=bars, env=env, pulse=pulse, enc=enc)


def _worker(args):
    idx, k0, k1, out_path = args
    sc, bars, env, pulse, enc = _G["sc"], _G["bars"], _G["env"], _G["pulse"], _G["enc"]
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{sc.W}x{sc.H}",
           "-r", str(sc.fps), "-i", "-", "-c:v", "libx264", "-preset", enc["preset"], "-crf", str(enc["crf"]),
           "-pix_fmt", "yuv420p", "-threads", "1", "-x264-params", "aq-mode=3", out_path]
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
    for key in ("cover", "audio", "output", "lrc", "background", "logo_left", "logo_right"):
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
    bars, env, pulse, aux = analyze_audio(cfg["audio"], fps, n_frames, sc.n_bars)
    k_first = int(start * fps)
    sc.aux, sc.k_first, sc.k_last = aux, k_first, n_frames
    if aux["drops"]:
        print("  vào drop lúc:", ", ".join(f"{d // fps // 60}:{d // fps % 60:02d}" for d in aux["drops"]), flush=True)
    enc = {"preset": cfg.get("preset", "fast"), "crf": cfg.get("crf", 16)}
    _G.update(sc=sc, bars=bars, env=env, pulse=pulse, enc=enc)
    if cfg.get("preview_frame") is not None:  # chỉ xuất 1 khung hình để xem nhanh
        k = int(float(cfg["preview_frame"]) * fps)
        out = os.path.splitext(cfg["output"])[0] + f"_t{cfg['preview_frame']}.png"
        render_frame(sc, k, bars, env, pulse).save(out)
        print("xong:", out)
        return
    workers = cfg.get("workers") or os.cpu_count() or 2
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
                                          initargs=(cfg, W, H, fps, n_frames, bars, env, pulse, enc, aux, k_first)) as pool:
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
