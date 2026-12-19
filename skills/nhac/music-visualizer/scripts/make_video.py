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
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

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
        text = re.sub(r"\[[^\]]*\]", "", line)
        text = " ".join(re.sub(r"<\d+:\d+(?:\.\d+)?>", " ", text).split())
        for m, s in tags:  # dòng có mốc nhưng trống = ngắt khối (ẩn lời tới câu sau)
            out.append((int(m) * 60 + float(s), text))
    return sorted(out)


def parse_lrc_words(path):
    """LRC có mốc từng chữ: [mm:ss.xx]<mm:ss.xx>chữ <mm:ss.xx>chữ ... <mm:ss.xx> (mốc cuối = hết câu).
    Trả về {mốc câu: [(bắt đầu, kết thúc, chữ), ...]}."""
    out = {}
    for line in open(path, encoding="utf-8-sig"):
        tags = re.findall(r"\[(\d+):(\d+(?:\.\d+)?)\]", line)
        body = re.sub(r"\[[^\]]*\]", "", line).strip()
        parts = re.split(r"<(\d+):(\d+(?:\.\d+)?)>", body)
        if not tags or len(parts) < 4:
            continue
        seq = []  # (mốc, chữ sau mốc)
        for i in range(1, len(parts) - 2, 3):
            seq.append((int(parts[i]) * 60 + float(parts[i + 1]), parts[i + 2].strip()))
        words = []
        for j, (wt, wd) in enumerate(seq):
            if not wd:
                continue
            nxt = seq[j + 1][0] if j + 1 < len(seq) else wt + 0.6
            words.append((wt, nxt, wd))
        for m, s_ in tags:
            out[round(int(m) * 60 + float(s_), 2)] = words
    return out


def word_fill(words, txt, t, fnt):
    """Tỉ lệ tô (0..1) theo bề rộng chữ: trong một chữ thì chạy đều từ lúc bắt đầu tới lúc kết thúc chữ đó,
    giữa hai chữ (ngân/nghỉ) thì đứng ở cuối chữ trước."""
    toks = txt.split()
    if len(toks) != len(words):
        return None
    total = fnt.getlength(txt) or 1.0
    f, pre = 0.0, ""
    for i, (ws, we, _) in enumerate(words):
        x0 = fnt.getlength(pre + (" " if pre else "")) if pre else 0.0
        cur = pre + (" " if pre else "") + toks[i]
        x1 = fnt.getlength(cur)
        if t < ws:
            break
        u = min(1.0, (t - ws) / max(0.08, we - ws))
        f = (x0 + (x1 - x0) * u) / total
        pre = cur
    return f


def lyric_schedule(cfg, duration):
    """Trả về danh sách khối: {start, end, lines:[(text, t_reveal)], dots_t}."""
    per = cfg.get("lines_per_block", 4)
    reveal = cfg.get("line_reveal", 0.35)
    blocks = []
    if cfg.get("lrc"):
        items = parse_lrc(cfg["lrc"])
        grp = []

        def close(end):
            if grp:
                start = grp[0][0]
                lines = [(t, max(start, tt)) for tt, t in grp]
                blocks.append({"start": start, "end": end, "lines": lines, "dots_t": lines[-1][1] + reveal})
            grp.clear()

        for tt, text in items:
            if not text:
                close(tt)
                continue
            if len(grp) >= per:
                close(tt)
            grp.append((tt, text))
        close(duration)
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
# kiểu card-lyrics: nền đá vân + hạt vàng + chòm sao; đoạn hát: bìa trái, lời phải;
# vào drop: chuyển cảnh xoáy, bìa ra giữa có sóng nhạc sọc hai bên; intro: bìa hiện từng ô pixel,
# nghiêng 3D, chữ hiện lộn xộn rồi thu về chỗ
# =====================================================================
def marble_bg(W, H, seed):
    """Đá vân cẩm thạch tối (nhiễu fBm uốn miền + vân đồng tâm)."""
    rng = np.random.default_rng(seed)
    h, w = H // 2, W // 2

    def noise(sc_):
        gh, gw = h // sc_ + 3, w // sc_ + 3
        g = Image.fromarray((rng.random((gh, gw)) * 255).astype(np.uint8))
        return np.asarray(g.resize((gw * sc_, gh * sc_), Image.BICUBIC), np.float32)[:h, :w] / 255

    def fbm():
        return noise(320) * 0.6 + noise(160) * 0.25 + noise(80) * 0.1 + noise(40) * 0.05

    wx, wy, base = fbm(), fbm(), fbm()
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ix = np.clip(xx + (wx - 0.5) * 420, 0, w - 1).astype(int)
    iy = np.clip(yy + (wy - 0.5) * 420, 0, h - 1).astype(int)
    v = base[iy, ix]
    v = (v - v.min()) / (v.max() - v.min() + 1e-6)
    rings = 0.5 + 0.5 * np.sin(v * 34)
    fine = 0.5 + 0.5 * np.sin(v * 120 + wx * 4)
    lum = 12 + 46 * v ** 1.5 + 22 * rings ** 6 + 8 * fine ** 10
    rgb = np.stack([lum * 1.0, lum * 0.95, lum * 0.88], -1)
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
    return im.filter(ImageFilter.GaussianBlur(2.5))


def find_coeffs(dst, src):
    """Hệ số PERSPECTIVE của PIL: điểm trên ảnh ra (dst) → điểm trên ảnh gốc (src)."""
    A, B = [], []
    for (x, y), (X, Y) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -X * x, -X * y])
        A.append([0, 0, 0, x, y, 1, -Y * x, -Y * y])
        B += [X, Y]
    return np.linalg.solve(np.array(A, float), np.array(B, float)).tolist()


def tilt(img, yaw, pitch):
    """Xoay ảnh trong không gian 3D (độ). Trả về (ảnh, toạ độ tâm trong ảnh mới)."""
    w, h = img.size
    if abs(yaw) + abs(pitch) < 0.3:
        return img, (w / 2, h / 2)
    f = 2.4 * max(w, h)
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    pts = []
    for x, y in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
        X, Z = x * cy, x * sy
        Y, Z = y * cp - Z * sp, y * sp + Z * cp
        kk = f / (f + Z)
        pts.append((X * kk, Y * kk))
    mx, my = min(p[0] for p in pts), min(p[1] for p in pts)
    ow = int(math.ceil(max(p[0] for p in pts) - mx)) + 2
    oh = int(math.ceil(max(p[1] for p in pts) - my)) + 2
    dst = [(px - mx + 1, py - my + 1) for px, py in pts]
    out = img.transform((ow, oh), Image.PERSPECTIVE, find_coeffs(dst, [(0, 0), (w, 0), (w, h), (0, h)]),
                        Image.BICUBIC)
    return out, (-mx + 1, -my + 1)


def ease_io(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def music_note(size, color):
    """Biểu tượng nốt nhạc đôi vẽ tay (font không có ký tự ♫)."""
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    r = size * 0.17
    lw = max(2, int(size * 0.09))
    for cx in (size * 0.25, size * 0.72):
        d.ellipse([cx - r, size * 0.78 - r * 0.8, cx + r, size * 0.78 + r * 0.8], fill=color)
        d.line([(cx + r - lw / 2, size * 0.78), (cx + r - lw / 2, size * 0.12)], fill=color, width=lw)
    d.polygon([(size * 0.25 + r - lw, size * 0.12), (size * 0.72 + r, size * 0.06),
               (size * 0.72 + r, size * 0.24), (size * 0.25 + r - lw, size * 0.3)], fill=color)
    return im


def cl_card(cfg, cs, s, F):
    """Thẻ bìa: ảnh bìa bo góc + dải kính mờ ở đáy + viền góc mảnh. Trả về (thẻ chưa chữ, thẻ đủ chữ, danh sách ký tự)."""
    radius = int(18 * s)
    cover, mask = cover_image(cfg.get("cover"), cs, radius)
    ph = int(cs * 0.115)
    y0 = cs - ph
    region = cover.convert("RGB").crop((0, y0 - int(30 * s), cs, cs)).filter(ImageFilter.GaussianBlur(16 * s))
    frost = Image.blend(region, Image.new("RGB", region.size, (150, 150, 156)), 0.45).point(lambda v: int(v * 0.72))
    fa = np.full((region.height, cs), 255, np.float32)
    ramp = int(30 * s)
    fa[:ramp] = np.linspace(0, 255, ramp)[:, None]
    frost = frost.convert("RGBA")
    frost.putalpha(Image.fromarray(fa.astype(np.uint8), "L"))
    base = cover.copy()
    base.alpha_composite(frost, (0, y0 - int(30 * s)))
    # viền góc mảnh phía trên
    br = Image.new("RGBA", (cs, cs), (0, 0, 0, 0))
    ins = int(16 * s)
    ImageDraw.Draw(br).rounded_rectangle([ins, ins, cs - ins, cs - ins], int(14 * s), outline=(255, 255, 255, 210),
                                         width=max(2, int(2.5 * s)))
    ba = np.asarray(br.getchannel("A"), np.float32).copy()
    yy, xx = np.mgrid[0:cs, 0:cs]
    keep = (yy < cs * 0.11) & (np.abs(xx - cs / 2) > cs * 0.36)
    br.putalpha(Image.fromarray((ba * keep).astype(np.uint8), "L"))
    base.alpha_composite(br)
    base.putalpha(ImageChops.multiply(base.getchannel("A"), mask))
    # chữ trên dải: từng ký tự (để hiện lộn xộn ở intro)
    title = cfg.get("card_title") or (" ".join(cfg["title"]) if isinstance(cfg.get("title"), list) else cfg.get("title", ""))
    items = []
    ft = font(F["bold"], int(cs * 0.046), 800)
    fsub = font(F["bold"], int(cs * 0.026), 500)
    fl = font(F["bold"], int(cs * 0.022), 500)
    fn = font(F["bold"], int(cs * 0.027), 800)
    px = cs * 0.045
    ew = max(fl.getlength(cfg.get("edit_label", "edit by")), fn.getlength(cfg.get("edit_by", "")))
    tsz = int(cs * 0.046)
    while tsz > 12 and ft.getlength(title.upper()) > cs - 2 * px - ew - cs * 0.04:
        tsz -= 1
        ft = font(F["bold"], tsz, 800)
    for text, fnt, x, y, right in ((title.upper(), ft, px, y0 + ph * 0.12, False),
                                   (cfg.get("subtitle", "").upper(), fsub, px, y0 + ph * 0.6, False),
                                   (cfg.get("edit_label", "edit by"), fl, cs - px, y0 + ph * 0.2, True),
                                   (cfg.get("edit_by", ""), fn, cs - px, y0 + ph * 0.46, True)):
        if not text:
            continue
        if right:
            x -= fnt.getlength(text)
        for i, ch in enumerate(text):
            if ch.strip():
                items.append((x + fnt.getlength(text[:i]), y, ch, fnt))
    full = base.copy()
    d = ImageDraw.Draw(full)
    for x, y, ch, fnt in items:
        d.text((x, y), ch, font=fnt, fill=(255, 255, 255, 255))
    full.putalpha(ImageChops.multiply(full.getchannel("A"), mask))
    return base, full, items, mask, radius


def hatch_strip(L, th, s):
    """Thanh sóng nhạc kẻ sọc chéo, dài L, dày th (vẽ sẵn dài tối đa rồi cắt)."""
    im = Image.new("RGBA", (L, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    lw = max(1, int(2 * s))
    d.line([(0, 0), (L, 0)], fill=(255, 255, 255, 235), width=lw)
    d.line([(0, th - 1), (L, th - 1)], fill=(255, 255, 255, 235), width=lw)
    step = max(4, int(9 * s))
    for x in range(-th, L, step):
        d.line([(x, th - 2), (x + th - 4, 2)], fill=(255, 255, 255, 200), width=lw)
    return im


CL_THEMES = {
    # nền đá vân + hạt vàng + chòm sao, sóng sọc, chuyển xoáy, intro ô pixel
    "gold": {"background": "marble", "atmosphere": "gold", "eq_style": "hatch", "transition": "warp",
             "intro_reveal": "pixel", "accent": "#ffcf8a", "glow": "#ffe1b4"},
    # đêm mưa: đèn phố nhoè xanh tím, mưa rơi, sương trôi, giọt nước trên kính; sóng LED chấm,
    # chuyển cảnh nhiễu glitch, intro quét tia sáng ngang
    "night-rain": {"background": "night-rain", "atmosphere": "rain", "eq_style": "led", "transition": "glitch",
                   "intro_reveal": "scan", "accent": "#9fc2ff", "glow": "#c9dcff"},
    # sông trăng: đêm mặt sông, trăng + bóng trăng lấp lánh, núi xa, sương mặt nước, đom đóm, vòng sóng theo phách;
    # sóng nhạc dải lụa, intro giọt nước rơi → thẻ hiện theo vòng sóng loang, chuyển cảnh gợn sóng nước
    "moon-river": {"background": "moon-lake", "atmosphere": "fireflies", "eq_style": "ribbon", "transition": "ripple",
                   "intro_reveal": "drop", "accent": "#9fe8df", "glow": "#d4fbf5"},
    # đêm mưa hổ phách (biến tấu của night-rain): phố đêm đèn natri nhoè + mặt đường ướt, mưa ấm, giọt trượt trên kính,
    # đèn xe quét qua, quầng đèn sau thẻ đập theo bass; sóng nhạc khung (vạch toả từ 4 cạnh thẻ),
    # ảnh giật theo kick (zoom dồn + tách màu), chuyển cảnh lia máy, intro lau kính mờ hơi nước
    "amber-rain": {"background": "amber-city", "atmosphere": "rain-glass", "eq_style": "frame", "transition": "whip",
                   "intro_reveal": "wipe", "accent": "#ffb15e", "glow": "#ffd6a0", "punch": True},
    # mưa đỏ thẫm: như amber-rain nhưng tông neon đỏ (hợp ảnh bìa phòng đèn đỏ)
    "crimson-rain": {"background": "crimson-city", "atmosphere": "rain-glass", "eq_style": "frame", "transition": "whip",
                     "intro_reveal": "wipe", "accent": "#ff5a66", "glow": "#ffa3aa", "punch": True},
    # mực đỏ (tông crimson, không mưa): nền giấy tối loang màu nước + mây mực trôi, bụi màu; phách mạnh làm vết mực
    # loang sau thẻ + quầng đỏ + thẻ nhún nhẹ (KHÔNG giật cả khung, chữ đứng yên); sóng nét cọ ngang đáy khung;
    # intro thẻ được quét lên bằng nét cọ, outro thẻ tan thành màu nước; chuyển cảnh mực loang từ mép
    "crimson-ink": {"background": "ink-wash", "atmosphere": "ink", "eq_style": "brush", "transition": "inkbleed",
                    "intro_reveal": "paint", "accent": "#ff5a66", "glow": "#ffa3aa", "punch": False,
                    "fx": {"rgb_split": 0, "flash": 0.12}},  # không tách màu/loé cả khung: lời luôn đứng yên, rõ
    # than phim (biến tấu từ crimson-ink, hợp ảnh bìa phim Kodak tông xanh rêu + đèn lửa cam): nền phim đêm có bokeh,
    # khói ấm + tàn lửa bay lên, phách mạnh làm loé vệt lửa ở mép/góc khung; sóng cột chấm ở đáy; intro thẻ cháy lộ
    # ra, outro thẻ cháy rụi; chuyển cảnh vệt sáng phim lướt ngang; xước + bụi phim nhẹ
    "ember-film": {"background": "ember-film", "atmosphere": "ember", "eq_style": "dots", "transition": "leak",
                   "intro_reveal": "burn", "accent": "#f2a65a", "glow": "#ffd9a8", "punch": False,
                   "fx": {"rgb_split": 0, "flash": 0.2}},
    # thép & ánh đèn (ảnh bìa rock tông tối): tường bê tông + song sắt mờ, tia sáng thể tích từ trên xuyên khói lạnh,
    # bụi chỉ lấp lánh trong tia; sóng dao động ký vẽ dạng sóng thật của âm thanh có vệt dư âm; phách mạnh bắn vòng
    # xung kích từ viền thẻ; intro đèn rọi chập chờn rồi bật sáng thẻ, outro đèn chập chờn rồi tắt; chuyển cảnh lens flare
    "steel-light": {"background": "noir-grunge", "atmosphere": "noir", "eq_style": "scope", "transition": "flare",
                    "intro_reveal": "spot", "accent": "#f2c14e", "glow": "#fff0c4", "punch": False,
                    "fx": {"rgb_split": 0, "flash": 0.25}},
    # trời sao (người dùng chọn cho bài ballad nhớ nhung): trời đêm xanh tím + dải ngân hà chéo, sao lấp lánh có tia,
    # sao băng 5–11 s một lần, mây đêm trôi; sóng dao động ký + vòng xung kích, intro/outro đèn rọi, chuyển cảnh flare
    "starlight": {"background": "star-night", "atmosphere": "stars", "eq_style": "scope", "transition": "flare",
                  "intro_reveal": "spot", "accent": "#f2c14e", "glow": "#fff0c4", "punch": False,
                  "fx": {"rgb_split": 0, "flash": 0.25}},
    # rèm nắng đen trắng (ảnh bìa trắng đen, ballad buồn): tường vữa xám than, nắng xuyên rèm lá sách đổ sọc chéo
    # (trôi chậm, loé sáng ở phách mạnh), bụi chỉ hiện trong vệt nắng, xước phim; sóng núi xếp lớp kiểu Unknown
    # Pleasures; intro lá rèm lật mở lộ thẻ, outro lật đóng; chuyển cảnh chớp phim chiếu
    "mono-blinds": {"background": "mono-wall", "atmosphere": "blinds", "eq_style": "ridge", "transition": "flicker",
                    "intro_reveal": "blinds", "accent": "#e6e6e6", "glow": "#ffffff", "punch": False,
                    "fx": {"rgb_split": 0, "flash": 0.2}},
    # khói trắng (người dùng chốt cho bài "Họ Yêu Ai Mất Rồi"): nền đen sâu, khói trắng mỏng trôi, sáng bừng ở phách
    # mạnh; sóng viền gợn ôm sát thẻ có 2 viền dư âm; intro/outro lá rèm lật; chuyển cảnh chớp phim chiếu
    # xanh đêm kim sa (người dùng chọn cho bài "Bữa Tối Một Mình", ảnh bìa áo kim sa xanh bạc): nền lấp lánh, sao nhấp
    # nháy + sao băng; sóng đom đóm bay quanh thẻ; intro/outro lấy nét / lệch nét
    # đáy nước xanh (bài "Khó Gần Dễ Xa", ảnh bìa xanh pastel): ánh sáng đáy nước lăn tăn, loé ở phách mạnh, tia nắng
    # xuyên nước lay nhẹ, hạt nổi lên; intro/outro trồi lên / chìm xuống mặt nước; chuyển cảnh gợn nước
    # khói đỏ tàn lửa (bài "Nếu Không Thể Đến Với Nhau", ảnh bìa đỏ tối, vest đen): nền khói đỏ rượu giữ yên, khói
    # trôi đều; tàn lửa bắn từ mép thẻ; chỉ thẻ giật theo kick, cột tên bài + lời đứng yên; intro/outro bén lửa từ tâm
    # sân khấu piano (bài "Tự Lau Nước Mắt", ảnh bìa xanh đêm, cây đàn): đèn rọi, bụi trong nón đèn; nốt nhạc bay quanh
    # thẻ; intro/outro bật/tắt đèn; chuyển cảnh tắt đèn sân khấu
    # rèm voan kim tuyến (bài "Vô Ý Nhưng Thật Lòng", ảnh bìa vàng ấm): rèm voan ngược sáng lay nhẹ, bụi vàng; vành
    # kim tuyến xoay quanh thẻ; intro/outro rèm kéo mở/khép; chuyển cảnh vệt nắng chéo
    # cực quang bông tuyết (bài "Lạc Đường x Anh Khác Hay Em Khác", ảnh bìa pha lê băng): trời đêm sao, cực quang
    # uốn lượn chậm (không bừng theo nhạc, dịu sau cột chữ); bông tuyết bay quanh thẻ; chỉ thẻ giật theo kick;
    # intro/outro băng giá tan / phủ thẻ; chuyển cảnh đóng băng từ mép khung
    "aurora-snow": {"background": "aurora-sky", "atmosphere": "aurora", "eq_style": "snowflakes", "transition": "freeze",
                    "intro_reveal": "frost", "accent": "#8fe6f0", "glow": "#dffaff", "punch": True, "punch_text": False,
                    "bounce": 2.4, "fx": {"rgb_split": 0, "flash": 0.0}},
    # sao băng nắng-bão (bài "Không Ai Nói Chia Tay x Hứa Đợi Nhưng Chẳng Tới"): trái mây giông xanh, phải hoàng hôn cam
    # (giữ yên); mưa sao băng chéo quanh thẻ, đuôi trắng sang xanh/cam; chỉ thẻ giật; intro sao băng lao vào thẻ rồi
    # vòng sáng lan làm thẻ hiện, outro thẻ tan thành bụi sao; chuyển cảnh sao băng lao chéo cả khung
    "rain-wall": {"background": "rain-wall", "atmosphere": "none", "eq_style": "glassrain", "transition": "rainsheet",
                  "intro_reveal": "rainwash", "accent": "#a9c4ff", "glow": "#ffffff", "punch": True, "punch_text": False,
                  "bounce": 2.4, "fx": {"rgb_split": 0, "flash": 0.0}},
    "meteor-storm": {"background": "sun-storm", "atmosphere": "none", "eq_style": "meteors", "transition": "starfall",
                     "intro_reveal": "meteor", "accent": "#ffb07a", "glow": "#ffffff", "punch": True, "punch_text": False,
                     "bounce": 2.4, "fx": {"rgb_split": 0, "flash": 0.0}},
    "ember-noir": {"background": "red-smoke", "atmosphere": "smokedrift", "eq_style": "embers", "transition": "smolder",
                   "intro_reveal": "ignite", "accent": "#ff8a5c", "glow": "#ffd2b8", "punch": True, "punch_text": False,
                   "bounce": 2.4, "fx": {"rgb_split": 0, "flash": 0.0}},
    "piano-stage": {"background": "stage-spot", "atmosphere": "stars", "eq_style": "notes", "transition": "dimout",
                    "intro_reveal": "stagelight", "accent": "#8fbfff", "glow": "#d6e6ff", "punch": True, "bounce": 2.4,
                    "fx": {"rgb_split": 0, "flash": 0.12}},
    "gold-curtain": {"background": "sheer-curtain", "atmosphere": "sheer", "eq_style": "glitter", "transition": "glint",
                     "intro_reveal": "curtain", "accent": "#f2c27a", "glow": "#ffe2b0", "punch": True, "bounce": 2.4,
                     "fx": {"rgb_split": 0, "flash": 0.15}},
    "caustic-sea": {"background": "caustic-sea", "atmosphere": "underwater", "eq_style": "pearls", "transition": "liquid",
                    "intro_reveal": "surface", "accent": "#8fd8ee", "glow": "#dff6ff", "punch": True, "bounce": 2.4,
                    "fx": {"rgb_split": 0, "flash": 0.15}},
    "sequin-night": {"background": "sequin-night", "atmosphere": "stars", "eq_style": "swarm", "transition": "defocus",
                     "intro_reveal": "focus", "accent": "#8fd3e8", "glow": "#d6f3ff", "punch": False,
                     "fx": {"rgb_split": 0, "flash": 0.15}},
    # phòng ăn đêm (bài "Bữa Tối Một Mình"): kính nhìn ra phố bokeh, đèn khuya treo hắt hiu (chập chờn, sụt rồi bừng ở
    # phách mạnh), thiêu thân lượn quanh đèn; sóng đom đóm bay vòng quanh thẻ; intro/outro lấy nét / lệch nét
    "night-dinner": {"background": "night-window", "atmosphere": "lamp", "eq_style": "swarm", "transition": "defocus",
                     "intro_reveal": "focus", "accent": "#f2b866", "glow": "#ffd9a0", "punch": False,
                     "fx": {"rgb_split": 0, "flash": 0.15}},
    "mono-smoke": {"background": "mono-smoke", "atmosphere": "smoke", "eq_style": "rays", "transition": "flicker",
                   "intro_reveal": "blinds", "accent": "#e6e6e6", "glow": "#ffffff", "punch": False,
                   "fx": {"rgb_split": 0, "flash": 0.2}},
}


def night_bg(W, H, seed):
    """Nền đêm: chuyển màu xanh đen → tím, đèn phố nhoè (bokeh lạnh), quầng trăng mờ."""
    rng = np.random.default_rng(seed)
    w, h = W // 2, H // 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = yy / h
    top, bot = np.array([7, 9, 24], np.float32), np.array([30, 18, 46], np.float32)
    arr = top + (bot - top) * v[..., None]
    moon = np.exp(-(((xx - 0.78 * w) / (0.3 * w)) ** 2 + ((yy - 0.1 * h) / (0.35 * h)) ** 2))
    arr += moon[..., None] * np.array([40, 46, 80], np.float32)
    acc = Image.new("RGB", (w, h), (0, 0, 0))
    pal = [(80, 130, 255), (140, 100, 255), (255, 110, 175), (110, 200, 255), (190, 150, 255), (255, 180, 120)]
    pw = [0.26, 0.22, 0.14, 0.2, 0.13, 0.05]
    for _ in range(60):
        r = int(rng.uniform(6, 30) * w / 960)
        x, y = rng.uniform(0, w), h * (1.05 - 0.7 * rng.beta(1.2, 2.2))
        col = pal[rng.choice(len(pal), p=pw)]
        a = rng.uniform(0.1, 0.38)
        dot = Image.new("RGB", (r * 4, r * 4), (0, 0, 0))
        ImageDraw.Draw(dot).ellipse([r, r, 3 * r, 3 * r], fill=tuple(int(c * a) for c in col))
        dot = dot.filter(ImageFilter.GaussianBlur(r * 0.5))
        box = (int(x - 2 * r), int(y - 2 * r))
        reg = acc.crop((box[0], box[1], box[0] + 4 * r, box[1] + 4 * r))
        acc.paste(ImageChops.add(reg, dot), box)
    arr = np.asarray(acc, np.float32) + arr
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
    return im.filter(ImageFilter.GaussianBlur(3))


def rain_layer(W, H, n, seed, s, length, alpha, width, color=(200, 215, 255)):
    """Vệt mưa xiên nhẹ, lặp liền theo chiều dọc (cao 2H) để cuộn."""
    rng = np.random.default_rng(seed)
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    slant = math.tan(math.radians(8))
    for _ in range(n):
        L = rng.uniform(*length) * s
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        a = int(rng.uniform(*alpha))
        for dy in (0, -H, H):
            d.line([(x, y + dy), (x - L * slant, y + dy + L)], fill=tuple(color) + (a,), width=max(1, int(width * s)))
    lay = lay.filter(ImageFilter.GaussianBlur(0.6 * s))
    tall = Image.new("RGBA", (W, 2 * H), (0, 0, 0, 0))
    tall.paste(lay, (0, 0))
    tall.paste(lay, (0, H))
    return tall


def fog_layer(W, H, seed, color):
    """Sương mù mỏng (nhiễu mượt), rộng 2W, hai mép khớp nhau để trôi ngang vô tận."""
    rng = np.random.default_rng(seed)
    w, h = W // 4, H // 4
    acc = np.zeros((h, w), np.float32)
    for sc_, k in ((60, 0.6), (30, 0.3), (15, 0.1)):
        g = rng.random((h // sc_ + 3, w // sc_ + 3)).astype(np.float32)
        g[:, -3:] = g[:, :3]
        im = Image.fromarray((g * 255).astype(np.uint8)).resize(((w // sc_ + 3) * sc_, (h // sc_ + 3) * sc_), Image.BICUBIC)
        acc += np.asarray(im, np.float32)[:h, :w] / 255 * k
    acc = np.clip((acc - 0.45) * 2.2, 0, 1) * np.linspace(0.4, 1, h)[:, None]
    a = Image.fromarray((acc * 70).astype(np.uint8), "L").resize((W, H), Image.BICUBIC)
    lay = Image.new("RGBA", (W, H), color + (0,))
    lay.putalpha(a)
    wide = Image.new("RGBA", (2 * W, H), (0, 0, 0, 0))
    wide.paste(lay, (0, 0))
    wide.paste(lay.transpose(Image.FLIP_LEFT_RIGHT), (W, 0))
    return wide


def glass_drops(W, H, n, seed, s):
    """Giọt nước đọng trên kính (lớp phủ trước cùng): thân trong, viền tối phía trên, chấm sáng phía dưới."""
    rng = np.random.default_rng(seed)
    pad = int(30 * s)
    lay = Image.new("RGBA", (W + 2 * pad, H + 2 * pad), (0, 0, 0, 0))
    for _ in range(n):
        r = rng.uniform(2, 9) * s * (2.2 if rng.random() < 0.06 else 1)
        x, y = rng.uniform(0, W) + pad, rng.uniform(0, H) + pad
        ry = r * rng.uniform(1.0, 1.35)
        sz = int(ry * 2 + 6)
        drop = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
        d = ImageDraw.Draw(drop)
        c = sz / 2
        d.ellipse([c - r, c - ry, c + r, c + ry], fill=(190, 205, 240, 34))
        d.arc([c - r, c - ry, c + r, c + ry], 200, 340, fill=(0, 0, 10, 90), width=max(1, int(r * 0.35)))
        hr = max(1, r * 0.28)
        d.ellipse([c + r * 0.15 - hr, c + ry * 0.35 - hr, c + r * 0.15 + hr, c + ry * 0.35 + hr], fill=(255, 255, 255, 170))
        drop = drop.filter(ImageFilter.GaussianBlur(max(0.5, r * 0.08)))
        px, py = int(x - c), int(y - c)
        if 0 <= px <= lay.width - sz and 0 <= py <= lay.height - sz:
            lay.alpha_composite(drop, (px, py))
    return lay.crop((pad, pad, pad + W, pad + H))


def cl_glitch(sc, im, p, k):
    """Chuyển cảnh nhiễu: dải ngang xô lệch, tách kênh màu, vạch quét, loé xanh ở giữa."""
    W, H, s = sc.W, sc.H, sc.s
    arr = np.asarray(im).copy()
    rng = np.random.default_rng(k * 7 + 1)
    for _ in range(int(3 + 12 * p)):
        y0 = int(rng.integers(0, H))
        hh = int(rng.integers(max(2, int(6 * s)), max(3, int(80 * s))))
        dx = int(rng.normal(0, 90 * s * p))
        arr[y0:y0 + hh] = np.roll(arr[y0:y0 + hh], dx, axis=1)
    d = int(14 * s * p)
    if d:
        arr[..., 0] = np.roll(arr[..., 0], d, axis=1)
        arr[..., 2] = np.roll(arr[..., 2], -d, axis=1)
    out = arr.astype(np.float32)
    out[::3] *= 1 - 0.3 * p
    acc = np.array(sc.accent, np.float32)
    out = out * (1 - 0.12 * p) + acc * 0.12 * p + 255 * 0.12 * p ** 6
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def led_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng nhạc chấm LED hai bên thẻ: số chấm sáng theo phổ, có chấm đỉnh rơi chậm."""
    W, H, s = sc.W, sc.H, sc.s
    cs = sc.cs
    half = cs * scale / 2
    rows, th = sc.eq_rows, sc.eq_th
    span = cs * scale * 0.78
    gap = (span - rows * th) / max(1, rows - 1)
    maxl = {0: (int(150 * s), int(min(240 * s, sc.text_x - (sc.pos[0][0] + cs / 2) - 40 * s))),
            1: (sc.eq_max, sc.eq_max)}[lay]
    step = th * 1.5
    eq = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    de = ImageDraw.Draw(eq)
    nb = len(bars[k])
    acc = np.array(sc.accent, np.float32)
    hist = np.asarray(bars[max(0, k - 14):k + 1], np.float32)
    decay = np.linspace(0.55, 1.0, len(hist))[:, None]
    peak_all = (hist ** 1.4 * decay).max(0)
    r = th * 0.42
    for i in range(rows):
        y = cy - span / 2 + i * (th + gap) + th / 2
        for side in (0, 1):
            c = rows * (0.35 if side == 0 else 0.65)
            idx = min(nb - 1, int(abs(i - c) / rows * nb * 1.1))
            v = float(bars[k][idx]) ** 1.4 * (0.55 + 0.45 * inten)
            n = max(1, int(maxl[side] / step))
            lit = int(round(v * n))
            pk = min(n - 1, int(round(peak_all[idx] * (0.55 + 0.45 * inten) * n)))
            sg = -1 if side == 0 else 1
            x0 = cx + sg * (half + 10 * s + r)
            for j in range(n):
                x = x0 + sg * j * step
                if j < lit:
                    u = j / max(1, n - 1)
                    col = tuple(int(q) for q in acc + (255 - acc) * u * 0.8) + (240,)
                elif j == pk and pk >= lit:
                    col = (255, 255, 255, 230)
                else:
                    col = (150, 170, 220, 38)
                de.ellipse([x - r, y - r, x + r, y + r], fill=col)
    eg = eq.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2.5))
    egl = Image.new("RGBA", eg.size, sc.accent + (0,))
    egl.putalpha(eg.getchannel("A").point(lambda q: min(255, q * 2)))
    frame.alpha_composite(scale_alpha(egl.resize((W, H), Image.BILINEAR), eq_a))
    frame.alpha_composite(scale_alpha(eq, eq_a))


def scan_card(sc, frame, card, cx, cy, r, t):
    """Thẻ hiện dần từ trên xuống theo một tia sáng quét ngang (r: 0..1)."""
    w, h = card.size
    yl = int(h * r)
    if yl > 0:
        part = card.crop((0, 0, w, yl))
        frame.alpha_composite(part, (int(cx - w / 2), int(cy - h / 2)))
        # vệt nhiễu mảnh ngay trên tia
        band = card.crop((0, max(0, yl - int(18 * sc.s)), w, yl))
        if band.height > 0:
            off = int(10 * sc.s * math.sin(t * 90))
            frame.alpha_composite(scale_alpha(band, 0.5), (int(cx - w / 2 + off), int(cy - h / 2 + yl - band.height)))
    if r < 1:
        lw = int(w * 1.25)
        ln = Image.new("RGBA", (lw, int(40 * sc.s)), (0, 0, 0, 0))
        dl = ImageDraw.Draw(ln)
        mid = ln.height // 2
        dl.line([(0, mid), (lw, mid)], fill=sc.accent + (255,), width=max(2, int(3 * sc.s)))
        g = ln.filter(ImageFilter.GaussianBlur(8 * sc.s))
        g.alpha_composite(ln)
        dl2 = ImageDraw.Draw(g)
        dl2.line([(lw * 0.1, mid), (lw * 0.9, mid)], fill=(255, 255, 255, 255), width=max(1, int(1.5 * sc.s)))
        frame.alpha_composite(g, (int(cx - lw / 2), int(cy - h / 2 + yl - mid)))


def moon_lake_bg(W, H, seed, hz_f=0.6, moon_xy=(0.14, 0.17)):
    """Nền đêm sông trăng: trời chàm → xanh ngọc mờ ở chân trời, trăng + quầng, sao, hai lớp núi xa,
    mặt nước phản chiếu trời (tối hơn, gợn ngang) và cột bóng trăng. Trả về ảnh RGB."""
    rng = np.random.default_rng(seed)
    w, h = W // 2, H // 2
    hz = int(h * hz_f)
    mx, my = moon_xy[0] * w, moon_xy[1] * h
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    top, hor = np.array([5, 9, 26], np.float32), np.array([30, 58, 78], np.float32)
    v = np.clip(yy / max(1, hz), 0, 1) ** 1.6
    sky = top + (hor - top) * v[..., None]
    halo = np.exp(-(((xx - mx) ** 2 + (yy - my) ** 2) / (0.22 * h) ** 2))
    sky += halo[..., None] * np.array([52, 66, 78], np.float32)
    halo2 = np.exp(-(((xx - mx) ** 2 + (yy - my) ** 2) / (0.06 * h) ** 2))
    sky += halo2[..., None] * np.array([60, 66, 70], np.float32)
    im = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(int(260 * w / 960)):  # sao, thưa dần về chân trời
        x, y = rng.uniform(0, w), hz * rng.beta(1.1, 2.6)
        if (x - mx) ** 2 + (y - my) ** 2 < (0.1 * h) ** 2:
            continue
        b = rng.uniform(70, 230) * (1 - y / hz) ** 0.5
        r = rng.choice([0.5, 0.7, 1.0, 1.4], p=[0.45, 0.3, 0.18, 0.07])
        d.ellipse([x - r, y - r, x + r, y + r], fill=(int(b * 0.9), int(b * 0.95), int(b)))
    # trăng: đĩa sáng mép mềm, vài vết mờ
    R = 0.055 * h
    mo = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mo).ellipse([mx - R, my - R, mx + R, my + R], fill=255)
    mo = mo.filter(ImageFilter.GaussianBlur(R * 0.06))
    tex = np.asarray(mo, np.float32) / 255
    spots = np.zeros((h, w), np.float32)
    for _ in range(7):
        sx, sy, sr = mx + rng.uniform(-0.6, 0.6) * R, my + rng.uniform(-0.6, 0.6) * R, rng.uniform(0.12, 0.3) * R
        spots += 0.05 * np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / sr ** 2))
    arr = np.asarray(im, np.float32)
    moonc = np.array([246, 242, 228], np.float32)[None, None, :] * (1 - spots[..., None])
    arr = arr * (1 - tex[..., None]) + moonc * tex[..., None]
    # núi xa 2 lớp dọc chân trời
    xs = np.arange(w, dtype=np.float32)
    for amp, col, sm, off in ((0.07, (20, 36, 52), 90, 0.0), (0.04, (11, 20, 32), 45, 0.012)):
        ridge = np.zeros(w, np.float32)
        for fr, a in ((1, 1.0), (2.3, 0.5), (5.1, 0.25), (11, 0.1)):
            ridge += a * np.sin(xs / w * 2 * math.pi * fr + rng.uniform(0, 6.28))
        ridge = (ridge - ridge.min()) / (np.ptp(ridge) + 1e-6)
        top_y = hz - (off * h + amp * h * ridge)
        m = (yy >= top_y[None, :]) & (yy < hz)
        arr[m] = arr[m] * 0.25 + np.array(col, np.float32) * 0.75
    # mặt nước: soi bóng trời (lật), tối hơn, gợn ngang
    wh = h - hz
    src = arr[max(0, hz - wh):hz][::-1]
    if src.shape[0] < wh:
        src = np.concatenate([src, np.repeat(src[-1:], wh - src.shape[0], 0)], 0)
    water = src[:wh] * 0.5 + np.array([4, 10, 16], np.float32)
    wy = np.arange(wh, dtype=np.float32)[:, None]
    ripple = 1 + 0.07 * np.sin(xs[None, :] * 0.05 + rng.uniform(0, 6) + wy * 0.9) * np.sin(wy * 0.37)
    water = water * ripple[..., None]
    # cột bóng trăng: vệt ngang đứt đoạn, rộng dần về gần
    col_img = Image.new("L", (w, wh), 0)
    dc = ImageDraw.Draw(col_img)
    for _ in range(int(900 * w / 960)):
        dy = wh * rng.beta(1.2, 1.6)
        spread = (0.02 + 0.12 * (dy / wh) ** 0.9) * w
        x = mx + rng.normal(0, spread * 0.45)
        L = rng.uniform(4, 22) * (0.4 + dy / wh)
        b = int(rng.uniform(40, 150) * math.exp(-abs(x - mx) / (spread * 0.9)))
        dc.line([(x - L / 2, dy), (x + L / 2, dy)], fill=b, width=1)
    col_img = col_img.filter(ImageFilter.GaussianBlur(0.8))
    cm = np.asarray(col_img, np.float32)[..., None] / 255
    water = water + cm * np.array([230, 228, 210], np.float32)
    arr[hz:] = water
    # vệt sáng mảnh ở mép nước
    arr[hz:hz + 1] = arr[hz:hz + 1] * 0.6 + np.array([90, 110, 120], np.float32) * 0.4
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
    return im.filter(ImageFilter.GaussianBlur(1.2))


def firefly_sprite(r, col):
    n = int(r * 6)
    im = Image.new("RGBA", (n, n), col + (0,))
    a = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(a)
    d.ellipse([n / 2 - r * 1.6, n / 2 - r * 1.6, n / 2 + r * 1.6, n / 2 + r * 1.6], fill=70)
    a = a.filter(ImageFilter.GaussianBlur(r * 0.9))
    d = ImageDraw.Draw(a)
    d.ellipse([n / 2 - r * 0.45, n / 2 - r * 0.45, n / 2 + r * 0.45, n / 2 + r * 0.45], fill=255)
    a = a.filter(ImageFilter.GaussianBlur(max(0.6, r * 0.12)))
    im.putalpha(a)
    core = Image.new("RGBA", (n, n), (255, 255, 240, 0))
    ca = Image.new("L", (n, n), 0)
    ImageDraw.Draw(ca).ellipse([n / 2 - r * 0.25, n / 2 - r * 0.25, n / 2 + r * 0.25, n / 2 + r * 0.25], fill=255)
    core.putalpha(ca.filter(ImageFilter.GaussianBlur(max(0.5, r * 0.1))))
    im.alpha_composite(core)
    return im


def moon_build(sc, cfg, W, H, s, seed):
    """Phần động của nền sông trăng: lấp lánh bóng trăng, vòng sóng theo phách, sương mặt nước, đom đóm."""
    rng = np.random.default_rng(seed + 31)
    m = sc.margin
    sc.hz = int((H + 2 * m) * 0.6) - m  # chân trời theo toạ độ màn hình khi nền ở vị trí giữa
    sc.moon_x = (W + 2 * m) * cfg.get("moon_xy", (0.14, 0.17))[0] - m  # trăng góc trên trái: không nằm sau chữ
    n = 110
    dep = rng.beta(1.2, 1.5, n)
    sc.glints = {"d": dep, "x": rng.normal(0, 1, n), "L": rng.uniform(6, 34, n) * s * (0.5 + dep),
                 "ph": rng.uniform(0, 6.28, n), "f": rng.uniform(0.3, 1.1, n)}
    fog = fog_layer(W, H, seed + 23, (175, 205, 215))
    a = np.asarray(fog.getchannel("A"), np.float32)
    yy = np.arange(H, dtype=np.float32)[:, None]
    band = np.exp(-((yy - (sc.hz + 0.06 * H)) / (0.11 * H)) ** 2)
    fog.putalpha(Image.fromarray(np.clip(a * band * 1.7, 0, 255).astype(np.uint8)))
    sc.mist = fog
    nf = cfg.get("fireflies", 34)
    sc.ff = {"x": rng.uniform(0, W, nf), "y": rng.uniform(H * 0.25, H * 0.95, nf),
             "ax": rng.uniform(40, 160, nf) * s, "ay": rng.uniform(20, 90, nf) * s,
             "fx": rng.uniform(0.02, 0.08, nf), "fy": rng.uniform(0.03, 0.1, nf), "ph": rng.uniform(0, 6.28, nf),
             "bf": rng.uniform(0.15, 0.45, nf), "sz": rng.choice([0, 1, 2], nf, p=[0.5, 0.35, 0.15])}
    sc.ff_spr = [firefly_sprite(r * s, (255, 214, 120)) for r in (5, 8, 12)]
    sc.ripple_rng = np.random.default_rng(seed + 77)


def moon_render(sc, frame, t, k, b, hi, inten, pulse, dy_bg):
    """Vẽ phần động lên frame (sau nền, trước thẻ)."""
    W, H, s, fps = sc.W, sc.H, sc.s, sc.fps
    hz = sc.hz - dy_bg
    d = ImageDraw.Draw(frame)
    # lấp lánh trên cột bóng trăng
    G = sc.glints
    wh = H - hz
    for i in range(len(G["d"])):
        dd = G["d"][i]
        y = hz + 4 * s + dd ** 1.25 * (wh - 4 * s)
        spread = (0.02 + 0.12 * dd ** 0.9) * W * 0.45
        x = sc.moon_x + G["x"][i] * spread + 5 * s * math.sin(t * 0.8 + G["ph"][i])
        a = (0.5 + 0.5 * math.sin(2 * math.pi * G["f"][i] * t + G["ph"][i])) ** 3 * (0.45 + 0.4 * min(1.0, hi))
        if a > 0.04:
            L = G["L"][i]
            d.line([(x - L / 2, y), (x + L / 2, y)], fill=(255, 248, 225, int(235 * a)), width=max(1, int(1.6 * s)))
    # vòng sóng loang trên mặt nước theo phách mạnh (2.4 s gần nhất)
    k0 = max(0, k - int(2.4 * fps))
    beats = [j for j in range(k0, k + 1) if pulse[j] >= 0.999]
    for j in beats[-3:]:
        age = (k - j) / fps
        rr = np.random.default_rng(j)
        x0 = W * rr.uniform(0.15, 0.85)
        y0 = hz + wh * rr.uniform(0.25, 0.8)
        persp = 0.18 + 0.12 * (y0 - hz) / wh
        st = 0.15 + 0.85 * float(intensity(sc, j)) ** 1.5  # đoạn lắng: vòng sóng rất nhẹ
        for ring in range(2):
            ra = age - ring * 0.18
            if ra <= 0:
                continue
            R = (40 + 260 * ra) * s * (0.6 + 0.6 * (y0 - hz) / wh)
            al = (1 - ra / 2.2) ** 2 * st * (1 - ring * 0.25)
            if al > 0.02:
                d.ellipse([x0 - R, y0 - R * persp, x0 + R, y0 + R * persp],
                          outline=(200, 235, 235, int(90 * al)), width=max(1, int(1.6 * s)))
    # sương là là mặt nước
    fx_ = int((t * 12 * s) % W)
    frame.alpha_composite(sc.mist.crop((fx_, 0, fx_ + W, H)), (0, -int(dy_bg)))
    # đom đóm
    F = sc.ff
    xs = F["x"] + F["ax"] * np.sin(2 * math.pi * F["fx"] * t + F["ph"])
    ys = F["y"] + F["ay"] * np.cos(2 * math.pi * F["fy"] * t + F["ph"] * 1.3)
    for i in range(len(xs)):
        bl = 0.5 + 0.5 * math.sin(2 * math.pi * F["bf"][i] * t + F["ph"][i] * 2)
        a = bl ** 2 * (0.6 + 0.4 * min(1.0, b * inten + 0.3))
        if a < 0.05:
            continue
        spr = sc.ff_spr[int(F["sz"][i])]
        x, y = int(xs[i] - spr.width / 2), int(ys[i] - spr.height / 2)
        if -spr.width < x < W and -spr.height < y < H:
            frame.alpha_composite(scale_alpha(spr, min(1.0, a)), (max(0, x), max(0, y)),
                                  (max(0, -x), max(0, -y)))


def ribbon_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a, t):
    """Sóng nhạc dải lụa: nhiều đường cong mềm uốn lượn hai bên thẻ, biên độ theo phổ, chạy ra xa."""
    W, H, s = sc.W, sc.H, sc.s
    half = sc.cs * scale / 2
    maxl = {0: (int(160 * s), int(min(260 * s, sc.text_x - (sc.pos[0][0] + sc.cs / 2) - 30 * s))),
            1: (int(560 * s), int(560 * s))}[lay]
    lay_ = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay_)
    bk = np.asarray(bars[k], np.float32)
    nb = len(bk)
    acc = np.array(sc.accent, np.float32)
    nl = 7
    for side in (0, 1):
        L = maxl[side]
        if L < 20 * s:
            continue
        sg = -1 if side == 0 else 1
        x0 = cx + sg * (half + 6 * s)
        n = max(8, int(L / (6 * s)))
        u = np.linspace(0, 1, n)
        band = np.interp(u * (nb - 1) * 0.8, np.arange(nb), bk)  # trầm sát thẻ, cao ra xa
        env = np.sin(np.pi * np.clip(u * 1.05, 0, 1)) ** 0.8 * (1 - 0.35 * u)
        A = (14 + 150 * band ** 1.2 * (0.55 + 0.45 * inten)) * s * env * (0.55 if lay == 0 else 1.0)
        for i in range(nl):
            ph = i * 0.85 + side * 1.7
            ai = 0.35 + 0.65 * abs(math.cos(i * 0.7))
            ys = cy + A * ai * np.sin(2 * math.pi * (u * 1.4) - t * (1.8 + 0.25 * i) + ph) \
                + A * 0.25 * np.sin(2 * math.pi * u * 3.1 + t * 1.1 + i)
            xs = x0 + sg * u * L
            w_ = 0.35 + 0.65 * (i == nl // 2)
            col = acc + (255 - acc) * (0.7 if i == nl // 2 else 0.25)
            al = int(255 * (0.45 + 0.55 * w_) * (1.0 if i == nl // 2 else 0.6))
            d.line(list(zip(xs.tolist(), ys.tolist())), fill=tuple(int(c) for c in col) + (al,),
                   width=max(1, int((2.6 if i == nl // 2 else 1.4) * s)), joint="curve")
    eg = lay_.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(3))
    egl = Image.new("RGBA", eg.size, sc.accent + (0,))
    egl.putalpha(eg.getchannel("A").point(lambda q: min(255, q * 3)))
    frame.alpha_composite(scale_alpha(egl.resize((W, H), Image.BILINEAR), eq_a))
    frame.alpha_composite(scale_alpha(lay_, eq_a))


def drop_card(sc, frame, card, cx, cy, q, t):
    """Thẻ hiện ra theo vòng sóng loang từ một giọt nước rơi giữa thẻ (q: 0..1). Mép vòng gợn sóng."""
    w, h = card.size
    s = sc.s
    if q <= 0:
        return
    Rmax = math.hypot(w, h) / 2 * 1.02
    R = Rmax * ease_out(q)
    if not hasattr(sc, "drop_grid") or sc.drop_grid[0] != (w, h):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        sc.drop_grid = ((w, h), np.hypot(xx - w / 2, yy - h / 2), np.arctan2(yy - h / 2, xx - w / 2))
    _, rr, th = sc.drop_grid
    wob = (1 - q) * 0.022 * w * np.sin(5 * th + t * 6) + (1 - q) * 0.01 * w * np.sin(11 * th - t * 9)
    edge = 10 * s
    m = np.clip((R + wob - rr) / edge, 0, 1)
    part = card.copy()
    part.putalpha(ImageChops.multiply(card.getchannel("A"), Image.fromarray((m * 255).astype(np.uint8), "L")))
    # khúc xạ nhẹ ở mép: vòng sáng
    ring = np.clip(1 - np.abs(rr - (R + wob)) / (14 * s), 0, 1) * (1 - q) ** 0.5
    ri = Image.new("RGBA", (w, h), (235, 255, 252, 0))
    ri.putalpha(Image.fromarray((ring * 200).astype(np.uint8), "L"))
    part.alpha_composite(ri)
    frame.alpha_composite(part, (int(cx - w / 2), int(cy - h / 2)))
    d = ImageDraw.Draw(frame)
    for j in range(3):  # vòng sóng loang ra ngoài thẻ
        rq = q * 1.25 - j * 0.12
        if rq <= 0:
            continue
        Rj = Rmax * 0.4 + Rmax * 0.9 * rq
        al = max(0.0, 1 - rq) ** 1.5
        if al > 0.02:
            d.ellipse([cx - Rj, cy - Rj, cx + Rj, cy + Rj], outline=sc.accent + (int(150 * al),),
                      width=max(1, int(2 * s)))
    if q < 0.18:  # chớp ở điểm giọt rơi
        a = 1 - q / 0.18
        r0 = 30 * s
        d.ellipse([cx - r0, cy - r0, cx + r0, cy + r0], fill=(255, 255, 255, int(120 * a)))


def drop_fall(sc, frame, cx, cy, u):
    """Giọt nước rơi từ trên xuống tâm thẻ (u: 0..1)."""
    s = sc.s
    y = -40 * s + (cy + 40 * s) * u * u
    d = ImageDraw.Draw(frame)
    r = 7 * s
    d.ellipse([cx - r, y - r * 1.5, cx + r, y + r], fill=(235, 255, 250, 230))
    d.line([(cx, y - r * 1.5), (cx, y - r * 1.5 - 60 * s * u)], fill=(235, 255, 250, 80), width=max(1, int(2 * s)))


def cl_ripple(sc, im, p, prog):
    """Chuyển cảnh gợn sóng nước: méo xuyên tâm theo sóng lan ra (prog 0→1), mạnh nhất giữa chừng (p)."""
    W, H = sc.W, sc.H
    w, h = W // 2, H // 2
    if not hasattr(sc, "rip_grid"):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        X, Y = xx - w / 2, yy - h / 2
        r = np.sqrt(X * X + Y * Y) + 1e-3
        sc.rip_grid = (xx, yy, X / r, Y / r, r / (h / 2))
    xx, yy, ux, uy, rn = sc.rip_grid
    src = np.asarray(im.resize((w, h), Image.BILINEAR), np.float32)
    front = 0.1 + 1.9 * prog
    wave = np.sin((rn - front) * 18) * np.exp(-((rn - front) / 0.35) ** 2)
    amp = 9 * p * (1 - 0.3 * p) * (h / 540)
    sx = np.clip(xx + ux * wave * amp, 0, w - 1).astype(np.int32)
    sy = np.clip(yy + uy * wave * amp, 0, h - 1).astype(np.int32)
    out = src[sy, sx]
    out = out + np.clip(wave, 0, 1)[..., None] * 26 * p * np.array([0.8, 1.0, 1.0])
    warped = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    return Image.blend(im, warped, min(1.0, p * 2.5))


RAIN_TONES = {  # bảng màu cho nền phố mưa: (trên, giữa, dưới), quầng chân trời, đèn + tỉ lệ, mưa xa, mưa gần, sương, đèn xe
    "amber": {"grad": ((9, 7, 11), (36, 21, 15), (16, 11, 10)), "haze": (46, 24, 9),
              "pal": [(255, 146, 52), (255, 188, 104), (255, 224, 180), (70, 196, 205), (255, 70, 58), (255, 120, 40)],
              "pw": [0.36, 0.2, 0.12, 0.1, 0.08, 0.14], "rain_far": (255, 214, 170), "rain_near": (255, 226, 190),
              "fog": (170, 120, 80), "beam": (255, 222, 175)},
    # đỏ thẫm: đèn neon đỏ/hồng, vài đèn trắng ấm và xanh lạnh làm điểm nhấn
    "crimson": {"grad": ((8, 5, 8), (34, 9, 13), (14, 6, 8)), "haze": (52, 10, 14),
                "pal": [(255, 52, 64), (255, 96, 110), (255, 170, 160), (255, 220, 205), (90, 150, 255), (200, 30, 60)],
                "pw": [0.34, 0.2, 0.12, 0.1, 0.08, 0.16], "rain_far": (255, 196, 200), "rain_near": (255, 214, 214),
                "fog": (160, 60, 70), "beam": (255, 210, 210)},
}


def amber_city_bg(W, H, seed, tone="amber"):
    """Nền phố đêm mưa tông hổ phách: đèn natri nhoè (bokeh có viền sáng), vài đèn xanh/đỏ,
    quầng sáng chân trời, mặt đường ướt phản chiếu thành vệt dọc."""
    rng = np.random.default_rng(seed)
    w, h = W // 2, H // 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = yy / h
    T = RAIN_TONES[tone]
    top, mid, bot = (np.array(c, np.float32) for c in T["grad"])
    g1 = np.clip(v / 0.62, 0, 1)[..., None]
    g2 = np.clip((v - 0.62) / 0.38, 0, 1)[..., None]
    arr = top + (mid - top) * g1
    arr = arr + (bot - mid) * g2
    haze = np.exp(-((v - 0.6) / 0.12) ** 2) * (0.7 + 0.3 * np.sin(xx / w * 5.3 + 1.2))
    arr += haze[..., None] * np.array(T["haze"], np.float32)
    acc = Image.new("RGB", (w, h), (0, 0, 0))
    pal, pw = T["pal"], T["pw"]
    ground = 0.72 * h
    for _ in range(60):
        r = int(rng.uniform(4, 26) * w / 960)
        x = rng.uniform(0, w)
        y = h * (0.62 - 0.4 * rng.beta(1.3, 2.4)) if rng.random() < 0.8 else h * rng.uniform(0.1, 0.7)
        col = pal[rng.choice(len(pal), p=pw)]
        a = rng.uniform(0.08, 0.34)
        dot = Image.new("RGB", (r * 4 + 4, r * 4 + 4), (0, 0, 0))
        dd = ImageDraw.Draw(dot)
        c0 = r * 2 + 2
        dd.ellipse([c0 - r, c0 - r, c0 + r, c0 + r], fill=tuple(int(c * a) for c in col),
                   outline=tuple(int(min(255, c * a * 1.6)) for c in col), width=max(1, r // 6))
        dot = dot.filter(ImageFilter.GaussianBlur(max(0.6, r * 0.18)))
        box = (int(x - c0), int(y - c0))
        reg = acc.crop((box[0], box[1], box[0] + dot.width, box[1] + dot.height))
        acc.paste(ImageChops.add(reg, dot), box)
        if y < ground:  # bóng đèn trên mặt đường ướt: vệt dọc mờ
            ry = int(r * rng.uniform(4, 8))
            st = Image.new("RGB", (r * 4, ry * 2 + 8), (0, 0, 0))
            ImageDraw.Draw(st).ellipse([r * 1.4, 4, r * 2.6, ry * 2 + 4], fill=tuple(int(c * a * 0.55) for c in col))
            st = st.filter(ImageFilter.GaussianBlur(r * 0.4))
            yb = int(2 * ground - y - ry * 0.4)
            reg = acc.crop((int(x - 2 * r), yb, int(x - 2 * r) + st.width, yb + st.height))
            acc.paste(ImageChops.add(reg, st), (int(x - 2 * r), yb))
    arr = np.asarray(acc, np.float32) + arr
    # mặt đường hơi tối + gợn ngang
    wet = np.clip((v - 0.72) / 0.28, 0, 1)
    arr *= (1 - 0.25 * wet * (0.6 + 0.4 * np.sin(yy * 0.9 + np.sin(xx * 0.05) * 2)))[..., None]
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
    return im.filter(ImageFilter.GaussianBlur(3))


def amber_build(sc, cfg, W, H, s, seed):
    """Lớp phủ cho đêm mưa hổ phách: mưa ấm, sương, giọt đọng, giọt trượt trên kính, đèn xe quét, quầng sau thẻ."""
    rng = np.random.default_rng(seed + 31)
    T = RAIN_TONES[getattr(sc, "tone", "amber")]
    sc.rain_far = rain_layer(W, H, 240, seed + 21, s, (25, 60), (22, 60), 1, T["rain_far"])
    sc.rain_near = rain_layer(W, H, 80, seed + 22, s, (70, 150), (36, 100), 2, T["rain_near"])
    sc.fog = fog_layer(W, H, seed + 23, T["fog"])
    sc.drops = glass_drops(W, H, cfg.get("drops", 200), seed + 24, s)
    # giọt trượt: thân giọt + vệt nước phía trên, trượt kiểu khựng-chạy
    sc.drips = []
    for i in range(cfg.get("drips", 9)):
        r = rng.uniform(4, 8) * s
        L = int(rng.uniform(90, 260) * s)
        tw = max(2, int(r * 0.9))
        tr = Image.new("RGBA", (tw * 3, L), (0, 0, 0, 0))
        ar = np.zeros((L, tw * 3), np.float32)
        xs = np.arange(tw * 3) - tw * 1.5
        prof = np.clip(1 - np.abs(xs) / (tw * 0.6), 0, 1)
        fade = np.linspace(0, 1, L) ** 1.6
        ar[:] = prof[None] * fade[:, None]
        tr.putalpha(Image.fromarray((ar * 70).astype(np.uint8), "L"))
        trd = ImageDraw.Draw(tr)
        for _ in range(int(L / (40 * s))):  # hạt nước sót lại trên vệt
            by = rng.uniform(0.1, 0.8) * L
            br = rng.uniform(0.8, 2.0) * s
            trd.ellipse([tw * 1.5 - br, by - br, tw * 1.5 + br, by + br], fill=(255, 240, 220, 120))
        rgb = Image.new("RGBA", tr.size, (220, 205, 190, 0))
        rgb.putalpha(tr.getchannel("A"))
        sz = int(r * 2.6 + 6)
        body = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
        bd = ImageDraw.Draw(body)
        c = sz / 2
        bd.ellipse([c - r, c - r * 1.15, c + r, c + r * 1.15], fill=(205, 190, 180, 60))
        bd.arc([c - r, c - r * 1.15, c + r, c + r * 1.15], 200, 340, fill=(10, 5, 0, 110), width=max(1, int(r * 0.35)))
        hr = max(1, r * 0.3)
        bd.ellipse([c + r * 0.15 - hr, c + r * 0.4 - hr, c + r * 0.15 + hr, c + r * 0.4 + hr], fill=(255, 250, 240, 200))
        body = body.filter(ImageFilter.GaussianBlur(max(0.5, r * 0.08)))
        sc.drips.append({"x": rng.uniform(0.03, 0.97) * W, "v": rng.uniform(70, 190) * s, "per": rng.uniform(7, 16),
                         "ph": rng.uniform(0, 20), "trail": rgb, "body": body, "wob": rng.uniform(0.3, 0.45)})
    # đèn xe quét qua: dải sáng chéo mềm
    bw, bh = int(W * 0.42), int(H * 1.5)
    xb = np.linspace(-1, 1, bw, dtype=np.float32)
    prof = np.exp(-(xb / 0.32) ** 2) + 0.35 * np.exp(-((xb - 0.45) / 0.12) ** 2)
    yb = np.linspace(0, 1, bh, dtype=np.float32)
    vprof = 0.55 + 0.45 * np.sin(np.pi * yb)
    al = np.clip(prof[None] * vprof[:, None], 0, 1)
    beam = Image.new("RGBA", (bw, bh), T["beam"] + (0,))
    beam.putalpha(Image.fromarray((al * 255).astype(np.uint8), "L"))
    sc.beam = beam.rotate(-16, resample=Image.BICUBIC, expand=True)
    # quầng đèn ấm sau thẻ (đập theo bass)
    R = int(sc.cs * 1.15)
    yy, xx = np.mgrid[0:2 * R, 0:2 * R].astype(np.float32)
    d = np.sqrt((xx - R) ** 2 + (yy - R) ** 2) / R
    halo = Image.new("RGBA", (2 * R, 2 * R), sc.accent + (0,))
    halo.putalpha(Image.fromarray((np.clip(1 - d, 0, 1) ** 2.2 * 255).astype(np.uint8), "L"))
    sc.halo = halo


def amber_sweeps(sc):
    """Mốc đèn xe quét: lúc vào drop + rải đều 10–17 s một lần (tính một lần)."""
    if hasattr(sc, "sweeps"):
        return sc.sweeps
    fps = sc.fps
    rng = np.random.default_rng(97)
    ts = [d / fps for d in (getattr(sc, "aux", None) or {}).get("drops", [])]
    t, t_end = getattr(sc, "k_first", 0) / fps + 6.0, sc.k_last / fps - 5.0
    while t < t_end:
        if all(abs(t - u) > 4 for u in ts):
            ts.append(t)
        t += rng.uniform(10, 17)
    sc.sweeps = sorted((u, rng.choice([-1, 1])) for u in ts)
    return sc.sweeps


def amber_render_back(sc, frame, t, k, b, inten):
    """Sương trôi + mưa 2 lớp (tông ấm)."""
    W, H, s = sc.W, sc.H, sc.s
    fx_ = int((t * 12 * s) % W)
    frame.alpha_composite(scale_alpha(sc.fog.crop((fx_, 0, fx_ + W, H)), 0.9))
    for layer, spd, a in ((sc.rain_far, 850, 0.5 + 0.3 * inten), (sc.rain_near, 1400, 0.45 + 0.5 * inten)):
        off = int((t * spd * s) % H)
        frame.alpha_composite(scale_alpha(layer.crop((0, H - off, W, 2 * H - off)), min(1.0, a)))


def amber_halo(sc, frame, cx, cy, scale, b, inten, a=1.0):
    """Quầng đèn hổ phách sau thẻ, sáng lên theo nhịp."""
    q = (0.22 + 0.5 * b * (0.4 + 0.6 * inten)) * a
    if q < 0.02:
        return
    hl = sc.halo
    if abs(scale - 1) > 0.01:
        hl = hl.resize((int(hl.width * scale), int(hl.height * scale)), Image.BILINEAR)
    frame.alpha_composite(scale_alpha(hl, min(1.0, q)), (int(cx - hl.width / 2), int(cy - hl.height / 2)))


def amber_render_front(sc, frame, t):
    """Lớp kính phía trước: đèn xe quét qua, giọt đọng (lấp lánh khi đèn quét), giọt trượt."""
    W, H, s = sc.W, sc.H, sc.s
    lit = 0.0
    for t0, dr in amber_sweeps(sc):
        u = (t - t0) / 2.4
        if 0 <= u <= 1:
            e = math.sin(math.pi * u) ** 1.5
            lit = max(lit, e)
            bm = sc.beam
            x = (-0.35 + 1.7 * ease_io(u)) * W
            if dr < 0:
                x = W - x
            frame.alpha_composite(scale_alpha(bm, 0.2 * e), (int(x - bm.width / 2), int(H / 2 - bm.height / 2)))
    frame.alpha_composite(scale_alpha(sc.drops, min(1.0, 0.65 + 0.35 * lit)))
    for dp in sc.drips:
        tt = (t + dp["ph"]) % dp["per"]
        w2 = 2 * math.pi * 0.7
        y = dp["v"] * (tt + dp["wob"] * math.sin(w2 * tt) / w2 * 1.0) - 80 * s  # khựng rồi chạy, không đi lùi
        if y > H + 40 * s:
            continue
        tr, bd = dp["trail"], dp["body"]
        x = dp["x"] + 3 * s * math.sin(y / (60 * s))
        frame.alpha_composite(tr, (int(x - tr.width / 2), int(y - tr.height)))
        frame.alpha_composite(bd, (int(x - bd.width / 2), int(y - bd.height / 2)))


def frame_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng nhạc khung: vạch sáng toả ra từ cả 4 cạnh thẻ, trầm ở giữa mỗi cạnh, có chấm đỉnh rơi chậm."""
    W, H, s = sc.W, sc.H, sc.s
    half = sc.cs * scale / 2
    n = 30
    gap = 9 * s
    if lay == 0:
        room = {"l": min(170 * s, cx - half - 30 * s), "r": min(95 * s, sc.text_x - (cx + half) - 35 * s),
                "t": min(140 * s, cy - half - 25 * s), "b": min(140 * s, H - (cy + half) - 25 * s)}
    else:
        room = {"l": 470 * s, "r": 470 * s, "t": min(150 * s, cy - half - 25 * s), "b": min(150 * s, H - (cy + half) - 25 * s)}
    bk = np.asarray(bars[k], np.float32)
    nb = len(bk)
    hist = np.asarray(bars[max(0, k - 16):k + 1], np.float32)
    peak = (hist ** 1.3 * np.linspace(0.5, 1.0, len(hist))[:, None]).max(0)
    lay_ = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay_)
    acc = np.array(sc.accent, np.float32)
    edge = 2 * half
    step = edge / n
    th = max(2.0, step * 0.3)
    gain = 0.5 + 0.5 * inten
    for side in ("t", "b", "l", "r"):
        L = room[side]
        if L < 12 * s:
            continue
        for i in range(n):
            pos = -half + (i + 0.5) * step
            idx = min(nb - 1, int(abs(i - (n - 1) / 2) / (n / 2) * (nb - 1) * 0.85))
            if side in ("l", "r"):
                idx = min(nb - 1, idx + 1)
            v = float(bk[idx]) ** 1.3 * gain
            ln = 4 * s + v * L
            pk = 4 * s + float(peak[idx]) * gain * L
            u = min(1.0, v)
            col = tuple(int(q) for q in acc + (255 - acc) * u * 0.6) + (int(120 + 110 * u),)
            if side == "t":
                x, y0 = cx + pos, cy - half - gap
                d.rectangle([x - th / 2, y0 - ln, x + th / 2, y0], fill=col)
                d.rectangle([x - th / 2, y0 - pk - 2 * s, x + th / 2, y0 - pk], fill=(255, 245, 230, 210))
            elif side == "b":
                x, y0 = cx + pos, cy + half + gap
                d.rectangle([x - th / 2, y0, x + th / 2, y0 + ln], fill=col)
                d.rectangle([x - th / 2, y0 + pk, x + th / 2, y0 + pk + 2 * s], fill=(255, 245, 230, 210))
            elif side == "l":
                y, x0 = cy + pos, cx - half - gap
                d.rectangle([x0 - ln, y - th / 2, x0, y + th / 2], fill=col)
                d.rectangle([x0 - pk - 2 * s, y - th / 2, x0 - pk, y + th / 2], fill=(255, 245, 230, 210))
            else:
                y, x0 = cy + pos, cx + half + gap
                d.rectangle([x0, y - th / 2, x0 + ln, y + th / 2], fill=col)
                d.rectangle([x0 + pk, y - th / 2, x0 + pk + 2 * s, y + th / 2], fill=(255, 245, 230, 210))
    eg = lay_.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(3))
    egl = Image.new("RGBA", eg.size, sc.accent + (0,))
    egl.putalpha(eg.getchannel("A").point(lambda q: min(255, int(q * 1.6))))
    frame.alpha_composite(scale_alpha(egl.resize((W, H), Image.BILINEAR), eq_a))
    frame.alpha_composite(scale_alpha(lay_, eq_a))


def wipe_card(sc, frame, card, cx, cy, r, fog_a, clear_a=1.0):
    """Thẻ sau lớp kính mờ hơi nước; một vệt lau ngoằn ngoèo (r: 0..1) làm lộ thẻ rõ.
    fog_a: độ đậm lớp kính mờ, clear_a: độ hiện phần đã lau."""
    w, h = card.size
    s = sc.s
    key = id(card)
    cache = sc.__dict__.setdefault("fog_cards", {})
    if key not in cache:
        fg = card.filter(ImageFilter.GaussianBlur(16 * s))
        rgb = Image.blend(fg.convert("RGB"), Image.new("RGB", card.size, (196, 170, 148)), 0.5)
        fc = rgb.convert("RGBA")
        fc.putalpha(card.getchannel("A").point(lambda v: v * 235 // 255))
        # hạt nước li ti trên kính mờ
        rng = np.random.default_rng(5)
        dd = ImageDraw.Draw(fc)
        for _ in range(int(260 * s)):
            x, y, rr = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.8, 2.6) * s
            dd.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(235, 220, 205, 150))
        cache[key] = fc
    if not hasattr(sc, "wipe_path"):  # đường lau: 4 lượt ngang qua lại, hơi cong
        pts = []
        for j in range(4):
            yb = (0.14 + 0.24 * j)
            xs = np.linspace(-0.05, 1.05, 60)
            if j % 2:
                xs = xs[::-1]
            for x in xs:
                pts.append((x, yb + 0.05 * math.sin(x * 5.2 + j)))
        sc.wipe_path = pts
    fog = cache[key]
    if fog_a > 0.01:
        frame.alpha_composite(scale_alpha(fog, min(1.0, fog_a)), (int(cx - w / 2), int(cy - h / 2)))
    if r <= 0 or clear_a <= 0.01:
        return
    sw, sh = w // 3, h // 3
    m = Image.new("L", (sw, sh), 0)
    md = ImageDraw.Draw(m)
    if r >= 1:
        m.paste(255, (0, 0, sw, sh))
    else:
        npts = max(2, int(len(sc.wipe_path) * r))
        P = [(x * sw, y * sh) for x, y in sc.wipe_path[:npts]]
        md.line(P, fill=255, width=int(sh * 0.3), joint="curve")
        rr = sh * 0.15
        for x, y in (P[0], P[-1]):
            md.ellipse([x - rr, y - rr, x + rr, y + rr], fill=255)
    m = m.filter(ImageFilter.GaussianBlur(3)).resize((w, h), Image.BILINEAR)
    clear = card.copy()
    a = ImageChops.multiply(card.getchannel("A"), m)
    if clear_a < 1:
        a = a.point(lambda v: int(v * clear_a))
    clear.putalpha(a)
    frame.alpha_composite(clear, (int(cx - w / 2), int(cy - h / 2)))


def cl_whip(sc, im, p, dr):
    """Chuyển cảnh lia máy: nhoè chuyển động ngang mạnh dần rồi giảm, hơi loé sáng."""
    W, H = sc.W, sc.H
    w, h = W // 2, H // 2
    src = np.asarray(im.resize((w, h), Image.BILINEAR), np.float32)
    mx = int(70 * p * h / 540) + 1
    pad = np.pad(src, ((0, 0), (mx * 2, mx * 2), (0, 0)), mode="edge")
    off = int(dr * 40 * p * h / 540)
    acc = np.zeros_like(src)
    taps = 12
    for i in range(taps):
        dx = int((i / (taps - 1) - 0.5) * 2 * mx) + off
        acc += pad[:, mx * 2 + dx:mx * 2 + dx + w]
    out = acc / taps * (1 + 0.18 * p) + 10 * p
    sm = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    return Image.blend(im, sm, min(1.0, p * 2.2))


def cl_punch(sc, im, a, k):
    """Giật ảnh theo kick: zoom dồn nhanh + hẫng nhẹ xuống, tách kênh màu, bóng mờ."""
    if a < 0.04:
        return im
    W, H, s = sc.W, sc.H, sc.s
    z = 1 + 0.045 * a
    dy = 9 * s * a

    def zoom(ch, zz):
        cw, chh = W / zz, H / zz
        x0, y0 = (W - cw) / 2, (H - chh) / 2 - dy
        return ch.transform((W, H), Image.EXTENT, (x0, y0, x0 + cw, y0 + chh), Image.BILINEAR)

    r, g, b = im.split()
    ca = 0.006 * a
    out = Image.merge("RGB", (zoom(r, z * (1 + ca)), zoom(g, z), zoom(b, z * (1 - ca))))
    if a > 0.25:  # bóng mờ của khung trước cú giật
        out = Image.blend(out, im, 0.18 * a)
    return out.point(lambda v: min(255, int(v * (1 + 0.06 * a))))


def ink_wash_bg(W, H, seed, tone="crimson"):
    """Nền giấy tối loang màu nước: chuyển màu đen đỏ, vân giấy, vài vệt màu nước lớn có mép đậm (như mực khô)."""
    rng = np.random.default_rng(seed)
    w, h = W // 2, H // 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    T = RAIN_TONES.get(tone, RAIN_TONES["crimson"])
    top, mid, bot = (np.array(c, np.float32) for c in T["grad"])
    v = yy / h
    arr = top + (mid - top) * np.clip(v / 0.55, 0, 1)[..., None]
    arr = arr + (bot - mid) * np.clip((v - 0.55) / 0.45, 0, 1)[..., None]
    for _ in range(7):  # vệt màu nước: thân nhạt, mép đậm hơn
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        R = rng.uniform(0.12, 0.32) * w
        ang = np.arctan2(yy - cy, xx - cx)
        wob = 1 + 0.18 * np.sin(3 * ang + rng.uniform(0, 6)) + 0.1 * np.sin(7 * ang + rng.uniform(0, 6))
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (R * wob)
        body = np.clip(1 - d, 0, 1) ** 0.6 * 0.45
        rim = np.exp(-((d - 0.97) / 0.09) ** 2) * 0.1
        col = np.array(T["pal"][rng.integers(0, 3)], np.float32) * rng.uniform(0.12, 0.22)
        arr += (body + rim)[..., None] * col
    g = rng.normal(0, 1, (h, w)).astype(np.float32)  # vân giấy
    g = np.asarray(Image.fromarray(np.clip(g * 40 + 128, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8)),
                   np.float32) / 128 - 1
    arr *= (1 + 0.06 * g)[..., None]
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
    return im.filter(ImageFilter.GaussianBlur(1.5))


def ink_splat(R, seed, col):
    """Vết mực/màu nước bắn: khối loang méo, mép đậm, vài giọt văng quanh, vệt chảy. RGBA cỡ 2R."""
    rng = np.random.default_rng(seed)
    S = 2 * R
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    ang = np.arctan2(yy - R, xx - R)
    wob = 1 + sum(rng.uniform(0.05, 0.16) * np.sin(f * ang + rng.uniform(0, 6)) for f in (3, 5, 8, 13))
    d = np.sqrt((xx - R) ** 2 + (yy - R) ** 2) / (R * 0.55 * wob)
    a = np.clip(1 - d, 0, 1) ** 0.35 * 0.55 + np.exp(-((d - 0.96) / 0.06) ** 2) * 0.5 * (d < 1.05)
    for _ in range(rng.integers(10, 22)):  # giọt văng
        th, rr = rng.uniform(0, 2 * math.pi), rng.uniform(0.62, 0.95) * R
        gx, gy, gr = R + rr * math.cos(th), R + rr * math.sin(th), rng.uniform(0.012, 0.05) * R
        a = np.maximum(a, np.clip(1 - np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2) / gr, 0, 1) ** 0.5 * 0.8)
    for _ in range(rng.integers(3, 7)):  # tia mảnh toả ra
        th = rng.uniform(0, 2 * math.pi)
        L = rng.uniform(0.6, 0.95)
        px, py = xx - R, yy - R
        along = px * math.cos(th) + py * math.sin(th)
        across = -px * math.sin(th) + py * math.cos(th)
        ray = np.exp(-(across / (R * 0.012 * (1.2 - along / R))) ** 2) * ((along > R * 0.4) & (along < R * L))
        a = np.maximum(a, ray * 0.6)
    img = Image.new("RGBA", (S, S), col + (0,))
    img.putalpha(Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(R * 0.006 + 0.5)))
    return img


def ink_build(sc, cfg, W, H, s, seed):
    """Không mưa: mây mực trôi chậm, bụi màu lơ lửng, vết mực loang theo phách, quầng sau thẻ, nét cọ cho intro."""
    rng = np.random.default_rng(seed + 71)
    a_ = np.array(sc.accent, np.float32)
    m = sc.margin
    sc.ink = [fog_layer(W, H, seed + 72, tuple(int(c * 0.55) for c in a_)),
              fog_layer(W, H, seed + 73, (150, 70, 85))]
    sc.dust_big = particles(W, H, 40, seed + 74, tuple(int(min(255, c * 1.1)) for c in a_), sizes=(5, 8, 12), probs=(.5, .3, .2))
    sc.dust_small = particles(W, H, 90, seed + 75, (255, 200, 205), sizes=(2, 3), probs=(.6, .4))
    sc.splats = [ink_splat(int(rng.uniform(260, 380) * s), seed + 80 + i,
                           tuple(int(min(255, c * f)) for c in a_)) for i, f in enumerate((0.9, 0.75, 1.0, 0.6, 0.85, 0.7))]
    R = int(sc.cs * 1.15)
    yy, xx = np.mgrid[0:2 * R, 0:2 * R].astype(np.float32)
    d = np.sqrt((xx - R) ** 2 + (yy - R) ** 2) / R
    halo = Image.new("RGBA", (2 * R, 2 * R), sc.accent + (0,))
    halo.putalpha(Image.fromarray((np.clip(1 - d, 0, 1) ** 2.2 * 255).astype(np.uint8), "L"))
    sc.halo = halo
    # vân cọ khô (dải ngang lốm đốm) cho sóng nét cọ
    tw = W * 2
    g = rng.random((18, tw // 60)).astype(np.float32)
    tex = Image.fromarray((g * 255).astype(np.uint8)).resize((tw, 18), Image.BICUBIC).resize((tw, int(200 * s)), Image.BICUBIC)
    sc.brush_tex = np.clip(0.55 + (np.asarray(tex, np.float32) / 255 - 0.5) * 1.1, 0.3, 1.0)
    # nhiễu cho mép nét cọ / tan màu
    cs3 = max(8, sc.cs // 3)
    nz = rng.random((cs3 // 10 + 2, cs3 // 10 + 2)).astype(np.float32)
    nz = np.asarray(Image.fromarray((nz * 255).astype(np.uint8)).resize((cs3, cs3), Image.BICUBIC), np.float32) / 255
    fine = rng.random((cs3, cs3)).astype(np.float32)
    sc.ink_noise = nz * 0.9 + fine * 0.1
    sc.paint_strokes = []
    for i in range(7):  # 7 nét cọ chéo phủ kín thẻ, nét sau đè nét trước
        y0 = -0.05 + i * 0.17
        sl = rng.uniform(-0.12, 0.12)
        sc.paint_strokes.append(((-0.1, y0 + sl), (1.1, y0 - sl + rng.uniform(-0.05, 0.05)), rng.uniform(0.2, 0.26)))
    big = max(8, W // 4)
    nzt = rng.random((H // 40 + 2, W // 40 + 2)).astype(np.float32)
    sc.bleed_noise = np.asarray(Image.fromarray((nzt * 255).astype(np.uint8)).resize((big, H // 4), Image.BICUBIC),
                                np.float32) / 255


def ink_blooms(sc, pulse):
    """Mốc vết mực loang: các phách mạnh, cách nhau ≥ 0.45 s (tính một lần)."""
    if hasattr(sc, "blooms"):
        return sc.blooms
    fps = sc.fps
    rng = np.random.default_rng(123)
    out, last = [], -10 ** 9
    for k in range(1, len(pulse)):
        if pulse[k] >= 0.99 and pulse[k - 1] < 0.99 and k - last > 0.45 * fps and intensity(sc, k) > 0.45:
            out.append((k, int(rng.integers(0, len(sc.splats))), rng.uniform(0.08, 0.92), rng.uniform(0.12, 0.88),
                        rng.uniform(0, 360)))
            last = k
    sc.blooms = out
    return out


def ink_render_back(sc, frame, t, k, b, inten, pulse, hi):
    W, H, s, m = sc.W, sc.H, sc.s, sc.margin
    lift = 0.35 + 0.65 * min(1.0, 0.5 * b * inten + 0.3)
    for i, sm in enumerate(sc.ink):  # mây mực mềm trôi ngang ngược chiều
        fx = int((t * (9 + 5 * i) * s * (1 if i == 0 else -1)) % W)
        frame.alpha_composite(scale_alpha(sm.crop((fx, 0, fx + W, H)), min(1.0, (1.0 if i == 0 else 0.7) * lift)))
    for k0, idx, fx, fy, rot in ink_blooms(sc, pulse):  # vết mực loang theo phách
        u = (k - k0) / sc.fps
        if u < 0 or u > 1.8:
            continue
        g = ease_out(u / 0.5)
        al = (1 - ease_io((u - 0.25) / 1.55)) * 0.55
        spr = sc.splats[idx]
        sz = max(8, int(spr.width * (0.55 + 0.45 * g)))
        im = spr.resize((sz, sz), Image.BILINEAR).rotate(rot)
        x, y = int(fx * W - sz / 2), int(fy * H - sz / 2)
        frame.alpha_composite(scale_alpha(im, al), (max(0, x), max(0, y)), (max(0, -x), max(0, -y)))
    for layer, spd, a in ((sc.dust_big, 10, 0.35 + 0.25 * min(1.0, hi)), (sc.dust_small, 18, 0.45 + 0.2 * b)):
        off = int((t * spd * s) % H)
        frame.alpha_composite(scale_alpha(layer.crop((0, H - off, W, 2 * H - off)), a))


def brush_eq(sc, frame, bars, k, lay, inten, eq_a):
    """Sóng nét cọ: một dải mực ngang chạy hết bề ngang đáy khung, dày mỏng theo phổ (trầm giữa, cao ra mép),
    vân cọ khô trôi ngang, sống sáng mảnh ở giữa, có quầng."""
    W, H, s = sc.W, sc.H, sc.s
    nb = len(bars[k])
    t = k / sc.fps
    n = 241
    xs = np.linspace(0, W, n, dtype=np.float32)
    dd = np.abs(xs - W / 2) / (W / 2)
    bk = np.asarray(bars[k], np.float32) * (1 + 1.0 * np.arange(nb) / nb)
    v = np.clip(np.interp(dd * (nb - 1), np.arange(nb), bk), 0, 1.2)
    v = np.convolve(np.pad(v, 5, mode="edge"), np.ones(11) / 11, mode="valid")
    amp = (95 if lay == 1 else 58) * s * (0.6 + 0.4 * inten)
    base = H - (78 if lay == 1 else 62) * s
    taper = np.clip(np.minimum(xs, W - xs) / (W * 0.06), 0, 1)
    up = (4 * s + v ** 1.2 * amp) * taper
    dn = up * 0.45
    wav = 6 * s * np.sin(xs / W * 9 + t * 1.3)
    hgt = int(amp * 1.6 + 40 * s)
    top = int(base - amp * 1.2 - 20 * s)
    yy = np.arange(hgt, dtype=np.float32)[:, None] + top
    yi = np.interp(np.arange(W), xs, base + wav)
    ui = np.interp(np.arange(W), xs, up)
    di = np.interp(np.arange(W), xs, dn)
    inside = np.clip(np.minimum(yy - (yi - ui), (yi + di) - yy) / (2.5 * s), 0, 1)
    tex = sc.brush_tex
    sh = int((t * 120 * s) % (tex.shape[1] - W))
    ty = np.clip(((yy - (yi - ui)) / np.maximum(ui + di, 1)) * (tex.shape[0] - 1), 0, tex.shape[0] - 1).astype(int)
    tx = np.arange(W)[None, :] + sh
    dry = tex[ty, np.broadcast_to(tx, ty.shape)]
    a = inside * dry
    core = np.exp(-((yy - yi) / (1.6 * s)) ** 2) * np.clip(ui / (10 * s), 0, 1)
    acc = np.array(sc.accent, np.float32)
    rgb = acc[None, None] * (0.75 + 0.25 * dry[..., None]) + (255 - acc)[None, None] * core[..., None] * 0.85
    al = np.clip(a * 210 + core * 240, 0, 255) * eq_a
    lay_ = Image.fromarray(np.concatenate([np.clip(rgb, 0, 255), al[..., None]], -1).astype(np.uint8), "RGBA")
    g = lay_.resize((W // 4, max(1, hgt // 4)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(3))
    gl = Image.new("RGBA", g.size, sc.accent + (0,))
    gl.putalpha(g.getchannel("A").point(lambda q: min(255, int(q * 1.6))))
    frame.alpha_composite(gl.resize(lay_.size, Image.BILINEAR), (0, max(0, top)), (0, max(0, -top)))
    frame.alpha_composite(lay_, (0, max(0, top)), (0, max(0, -top)))


def paint_card(sc, frame, card, cx, cy, r, t, out=False):
    """Intro: thẻ được quét lên bằng 7 nét cọ (màu nhấn đi trước, ảnh hiện sau, mép nét lởm chởm).
    Outro (out=True): thẻ tan thành màu nước theo nhiễu, mép tan ánh màu nhấn."""
    w, h = card.size
    s = sc.s
    nz = sc.ink_noise
    n3 = nz.shape[0]
    if out:
        thr = r * 1.15 - 0.1  # r: 1 → 0
        keep = np.clip((thr - nz) / 0.05, 0, 1)
        edge = np.exp(-((nz - thr) / 0.05) ** 2)
        m = Image.fromarray((keep * 255).astype(np.uint8), "L").resize((w, h), Image.BILINEAR)
        e = Image.fromarray((edge * 220 * min(1.0, r * 3)).astype(np.uint8), "L").resize((w, h), Image.BILINEAR)
        part = card.copy()
        part.putalpha(ImageChops.multiply(card.getchannel("A"), m))
        rim = Image.new("RGBA", (w, h), sc.accent + (0,))
        rim.putalpha(ImageChops.multiply(card.getchannel("A"), e))
        frame.alpha_composite(rim.filter(ImageFilter.GaussianBlur(3 * s)), (int(cx - w / 2), int(cy - h / 2)))
        frame.alpha_composite(part, (int(cx - w / 2), int(cy - h / 2)))
        return

    def mask_at(q):
        mk = Image.new("L", (n3, n3), 0)
        d = ImageDraw.Draw(mk)
        N = len(sc.paint_strokes)
        for i, ((x0, y0), (x1, y1), wd) in enumerate(sc.paint_strokes):
            pi = min(1.0, max(0.0, (q - i / N * 0.75) / 0.28))
            if pi <= 0:
                continue
            xe, ye = x0 + (x1 - x0) * pi, y0 + (y1 - y0) * pi
            d.line([(x0 * n3, y0 * n3), (xe * n3, ye * n3)], fill=255, width=max(2, int(wd * n3)))
            rr = wd * n3 / 2
            d.ellipse([xe * n3 - rr, ye * n3 - rr, xe * n3 + rr, ye * n3 + rr], fill=255)
        a = np.asarray(mk.filter(ImageFilter.GaussianBlur(2)), np.float32) / 255
        a = np.clip((a - 0.5 + 0.45 * (nz - 0.5)) * 5 + 0.5, 0, 1)  # mép lởm chởm như lông cọ
        return Image.fromarray((a * 255).astype(np.uint8), "L").resize((w, h), Image.BILINEAR)

    lead = mask_at(r + 0.045)
    m = mask_at(r) if r < 1 else Image.new("L", (w, h), 255)
    if not hasattr(sc, "paint_tex"):  # lớp sơn đỏ thẫm có vân lông cọ (không phẳng màu)
        nzr = Image.fromarray((nz * 255).astype(np.uint8), "L").resize((w, h), Image.BICUBIC)
        stre = Image.fromarray((np.random.default_rng(3).random((h // 6 + 1, 8)) * 255).astype(np.uint8), "L").resize((w, h), Image.BICUBIC)
        lum = ImageChops.add(nzr.point(lambda v: v // 2), stre.point(lambda v: v // 2))
        acc = np.array(sc.accent, np.float32)
        L = np.asarray(lum, np.float32)[..., None] / 255
        rgb = acc * (0.35 + 0.5 * L)
        sc.paint_tex = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).convert("RGBA")
    paint = sc.paint_tex.copy()
    paint.putalpha(ImageChops.multiply(card.getchannel("A"), lead.point(lambda v: v * 235 // 255)))
    frame.alpha_composite(paint, (int(cx - w / 2), int(cy - h / 2)))
    part = card.copy()
    part.putalpha(ImageChops.multiply(card.getchannel("A"), m))
    frame.alpha_composite(part, (int(cx - w / 2), int(cy - h / 2)))


def cl_inkbleed(sc, im, p):
    """Chuyển cảnh mực loang: mảng mực đậm lan theo nhiễu từ mép vào, lớn nhất ở mốc đổi bố cục, viền ánh màu nhấn."""
    W, H = sc.W, sc.H
    nz = sc.bleed_noise
    h, w = nz.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    edge = np.minimum(np.minimum(xx, w - 1 - xx) / w, np.minimum(yy, h - 1 - yy) / h) * 2.2
    f = nz * 0.55 + edge * 0.45
    thr = p * 0.78
    cov = np.clip((thr - f) / 0.04, 0, 1)
    rim = np.exp(-((f - thr) / 0.025) ** 2) * (p > 0.02)
    acc = np.array(sc.accent, np.float32)
    rgb = np.array([12, 3, 6], np.float32)[None, None] * cov[..., None] + acc[None, None] * rim[..., None]
    a = np.clip(cov * 0.92 + rim * 0.8, 0, 1)
    ov = Image.fromarray(np.concatenate([np.clip(rgb, 0, 255), (a * 255)[..., None]], -1).astype(np.uint8), "RGBA")
    ov = ov.resize((W, H), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2))
    out = im.convert("RGBA")
    out.alpha_composite(ov)
    return out.convert("RGB")


def ember_film_bg(W, H, seed):
    """Nền phim ấm: xanh rêu đen (như ảnh phim Kodak đêm), góc trên phải ửng lửa, đèn nhoè bokeh cam/xanh, hạt phim."""
    rng = np.random.default_rng(seed)
    w, h = W // 2, H // 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    top, bot = np.array((16, 32, 32), np.float32), np.array((6, 12, 12), np.float32)
    arr = top + (bot - top) * v[..., None]
    warm = np.exp(-((u - 0.82) ** 2 / 0.09 + (v - 0.12) ** 2 / 0.06))
    arr += warm[..., None] * np.array((70, 34, 10), np.float32)
    cool = np.exp(-((u - 0.1) ** 2 / 0.06 + (v - 0.55) ** 2 / 0.12))
    arr += cool[..., None] * np.array((8, 30, 30), np.float32)
    bok = np.zeros((h, w, 3), np.float32)
    pal_w = ((255, 140, 50), (255, 185, 100), (240, 110, 40))
    pal_c = ((80, 160, 150), (120, 190, 170))
    for i in range(34):
        warm_one = i % 3 != 0
        if warm_one:
            cx, cy = rng.normal(0.72, 0.18) * w, rng.normal(0.25, 0.18) * h
            col = np.array(pal_w[rng.integers(0, 3)], np.float32)
        else:
            cx, cy = rng.uniform(0, 0.45) * w, rng.uniform(0.2, 0.9) * h
            col = np.array(pal_c[rng.integers(0, 2)], np.float32)
        R = rng.uniform(0.015, 0.06) * w
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / R
        disc = np.clip((1 - d) / 0.12, 0, 1) * (0.75 + 0.25 * np.clip(d, 0, 1) ** 4)  # đĩa bokeh, viền sáng hơn
        bok += disc[..., None] * col * rng.uniform(0.06, 0.18)
    bok = np.asarray(Image.fromarray(np.clip(bok, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.5)), np.float32)
    arr += bok
    g = rng.normal(0, 1, (h, w)).astype(np.float32)  # hạt phim
    arr *= (1 + 0.05 * g)[..., None]
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
    return im.filter(ImageFilter.GaussianBlur(1.2))


def ember_build(sc, cfg, W, H, s, seed):
    """Khói ấm trôi, tàn lửa bay lên, vệt lửa (light leak) loé theo phách, quầng sau thẻ, trường cháy cho intro/outro."""
    rng = np.random.default_rng(seed + 91)
    a_ = np.array(sc.accent, np.float32)
    sc.smoke = [fog_layer(W, H, seed + 92, (70, 110, 100)), fog_layer(W, H, seed + 93, tuple(int(c * 0.5) for c in a_))]
    sc.em_spr = wk_spark_sprites(s, sc.accent)
    sc.embers = []
    for i in range(cfg.get("embers", 60)):
        z = rng.uniform(0.35, 1.2)
        sc.embers.append({"x": rng.uniform(0, W), "y": rng.uniform(0, H), "vy": rng.uniform(25, 80) * z * s,
                          "amp": rng.uniform(15, 70) * s, "f": rng.uniform(0.04, 0.2), "ph": rng.uniform(0, 6.3),
                          "fl": rng.uniform(1.2, 4), "sz": min(3, int(z * 2.8)), "z": z})
    # vệt lửa: quầng cam lớn mềm (nửa độ phân giải), đặt ở mép/góc khi có phách mạnh
    R = int(W * 0.32)
    yy, xx = np.mgrid[0:R, 0:R].astype(np.float32) - R / 2
    d = np.sqrt(xx ** 2 + (yy * 1.25) ** 2) / (R / 2)
    a = np.clip(1 - d, 0, 1) ** 1.8
    rgb = np.array((255, 120, 40), np.float32) * (1 - a[..., None] * 0.4) + np.array((255, 225, 170), np.float32) * a[..., None] * 0.4
    sc.leak_spr = Image.fromarray(np.concatenate([np.clip(rgb, 0, 255), (a * 200)[..., None]], -1).astype(np.uint8), "RGBA")
    Rh = int(sc.cs * 1.15)
    yy, xx = np.mgrid[0:2 * Rh, 0:2 * Rh].astype(np.float32)
    d = np.sqrt((xx - Rh) ** 2 + (yy - Rh) ** 2) / Rh
    halo = Image.new("RGBA", (2 * Rh, 2 * Rh), sc.accent + (0,))
    halo.putalpha(Image.fromarray((np.clip(1 - d, 0, 1) ** 2.2 * 255).astype(np.uint8), "L"))
    sc.halo = halo
    # trường cháy: lan từ góc dưới trái + nhiễu, dùng cho intro (cháy lộ ra) và outro (cháy mất)
    n = max(16, sc.cs // 3)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    rad = np.sqrt((xx - 0.18) ** 2 + (yy - 0.85) ** 2) / 1.2
    nz = rng.random((n // 12 + 2, n // 12 + 2)).astype(np.float32)
    nz = np.asarray(Image.fromarray((nz * 255).astype(np.uint8)).resize((n, n), Image.BICUBIC), np.float32) / 255
    fine = rng.random((n // 4 + 2, n // 4 + 2)).astype(np.float32)
    fine = np.asarray(Image.fromarray((fine * 255).astype(np.uint8)).resize((n, n), Image.BICUBIC), np.float32) / 255
    f = rad * 0.8 + nz * 0.16 + fine * 0.04
    sc.burn_field = (f - f.min()) / (f.max() - f.min())
    sc.dot_hist = {}


def ember_leaks(sc, pulse):
    """Mốc vệt lửa: phách mạnh ở đoạn có độ căng, cách nhau ≥ 0.9 s."""
    if hasattr(sc, "leaks"):
        return sc.leaks
    fps = sc.fps
    rng = np.random.default_rng(321)
    spots = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.0), (0.85, 0.1), (0.1, 0.5))
    out, last = [], -10 ** 9
    for k in range(1, len(pulse)):
        if pulse[k] >= 0.99 and pulse[k - 1] < 0.99 and k - last > 0.9 * fps and intensity(sc, k) > 0.4:
            out.append((k, spots[int(rng.integers(0, len(spots)))], rng.uniform(0.8, 1.3)))
            last = k
    sc.leaks = out
    return out


def ember_render_back(sc, frame, t, k, b, inten, pulse, hi):
    W, H, s = sc.W, sc.H, sc.s
    lift = 0.4 + 0.6 * min(1.0, 0.5 * b * inten + 0.3)
    for i, sm in enumerate(sc.smoke):  # khói trôi chậm ngược chiều
        fx = int((t * (7 + 5 * i) * s * (1 if i == 0 else -1)) % W)
        frame.alpha_composite(scale_alpha(sm.crop((fx, 0, fx + W, H)), min(1.0, (0.9 if i == 0 else 0.6) * lift)))
    lay = Image.new("RGBA", (W // 2, H // 2), (0, 0, 0, 0))
    for k0, (px, py), sz in ember_leaks(sc, pulse):  # vệt lửa loé theo phách
        u = (k - k0) / sc.fps
        if u < -0.05 or u > 1.6:
            continue
        al = min(1.0, max(0.0, u + 0.05) / 0.12) * (1 - ease_io((u - 0.1) / 1.5)) * 0.85
        spr = sc.leak_spr
        if abs(sz - 1) > 0.02:
            spr = spr.resize((int(spr.width * sz), int(spr.height * sz)), Image.BILINEAR)
        x, y = int(px * W / 2 - spr.width / 2), int(py * H / 2 - spr.height / 2)
        lay.alpha_composite(scale_alpha(spr, al), (max(0, x), max(0, y)), (max(0, -x), max(0, -y)))
    frame.alpha_composite(lay.resize((W, H), Image.BILINEAR))
    M = int(40 * s)
    for em in sc.embers:  # tàn lửa bay lên, chập chờn
        y = H + M - ((em["y"] + em["vy"] * t) % (H + 2 * M))
        x = (em["x"] + em["amp"] * math.sin(2 * math.pi * em["f"] * t + em["ph"])) % (W + 2 * M) - M
        fl = 0.55 + 0.45 * math.sin(2 * math.pi * em["fl"] * t + em["ph"] * 3)
        life = min(1.0, (H + M - y) / (H * 0.2)) * min(1.0, (y + M) / (H * 0.4))
        a = fl * life * (0.45 + 0.4 * min(1.0, hi * 1.2) + 0.15 * b)
        if a < 0.05:
            continue
        spr = sc.em_spr[em["sz"]]
        px_, py_ = int(x - spr.width / 2), int(y - spr.height / 2)
        if 0 <= px_ <= W - spr.width and 0 <= py_ <= H - spr.height:
            frame.alpha_composite(scale_alpha(spr, min(1.0, a)), (px_, py_))


def ember_render_front(sc, frame, t, k):
    """Vết xước + bụi phim lấm tấm (đổi mỗi 2 khung), rất nhẹ."""
    W, H, s = sc.W, sc.H, sc.s
    rng = np.random.default_rng(k // 2 + 7)
    lay = Image.new("RGBA", (W // 2, H // 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for _ in range(int(rng.integers(0, 3))):
        x = rng.uniform(0, W / 2)
        d.line([(x, 0), (x + rng.uniform(-6, 6), H / 2)], fill=(255, 235, 200, int(rng.uniform(15, 40))), width=1)
    for _ in range(int(rng.integers(3, 9))):
        x, y, r = rng.uniform(0, W / 2), rng.uniform(0, H / 2), rng.uniform(0.6, 1.8)
        c = (20, 16, 12, int(rng.uniform(40, 90))) if rng.random() < 0.6 else (255, 230, 190, int(rng.uniform(30, 70)))
        d.ellipse([x - r, y - r, x + r, y + r], fill=c)
    frame.alpha_composite(lay.resize((W, H), Image.BILINEAR))


def dots_eq(sc, frame, bars, k, lay, inten, eq_a):
    """Sóng chấm: hàng cột chấm tròn chạy hết bề ngang đáy khung (đối xứng, trầm ở giữa), chấm sáng dần lên trên,
    chấm đỉnh rơi chậm, có quầng ấm."""
    W, H, s = sc.W, sc.H, sc.s
    nb = len(bars[k])
    ncol = 64
    rows = 9 if lay == 1 else 6
    gap = W / ncol
    r = 4.2 * s
    step = 11 * s
    base = H - 34 * s
    xs = (np.arange(ncol) + 0.5) * gap
    dd = np.abs(xs - W / 2) / (W / 2)

    def col_vals(kk):
        bk = np.asarray(bars[max(0, kk)], np.float32) * (1 + 1.0 * np.arange(nb) / nb)
        v = np.clip(np.interp(dd * (nb - 1), np.arange(nb), bk), 0, 1.15)
        return v * np.clip((1 - dd) / 0.08, 0, 1) ** 0.5 * (0.6 + 0.4 * inten)

    v = col_vals(k)
    peak = v.copy()
    for j in range(1, 16):
        peak = np.maximum(peak, col_vals(k - j) - 0.0025 * j * j)
    hgt = int(rows * step + 30 * s)
    top = int(base - rows * step - 15 * s)
    layer = Image.new("RGBA", (W, hgt), (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer)
    acc = np.array(sc.accent, np.float32)
    cream = np.array((255, 236, 200), np.float32)
    for c in range(ncol):
        lit = v[c] * rows
        x = xs[c]
        for i in range(rows):
            a = min(1.0, max(0.0, lit - i))
            yc = base - top - i * step
            q = i / max(1, rows - 1)
            col = tuple(int(z) for z in acc + (cream - acc) * q)
            if a > 0.02:
                dr.ellipse([x - r, yc - r, x + r, yc + r], fill=col + (int(240 * a * eq_a),))
            else:
                dr.ellipse([x - r * 0.45, yc - r * 0.45, x + r * 0.45, yc + r * 0.45], fill=col + (int(40 * eq_a),))
        pi = int(min(rows - 1, peak[c] * rows))
        if peak[c] * rows > lit + 0.6:
            yc = base - top - pi * step
            dr.ellipse([x - r * 0.7, yc - r * 0.7, x + r * 0.7, yc + r * 0.7], fill=(255, 245, 225, int(220 * eq_a)))
    g = layer.resize((W // 4, max(1, hgt // 4)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2.5))
    gl = Image.new("RGBA", g.size, sc.accent + (0,))
    gl.putalpha(g.getchannel("A").point(lambda q_: min(255, int(q_ * 2.2))))
    frame.alpha_composite(gl.resize(layer.size, Image.BILINEAR), (0, max(0, top)), (0, max(0, -top)))
    frame.alpha_composite(layer, (0, max(0, top)), (0, max(0, -top)))


def burn_card(sc, frame, card, cx, cy, r, out=False):
    """Intro: thẻ cháy lộ ra từ góc dưới trái (mép lửa vàng trắng → cam, viền cháy sém nâu).
    Outro (out=True, r: 1 → 0): thẻ cháy rụi dần về góc đó."""
    w, h = card.size
    s = sc.s
    f = sc.burn_field
    thr = r * 1.12 - 0.04
    keep = np.clip((thr - f) / 0.025, 0, 1)
    char = np.exp(-((thr - f - 0.035) / 0.03) ** 2) * keep
    rim = np.exp(-((f - thr) / 0.02) ** 2) * (0 < r < 1)
    km = Image.fromarray((keep * 255).astype(np.uint8), "L").resize((w, h), Image.BILINEAR)
    cm = np.asarray(Image.fromarray((char * 255).astype(np.uint8), "L").resize((w, h), Image.BILINEAR), np.float32) / 255
    rm = Image.fromarray((rim * 255).astype(np.uint8), "L").resize((w, h), Image.BILINEAR)
    arr = np.asarray(card, np.float32).copy()
    arr[..., :3] = arr[..., :3] * (1 - 0.7 * cm[..., None]) + np.array((60, 25, 8), np.float32) * 0.7 * cm[..., None]
    part = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    part.putalpha(ImageChops.multiply(card.getchannel("A"), km))
    ca = card.getchannel("A")
    glow = Image.new("RGBA", (w, h), (255, 120, 30, 0))
    glow.putalpha(ImageChops.multiply(ca, rm))
    hot = Image.new("RGBA", (w, h), (255, 236, 180, 0))
    hot.putalpha(ImageChops.multiply(ca, rm.point(lambda v: max(0, v * 2 - 255))))
    ox, oy = int(cx - w / 2), int(cy - h / 2)
    frame.alpha_composite(glow.filter(ImageFilter.GaussianBlur(9 * s)), (ox, oy))
    frame.alpha_composite(part, (ox, oy))
    frame.alpha_composite(glow.filter(ImageFilter.GaussianBlur(2 * s)), (ox, oy))
    frame.alpha_composite(hot, (ox, oy))


def cl_leak(sc, im, p, q):
    """Chuyển cảnh vệt sáng phim: dải sáng cam-kem lướt ngang qua khung (screen), mạnh nhất ở mốc đổi bố cục."""
    W, H = sc.W, sc.H
    if not hasattr(sc, "sweep_tex"):
        w, h = W // 4, H // 4
        xx = np.arange(2 * w, dtype=np.float32)[None, :] / w
        yy = np.arange(h, dtype=np.float32)[:, None] / h
        band = np.exp(-((xx - 1.0 + 0.25 * (yy - 0.5)) / 0.22) ** 2)
        rgb = np.array((255, 150, 60), np.float32) * band[..., None] + np.array((255, 230, 190), np.float32) * (band ** 4)[..., None] * 0.6
        sc.sweep_tex = np.clip(rgb, 0, 255)
    w = W // 4
    off = int((1 - q) * w)
    sl = sc.sweep_tex[:, off:off + w] * (0.85 * p)
    ov = Image.fromarray(np.clip(sl, 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    return ImageChops.screen(im, ov)


def noir_grunge_bg(W, H, seed):
    """Nền tường bê tông/thép tối (như ảnh rock): vân bê tông nhiều lớp, song sắt mờ xa, vết xước, tối viền."""
    rng = np.random.default_rng(seed)
    w, h = W // 2, H // 2
    acc = np.zeros((h, w), np.float32)
    for sc_, k in ((90, 0.45), (30, 0.3), (8, 0.15), (2, 0.1)):
        g = rng.random((h // sc_ + 3, w // sc_ + 3)).astype(np.float32)
        im = Image.fromarray((g * 255).astype(np.uint8)).resize(((w // sc_ + 3) * sc_, (h // sc_ + 3) * sc_), Image.BICUBIC)
        acc += np.asarray(im, np.float32)[:h, :w] / 255 * k
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    base = np.array((20, 23, 28), np.float32) + (acc[..., None] - 0.5) * np.array((26, 28, 32), np.float32)
    spot = np.exp(-((u - 0.5) ** 2 / 0.18 + (v - 0.05) ** 2 / 0.25))  # tường sáng hơn chỗ đèn chiếu xuống
    base += spot[..., None] * np.array((24, 24, 22), np.float32)
    bars = np.zeros((h, w), np.float32)  # song sắt xa, nhoè
    for x0 in np.arange(rng.uniform(0, 0.08), 1, rng.uniform(0.09, 0.12)):
        bars += np.exp(-((u - x0) / 0.006) ** 2)
    for y0 in (0.33, 0.72):
        bars += np.exp(-((v - y0) / 0.008) ** 2) * 0.8
    bars = np.asarray(Image.fromarray(np.clip(bars * 255, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3)),
                      np.float32) / 255
    base *= (1 - 0.45 * bars)[..., None]
    scr = Image.new("L", (w, h), 0)  # vết xước mảnh
    d = ImageDraw.Draw(scr)
    for _ in range(90):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        L, a = rng.uniform(8, 60), rng.uniform(-1.2, 1.2)
        d.line([(x, y), (x + L * math.cos(a), y + L * math.sin(a))], fill=int(rng.uniform(25, 70)), width=1)
    base += (np.asarray(scr, np.float32) / 255)[..., None] * 30
    vig = np.clip(1 - 0.75 * (((u - 0.5) / 0.75) ** 2 + ((v - 0.45) / 0.8) ** 2), 0.15, 1)
    base *= vig[..., None]
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)


def noir_build(sc, cfg, W, H, s, seed):
    """Tia sáng thể tích từ trên xuống xuyên khói, bụi chỉ hiện trong vùng sáng, khói lạnh; dạng sóng thật của âm thanh
    cho sóng dao động ký; quầng sau thẻ."""
    rng = np.random.default_rng(seed + 101)
    w, h = W // 2, H // 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ox, oy = w * 0.5, -h * 0.35  # nguồn sáng phía trên khung
    ang = np.arctan2(xx - ox, yy - oy)
    dist = np.sqrt((xx - ox) ** 2 + (yy - oy) ** 2) / h
    sc.ray_maps = []
    for j in range(2):  # 2 lớp tia, xoay ngược chiều nhau cho chuyển động tự nhiên
        a_ = np.zeros_like(ang)
        for _ in range(9):
            c, wd = rng.uniform(-0.55, 0.55), rng.uniform(0.012, 0.05)
            a_ += np.exp(-((ang - c) / wd) ** 2) * rng.uniform(0.4, 1.0)
        fall = np.clip(1.25 - dist * 0.55, 0, 1) ** 1.6
        sc.ray_maps.append(np.clip(a_ * fall, 0, 1.3))
    sc.ray_col = np.array((225, 232, 240), np.float32)
    sc.smoke = [fog_layer(W, H, seed + 102, (120, 130, 145)), fog_layer(W, H, seed + 103, (90, 95, 110))]
    sc.dust_big = particles(W, H, 70, seed + 104, (255, 245, 225), sizes=(3, 4, 6), probs=(.5, .3, .2))
    sc.dust_small = particles(W, H, 180, seed + 105, (255, 255, 255), sizes=(2, 3), probs=(.7, .3))
    Rh = int(sc.cs * 1.2)
    yy2, xx2 = np.mgrid[0:2 * Rh, 0:2 * Rh].astype(np.float32)
    d = np.sqrt((xx2 - Rh) ** 2 + (yy2 - Rh) ** 2) / Rh
    halo = Image.new("RGBA", (2 * Rh, 2 * Rh), sc.accent + (0,))
    halo.putalpha(Image.fromarray((np.clip(1 - d, 0, 1) ** 2.4 * 255).astype(np.uint8), "L"))
    sc.halo = halo
    scope_load(sc, cfg)


def scope_load(sc, cfg):
    """Nạp dạng sóng âm thanh (mono 11 kHz) cho sóng dao động ký."""
    sr = 11025
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", cfg["audio"], "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    sc.wav, sc.wav_sr = np.frombuffer(raw, np.float32).copy(), sr
    n = len(sc.wav) // 512  # độ lớn cục bộ để tự chỉnh biên độ
    rms = np.sqrt((sc.wav[:n * 512].reshape(n, 512) ** 2).mean(1) + 1e-8)
    sc.wav_rms = np.convolve(rms, np.ones(9) / 9, mode="same")
    sc.wav_peak = float(np.percentile(sc.wav_rms, 95)) + 1e-6


def noir_render_back(sc, frame, t, k, b, inten, hi):
    W, H, s = sc.W, sc.H, sc.s
    w, h = W // 2, H // 2
    lift = 0.45 + 0.55 * min(1.0, 0.35 + 0.65 * b * inten)
    for i, sm in enumerate(sc.smoke):  # khói lạnh trôi ngang
        fx = int((t * (6 + 4 * i) * s * (1 if i == 0 else -1)) % W)
        frame.alpha_composite(scale_alpha(sm.crop((fx, 0, fx + W, H)), (0.8 if i == 0 else 0.55)))
    rays = np.zeros((h, w), np.float32)
    for j, rm in enumerate(sc.ray_maps):
        sh = int(round(w * 0.03 * math.sin(2 * math.pi * t / (23 + 9 * j) + j * 2.1)))
        rays += np.roll(rm, sh, axis=1) * (0.6 if j == 0 else 0.4) * (0.75 + 0.25 * math.sin(2 * math.pi * t / (7 + 3 * j) + j))
    rays = np.clip(rays * lift, 0, 1)
    ra = Image.fromarray((rays * 115).astype(np.uint8), "L")
    lay = Image.new("RGBA", (w, h), tuple(int(c) for c in sc.ray_col) + (0,))
    lay.putalpha(ra)
    frame.alpha_composite(lay.resize((W, H), Image.BILINEAR))
    ra_full = Image.fromarray(np.clip(rays * 255 * 1.6, 0, 255).astype(np.uint8), "L").resize((W, H), Image.BILINEAR)
    dust = Image.new("RGBA", (W, H), (0, 0, 0, 0))  # bụi chỉ lấp lánh trong vùng tia sáng
    for layer, spd, a in ((sc.dust_big, 9, 0.8), (sc.dust_small, 15, 0.9)):
        off = int((t * spd * s) % H)
        dust.alpha_composite(scale_alpha(layer.crop((0, H - off, W, 2 * H - off)), a))
    dust.putalpha(ImageChops.multiply(dust.getchannel("A"), ra_full))
    frame.alpha_composite(dust)


def scope_eq(sc, frame, k, lay, inten, eq_a):
    """Sóng dao động ký: vẽ dạng sóng THẬT của âm thanh quanh thời điểm hiện tại thành một đường sáng chạy ngang
    toàn khung (mép thuôn), có 3 vệt dư âm như màn phosphor, quầng ấm; tự chỉnh biên độ theo độ lớn đoạn nhạc."""
    W, H, s = sc.W, sc.H, sc.s
    sr = sc.wav_sr
    n = 360
    xs = np.linspace(0, W, n, dtype=np.float32)
    env = np.clip(np.sin(np.pi * np.clip(xs / W, 0, 1)), 0, 1) ** 0.8
    cy = H - (112 if lay == 1 else 82) * s
    amp = (90 if lay == 1 else 60) * s
    hgt = int(amp * 2.6 + 40 * s)
    top = int(cy - hgt / 2)
    layer = Image.new("RGBA", (W, hgt), (0, 0, 0, 0))
    dl = ImageDraw.Draw(layer)
    acc = np.array(sc.accent, np.float32)
    for lag, al, wd in ((6, 0.18, 1.4), (3, 0.38, 1.8), (0, 1.0, 2.6)):
        kk = max(0, k - lag)
        c = int(kk / sc.fps * sr)
        span = int(sr * 0.09)
        seg = sc.wav[max(0, c - span // 2):c + span // 2]
        if len(seg) < 32:
            seg = np.zeros(span, np.float32)
        seg = np.convolve(seg, np.ones(5) / 5, mode="same")
        y = np.interp(np.linspace(0, len(seg) - 1, n), np.arange(len(seg)), seg)
        ri = min(len(sc.wav_rms) - 1, c // 512)
        gain = 1.0 / (0.35 * sc.wav_peak + 0.65 * max(sc.wav_rms[ri], 0.15 * sc.wav_peak)) * 0.33
        y = np.tanh(y * gain * 2.2) * amp * env * (0.7 + 0.3 * inten)
        pts = [(float(xs[i]), float(hgt / 2 - y[i])) for i in range(n)]
        col = tuple(int(z) for z in acc + (255 - acc) * (0.6 if lag == 0 else 0.2))
        dl.line(pts, fill=col + (int(235 * al * eq_a),), width=max(1, int(wd * s)), joint="curve")
    dl.line([(0, hgt / 2), (W, hgt / 2)], fill=sc.accent + (int(35 * eq_a),), width=max(1, int(s)))
    g = layer.resize((W // 4, max(1, hgt // 4)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(3))
    gl = Image.new("RGBA", g.size, sc.accent + (0,))
    gl.putalpha(g.getchannel("A").point(lambda q: min(255, int(q * 2.6))))
    frame.alpha_composite(gl.resize(layer.size, Image.BILINEAR), (0, max(0, top)), (0, max(0, -top)))
    frame.alpha_composite(layer, (0, max(0, top)), (0, max(0, -top)))


def noir_shocks(sc, pulse):
    """Mốc sóng xung kích: phách mạnh ở đoạn căng, cách nhau ≥ 0.6 s."""
    if hasattr(sc, "shocks"):
        return sc.shocks
    out, last = [], -10 ** 9
    for k in range(1, len(pulse)):
        if pulse[k] >= 0.99 and pulse[k - 1] < 0.99 and k - last > 0.6 * sc.fps and intensity(sc, k) > 0.5:
            out.append(k)
            last = k
    sc.shocks = out
    return out


def noir_shock(sc, frame, k, cx, cy, scale, pulse):
    """Nháy theo nhạc: vòng xung kích mảnh lan ra từ viền thẻ (bo góc), mờ dần; không chạm vào chữ."""
    s = sc.s
    for k0 in noir_shocks(sc, pulse):
        u = (k - k0) / sc.fps
        if u < 0 or u > 0.9:
            continue
        g = ease_out(u / 0.9)
        half = sc.cs * scale / 2 + g * 120 * s
        al = (1 - g) ** 1.5
        pad = int(30 * s)
        R = int(half + pad)
        lay = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
        ImageDraw.Draw(lay).rounded_rectangle([pad, pad, 2 * R - pad, 2 * R - pad], int(26 * s + g * 40 * s),
                                              outline=sc.accent + (int(230 * al),), width=max(2, int((5 - 3 * g) * s)))
        glow = lay.filter(ImageFilter.GaussianBlur(8 * s))
        frame.alpha_composite(glow, (int(cx - R), int(cy - R)))
        frame.alpha_composite(lay, (int(cx - R), int(cy - R)))


def spot_card(sc, frame, card, cx, cy, r, t, out=False):
    """Intro: đèn rọi bật lên (chập chờn 2 lần như bóng đèn sân khấu) rồi vùng sáng loang từ trên xuống làm thẻ hiện ra
    từ bóng tối. Outro (out=True, r: 1 → 0): đèn chập chờn rồi tắt, thẻ chìm vào tối."""
    w, h = card.size
    if not hasattr(sc, "spot_y"):
        yy, xx = np.mgrid[0:h // 4, 0:w // 4].astype(np.float32)
        sc.spot_y = (yy / (h // 4), xx / (w // 4))
    yy, xx = sc.spot_y
    q = r
    flick = 1.0
    if out:
        if q < 0.35:
            flick = 0.0 if (q * 40) % 3 < 1.2 else 0.6
        q = min(1.0, q * 1.5)
    else:
        if q < 0.25:
            flick = 0.0 if (q * 40) % 3 < 1.4 else 0.7
    reach = q * 1.6
    d = np.sqrt(((xx - 0.5) / 0.9) ** 2 + ((yy + 0.25) / 1.0) ** 2)
    m = np.clip((reach - d) / 0.35, 0, 1) * flick
    mk = Image.fromarray((m * 255).astype(np.uint8), "L").resize((w, h), Image.BILINEAR)
    part = card.copy()
    part.putalpha(ImageChops.multiply(card.getchannel("A"), mk))
    ox, oy = int(cx - w / 2), int(cy - h / 2)
    if flick > 0 and q < 1:
        beam = Image.new("RGBA", (w, h), (235, 240, 250, 0))
        beam.putalpha(ImageChops.multiply(card.getchannel("A"), mk.point(lambda v: int(v * 0.25 * (1 - q)))))
        frame.alpha_composite(part, (ox, oy))
        frame.alpha_composite(beam, (ox, oy))
    else:
        frame.alpha_composite(part, (ox, oy))


def cl_flare(sc, im, p):
    """Chuyển cảnh lens flare ngang (anamorphic): vệt sáng dài xanh trắng ngang khung + loé nhẹ ở tâm."""
    W, H = sc.W, sc.H
    if not hasattr(sc, "flare_tex"):
        w, h = W // 4, H // 4
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = (xx - w / 2) / w, (yy - h / 2) / h
        streak = np.exp(-(v / 0.012) ** 2) * np.exp(-np.abs(u) / 0.45)
        core = np.exp(-((u / 0.07) ** 2 + (v / 0.12) ** 2))
        rgb = (np.array((150, 190, 255), np.float32) * streak[..., None] + np.array((255, 250, 240), np.float32) *
               (core * 0.8 + streak ** 3 * 0.5)[..., None])
        sc.flare_tex = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    ov = sc.flare_tex.point(lambda v: int(v * min(1.0, p * 1.1)))
    return ImageChops.screen(im, ov)


def night_sky_bg(W, H, seed, kind="silk"):
    """Nền đêm sâu: silk = đen xanh than ánh vàng nhẹ ở đáy; star = xanh đêm có tinh vân mờ tím/xanh."""
    rng = np.random.default_rng(seed)
    w, h = W // 2, H // 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    if kind == "star":
        top, bot = np.array((6, 9, 22), np.float32), np.array((14, 12, 30), np.float32)
    else:
        top, bot = np.array((5, 7, 12), np.float32), np.array((16, 13, 10), np.float32)
    arr = top + (bot - top) * v[..., None]
    acc = np.zeros((h, w), np.float32)
    for sc_, k in ((120, 0.55), (50, 0.3), (20, 0.15)):
        g = rng.random((h // sc_ + 3, w // sc_ + 3)).astype(np.float32)
        im = Image.fromarray((g * 255).astype(np.uint8)).resize(((w // sc_ + 3) * sc_, (h // sc_ + 3) * sc_), Image.BICUBIC)
        acc += np.asarray(im, np.float32)[:h, :w] / 255 * k
    neb = np.clip((acc - 0.45) * 2.5, 0, 1) ** 1.5
    if kind == "star":
        band = np.exp(-((v - 0.25 - 0.5 * u) / 0.28) ** 2)  # dải ngân hà chéo
        arr += (neb * band)[..., None] * np.array((60, 40, 95), np.float32)
        arr += (neb * (1 - band))[..., None] * np.array((10, 30, 60), np.float32)
        st = np.zeros((h, w), np.float32)
        n = 2600
        ys, xs = rng.integers(0, h, n), rng.integers(0, w, n)
        st[ys, xs] = rng.uniform(0.2, 1.0, n) ** 2 * (0.4 + 0.6 * band[ys, xs])
        st = np.asarray(Image.fromarray((st * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.5)), np.float32) / 255
        arr += st[..., None] * 380
    else:
        arr += neb[..., None] * np.array((14, 13, 12), np.float32)
        glow = np.exp(-((u - 0.5) ** 2 / 0.25 + (v - 1.05) ** 2 / 0.12))
        arr += glow[..., None] * np.array((70, 50, 20), np.float32)
    vig = np.clip(1 - 0.6 * (((u - 0.5) / 0.8) ** 2 + ((v - 0.5) / 0.85) ** 2), 0.2, 1)
    arr *= vig[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)


def silk_build(sc, cfg, W, H, s, seed):
    """Dải lụa ánh sáng uốn lượn chậm (vàng + xanh lạnh) và bụi vàng; quầng sau thẻ."""
    rng = np.random.default_rng(seed + 131)
    sc.silks = []
    for i, col in enumerate(((242, 193, 78), (120, 160, 230), (255, 220, 160))):
        sc.silks.append({"y0": rng.uniform(0.35, 0.8), "amp": rng.uniform(0.06, 0.14), "f1": rng.uniform(0.6, 1.4),
                         "f2": rng.uniform(1.6, 2.8), "sp": rng.uniform(0.03, 0.07) * (1 if i % 2 else -1),
                         "ph": rng.uniform(0, 6.3), "wd": rng.uniform(0.05, 0.11), "col": col,
                         "a": (0.55, 0.4, 0.3)[i]})
    sc.dust_big = particles(W, H, 45, seed + 132, sc.accent, sizes=(3, 5, 8), probs=(.5, .3, .2))
    sc.dust_small = particles(W, H, 110, seed + 133, (255, 240, 210), sizes=(2, 3), probs=(.7, .3))
    Rh = int(sc.cs * 1.2)
    yy2, xx2 = np.mgrid[0:2 * Rh, 0:2 * Rh].astype(np.float32)
    d = np.sqrt((xx2 - Rh) ** 2 + (yy2 - Rh) ** 2) / Rh
    halo = Image.new("RGBA", (2 * Rh, 2 * Rh), sc.accent + (0,))
    halo.putalpha(Image.fromarray((np.clip(1 - d, 0, 1) ** 2.4 * 255).astype(np.uint8), "L"))
    sc.halo = halo


def silk_render_back(sc, frame, t, k, b, inten, hi):
    W, H, s = sc.W, sc.H, sc.s
    w, h = W // 4, H // 4
    lift = 0.55 + 0.45 * min(1.0, 0.3 + 0.7 * b * inten)
    xs = np.linspace(0, 1, 160)
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for sk in sc.silks:  # mỗi dải lụa = nhiều sợi mảnh lệch pha → mặt lụa có nếp
        for j in range(7):
            off = (j - 3) / 3
            y = (sk["y0"] + sk["amp"] * np.sin(2 * math.pi * (sk["f1"] * xs + sk["sp"] * t) + sk["ph"] + off * 0.35)
                 + 0.03 * np.sin(2 * math.pi * (sk["f2"] * xs - sk["sp"] * 1.7 * t) + off)
                 + off * sk["wd"] * (0.6 + 0.4 * np.sin(2 * math.pi * xs * 1.3 + t * 0.2))) * h
            pts = [(float(xs[i] * w), float(y[i])) for i in range(len(xs))]
            al = int(min(255, 255 * sk["a"] * lift * (1 - abs(off)) ** 1.1 * 1.3))
            ImageDraw.Draw(lay).line(pts, fill=sk["col"] + (al,), width=1)
    glow = lay.filter(ImageFilter.GaussianBlur(5))
    frame.alpha_composite(glow.resize((W, H), Image.BILINEAR))
    frame.alpha_composite(glow.resize((W, H), Image.BILINEAR))
    frame.alpha_composite(lay.filter(ImageFilter.GaussianBlur(0.6)).resize((W, H), Image.BILINEAR))
    for layer, spd, a in ((sc.dust_big, 10, 0.5 + 0.3 * min(1.0, hi)), (sc.dust_small, 16, 0.55 + 0.25 * b)):
        off = int((t * spd * s) % H)
        frame.alpha_composite(scale_alpha(layer.crop((0, H - off, W, 2 * H - off)), a))


def stars_build(sc, cfg, W, H, s, seed):
    """Sao lấp lánh (lớp vẽ theo khung), sao băng thỉnh thoảng, mây đêm trôi; quầng sau thẻ."""
    rng = np.random.default_rng(seed + 141)
    n = 140
    sc.twk = {"x": rng.uniform(0, W, n), "y": rng.uniform(0, H * 0.9, n), "f": rng.uniform(0.3, 1.5, n),
              "ph": rng.uniform(0, 6.3, n), "r": rng.uniform(1.0, 2.6, n) * s}
    sc.clouds = [fog_layer(W, H, seed + 142, (60, 70, 120)), fog_layer(W, H, seed + 143, (90, 60, 120))]
    dur = 1000
    sc.meteors = [(t0, rng.uniform(0.1, 0.9), rng.uniform(0.02, 0.3), rng.uniform(0.35, 0.6))
                  for t0 in np.cumsum(rng.uniform(5, 11, int(dur / 5)))]
    Rh = int(sc.cs * 1.2)
    yy2, xx2 = np.mgrid[0:2 * Rh, 0:2 * Rh].astype(np.float32)
    d = np.sqrt((xx2 - Rh) ** 2 + (yy2 - Rh) ** 2) / Rh
    halo = Image.new("RGBA", (2 * Rh, 2 * Rh), sc.accent + (0,))
    halo.putalpha(Image.fromarray((np.clip(1 - d, 0, 1) ** 2.4 * 255).astype(np.uint8), "L"))
    sc.halo = halo


def stars_render_back(sc, frame, t, k, b, inten, hi):
    W, H, s = sc.W, sc.H, sc.s
    for i, cl in enumerate(sc.clouds):
        fx = int((t * (5 + 3 * i) * s * (1 if i == 0 else -1)) % W)
        frame.alpha_composite(scale_alpha(cl.crop((fx, 0, fx + W, H)), 0.6 if i == 0 else 0.4))
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    T = sc.twk
    a = 0.5 + 0.5 * np.sin(2 * math.pi * T["f"] * t + T["ph"])
    a = np.clip(a ** 2 * (0.7 + 0.3 * hi), 0, 1)
    for i in range(len(T["x"])):
        if a[i] < 0.08:
            continue
        x, y, r = T["x"][i], T["y"][i], T["r"][i] * (0.7 + 0.5 * a[i])
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 250, 235, int(255 * a[i])))
        if a[i] > 0.75:
            L = r * 5
            d.line([(x - L, y), (x + L, y)], fill=(255, 250, 235, int(120 * a[i])), width=1)
            d.line([(x, y - L), (x, y + L)], fill=(255, 250, 235, int(120 * a[i])), width=1)
    for t0, x0, y0, sp in sc.meteors:
        u = (t - t0) / 1.1
        if 0 <= u <= 1:
            x1, y1 = (x0 + sp * u) * W, (y0 + sp * 0.45 * u) * H
            tail = 260 * s
            al = math.sin(math.pi * u)
            for q in range(12):
                f = q / 12
                d.line([(x1 - tail * f * 0.9, y1 - tail * f * 0.4), (x1 - tail * (f + 1 / 12) * 0.9, y1 - tail * (f + 1 / 12) * 0.4)],
                       fill=(255, 240, 210, int(230 * al * (1 - f))), width=max(1, int(2.5 * s * (1 - f))))
    g = lay.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2))
    gl = Image.new("RGBA", g.size, (200, 210, 255, 0))
    gl.putalpha(g.getchannel("A").point(lambda q: min(255, q * 2)))
    frame.alpha_composite(gl.resize((W, H), Image.BILINEAR))
    frame.alpha_composite(lay)


def mono_wall_bg(W, H, seed):
    """Nền tường vữa đen trắng: xám than, sáng dần về góc trên phải (phía cửa sổ), vân vữa + hạt, tối viền."""
    rng = np.random.default_rng(seed)
    w, h = W // 2, H // 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    acc = np.zeros((h, w), np.float32)
    for sc_, k in ((70, 0.5), (18, 0.3), (4, 0.2)):
        g = rng.random((h // sc_ + 3, w // sc_ + 3)).astype(np.float32)
        im = Image.fromarray((g * 255).astype(np.uint8)).resize(((w // sc_ + 3) * sc_, (h // sc_ + 3) * sc_), Image.BICUBIC)
        acc += np.asarray(im, np.float32)[:h, :w] / 255 * k
    lum = 22 + 34 * np.exp(-((u - 0.78) ** 2 / 0.35 + (v - 0.2) ** 2 / 0.5)) + (acc - 0.5) * 14
    lum *= np.clip(1 - 0.6 * (((u - 0.5) / 0.8) ** 2 + ((v - 0.5) / 0.9) ** 2), 0.25, 1)
    arr = np.stack([lum, lum, lum * 1.03], -1)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)


def blinds_build(sc, cfg, W, H, s, seed):
    """Nắng xuyên rèm lá sách đổ sọc chéo lên tường (trôi chậm), bụi lơ lửng chỉ hiện trong vệt nắng, quầng trắng
    sau thẻ, mốc loé sọc nắng theo phách."""
    w, h = W // 2, H // 2
    yy, xx = np.mgrid[0:2 * h, 0:2 * w].astype(np.float32)  # rộng gấp đôi để trượt
    ang = math.radians(-24)
    p = (xx * math.sin(ang) + yy * math.cos(ang))
    per = 34.0
    ph = (p % per) / per
    stripe = np.clip((np.cos(2 * math.pi * ph) + 0.1) * 1.4, 0, 1) ** 1.6
    cx, cy = w * 1.45, h * 0.35  # vùng nắng: một khung cửa sổ lớn chiếu xiên, mép mềm
    win = np.exp(-(((xx - cx) * math.cos(ang) - (yy - cy) * math.sin(ang)) / (w * 0.42)) ** 2
                 - (((xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)) / (h * 0.6)) ** 2)
    sc.blind_map = (stripe * win).astype(np.float32)
    sc.dust_big = particles(W, H, 60, seed + 152, (255, 255, 255), sizes=(2, 3, 5), probs=(.5, .35, .15))
    sc.dust_small = particles(W, H, 160, seed + 153, (255, 255, 255), sizes=(2,), probs=(1.0,))
    Rh = int(sc.cs * 1.2)
    yy2, xx2 = np.mgrid[0:2 * Rh, 0:2 * Rh].astype(np.float32)
    d = np.sqrt((xx2 - Rh) ** 2 + (yy2 - Rh) ** 2) / Rh
    halo = Image.new("RGBA", (2 * Rh, 2 * Rh), (255, 255, 255, 0))
    halo.putalpha(Image.fromarray((np.clip(1 - d, 0, 1) ** 2.6 * 140).astype(np.uint8), "L"))
    sc.halo = halo
    sc.spec_hist = None


def blinds_render_back(sc, frame, t, k, b, inten, pulse):
    W, H, s = sc.W, sc.H, sc.s
    w, h = W // 2, H // 2
    ox = int((t * 3.0) % 68)  # sọc nắng trượt rất chậm (mây che / nắng dịch)
    oy = int(h * 0.25 + h * 0.08 * math.sin(2 * math.pi * t / 41))
    m = sc.blind_map[oy:oy + h, ox + w // 2:ox + w // 2 + w]
    flare = 0.0
    for k0 in noir_shocks(sc, pulse):  # loé nắng theo phách mạnh
        u = (k - k0) / sc.fps
        if 0 <= u < 0.7:
            flare = max(flare, (1 - u / 0.7) ** 2)
    cloud = 0.82 + 0.18 * math.sin(2 * math.pi * t / 17) * math.sin(2 * math.pi * t / 29)
    a = np.clip(m * (0.2 * cloud + 0.4 * flare + 0.06 * b * inten), 0, 1)
    lay = Image.new("RGBA", (w, h), (255, 250, 240, 0))
    lay.putalpha(Image.fromarray((a * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(3)))
    frame.alpha_composite(lay.resize((W, H), Image.BILINEAR))
    mask = Image.fromarray(np.clip(m * 255 * 1.4 + 40, 0, 255).astype(np.uint8), "L").resize((W, H), Image.BILINEAR)
    dust = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for layer, spd, al in ((sc.dust_big, 7, 0.75), (sc.dust_small, 11, 0.8)):
        off = int((t * spd * s) % H)
        dust.alpha_composite(scale_alpha(layer.crop((0, H - off, W, 2 * H - off)), al))
    dust.putalpha(ImageChops.multiply(dust.getchannel("A"), mask))
    frame.alpha_composite(dust)


def ridge_eq(sc, frame, bars, k, lay, inten, eq_a):
    """Sóng núi xếp lớp (kiểu bìa Unknown Pleasures): 14 đường phổ của các khung vừa qua xếp chồng từ xa (trên) tới gần
    (dưới), mỗi đường che phần phía sau bằng mảng tối, đỉnh nhô ở giữa, phẳng dần ra hai mép."""
    W, H, s = sc.W, sc.H, sc.s
    nb = len(bars[k])
    N = 14
    gap = (8 if lay == 1 else 6.5) * s
    amp = (110 if lay == 1 else 66) * s
    n = 220
    xs = np.linspace(0, W, n, dtype=np.float32)
    dd = np.abs(xs - W / 2) / (W / 2)
    env = np.exp(-(dd / 0.42) ** 2) * 0.9 + 0.1 * np.exp(-(dd / 0.9) ** 2)
    base = H - 24 * s
    hgt = int(N * gap + amp * 1.5 + 30 * s)
    top = int(base - hgt + 10 * s)
    layer = Image.new("RGBA", (W, hgt), (0, 0, 0, 0))
    dl = ImageDraw.Draw(layer)
    rng = np.random.default_rng(5)
    jit = rng.uniform(-1, 1, (N, n)).astype(np.float32)
    for i in range(N - 1, -1, -1):  # xa trước, gần sau (đè lên)
        kk = max(0, k - i * 2)
        bk = np.asarray(bars[kk], np.float32) * (1 + 0.8 * np.arange(nb) / nb)
        v = np.clip(np.interp(dd * (nb - 1), np.arange(nb), bk), 0, 1.2)
        v = np.convolve(np.pad(v, 3, mode="edge"), np.ones(7) / 7, mode="valid")
        y0 = base - top - i * gap
        y = y0 - (v ** 1.3 * amp * env * (0.6 + 0.4 * inten) + jit[i] * 1.2 * s * env)
        pts = [(float(xs[j]), float(y[j])) for j in range(n)]
        dl.polygon(pts + [(W, y0 + gap * 0.8), (0, y0 + gap * 0.8)], fill=(10, 10, 12, int(235 * eq_a)))
        fade = 1 - i / N * 0.7
        dl.line(pts, fill=(245, 245, 245, int(235 * fade * eq_a)), width=max(1, int(1.6 * s)), joint="curve")
    g = layer.resize((W // 4, max(1, hgt // 4)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2))
    gl = Image.new("RGBA", g.size, (255, 255, 255, 0))
    gl.putalpha(g.getchannel("A").point(lambda q: min(255, int(q * 0.5))))
    frame.alpha_composite(gl.resize(layer.size, Image.BILINEAR), (0, max(0, top)), (0, max(0, -top)))
    frame.alpha_composite(layer, (0, max(0, top)), (0, max(0, -top)))


def blinds_card(sc, frame, card, cx, cy, r, t, out=False):
    """Intro: thẻ hiện qua 12 lá rèm lật mở lần lượt từ trên xuống (lá đang lật co dọc + tối hơn, mép lá sáng).
    Outro (out=True, r: 1 → 0): lá rèm lật đóng từ dưới lên."""
    w, h = card.size
    N = 12
    sh = h / N
    ox, oy = int(cx - w / 2), int(cy - h / 2)
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for i in range(N):
        j = (N - 1 - i) if out else i
        q = min(1.0, max(0.0, (r * 1.45 - j / N * 0.45) / 1.0))
        if q <= 0.01:
            continue
        op = math.sin(q * math.pi / 2)
        y0, y1 = int(i * sh), int((i + 1) * sh)
        strip = card.crop((0, y0, w, y1))
        hh = max(1, int((y1 - y0) * op))
        strip = strip.resize((w, hh), Image.BILINEAR)
        if op < 0.98:
            dk = Image.new("RGBA", strip.size, (0, 0, 0, 0))
            dk.putalpha(strip.getchannel("A").point(lambda v: int(v * 0.55 * (1 - op))))
            strip.alpha_composite(dk)
        yc = int((y0 + y1) / 2 - hh / 2)
        lay.alpha_composite(strip, (0, yc))
        if op < 0.98:
            ImageDraw.Draw(lay).line([(0, yc), (w, yc)], fill=(255, 255, 255, int(160 * (1 - op))), width=1)
    frame.alpha_composite(lay, (ox, oy))


def cl_flicker(sc, im, p, k):
    """Chuyển cảnh phim chiếu: chớp sáng/tối không đều + khung giật dọc nhẹ."""
    rng = np.random.default_rng(k * 7 + 1)
    W, H = sc.W, sc.H
    dy = int(rng.uniform(-1, 1) * 18 * sc.s * p)
    if dy:
        im = ImageChops.offset(im, 0, dy)
    lv = 1 + (rng.uniform(-0.35, 0.6)) * p
    return im.point(lambda v: min(255, int(v * lv)))


def mono_sky_bg(W, H, seed, kind="smoke"):
    """Nền đen trắng: smoke = đen sâu, sáng nhẹ ở giữa; moon = trời đêm xám bạc, trăng tròn sáng góc trên phải."""
    rng = np.random.default_rng(seed)
    w, h = W // 2, H // 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    if kind == "moon":
        lum = 10 + 26 * (1 - v) ** 1.5
        mx, my, mr = 0.37, 0.13, 0.042
        d = np.sqrt(((u - mx) * w / h) ** 2 + (v - my) ** 2)
        lum += 200 * np.clip((mr - d) / 0.004, 0, 1)  # đĩa trăng
        tex = np.zeros((h, w), np.float32)
        g = rng.random((12, 12)).astype(np.float32)
        tex = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32) / 255
        lum -= 40 * tex * np.clip((mr - d) / 0.004, 0, 1)  # vết trên mặt trăng
        lum += 55 * np.exp(-(d / 0.09) ** 2) + 25 * np.exp(-(d / 0.3) ** 2)  # quầng trăng
        st = np.zeros((h, w), np.float32)
        n = 700
        ys, xs = rng.integers(0, h, n), rng.integers(0, w, n)
        st[ys, xs] = rng.uniform(0.2, 1.0, n) ** 2 * (1 - v[ys, xs])
        lum += np.asarray(Image.fromarray((st * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.5)), np.float32) / 255 * 260
    else:
        lum = 6 + 22 * np.exp(-((u - 0.5) ** 2 / 0.3 + (v - 0.55) ** 2 / 0.3))
    lum *= np.clip(1 - 0.5 * (((u - 0.5) / 0.8) ** 2 + ((v - 0.5) / 0.9) ** 2), 0.3, 1)
    arr = np.stack([lum, lum, lum * 1.04], -1)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)


def smoke_layer(W, H, seed, color, strength=1.0):
    """Khói trắng dạng sợi (nhiễu gợn): rộng 2W, hai mép khớp để trôi ngang vô tận."""
    rng = np.random.default_rng(seed)
    w, h = W // 4, H // 4
    acc = np.zeros((h, w), np.float32)
    for sc_, k in ((110, 0.6), (50, 0.3), (22, 0.1)):
        g = rng.random((h // sc_ + 3, w // sc_ + 3)).astype(np.float32)
        g[:, -3:] = g[:, :3]
        im = Image.fromarray((g * 255).astype(np.uint8)).resize(((w // sc_ + 3) * sc_, (h // sc_ + 3) * sc_), Image.BICUBIC)
        acc += np.asarray(im, np.float32)[:h, :w] / 255 * k
    rid = 1 - np.abs(acc - 0.5) * 2  # gợn sợi: sáng ở đường đồng mức giữa
    a = np.clip((rid - 0.7) * 3.3, 0, 1) ** 2 * np.clip((acc - 0.35) * 3, 0, 1) * np.linspace(1, 0.35, h)[:, None]
    a = Image.fromarray(np.clip(a * 85 * strength, 0, 255).astype(np.uint8), "L").resize((W, H), Image.BICUBIC)
    a = a.filter(ImageFilter.GaussianBlur(6))
    lay = Image.new("RGBA", (W, H), color + (0,))
    lay.putalpha(a)
    wide = Image.new("RGBA", (2 * W, H), (0, 0, 0, 0))
    wide.paste(lay, (0, 0))
    wide.paste(lay.transpose(Image.FLIP_LEFT_RIGHT), (W, 0))
    return wide


def mono_build(sc, cfg, W, H, s, seed):
    """Khói trắng uốn trôi (smoke) / mây bạc trôi qua trăng (moon); bụi bạc; quầng trắng sau thẻ."""
    if sc.atmos == "smoke":
        sc.smokes = [smoke_layer(W, H, seed + 161, (235, 235, 240), 1.0), smoke_layer(W, H, seed + 162, (200, 200, 210), 0.8),
                     fog_layer(W, H, seed + 163, (150, 150, 160))]
    else:
        sc.smokes = [fog_layer(W, H, seed + 164, (170, 170, 180)), fog_layer(W, H, seed + 165, (120, 120, 130)),
                     fog_layer(W, H, seed + 166, (200, 200, 210))]
    sc.dust_big = particles(W, H, 40, seed + 167, (255, 255, 255), sizes=(2, 3, 5), probs=(.5, .35, .15))
    sc.dust_small = particles(W, H, 90, seed + 168, (255, 255, 255), sizes=(2,), probs=(1.0,))
    Rh = int(sc.cs * 1.2)
    yy2, xx2 = np.mgrid[0:2 * Rh, 0:2 * Rh].astype(np.float32)
    d = np.sqrt((xx2 - Rh) ** 2 + (yy2 - Rh) ** 2) / Rh
    halo = Image.new("RGBA", (2 * Rh, 2 * Rh), (255, 255, 255, 0))
    halo.putalpha(Image.fromarray((np.clip(1 - d, 0, 1) ** 2.6 * 140).astype(np.uint8), "L"))
    sc.halo = halo


def mono_render_back(sc, frame, t, k, b, inten, pulse):
    W, H, s = sc.W, sc.H, sc.s
    flare = 0.0
    for k0 in noir_shocks(sc, pulse):  # phách mạnh: khói/mây sáng bừng rồi dịu
        u = (k - k0) / sc.fps
        if 0 <= u < 0.8:
            flare = max(flare, (1 - u / 0.8) ** 2)
    lift = 0.55 + 0.25 * b * inten + 0.45 * flare
    spd = (14, -9, 5) if sc.atmos == "smoke" else (8, 5, 12)
    for i, sm in enumerate(sc.smokes):
        fx = int((t * spd[i] * s) % W)
        yo = int(18 * s * math.sin(2 * math.pi * t / (19 + 7 * i) + i))
        lay = sm.crop((fx, 0, fx + W, H))
        if yo:
            lay = ImageChops.offset(lay, 0, yo)
        frame.alpha_composite(scale_alpha(lay, min(1.0, lift * (1.0, 0.8, 0.6)[i])))
    for layer, sp, al in ((sc.dust_big, 6, 0.5 + 0.3 * flare), (sc.dust_small, 10, 0.55)):
        off = int((t * sp * s) % H)
        frame.alpha_composite(scale_alpha(layer.crop((0, H - off, W, 2 * H - off)), min(1.0, al)))


def _sq_dirs(N):
    th = np.linspace(0, 2 * math.pi, N, endpoint=False).astype(np.float32)
    c, si = np.cos(th), np.sin(th)
    pw = 2 / 12.0
    pos = np.abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    return np.sign(c) * np.abs(c) ** pw, np.sign(si) * np.abs(si) ** pw, pos


def _glow_paste(frame, lay_, x, y, gain=2.0, blur=3):
    g = lay_.resize((max(1, lay_.width // 4), max(1, lay_.height // 4)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(blur))
    gl = Image.new("RGBA", g.size, (255, 255, 255, 0))
    gl.putalpha(g.getchannel("A").point(lambda q: min(255, int(q * gain))))
    frame.alpha_composite(gl.resize(lay_.size, Image.BILINEAR), (x, y))
    frame.alpha_composite(lay_, (x, y))


def rays_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng tia: hàng trăm tia sáng mảnh toả ra từ mép thẻ như vầng hào quang, dài ngắn theo phổ (đối xứng trái
    phải, trầm ở đáy), gốc tia sáng rõ, ngọn mờ dần, đầu tia có chấm sáng."""
    s = sc.s
    nb = len(bars[k])
    N = 240
    ex, ey, pos = _sq_dirs(N)
    half = sc.cs * scale / 2 + 10 * s
    amp = (95 if lay == 1 else 70) * s * (0.55 + 0.45 * inten)
    bk = np.asarray(bars[k], np.float32) * (1 + 0.9 * np.arange(nb) / nb)
    v = np.clip(np.interp(pos * (nb - 1), np.arange(nb), bk), 0, 1.2)
    v = np.convolve(np.pad(v, 2, mode="wrap"), np.ones(5) / 5, mode="valid")
    L = 6 * s + v ** 1.2 * amp
    R = int(half + amp * 1.3 + 30 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    for i in range(N):
        x0, y0 = R + ex[i] * half, R + ey[i] * half
        for a0, a1, al in ((0, 0.45, 1.0), (0.45, 1.0, 0.45)):
            dl.line([(x0 + ex[i] * L[i] * a0, y0 + ey[i] * L[i] * a0), (x0 + ex[i] * L[i] * a1, y0 + ey[i] * L[i] * a1)],
                    fill=(255, 255, 255, int(225 * al * eq_a)), width=max(1, int(1.3 * s)))
        if v[i] > 0.35:
            r = 1.6 * s
            xt, yt = x0 + ex[i] * (L[i] + 4 * s), y0 + ey[i] * (L[i] + 4 * s)
            dl.ellipse([xt - r, yt - r, xt + r, yt + r], fill=(255, 255, 255, int(200 * min(1, v[i]) * eq_a)))
    _glow_paste(frame, lay_, int(cx - R), int(cy - R), 1.8)


def rings_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng vòng lan: 9 vòng vuông bo tròn đồng tâm quanh thẻ, vòng thứ j sáng theo tiếng trầm của j*2 khung trước →
    mỗi nhịp trống thành một gợn sáng lan từ mép thẻ ra ngoài như mặt nước; viền trong cùng gợn nhẹ theo phổ."""
    s = sc.s
    nb = len(bars[k])
    N = 300
    ex, ey, pos = _sq_dirs(N)
    half = sc.cs * scale / 2 + 14 * s
    gap = (13 if lay == 1 else 10) * s
    M = 9
    R = int(half + gap * (M + 1) + 30 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    for j in range(M - 1, -1, -1):
        bk = np.asarray(bars[max(0, k - j * 2)], np.float32)
        e = float(np.clip(bk[: max(2, nb // 6)].mean() * 1.3, 0, 1))
        d0 = half + j * gap
        if j == 0:
            bb = bk * (1 + 0.9 * np.arange(nb) / nb)
            v = np.clip(np.interp(pos * (nb - 1), np.arange(nb), bb), 0, 1.2)
            v = np.convolve(np.pad(v, 6, mode="wrap"), np.ones(13) / 13, mode="valid")
            d = d0 + v ** 1.3 * 14 * s
        else:
            d = np.full(N, d0 + e * 4 * s, np.float32)
        al = (0.3 + 0.7 * e ** 1.2) * (1 - j / M) ** 1.1
        pts = [(float(R + ex[i] * d[i]), float(R + ey[i] * d[i])) for i in range(N)]
        pts.append(pts[0])
        dl.line(pts, fill=(255, 255, 255, int(235 * al * eq_a)), width=max(1, int((2.2 if j == 0 else 1.4) * s)), joint="curve")
    _glow_paste(frame, lay_, int(cx - R), int(cy - R), 2.2)


def contour_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng viền: đường sáng liền ôm sát thẻ (dạng vuông bo tròn), gợn phồng ra ngoài theo phổ (trầm ở đáy, cao ở
    đỉnh, đối xứng trái phải), 2 viền dư âm trễ vài khung mờ dần, quầng sáng mềm."""
    s = sc.s
    nb = len(bars[k])
    N = 420
    th = np.linspace(0, 2 * math.pi, N, endpoint=False).astype(np.float32)
    c, si = np.cos(th), np.sin(th)
    pw = 2 / 12.0
    ex, ey = np.sign(c) * np.abs(c) ** pw, np.sign(si) * np.abs(si) ** pw
    half = sc.cs * scale / 2 + 16 * s
    amp = (70 if lay == 1 else 52) * s * (0.6 + 0.4 * inten)
    pos = np.abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2  # 0 ở đáy giữa → 1 ở đỉnh giữa
    R = int(half + amp * 1.3 + 30 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    for lag, al, wd in ((6, 0.22, 1.2), (3, 0.45, 1.6), (0, 1.0, 2.4)):
        bk = np.asarray(bars[max(0, k - lag)], np.float32) * (1 + 0.9 * np.arange(nb) / nb)
        v = np.clip(np.interp(pos * (nb - 1), np.arange(nb), bk), 0, 1.2)
        v = np.convolve(np.pad(v, 6, mode="wrap"), np.ones(13) / 13, mode="valid")
        d = half + v ** 1.25 * amp + lag * 2.5 * s
        xs, ys = R + ex * d, R + ey * d
        pts = [(float(xs[i]), float(ys[i])) for i in range(N)] + [(float(xs[0]), float(ys[0]))]
        col = (255, 255, 255) if lag == 0 else (210, 212, 220)
        dl.line(pts, fill=col + (int(235 * al * eq_a),), width=max(1, int(wd * s)), joint="curve")
    g = lay_.resize((lay_.width // 4, lay_.height // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(3))
    gl = Image.new("RGBA", g.size, (255, 255, 255, 0))
    gl.putalpha(g.getchannel("A").point(lambda q: min(255, int(q * 2.2))))
    frame.alpha_composite(gl.resize(lay_.size, Image.BILINEAR), (int(cx - R), int(cy - R)))
    frame.alpha_composite(lay_, (int(cx - R), int(cy - R)))


def sequin_night_bg(W, H, seed):
    """Xanh đêm kim sa: nền xanh than đậm dần lên trên, vân hoa mờ ánh xanh (như vải áo kim sa) lệch trái, hàng nghìn
    điểm lấp lánh bạc xanh dày hơn trên vân."""
    rng = np.random.default_rng(3 + seed - 7)
    w, h = W // 2, H // 2
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = x / w, y / h
    arr = np.stack([6 + 10 * (1 - v), 10 + 16 * (1 - v), 24 + 34 * (1 - v)], -1)
    acc = np.zeros((h, w), np.float32)
    for sc_, k in ((60, .5), (22, .3), (8, .2)):
        g = rng.random((h // sc_ + 3, w // sc_ + 3)).astype(np.float32)
        acc += np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize(((w // sc_ + 3) * sc_, (h // sc_ + 3) * sc_), Image.BICUBIC), np.float32)[:h, :w] / 255 * k
    rid = np.clip(1 - np.abs(acc - 0.5) * 7, 0, 1) ** 2
    arr += rid[..., None] * np.array((25, 40, 70)) * np.exp(-((u - 0.3) / 0.5) ** 2)[..., None]
    st = np.zeros((h, w), np.float32)
    n = int(3500 * w * h / (1050 * 630))
    ys, xs = rng.integers(0, h, n), rng.integers(0, w, n)
    st[ys, xs] = rng.uniform(.2, 1, n) ** 3 * (0.3 + rid[ys, xs])
    st = np.asarray(Image.fromarray((np.clip(st, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.6)), np.float32) / 255
    arr += st[..., None] * np.array((200, 230, 255)) * 1.4
    arr *= np.clip(1 - 0.6 * (((u - 0.5) / 0.8) ** 2 + ((v - 0.5) / 0.9) ** 2), 0.25, 1)[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)


def night_window_bg(W, H, seed):
    """Phòng ăn đêm: tường xanh than tối, khung kính lớn nửa trên nhìn ra phố (bokeh xanh/hổ phách mờ), mặt bàn
    tối ở đáy hắt chút ánh đèn ấm."""
    rng = np.random.default_rng(seed)
    w, h = W // 2, H // 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    arr = np.stack([8 + 10 * (1 - v), 12 + 14 * (1 - v), 22 + 26 * (1 - v)], -1)
    win = np.clip((0.62 - v) / 0.04, 0, 1)  # vùng kính phía trên
    arr += win[..., None] * np.array((6, 12, 22), np.float32)
    bok = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(bok)
    for _ in range(90):
        x, y = rng.uniform(0, w), rng.uniform(0.05, 0.58) * h
        r = rng.uniform(6, 26)
        warm = rng.random() < 0.45
        c = (255, 178, 90) if warm else (90, 150, 255)
        a = rng.uniform(0.15, 0.5)
        d.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(q * a) for q in c))
    bok = np.asarray(bok.filter(ImageFilter.GaussianBlur(4)), np.float32)
    arr += bok * win[..., None]
    fr = np.clip(1 - np.abs(v - 0.62) / 0.006, 0, 1)  # thanh khung kính
    arr += fr[..., None] * np.array((20, 22, 28), np.float32)
    table = np.clip((v - 0.86) / 0.02, 0, 1)
    arr = arr * (1 - 0.5 * table[..., None]) + table[..., None] * np.exp(-((u - 0.5) / 0.35) ** 2)[..., None] * np.array((40, 26, 12), np.float32)
    vig = np.clip(1 - 0.55 * (((u - 0.5) / 0.8) ** 2 + ((v - 0.5) / 0.9) ** 2), 0.25, 1)
    arr *= vig[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)


def lamp_build(sc, cfg, W, H, s, seed):
    """Đèn khuya treo trên cao: chóp đèn + quầng ấm toả xuống; bokeh phố trôi rất chậm; vài con thiêu thân lượn
    quanh đèn; quầng ấm sau thẻ."""
    rng = np.random.default_rng(seed + 171)
    w, h = W // 4, H // 4
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lx, ly = 0.5, -0.02
    sc.lamp_xy = (lx * W, 0.07 * H)
    d = np.sqrt(((xx / w - lx) * W / H) ** 2 + (yy / h - ly) ** 2)
    cone = np.exp(-(d / 0.55) ** 2) * 0.55 + np.exp(-(d / 0.18) ** 2) * 0.6
    cone *= np.clip(1 - np.abs(xx / w - lx) * W / H / (0.12 + 0.9 * yy / h), 0, 1) ** 0.6 * 0.6 + 0.4
    lay = Image.new("RGBA", (w, h), (255, 190, 110, 0))
    lay.putalpha(Image.fromarray(np.clip(cone * 200, 0, 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(3)))
    sc.lamp_cone = lay.resize((W, H), Image.BILINEAR)
    sh = Image.new("RGBA", (int(150 * s), int(70 * s)), (0, 0, 0, 0))  # chóp đèn
    ds = ImageDraw.Draw(sh)
    ds.polygon([(sh.width * 0.3, 0), (sh.width * 0.7, 0), (sh.width, sh.height * 0.85), (0, sh.height * 0.85)], fill=(20, 18, 16, 255))
    ds.ellipse([sh.width * 0.25, sh.height * 0.7, sh.width * 0.75, sh.height], fill=(255, 225, 170, 255))
    sc.lamp_shade = sh
    sc.bokeh_drift = particles(W, H, 26, seed + 172, (255, 190, 120), sizes=(10, 16, 24), probs=(.4, .35, .25))
    sc.moths = [(rng.uniform(0.4, 1.3), rng.uniform(0, 6.3), rng.uniform(60, 190) * s, rng.uniform(25, 90) * s) for _ in range(7)]
    sc.dust_small = particles(W, H, 70, seed + 173, (255, 220, 170), sizes=(2,), probs=(1.0,))
    Rh = int(sc.cs * 1.2)
    yy2, xx2 = np.mgrid[0:2 * Rh, 0:2 * Rh].astype(np.float32)
    dd = np.sqrt((xx2 - Rh) ** 2 + (yy2 - Rh) ** 2) / Rh
    halo = Image.new("RGBA", (2 * Rh, 2 * Rh), (255, 190, 120, 0))
    halo.putalpha(Image.fromarray((np.clip(1 - dd, 0, 1) ** 2.4 * 170).astype(np.uint8), "L"))
    sc.halo = halo


def lamp_level(sc, t, k, pulse):
    """Độ sáng đèn: chập chờn nhẹ liên tục (hắt hiu); ở phách mạnh đèn tối sụt rồi bừng lên."""
    base = 0.82 + 0.08 * math.sin(t * 13.1) * math.sin(t * 7.3) + 0.05 * math.sin(t * 2.1)
    for k0 in noir_shocks(sc, pulse):
        u = (k - k0) / sc.fps
        if 0 <= u < 0.6:
            base = base * (0.35 + 0.65 * min(1, u / 0.08)) + 0.4 * max(0, 1 - abs(u - 0.15) / 0.3)
    return max(0.2, base)


def lamp_render_back(sc, frame, t, k, b, inten, pulse):
    W, H, s = sc.W, sc.H, sc.s
    lv = lamp_level(sc, t, k, pulse)
    off = int((t * 4 * s) % H)
    frame.alpha_composite(scale_alpha(sc.bokeh_drift.crop((0, H - off, W, 2 * H - off)), 0.22 + 0.1 * b))
    frame.alpha_composite(scale_alpha(sc.lamp_cone, min(1.0, 0.75 * lv)))
    lx, ly = sc.lamp_xy
    frame.alpha_composite(sc.lamp_shade, (int(lx - sc.lamp_shade.width / 2), int(ly - sc.lamp_shade.height * 0.85)))
    d = ImageDraw.Draw(frame)
    d.line([(lx, 0), (lx, ly - sc.lamp_shade.height * 0.85)], fill=(30, 28, 26, 255), width=max(1, int(3 * s)))
    for sp, ph, rx, ry in sc.moths:  # thiêu thân lượn vòng quanh bóng đèn
        a = t * sp * 2.2 + ph
        x = lx + rx * math.cos(a) + 12 * s * math.sin(t * 9 + ph)
        y = ly + 70 * s + ry * math.sin(a * 1.3) + 8 * s * math.cos(t * 11 + ph)
        r = 2.2 * s
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 235, 200, int(200 * lv)))
    off2 = int((t * 7 * s) % H)
    frame.alpha_composite(scale_alpha(sc.dust_small.crop((0, H - off2, W, 2 * H - off2)), 0.4 * lv))


def swarm_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng đom đóm: ~170 đốm sáng ấm bay vòng quanh thẻ (chậm, mỗi đốm tốc độ riêng); khoảng cách tới mép thẻ đẩy
    ra theo phổ ở vị trí đó (trầm ở đáy, cao ở đỉnh), đốm lấp lánh, có vệt đuôi ngắn, quầng ấm."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    if not hasattr(sc, "swarm"):
        rng = np.random.default_rng(11)
        n = 170
        sc.swarm = {"th": rng.uniform(0, 2 * math.pi, n).astype(np.float32), "w": rng.uniform(0.04, 0.16, n) * rng.choice((-1, 1), n),
                    "j": rng.uniform(0, 1, n), "ph": rng.uniform(0, 6.3, n), "r": rng.uniform(1.6, 3.4, n)}
    S = sc.swarm
    half = sc.cs * scale / 2 + 12 * s
    amp = (95 if lay == 1 else 70) * s * (0.55 + 0.45 * inten)
    R = int(half + amp * 1.4 + 40 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    pw = 2 / 12.0
    for lag, al in ((4, 0.18), (2, 0.38), (0, 1.0)):
        tt = t - lag / sc.fps
        th = S["th"] + S["w"] * tt
        c, si = np.cos(th), np.sin(th)
        ex, ey = np.sign(c) * np.abs(c) ** pw, np.sign(si) * np.abs(si) ** pw
        pos = np.abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
        bk = np.asarray(bars[max(0, k - lag)], np.float32) * (1 + 0.9 * np.arange(nb) / nb)
        v = np.clip(np.interp(pos * (nb - 1), np.arange(nb), bk), 0, 1.2)
        dist = half + 6 * s + S["j"] * 22 * s + v ** 1.2 * amp + 5 * s * np.sin(tt * 3 + S["ph"])
        tw = 0.55 + 0.45 * np.sin(tt * 5 + S["ph"] * 3)
        xs, ys = R + ex * dist, R + ey * dist
        for i in range(len(xs)):
            r = S["r"][i] * s * (0.7 + 0.5 * min(1, v[i])) * (1 if lag == 0 else 0.7)
            a = int(255 * al * eq_a * tw[i] * (0.5 + 0.5 * min(1, v[i] * 1.5)))
            dl.ellipse([xs[i] - r, ys[i] - r, xs[i] + r, ys[i] + r], fill=(255, 214, 150, a))
    g = lay_.resize((lay_.width // 4, lay_.height // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2.5))
    gl = Image.new("RGBA", g.size, (255, 170, 80, 0))
    gl.putalpha(g.getchannel("A").point(lambda q: min(255, int(q * 2.6))))
    frame.alpha_composite(gl.resize(lay_.size, Image.BILINEAR), (int(cx - R), int(cy - R)))
    frame.alpha_composite(lay_, (int(cx - R), int(cy - R)))


def focus_card(sc, frame, card, cx, cy, r, t, out=False):
    """Intro: thẻ hiện từ nhoè sâu (lệch nét như ống kính chưa lấy nét) rồi rõ dần, hơi thu nhỏ về đúng cỡ.
    Outro (out=True, r: 1 → 0): thẻ nhoè dần rồi tan."""
    q = r
    a = min(1.0, q * 1.8)
    if a <= 0.01:
        return
    blur = (1 - q) ** 1.4 * 26 * sc.s
    sc_ = 1.06 - 0.06 * q
    w, h = card.size
    im = card
    if blur > 0.6:
        sm = card.resize((w // 3, h // 3), Image.BILINEAR).filter(ImageFilter.GaussianBlur(blur / 3))
        im = sm.resize((w, h), Image.BILINEAR)
    if abs(sc_ - 1) > 0.002:
        im = im.resize((int(w * sc_), int(h * sc_)), Image.BILINEAR)
    frame.alpha_composite(scale_alpha(im, a), (int(cx - im.width / 2), int(cy - im.height / 2)))


def cl_defocus(sc, im, p):
    """Chuyển cảnh lệch nét: cả khung nhoè đi rồi lấy nét lại, kèm sáng ấm nhẹ."""
    if p < 0.02:
        return im
    W, H = sc.W, sc.H
    sm = im.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(5 * p))
    bl = sm.resize((W, H), Image.BILINEAR)
    out = Image.blend(im, bl, min(1.0, p * 1.2))
    warm = Image.new("RGB", (W, H), (255, 190, 120))
    return Image.blend(out, warm, 0.06 * p)


def _eq_vals(bars, k, nb, pos, lagk=0):
    bk = np.asarray(bars[max(0, k - lagk)], np.float32) * (1 + 0.9 * np.arange(nb) / nb)
    return np.clip(np.interp(pos * (nb - 1), np.arange(nb), bk), 0, 1.2)


def _tint_glow(frame, lay_, x, y, col, gain=2.2, blur=2.5):
    g = lay_.resize((max(1, lay_.width // 4), max(1, lay_.height // 4)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(blur))
    gl = Image.new("RGBA", g.size, col + (0,))
    gl.putalpha(g.getchannel("A").point(lambda q: min(255, int(q * gain))))
    frame.alpha_composite(gl.resize(lay_.size, Image.BILINEAR), (x, y))
    frame.alpha_composite(lay_, (x, y))


def bubbles_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng bong bóng: bong bóng nước liên tục sinh ra ở mép thẻ, trôi ra ngoài rồi nổi lên, lắc nhẹ; cỡ bong bóng theo
    phổ ở vị trí sinh ra lúc đó (nhạc mạnh → bong bóng to, nhiều), viền sáng + chấm phản quang, vỡ tan khi hết đời."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    if not hasattr(sc, "bub"):
        rng = np.random.default_rng(21)
        n = 140
        sc.bub = {"th": rng.uniform(0, 2 * math.pi, n), "P": rng.uniform(2.2, 4.0, n), "ph": rng.uniform(0, 4, n),
                  "wob": rng.uniform(0, 6.3, n), "out": rng.uniform(10, 26, n)}
    B = sc.bub
    half = sc.cs * scale / 2 + 6 * s
    R = int(half + 260 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    pw = 2 / 12.0
    for i in range(len(B["th"])):
        age = (t + B["ph"][i]) % B["P"][i]
        u = age / B["P"][i]
        k0 = max(0, k - int(age * sc.fps))
        th = B["th"][i]
        c, si = math.cos(th), math.sin(th)
        ex, ey = math.copysign(abs(c) ** pw, c), math.copysign(abs(si) ** pw, si)
        pos = abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
        v = float(_eq_vals(bars, k0, nb, np.array([pos]))[0])
        if v < 0.12:
            continue
        r = (3 + v ** 1.3 * (16 if lay == 1 else 12)) * s * (0.6 + 0.4 * min(1, u * 4))
        d = half + B["out"][i] * s * age
        x = R + ex * d + 6 * s * math.sin(t * 3 + B["wob"][i])
        y = R + ey * d - (age ** 1.4) * 38 * s
        a = eq_a * min(1, u * 6) * (1 - u) ** 0.7 * (0.5 + 0.5 * min(1, v))
        if a < 0.03:
            continue
        dl.ellipse([x - r, y - r, x + r, y + r], fill=(160, 225, 245, int(40 * a)), outline=(215, 245, 255, int(230 * a)),
                   width=max(1, int(1.4 * s)))
        hr = max(1.0, r * 0.28)
        dl.ellipse([x - r * 0.45 - hr, y - r * 0.45 - hr, x - r * 0.45 + hr, y - r * 0.45 + hr], fill=(255, 255, 255, int(220 * a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (120, 210, 240), 1.6)


def _kicks(sc):
    """Mốc kick (đỉnh phách) cách nhau ≥ 0.25 s, dùng cho vòng gợn nước."""
    if hasattr(sc, "kicks"):
        return sc.kicks
    p = sc.pulse_arr
    out, last = [], -10 ** 9
    for k in range(1, len(p)):
        if p[k] >= 0.99 and p[k - 1] < 0.99 and k - last > 0.25 * sc.fps:
            out.append(k)
            last = k
    sc.kicks = np.array(out)
    return sc.kicks


def pearls_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng chuỗi ngọc: 64 hạt ngọc trai quanh mép thẻ, chuỗi xoay chậm; mỗi hạt phồng theo phổ ở vị trí của nó
    (trầm ở đáy, cao ở đỉnh), cả chuỗi bật ra ngoài theo kick; mỗi kick toả một vòng gợn nước từ mép thẻ lan ra."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    N = 64
    th = np.linspace(0, 2 * math.pi, N, endpoint=False) + math.pi / N + t * 0.12
    c, si = np.cos(th), np.sin(th)
    pw = 2 / 12.0
    ex, ey = np.sign(c) * np.abs(c) ** pw, np.sign(si) * np.abs(si) ** pw
    pos = np.abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.85 * _eq_vals(bars, k, nb, pos) + 0.15 * _eq_vals(bars, k, nb, pos, 1)
    half = sc.cs * scale / 2 + 22 * s
    R = int(half + 150 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    # vòng gợn nước theo kick: viền bo tròn lan ra, mờ dần
    ks = _kicks(sc)
    for k0 in ks[(ks <= k) & (ks > k - 1.1 * sc.fps)]:
        u = (k - k0) / (1.1 * sc.fps)
        g = half + (8 + 120 * (1 - (1 - u) ** 2.2)) * s
        a = int(150 * (1 - u) ** 1.6 * eq_a * (0.5 + 0.5 * inten))
        wd = max(1, int((4 - 2.5 * u) * s))
        dl.rounded_rectangle([R - g, R - g, R + g, R + g], radius=int(30 * s + (g - half) * 0.8), outline=(200, 240, 255, a), width=wd)
    push = (6 + 16 * b * inten) * s
    for i in range(N):
        r = (2.6 + v[i] ** 1.1 * (25 if lay == 1 else 19) * (0.5 + 0.5 * inten) + 4 * b * inten) * s
        d = half + r * 0.6 + push * (0.4 + v[i])
        x, y = R + ex[i] * d, R + ey[i] * d
        a = eq_a
        dl.ellipse([x - r, y - r, x + r, y + r], fill=(150, 205, 225, int(205 * a)))
        dl.ellipse([x - r * 0.8, y - r * 0.8, x + r * 0.6, y + r * 0.6], fill=(205, 238, 248, int(205 * a)))
        hr = max(1.0, r * 0.3)
        dl.ellipse([x - r * 0.4 - hr, y - r * 0.4 - hr, x - r * 0.4 + hr, y - r * 0.4 + hr], fill=(255, 255, 255, int(245 * a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (110, 200, 235), 1.4 + 1.6 * b * inten)


def mirror_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng soi nước: hàng cột sáng mảnh mọc lên từ mép trên thẻ (cao theo phổ, trầm ở giữa toả ra hai bên) và bóng
    phản chiếu của chúng ở dưới mép đáy thẻ, gợn sóng ngang như soi mặt nước, mờ dần xuống dưới."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    cw = sc.cs * scale
    N = 44
    xs = np.linspace(-0.5, 0.5, N)
    pos = np.abs(xs) * 2
    v = 0.65 * _eq_vals(bars, k, nb, pos) + 0.35 * _eq_vals(bars, k, nb, pos, 2)
    amp = (150 if lay == 1 else 110) * s * (0.55 + 0.45 * inten)
    Hh = int(amp * 1.3 + 20 * s)
    bw = max(2, int(cw / N * 0.45))
    top = Image.new("RGBA", (int(cw), Hh), (0, 0, 0, 0))
    dt = ImageDraw.Draw(top)
    for i in range(N):
        h = 4 * s + v[i] ** 1.2 * amp
        x = (xs[i] + 0.5) * (cw - bw)
        dt.rounded_rectangle([x, Hh - h, x + bw, Hh], radius=bw // 2, fill=(200, 240, 255, int(235 * eq_a)))
    yb = int(cy - cw / 2 - 10 * s - Hh)
    _tint_glow(frame, top, int(cx - cw / 2), yb, (110, 210, 240), 1.8)
    ref = top.transpose(Image.FLIP_TOP_BOTTOM)
    arr = np.asarray(ref).copy()
    out = np.zeros_like(arr)
    for y in range(arr.shape[0]):  # gợn ngang như mặt nước
        sh = int(5 * s * math.sin(y * 0.09 + t * 4) * (y / arr.shape[0] + 0.2))
        out[y] = np.roll(arr[y], sh, axis=0)
        out[y, :, 3] = (out[y, :, 3] * 0.55 * (1 - y / arr.shape[0]) ** 1.3).astype(np.uint8)
    ref = Image.fromarray(out)
    _tint_glow(frame, ref, int(cx - cw / 2), int(cy + cw / 2 + 10 * s), (110, 210, 240), 1.2)


def caustic_tex(w, h, seed):
    """Vân ánh sáng đáy nước (gợn sáng dạng lưới mềm), 0..1."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    for sc_, k in ((70, .6), (35, .3), (15, .1)):
        g = rng.random((h // sc_ + 3, w // sc_ + 3)).astype(np.float32)
        acc += np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize(((w // sc_ + 3) * sc_, (h // sc_ + 3) * sc_), Image.BICUBIC), np.float32)[:h, :w] / 255 * k
    return np.clip(1 - np.abs(acc - 0.5) * 6, 0, 1) ** 2.5


def caustic_sea_bg(W, H, seed):
    """Nền đáy nước xanh: xanh khói đậm dần xuống, vân sáng đáy nước mềm sáng hơn ở trên, tối viền."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / W, yy / H
    rng = np.random.default_rng(1)
    acc = np.zeros((H // 2, W // 2), np.float32)
    for sc_, k in ((80, .6), (30, .3), (10, .1)):
        g = rng.random((H // 2 // sc_ + 3, W // 2 // sc_ + 3)).astype(np.float32)
        acc += np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize(((W // 2 // sc_ + 3) * sc_, (H // 2 // sc_ + 3) * sc_), Image.BICUBIC), np.float32)[:H // 2, :W // 2] / 255 * k
    n = np.asarray(Image.fromarray((acc * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32) / 255
    base = np.stack([14 + 22 * (1 - v), 44 + 40 * (1 - v), 66 + 52 * (1 - v)], -1) + (n - 0.5)[..., None] * np.array((14, 26, 34))
    cc = caustic_tex(W // 2, H // 2, seed - 4)
    cc = np.asarray(Image.fromarray((cc * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC).filter(ImageFilter.GaussianBlur(7)), np.float32) / 255
    arr = base * 0.9 + cc[..., None] * np.array((40, 90, 110)) * (0.25 + 0.75 * (1 - v) ** 1.5)[..., None]
    arr *= np.clip(1 - 0.55 * (((u - 0.5) / 0.8) ** 2 + ((v - 0.5) / 0.9) ** 2), 0.3, 1)[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def underwater_build(sc, cfg, W, H, s, seed):
    """Dưới nước: 2 lớp vân sáng đáy nước trôi ngược chiều (lăn tăn), tia nắng xuyên nước từ trên lay nhẹ, hạt li ti nổi
    lên; quầng xanh sau thẻ."""
    w, h = W // 3, H // 3
    sc.caus = []
    for i in range(2):
        c = caustic_tex(w, h, seed + 181 + i)
        c = np.concatenate([c, c[:, ::-1]], 1)  # rộng gấp đôi, mép khớp để trôi vòng
        sc.caus.append(c.astype(np.float32))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sc.ray_uv = (xx / w, yy / h)
    sc.dust_small = particles(W, H, 80, seed + 183, (200, 240, 255), sizes=(2, 3), probs=(.7, .3))
    Rh = int(sc.cs * 1.2)
    yy2, xx2 = np.mgrid[0:2 * Rh, 0:2 * Rh].astype(np.float32)
    dd = np.sqrt((xx2 - Rh) ** 2 + (yy2 - Rh) ** 2) / Rh
    halo = Image.new("RGBA", (2 * Rh, 2 * Rh), (120, 210, 240, 0))
    halo.putalpha(Image.fromarray((np.clip(1 - dd, 0, 1) ** 2.4 * 170).astype(np.uint8), "L"))
    sc.halo = halo


def underwater_render_back(sc, frame, t, k, b, inten, pulse):
    W, H, s = sc.W, sc.H, sc.s
    w, h = W // 3, H // 3
    flare = 0.0
    for k0 in noir_shocks(sc, pulse):  # phách mạnh: ánh đáy nước loé sáng rồi dịu
        u = (k - k0) / sc.fps
        if 0 <= u < 0.9:
            flare = max(flare, (1 - u / 0.9) ** 2)
    o1 = int((t * 9 + 10 * b * inten) % w)  # phách đẩy ánh nước giật theo
    o2 = int((-t * 6 - 6 * b * inten) % w)
    c = sc.caus[0][:, o1:o1 + w] * sc.caus[1][:, o2:o2 + w]  # tích 2 lớp → điểm sáng lăn tăn đổi liên tục
    c = np.clip(c * 2.2, 0, 1)
    uu, vv = sc.ray_uv
    rays = np.zeros_like(c)
    for i, (x0, sp, wd) in enumerate(((0.25, 0.7, 0.05), (0.45, 0.5, 0.035), (0.68, 0.9, 0.06), (0.85, 0.6, 0.04))):
        xc = x0 + 0.04 * math.sin(t * sp + i) + (vv - 0) * 0.18
        rays += np.exp(-((uu - xc) / wd) ** 2) * (1 - vv) ** 1.5 * (0.6 + 0.4 * math.sin(t * 0.7 + i * 2))
    a = np.clip(c * (0.16 + 0.55 * b * inten + 0.9 * flare) * (0.35 + 0.65 * (1 - vv)) + rays * (0.1 + 0.12 * flare), 0, 1)
    lay = Image.new("RGBA", (w, h), (170, 230, 250, 0))
    lay.putalpha(Image.fromarray((a * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(1.2)))
    frame.alpha_composite(lay.resize((W, H), Image.BILINEAR))
    off = int((t * 14 * s) % H)  # hạt nổi lên
    frame.alpha_composite(scale_alpha(sc.dust_small.crop((0, off, W, off + H)), 0.5 + 0.3 * flare))


def _row_wave(arr, amp, freq, phase, damp=None):
    """Dời từng hàng ngang theo sóng sin (nhìn qua mặt nước)."""
    out = np.empty_like(arr)
    hgt = arr.shape[0]
    for y in range(hgt):
        a = amp * (damp[y] if damp is not None else 1)
        out[y] = np.roll(arr[y], int(a * math.sin(y * freq + phase)), axis=0)
    return out


def surface_card(sc, frame, card, cx, cy, r, t, out=False):
    """Intro: thẻ trồi lên từ dưới mặt nước — gợn sóng ngang mạnh, ám xanh, mờ rồi lặng dần và rõ nét.
    Outro (out=True, r: 1 → 0): gợn dần lên rồi chìm, tan vào nước."""
    q = r
    if q <= 0.01:
        return
    w, h = card.size
    amp = (1 - q) ** 1.6 * 34 * sc.s
    arr = np.asarray(card).copy()
    if amp > 0.5:
        arr = _row_wave(arr, amp, 0.045, t * 7)
        arr = _row_wave(arr.transpose(1, 0, 2), amp * 0.4, 0.03, t * 5).transpose(1, 0, 2)
        tint = (1 - q) * 0.45
        arr[..., :3] = (arr[..., :3] * (1 - tint) + np.array((120, 200, 230)) * tint).astype(np.uint8)
    im = Image.fromarray(arr)
    if q < 0.9:
        bl = (1 - q) * 6
        im = im.resize((w // 2, h // 2), Image.BILINEAR).filter(ImageFilter.GaussianBlur(bl / 2)).resize((w, h), Image.BILINEAR)
    dy = int((1 - q) ** 2 * 60 * sc.s)
    frame.alpha_composite(scale_alpha(im, min(1.0, q * 1.6)), (int(cx - w / 2), int(cy - h / 2 + dy)))


def cl_liquid(sc, im, p, k):
    """Chuyển cảnh gợn nước: cả khung gợn sóng ngang + dọc như nhìn qua mặt nước động, ám xanh nhẹ."""
    if p < 0.02:
        return im
    t = k / sc.fps
    sm = np.asarray(im.resize((sc.W // 2, sc.H // 2), Image.BILINEAR))
    a = _row_wave(sm, 22 * sc.s * p, 0.06, t * 9)
    a = _row_wave(a.transpose(1, 0, 2), 10 * sc.s * p, 0.04, t * 6).transpose(1, 0, 2)
    wv = Image.fromarray(a).resize((sc.W, sc.H), Image.BILINEAR)
    out = Image.blend(im, wv, min(1.0, p * 1.3))
    return Image.blend(out, Image.new("RGB", (sc.W, sc.H), (150, 215, 235)), 0.08 * p)


def _sq_xy(th, pw=2 / 12.0):
    c, si = np.cos(th), np.sin(th)
    return np.sign(c) * np.abs(c) ** pw, np.sign(si) * np.abs(si) ** pw


def veil_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng dải voan: 5 sợi lụa mảnh vàng ôm quanh thẻ, mỗi sợi uốn lượn theo sin riêng và phồng ra theo phổ ở vị trí
    đó; kick làm cả chùm bung ra rồi co lại."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    M = 220
    th = np.linspace(0, 2 * math.pi, M + 1)
    ex, ey = _sq_xy(th)
    pos = np.abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    half = sc.cs * scale / 2 + 18 * s
    R = int(half + 170 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    amp = (70 if lay == 1 else 52) * s * (0.5 + 0.5 * inten)
    for j in range(5):
        wv = np.sin(th * (3 + j) + t * (0.9 + 0.35 * j) + j * 1.7) * (6 + 3 * j) * s
        d = half + (8 + 9 * j) * s + wv + v ** 1.2 * amp * (1 - 0.12 * j) + b * inten * (10 + 6 * j) * s
        pts = list(zip(R + ex * d, R + ey * d))
        a = int((210 - 30 * j) * eq_a)
        dl.line(pts, fill=(255, 226, 170, a), width=max(1, int((3.2 - 0.45 * j) * s)), joint="curve")
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 196, 110), 1.6 + 1.4 * b * inten, 3)


def chandelier_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng rèm pha lê: hàng dây sáng mảnh rủ lên từ mép trên và rủ xuống từ mép dưới thẻ như dây đèn chùm, dài theo phổ
    (trầm ở giữa toả ra hai bên), đầu dây là hạt pha lê lấp lánh, đung đưa nhẹ; kick làm hạt loé sáng."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    cw = sc.cs * scale
    N = 30
    xs = np.linspace(-0.47, 0.47, N)
    pos = np.abs(xs) * 2
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    amp = (150 if lay == 1 else 115) * s * (0.5 + 0.5 * inten)
    R = int(cw / 2 + 200 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    for side in (-1, 1):
        y0 = R + side * (cw / 2 + 10 * s)
        for i in range(N):
            L = 10 * s + v[i] ** 1.15 * amp + 14 * b * inten * s
            sw = math.sin(t * 1.3 + i * 0.6) * 5 * s
            x0 = R + xs[i] * cw
            x1, y1 = x0 + sw, y0 + side * L
            a = int(200 * eq_a)
            dl.line([(x0, y0), (x1, y1)], fill=(255, 230, 180, int(a * 0.75)), width=max(1, int(1.6 * s)))
            r = (3 + 4 * v[i] + 3 * b * inten) * s
            dl.polygon([(x1, y1 - side * 0 - r * 1.6), (x1 + r, y1), (x1, y1 + r * 1.6), (x1 - r, y1)], fill=(255, 240, 205, a))
            hr = max(1.0, r * 0.35)
            dl.ellipse([x1 - hr, y1 - hr, x1 + hr, y1 + hr], fill=(255, 255, 255, min(255, a + 40)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 200, 120), 1.5 + 1.8 * b * inten, 2.5)


def glitter_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng kim tuyến: vành bụi vàng xoay quanh thẻ, mỗi hạt bị đẩy ra xa theo phổ ở góc của nó, nhấp nháy;
    hạt lớn là sao 4 cánh; kick làm cả vành bung ra và loé sáng."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    if not hasattr(sc, "gl"):
        rng = np.random.default_rng(31)
        n = 420
        sc.gl = {"th": rng.uniform(0, 2 * math.pi, n), "sp": rng.uniform(0.05, 0.22, n) * rng.choice([-1, 1], n),
                 "off": rng.uniform(0, 1, n) ** 1.6, "sz": rng.uniform(0.6, 1, n) ** 3, "ph": rng.uniform(0, 6.3, n)}
    g = sc.gl
    th = (g["th"] + t * g["sp"]) % (2 * math.pi)
    q = th / (2 * math.pi) * 4  # rải đều theo chu vi hình vuông (không dồn về góc)
    e, f = np.floor(q), q - np.floor(q)
    u2 = f * 2 - 1
    ex = np.select([e == 0, e == 1, e == 2], [np.ones_like(u2), -u2, -np.ones_like(u2)], u2)
    ey = np.select([e == 0, e == 1, e == 2], [u2, np.ones_like(u2), -u2], -np.ones_like(u2))
    pos = np.abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    half = sc.cs * scale / 2 + 14 * s
    amp = (95 if lay == 1 else 72) * s * (0.5 + 0.5 * inten)
    d = half + g["off"] * 40 * s + v ** 1.2 * amp * (0.4 + 0.6 * g["off"]) + b * inten * 22 * s * (0.5 + g["off"])
    R = int(half + 190 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    tw = 0.45 + 0.55 * np.abs(np.sin(t * 3.1 + g["ph"]))
    for i in range(len(th)):
        x, y = R + ex[i] * d[i], R + ey[i] * d[i]
        r = (1.2 + 3.6 * g["sz"][i] * (0.6 + 0.8 * v[i]) + 1.5 * b * inten) * s
        a = int(255 * eq_a * tw[i] * (0.55 + 0.45 * min(1.0, v[i] + b * 0.5)))
        if r > 3.2 * s:
            dl.polygon([(x, y - r * 2.2), (x + r * 0.35, y), (x, y + r * 2.2), (x - r * 0.35, y)], fill=(255, 238, 200, a))
            dl.polygon([(x - r * 2.2, y), (x, y - r * 0.35), (x + r * 2.2, y), (x, y + r * 0.35)], fill=(255, 238, 200, a))
        else:
            dl.ellipse([x - r, y - r, x + r, y + r], fill=(255, 222, 160, a))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 190, 100), 1.6 + 1.6 * b * inten, 2.5)


def capsule_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng thanh viên nang: 76 thanh bo tròn hai đầu toả ra từ mép thẻ, dày vừa, dài theo phổ (trầm ở đáy, đối xứng),
    màu chuyển trắng ở gốc → vàng ở ngọn; kick làm toàn bộ thanh vọt dài và loé."""
    s = sc.s
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    N = 76
    ex, ey, pos = _sq_dirs(N)
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    half = sc.cs * scale / 2 + 16 * s
    amp = (100 if lay == 1 else 76) * s * (0.5 + 0.5 * inten)
    L = 8 * s + v ** 1.15 * amp + 12 * b * inten * s
    R = int(half + 160 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    w = max(2, int(7 * s))
    for i in range(N):
        x0, y0 = R + ex[i] * half, R + ey[i] * half
        segs = 6
        for j in range(segs):
            a0, a1 = j / segs, (j + 1) / segs
            q = (j + 0.5) / segs
            col = (255, int(250 - 50 * q), int(235 - 120 * q), int(235 * eq_a * (1 - 0.35 * q)))
            dl.line([(x0 + ex[i] * L[i] * a0, y0 + ey[i] * L[i] * a0), (x0 + ex[i] * L[i] * a1, y0 + ey[i] * L[i] * a1)],
                    fill=col, width=w)
        for (xx, yy) in ((x0, y0), (x0 + ex[i] * L[i], y0 + ey[i] * L[i])):
            dl.ellipse([xx - w / 2, yy - w / 2, xx + w / 2, yy + w / 2], fill=(255, 225, 160, int(220 * eq_a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 196, 110), 1.4 + 1.6 * b * inten, 3)


def bokeh_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng bokeh: 40 đốm sáng tròn mờ (như đèn sân khấu lệch nét) trôi quanh thẻ; mỗi đốm phồng to và sáng lên theo
    phổ ở góc của nó, kick làm cả vòng đốm bung ra và rực lên; viền đốm sáng hơn tâm như bokeh ống kính."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    if not hasattr(sc, "bok"):
        rng = np.random.default_rng(41)
        n = 40
        sc.bok = {"th": np.linspace(0, 2 * math.pi, n, endpoint=False) + rng.uniform(-0.06, 0.06, n),
                  "off": rng.uniform(0, 1, n), "ph": rng.uniform(0, 6.3, n), "sz": rng.uniform(0.7, 1.3, n)}
    g = sc.bok
    th = g["th"] + t * 0.05
    ex, ey = _sq_xy(th, 2 / 6.0)
    pos = np.abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    half = sc.cs * scale / 2 + 30 * s
    d = half + (10 + 40 * g["off"]) * s + v * 45 * s + b * inten * 28 * s + 6 * s * np.sin(t * 0.8 + g["ph"])
    R = int(half + 200 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    for i in np.argsort(v):
        x, y = R + ex[i] * d[i], R + ey[i] * d[i]
        r = (10 + v[i] ** 1.1 * (40 if lay == 1 else 30) * (0.5 + 0.5 * inten) + 6 * b * inten) * s * g["sz"][i]
        a = eq_a * (0.35 + 0.65 * min(1.0, v[i] * 1.2 + 0.3 * b))
        dl.ellipse([x - r, y - r, x + r, y + r], fill=(255, 214, 150, int(95 * a)), outline=(255, 236, 196, int(190 * a)),
                   width=max(1, int(2.2 * s)))
    lay_ = lay_.filter(ImageFilter.GaussianBlur(2.2 * s))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 190, 110), 1.2 + 1.4 * b * inten, 4)


def flare_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng vệt loé: các vệt sáng ngang mảnh (kiểu loé ống kính anamorphic) bắn ra từ hai mép trái/phải thẻ ở nhiều
    độ cao, dài theo phổ (trầm ở giữa thẻ, cao ở hai đầu); mép trên/dưới có hàng vệt dọc ngắn; kick làm vệt vọt dài,
    lõi trắng, quầng vàng."""
    s = sc.s
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    cw = sc.cs * scale
    N = 26
    ys = np.linspace(-0.46, 0.46, N)
    pos = np.abs(ys) * 2
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    amp = (230 if lay == 1 else 170) * s * (0.5 + 0.5 * inten)
    R = int(cw / 2 + 300 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    for side in (-1, 1):
        x0 = R + side * (cw / 2 + 8 * s)
        for i in range(N):
            L = 10 * s + v[i] ** 1.3 * amp + 30 * b * inten * s
            y = R + ys[i] * cw
            for f, a, wd in ((1.0, 0.35, 5.0), (0.75, 0.7, 2.6), (0.45, 1.0, 1.4)):
                dl.line([(x0, y), (x0 + side * L * f, y)], fill=(255, int(215 + 40 * (f < 0.5)), int(150 + 90 * (f < 0.5)),
                        int(230 * a * eq_a)), width=max(1, int(wd * s)))
    for side in (-1, 1):
        y0 = R + side * (cw / 2 + 8 * s)
        M = 22
        xs = np.linspace(-0.45, 0.45, M)
        vv = 0.8 * _eq_vals(bars, k, nb, np.abs(xs) * 2) + 0.2 * _eq_vals(bars, k, nb, np.abs(xs) * 2, 1)
        for i in range(M):
            L = 4 * s + vv[i] ** 1.3 * amp * 0.28 + 8 * b * inten * s
            x = R + xs[i] * cw
            dl.line([(x, y0), (x, y0 + side * L)], fill=(255, 230, 180, int(200 * eq_a)), width=max(1, int(1.6 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 190, 100), 1.5 + 1.8 * b * inten, 3)


def sheer_curtain_bg(W, H, seed):
    """Nền rèm voan ngược sáng: nếp rèm dọc mềm (lượn nhẹ), nắng vàng chiếu từ phía sau bên phải."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / W, yy / H
    fold = 0.5 + 0.5 * np.sin(u * 2100 / 38 + 3 * np.sin(v * 3 + u * 4))
    fold2 = 0.5 + 0.5 * np.sin(u * 2100 / 17 + 1.7)
    sheer = 0.55 * fold + 0.25 * fold2
    sun = np.exp(-(((u - 0.72) / 0.25) ** 2 + ((v - 0.32) / 0.3) ** 2))
    lum = (0.12 + 0.35 * sun + sheer * (0.12 + 0.5 * sun)) * 0.72
    col = np.stack([255 * lum, 215 * lum * 0.95, 170 * lum * 0.85], -1)
    return Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3)).convert("RGBA")


def sheer_build(sc, cfg, W, H, s, seed):
    """Rèm voan: lớp sáng nếp rèm lay theo gió (nắng xuyên qua), bụi vàng lơ lửng; quầng vàng sau thẻ."""
    w, h = W // 3, H // 3
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sc.sh_uv = (xx / w, yy / h)
    sc.sh_sun = np.exp(-(((xx / w - 0.72) / 0.3) ** 2 + ((yy / h - 0.32) / 0.38) ** 2)).astype(np.float32)
    sc.dust_small = particles(W, H, 90, seed + 191, (255, 225, 170), sizes=(2, 3), probs=(.7, .3))
    Rh = int(sc.cs * 1.2)
    yy2, xx2 = np.mgrid[0:2 * Rh, 0:2 * Rh].astype(np.float32)
    dd = np.sqrt((xx2 - Rh) ** 2 + (yy2 - Rh) ** 2) / Rh
    halo = Image.new("RGBA", (2 * Rh, 2 * Rh), (255, 200, 120, 0))
    halo.putalpha(Image.fromarray((np.clip(1 - dd, 0, 1) ** 2.4 * 150).astype(np.uint8), "L"))
    sc.halo = halo


def sheer_render_back(sc, frame, t, k, b, inten, pulse):
    W, H, s = sc.W, sc.H, sc.s
    w, h = W // 3, H // 3
    flare = 0.0
    for k0 in noir_shocks(sc, pulse):  # phách mạnh: nắng sau rèm bừng lên rồi dịu
        u = (k - k0) / sc.fps
        if 0 <= u < 0.9:
            flare = max(flare, (1 - u / 0.9) ** 2)
    uu, vv = sc.sh_uv
    sway = 0.5 + 0.5 * np.sin(uu * 52 + t * 0.7 + 2.2 * np.sin(vv * 2.5 + t * 0.45 + uu * 3))  # nếp rèm lay theo gió
    sway2 = 0.5 + 0.5 * np.sin(uu * 23 - t * 0.4 + 1.3 * np.sin(vv * 1.7 - t * 0.3))
    lit = (0.6 * sway + 0.4 * sway2) ** 2
    a = np.clip(lit * sc.sh_sun * (0.16 + 0.42 * b * inten + 0.75 * flare) + sc.sh_sun * 0.18 * flare, 0, 1)
    lay = Image.new("RGBA", (w, h), (255, 222, 165, 0))
    lay.putalpha(Image.fromarray((a * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(1.5)))
    frame.alpha_composite(lay.resize((W, H), Image.BILINEAR))
    off = int((t * 9 * s) % H)  # bụi vàng trôi lên chậm
    frame.alpha_composite(scale_alpha(sc.dust_small.crop((0, off, W, off + H)), 0.45 + 0.35 * flare + 0.2 * b))


def _fbm_img(W, H, sc0, octv, seed):
    r = np.random.default_rng(seed)
    acc = np.zeros((H, W), np.float32)
    amp, tot = 1.0, 0.0
    for _ in range(octv):
        g = r.random((int(H / sc0) + 2, int(W / sc0) + 2)).astype(np.float32)
        acc += amp * np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)).astype(np.float32) / 255
        tot += amp
        sc0 /= 2
        amp *= 0.5
    return acc / tot


def red_smoke_bg(W, H, seed):
    """Nền khói đỏ rượu: nền đen đỏ, khói cuộn đỏ trầm, góc phải trên ánh đèn ấm, viền tối."""
    w, h = W // 2, H // 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    n = _fbm_img(w, h, 130, 5, seed + 3)
    n2 = _fbm_img(w, h, 70, 4, seed + 7)
    sm = np.clip((n - 0.42) * 2.2, 0, 1) ** 1.6 * np.clip(1 - np.abs(yy - h * 0.45) / (h * 0.7), 0, 1)
    col = np.array([22, 6, 9], np.float32) + sm[..., None] * np.array([150, 55, 50], np.float32)
    col = col + np.clip(n2 - 0.5, 0, 1)[..., None] * np.array([60, 25, 20], np.float32)
    col = col + np.exp(-(((xx - w * 0.78) / (w * 0.35)) ** 2 + ((yy - h * 0.3) / (h * 0.5)) ** 2))[..., None] * np.array([90, 30, 25], np.float32)
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    col = col * np.clip(1 - 0.55 * d ** 1.6, 0.15, 1)[..., None]
    return Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)


def smokedrift_build(sc, cfg, W, H, s, seed):
    """Khói trôi: 2 lớp khói đỏ mờ (rộng hơn khung) trôi ngang ngược chiều nhau, bụi tàn lửa li ti bay lên."""
    w, h = W // 3, H // 3
    sc.smk = []
    for j, (sc0, col) in enumerate(((90, (150, 45, 40)), (55, (190, 80, 60)))):
        n = _fbm_img(w * 2, h, sc0, 4, seed + 31 + j)
        a = np.clip((n - 0.5) * 2.6, 0, 1) ** 1.5
        lay = Image.new("RGBA", (w * 2, h), col + (0,))
        lay.putalpha(Image.fromarray((a * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(3)))
        sc.smk.append(lay)
    sc.dust_small = particles(W, H, 110, seed + 211, (255, 170, 110), sizes=(2, 3), probs=(.8, .2))
    Rh = int(sc.cs * 1.2)
    yy2, xx2 = np.mgrid[0:2 * Rh, 0:2 * Rh].astype(np.float32)
    dd = np.sqrt((xx2 - Rh) ** 2 + (yy2 - Rh) ** 2) / Rh
    halo = Image.new("RGBA", (2 * Rh, 2 * Rh), (255, 80, 50, 0))
    halo.putalpha(Image.fromarray((np.clip(1 - dd, 0, 1) ** 2.4 * 150).astype(np.uint8), "L"))
    sc.halo = halo


def smokedrift_render_back(sc, frame, t, k, b, inten, pulse):
    W, H, s = sc.W, sc.H, sc.s
    w, h = W // 3, H // 3
    flare = 0.0
    for k0 in noir_shocks(sc, pulse):
        u = (k - k0) / sc.fps
        if 0 <= u < 1.0:
            flare = max(flare, (1 - u) ** 2)
    acc = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for j, lay in enumerate(sc.smk):
        off = int((t * (9 if j == 0 else -14)) % w)
        piece = lay.crop((off, 0, off + w, h))
        acc.alpha_composite(scale_alpha(piece, 0.12 if j == 0 else 0.07))  # khói trôi đều, không bừng
    frame.alpha_composite(acc.resize((W, H), Image.BILINEAR))
    off = int((t * 22 * s) % H)
    d = sc.dust_small.crop((0, off, W, off + H))
    frame.alpha_composite(scale_alpha(d, 0.55))


def ignite_card(sc, frame, card, cx, cy, r, t, out=False):
    """Intro: thẻ bén lửa từ tâm — vòng cháy lan ra làm thẻ hiện dần, mép vòng đỏ cam rực có tàn lửa bắn ra; thẻ hơi
    phóng về cỡ thật. Outro (out=True, r: 1 → 0): vòng cháy thu về tâm, thẻ cháy tàn dần."""
    q = r
    if q <= 0.01:
        return
    s = sc.s
    w, h = card.size
    e = q * q * (3 - 2 * q)
    Rmax = math.hypot(w, h) / 2 + 6 * s
    rad = Rmax * e
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = np.arctan2(yy - h / 2, xx - w / 2)
    wob = 1 + 0.06 * np.sin(ang * 7 + t * 5) + 0.04 * np.sin(ang * 13 - t * 7)
    dd = np.hypot(xx - w / 2, yy - h / 2) / wob
    m = np.clip((rad - dd) / (10 * s), 0, 1)
    rim = np.exp(-((dd - rad) / (16 * s)) ** 2) * (1 - e) ** 0.4
    piece = card.copy()
    al = np.asarray(piece.getchannel("A")).astype(np.float32) * m
    piece.putalpha(Image.fromarray(al.astype(np.uint8), "L"))
    sc_ = 1.06 - 0.06 * e
    if abs(sc_ - 1) > 0.002:
        piece = piece.resize((int(w * sc_), int(h * sc_)), Image.BILINEAR)
    px, py = int(cx - piece.width / 2), int(cy - piece.height / 2)
    frame.alpha_composite(piece, (px, py))
    ring = Image.new("RGBA", (w, h), (255, 120, 50, 0))
    ring.putalpha(Image.fromarray((np.clip(rim * 1.2, 0, 1) * 255).astype(np.uint8), "L"))
    if abs(sc_ - 1) > 0.002:
        ring = ring.resize(piece.size, Image.BILINEAR)
    _tint_glow(frame, ring, px, py, (255, 90, 40), 2.4, 4)
    if e < 0.99:
        rng = np.random.default_rng(int(t * 30))
        dl = ImageDraw.Draw(frame)
        for _ in range(26):
            a0 = rng.uniform(0, 2 * math.pi)
            rr = rad * sc_ + rng.uniform(0, 60) * s
            x = cx + math.cos(a0) * rr
            y = cy + math.sin(a0) * rr - rng.uniform(0, 30) * s
            if abs(x - cx) > piece.width / 2 + 40 * s or abs(y - cy) > piece.height / 2 + 40 * s:
                continue
            L = rng.uniform(6, 18) * s
            dl.line([(x, y), (x + math.cos(a0) * L, y + math.sin(a0) * L - 4 * s)], fill=(255, 200, 120, int(230 * (1 - e))), width=max(1, int(2 * s)))


def cl_smolder(sc, im, p, k):
    """Chuyển cảnh khói cuộn: cả khung tối sầm sang đỏ rượu, một làn khói đỏ cuộn ngang che khung rồi tan, đỉnh có
    chớp cam nhẹ như tàn thuốc loé."""
    if p < 0.02:
        return im
    W, H = sc.W, sc.H
    w, h = W // 4, H // 4
    pos = 0.0
    for s0 in sc.cl_sw:
        if abs(k - s0) < int(0.4 * sc.fps):
            pos = (k - s0) / (0.4 * sc.fps)
            break
    if not hasattr(sc, "_smold"):
        sc._smold = _fbm_img(w * 2, h, 45, 4, 91)
    off = int((pos * 0.5 + 0.5) * w)
    n = sc._smold[:, off:off + w]
    a = np.clip((n - 0.5 + 0.55 * p) * 2.2, 0, 1) * p
    dark = Image.blend(im, Image.new("RGB", (W, H), (30, 6, 8)), 0.55 * p)
    if p > 0.3:
        sm = dark.resize((w, h), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2 * p))
        dark = Image.blend(dark, sm.resize((W, H), Image.BILINEAR), 0.6 * p)
    lay = Image.new("RGBA", (w, h), (120, 30, 28, 0))
    lay.putalpha(Image.fromarray((a * 220).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(2)))
    out = dark.convert("RGBA")
    out.alpha_composite(lay.resize((W, H), Image.BILINEAR))
    fl = max(0.0, 1 - abs(pos) / 0.25)
    return Image.blend(out.convert("RGB"), Image.new("RGB", (W, H), (255, 140, 80)), 0.12 * fl * p)


def rain_wall_bg(W, H, seed):
    """Nền tường đêm mưa (bài "Trót Tin Vào Lời Hứa"): tường xám xanh sần, nét chữ viết mờ trên tường, mưa rơi chéo nhẹ,
    góc trên phải có ánh xanh lạnh; viền tối. Tĩnh, không bừng theo nhạc."""
    rng = np.random.default_rng(2525 + seed - 7)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / W, yy / H
    s = H / 1260.0

    def noise(scl, octv, sd):
        r = np.random.default_rng(sd + seed - 7)
        n = np.zeros((H // 4, W // 4), np.float32)
        for o in range(octv):
            g = r.random((max(2, int(scl * 2 ** o * H / W)), max(2, int(scl * 2 ** o)))).astype(np.float32)
            n += np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BICUBIC), np.float32) / 255 / (2 ** o)
        n = (n - n.min()) / (n.max() - n.min())
        return np.asarray(Image.fromarray((n * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32) / 255

    vig = 1 - 0.6 * ((u - 0.45) ** 2 + (v - 0.5) ** 2) * 2.2
    wall = np.array([18, 20, 28]) + np.array([22, 24, 30]) * noise(7, 5, 253)[..., None] + np.array([10, 10, 12]) * noise(20, 3, 254)[..., None]
    im = Image.fromarray(np.clip(wall, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im, "RGBA")
    for i in range(40):
        x, y, L = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(80, 320) * s
        pts = [(x + q * 6 * s, y + math.sin(q * 0.9 + rng.uniform(0, 0.5)) * rng.uniform(4, 12) * s) for q in range(int(L / (6 * s)))]
        if len(pts) > 1:
            d.line(pts, fill=(200, 205, 215, int(rng.uniform(15, 45))), width=max(1, int(2 * s)))
    for i in range(800):
        x, y, L = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(25, 80) * s
        d.line([(x, y), (x - L * 0.12, y + L)], fill=(160, 185, 230, int(rng.uniform(20, 70))), width=1)
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(0.8 * s)), np.float32)
    a += np.array([40, 60, 110]) * np.exp(-np.hypot((u - 0.8) * W / H, v - 0.15) / 0.3)[..., None] * 0.6
    return Image.fromarray(np.clip(a * vig[..., None], 0, 255).astype(np.uint8))


def sun_storm_bg(W, H, seed):
    """Nền nắng và bão (bài "Không Ai Nói Chia Tay"): trái mây giông xanh tím có ánh chớp mờ, phải hoàng hôn cam hồng,
    chuyển mượt ở giữa; hạt nhiễu nhẹ, viền tối. Tĩnh, không bừng theo nhạc."""
    rng = np.random.default_rng(2424 + seed - 7)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / W, yy / H

    def noise(scl, octv, sd):
        r = np.random.default_rng(sd + seed - 7)
        n = np.zeros((H // 4, W // 4), np.float32)
        for o in range(octv):
            g = r.random((max(2, int(scl * 2 ** o * H / W)), max(2, int(scl * 2 ** o)))).astype(np.float32)
            n += np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BICUBIC), np.float32) / 255 / (2 ** o)
        n = (n - n.min()) / (n.max() - n.min())
        return np.asarray(Image.fromarray((n * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32) / 255

    vig = 1 - 0.6 * ((u - 0.45) ** 2 + (v - 0.5) ** 2) * 2.2
    t = np.clip((u - 0.25) / 0.6, 0, 1)
    t = t * t * (3 - 2 * t)
    cl, cl2 = noise(2.2, 6, 2401), noise(5, 5, 2402)
    storm = (np.array([8, 10, 22]) + (cl ** 2.2)[..., None] * np.array([95, 105, 160]) + (cl2 ** 3)[..., None] * np.array([30, 35, 60])
             + np.clip(cl * 1.6 - 0.7, 0, 1)[..., None] * np.array([150, 170, 255]) * np.exp(-((u - 0.18) ** 2 + (v - 0.28) ** 2) / 0.02)[..., None])
    sun = (np.array([60, 20, 30]) + np.array([255, 140, 80]) * np.exp(-np.hypot((u - 0.86) * W / H, v - 0.62) / 0.35)[..., None] * 0.9
           + cl[..., None] * np.array([80, 40, 50]))
    a = storm * (1 - t[..., None]) + sun * t[..., None]
    a = a * vig[..., None] + rng.normal(0, 3, (H, W, 1))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGBA")


def aurora_sky_bg(W, H, seed):
    """Nền trời đêm cực quang (tĩnh): xanh đen sáng dần xuống dưới, sao li ti; dải cực quang vẽ động ở lớp không khí."""
    rng = np.random.default_rng(seed + 5)
    yy = np.mgrid[0:H, 0:W][0].astype(np.float32) / H
    base = np.zeros((H, W, 3), np.float32) + np.array([4, 8, 20], np.float32) + yy[..., None] * np.array([6, 14, 30], np.float32)
    st = Image.new("L", (W, H), 0)
    sd = ImageDraw.Draw(st)
    for _ in range(int(500 * W * H / (2100 * 1180))):
        x, y, r = rng.uniform(0, W), rng.uniform(0, H * 0.8), rng.uniform(0.6, 1.8)
        sd.ellipse([x - r, y - r, x + r, y + r], fill=int(rng.uniform(80, 255)))
    base += np.asarray(st).astype(np.float32)[..., None] / 255 * 180
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1)).convert("RGBA")


def aurora_build(sc, cfg, W, H, s, seed):
    """Cực quang: 3 dải sáng xanh ngọc / xanh lam uốn lượn chậm, rèm sáng dọc rủ xuống từ dải, gợn trôi ngang."""
    w, h = W // 4, H // 4
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sc.au_uv = (xx / w, yy / h)
    sc.au_n = _fbm_img(w * 3, h, 75, 4, seed + 5)
    sc.dust_small = particles(W, H, 90, seed + 223, (200, 240, 255), sizes=(2, 3), probs=(.8, .2))
    Rh = int(sc.cs * 1.2)
    yy2, xx2 = np.mgrid[0:2 * Rh, 0:2 * Rh].astype(np.float32)
    dd = np.sqrt((xx2 - Rh) ** 2 + (yy2 - Rh) ** 2) / Rh
    halo = Image.new("RGBA", (2 * Rh, 2 * Rh), (90, 200, 230, 0))
    halo.putalpha(Image.fromarray((np.clip(1 - dd, 0, 1) ** 2.4 * 130).astype(np.uint8), "L"))
    sc.halo = halo


def aurora_render_back(sc, frame, t, k, b, inten, pulse):
    W, H, s = sc.W, sc.H, sc.s
    u, v = sc.au_uv
    h, w = u.shape
    off = int((t * 6) % (2 * w))
    n = sc.au_n[:, off:off + w]
    acc = np.zeros((h, w, 3), np.float32)
    for kk, (yc, colr, sp) in enumerate(((0.32, (60, 200, 220), 0.22), (0.45, (80, 140, 255), -0.16), (0.25, (120, 230, 200), 0.12))):
        yl = yc + 0.08 * np.sin(u * 6.3 * (1 + kk * 0.4) + kk + t * sp) + 0.05 * (n - 0.5)
        band = np.exp(-((v - yl) / 0.05) ** 2)
        curtain = np.clip((yl + 0.22 - v) / 0.22, 0, 1) * (v < yl + 0.22) * (v > yl - 0.02) * 0.5 * \
            (0.6 + 0.4 * np.sin(u * 90 + n * 20 + t * 0.6 * (kk + 1)))
        acc += (band * 0.9 + curtain * 0.5)[..., None] * np.array(colr, np.float32) * (0.6 + 0.6 * n)[..., None]
    acc = acc * 1.25
    a = np.clip(acc.max(-1) / 170.0, 0, 1)
    kk_ = min(k, len(sc.cl_lay) - 1)
    if int(sc.cl_lay[kk_]) == 0:  # bố cục có cột chữ: cực quang dịu sau tên bài + lời cho dễ đọc
        if not hasattr(sc, "_au_txt"):
            x0 = (sc.text_x - 60 * s) / W
            sc._au_txt = 1 - 0.35 * np.clip((u - x0) / 0.05, 0, 1) * np.clip((0.75 - v) / 0.1, 0, 1)
        a = a * sc._au_txt
    rgb = np.clip(acc / np.maximum(a[..., None], 1e-3), 0, 255)
    lay = Image.fromarray(np.dstack([rgb, a * 255]).astype(np.uint8), "RGBA").filter(ImageFilter.GaussianBlur(1.5))
    frame.alpha_composite(lay.resize((W, H), Image.BILINEAR))
    off2 = int((t * 14 * s) % H)
    frame.alpha_composite(scale_alpha(sc.dust_small.crop((0, off2, W, off2 + H)), 0.5))


def icicles_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng gai băng: gai băng nhọn trong suốt mọc ra từ 4 cạnh thẻ, dài theo phổ (trầm ở giữa cạnh), viền sáng + sống
    gai sáng trắng; kick làm cả vành gai vọt dài và loé xanh."""
    s = sc.s
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    half = sc.cs * scale / 2 + 8 * s
    N = 72
    ex, ey, pos = _sq_dirs(N)
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    amp = (150 if lay == 1 else 120) * s * (0.5 + 0.5 * inten)
    R = int(half + amp * 1.6 + 60 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    for i in range(N):
        nx, ny = ex[i], ey[i]
        nrm = math.hypot(nx, ny)
        dx, dy = nx / nrm, ny / nrm
        L = 8 * s + v[i] ** 1.1 * amp + 30 * b * inten * s
        if lay == 0 and nx > 0.9:
            L = min(L, 70 * s)
        bx, by = R + nx * half, R + ny * half
        wd = (7 + 5 * v[i]) * s
        px, py = -dy, dx
        tip = (bx + dx * L, by + dy * L)
        a = int(210 * eq_a * (0.5 + 0.5 * min(1.0, v[i] * 1.4)))
        dl.polygon([(bx + px * wd, by + py * wd), tip, (bx - px * wd, by - py * wd)], fill=(150, 210, 255, int(a * 0.45)),
                   outline=(220, 245, 255, a))
        dl.line([(bx, by), tip], fill=(245, 252, 255, a), width=max(1, int(1.6 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (90, 190, 255), 1.5 + 1.6 * b * inten, 3)


def snowflakes_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng bông tuyết: bông tuyết 6 cánh liên tục bay ra từ mép thẻ, xoay chậm, trôi xuống và tan; cỡ + độ sáng theo
    phổ ở chỗ sinh ra, kick đẩy cả loạt bay xa. Viền chấm băng mảnh ôm thẻ."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    if not hasattr(sc, "snf"):
        rng = np.random.default_rng(61)
        n = 80
        sc.snf = {"th": rng.uniform(0, 2 * math.pi, n), "P": rng.uniform(2.2, 4.0, n), "ph": rng.uniform(0, 4, n),
                  "out": rng.uniform(50, 140, n), "rot": rng.uniform(-1.5, 1.5, n), "a0": rng.uniform(0, 6.3, n)}
    g = sc.snf
    half = sc.cs * scale / 2 + 12 * s
    R = int(half + 260 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    q = ((t + g["ph"]) % g["P"]) / g["P"]
    ex, ey = _sq_xy(g["th"])
    nrm = np.hypot(ex, ey)
    pos = np.abs(((g["th"] / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(len(q)):
        qq = q[i]
        out = g["out"][i] * (0.4 + 0.9 * v[i]) + 40 * b * inten
        if lay == 0 and ex[i] > 0.5:
            out *= 0.4
        d = half + out * s * (1 - (1 - min(1.0, qq * 2)) ** 2)
        x = R + ex[i] * half + ex[i] / nrm[i] * (d - half)
        y = R + ey[i] * half + ey[i] / nrm[i] * (d - half) + qq * 60 * s
        sz = (8 + 14 * v[i] * (0.5 + 0.5 * inten) + 4 * b) * s
        a = int(235 * eq_a * min(1.0, qq * 6) * (1 - qq) ** 0.9 * (0.5 + 0.5 * min(1.0, v[i] * 1.4)))
        if a < 8:
            continue
        ang = g["a0"][i] + t * g["rot"][i]
        col = (225, 242, 255, a)
        w = max(1, int(1.6 * s))
        for j in range(6):
            aa = ang + j * math.pi / 3
            x2, y2 = x + math.cos(aa) * sz, y + math.sin(aa) * sz
            dl.line([(x, y), (x2, y2)], fill=col, width=w)
            for f in (0.55,):
                mx, my = x + math.cos(aa) * sz * f, y + math.sin(aa) * sz * f
                for sgn in (-1, 1):
                    dl.line([(mx, my), (mx + math.cos(aa + sgn * 0.8) * sz * 0.35, my + math.sin(aa + sgn * 0.8) * sz * 0.35)], fill=col, width=w)
    N = 150
    exx, eyy, poss = _sq_dirs(N)
    vv = 0.8 * _eq_vals(bars, k, nb, poss) + 0.2 * _eq_vals(bars, k, nb, poss, 1)
    for i in range(N):
        dd = half + (4 + 18 * vv[i] + 8 * b * inten) * s
        r = (1.2 + 2 * vv[i]) * s
        x, y = R + exx[i] * dd, R + eyy[i] * dd
        dl.ellipse([x - r, y - r, x + r, y + r], fill=(215, 240, 255, int(220 * eq_a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (110, 200, 255), 1.6 + 1.5 * b * inten, 2.5)


def auroraring_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng vành cực quang: dải sáng mềm xanh ngọc → xanh lam ôm quanh thẻ, mép ngoài gợn thành rèm sáng dọc theo phổ
    (chỗ nhạc mạnh rèm dài và sáng), cả vành trôi màu chậm; kick làm vành bung ra và sáng lên."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    half = sc.cs * scale / 2 + 10 * s
    R = int(half + 230 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    N = 220
    ex, ey, pos = _sq_dirs(N)
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(N):
        nrm = math.hypot(ex[i], ey[i])
        dx, dy = ex[i] / nrm, ey[i] / nrm
        L = (10 + 120 * v[i] ** 1.2 * (0.5 + 0.5 * inten) + 30 * b * inten) * s
        if lay == 0 and ex[i] > 0.9:
            L = min(L, 60 * s)
        bx, by = R + ex[i] * half, R + ey[i] * half
        hue = 0.5 + 0.5 * math.sin(i / N * 2 * math.pi * 2 + t * 0.7)
        col = (int(60 + 60 * hue), int(200 - 60 * hue), int(220 + 35 * hue))
        steps = 6
        for j in range(steps):
            f0, f1 = j / steps, (j + 1) / steps
            a = int(200 * eq_a * (1 - f0) ** 1.5 * (0.5 + 0.5 * min(1.0, v[i] * 1.5)))
            dl.line([(bx + dx * L * f0, by + dy * L * f0), (bx + dx * L * f1, by + dy * L * f1)], fill=col + (a,), width=max(2, int(4 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (80, 220, 220), 1.8 + 1.8 * b * inten, 3.5)


def _frost_tex(w, h, seed):
    """Vân băng giá (L 0..1): nhánh lá dương xỉ mảnh toả từ nhiều mầm + hạt băng li ti."""
    rng = np.random.default_rng(seed)
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)

    def branch(x, y, ang, L, depth):
        if depth == 0 or L < 3:
            return
        x2, y2 = x + math.cos(ang) * L, y + math.sin(ang) * L
        d.line([(x, y), (x2, y2)], fill=int(90 + 40 * depth), width=1)
        n = max(2, int(L / 7))
        for j in range(1, n):
            t = j / n
            px, py = x + (x2 - x) * t, y + (y2 - y) * t
            for sg in (-1, 1):
                branch(px, py, ang + sg * rng.uniform(0.9, 1.1), L * 0.3 * (1 - t * 0.5), depth - 1)
        branch(x2, y2, ang + rng.uniform(-0.3, 0.3), L * 0.6, depth - 1)
    for _ in range(28):
        x0, y0 = rng.uniform(0, w), rng.uniform(0, h)
        for _ in range(3):
            branch(x0, y0, rng.uniform(0, 2 * math.pi), rng.uniform(w * 0.08, w * 0.2), 3)
    a = np.asarray(img.filter(ImageFilter.GaussianBlur(0.6))).astype(np.float32) / 255
    a = np.maximum(a, rng.random((h, w)).astype(np.float32) ** 18 * 0.9)
    return a


def frost_card(sc, frame, card, cx, cy, r, t, out=False):
    """Intro: thẻ hiện ra dưới lớp băng giá — băng phủ trắng xanh tan dần từ tâm ra mép (mép tan lấp lánh), thẻ rõ
    dần. Outro (out=True, r: 1 → 0): băng bò từ mép vào phủ kín thẻ rồi thẻ mờ tắt."""
    q = r
    if q <= 0.01:
        return
    s = sc.s
    w, h = card.size
    if not hasattr(sc, "_frost_c"):
        sc._frost_c = _frost_tex(w // 2, h // 2, 13)
        yy, xx = np.mgrid[0:h // 2, 0:w // 2].astype(np.float32)
        sc._frost_d = np.hypot(xx - w / 4, yy - h / 4) / (math.hypot(w, h) / 4)
    e = q * q * (3 - 2 * q)
    melt = np.clip((e * 1.25 - sc._frost_d + 0.12 * (sc._frost_c - 0.3)) / 0.12, 0, 1)  # 1 = đã tan
    cov = 1 - melt
    piece = card.copy()
    piece = scale_alpha(piece, min(1.0, 0.25 + 0.75 * e))
    frame.alpha_composite(piece, (int(cx - w / 2), int(cy - h / 2)))
    ice = np.clip(0.55 * cov + sc._frost_c * cov * 0.9, 0, 1)
    edge = np.exp(-((melt - 0.5) / 0.18) ** 2) * (cov > 0.02)
    rgba = np.zeros((h // 2, w // 2, 4), np.float32)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 215 + 40 * edge, 235 + 20 * edge, 255
    rgba[..., 3] = np.clip(ice * 235 + edge * 200, 0, 255) * min(1.0, q * 4)
    lay = Image.fromarray(rgba.astype(np.uint8), "RGBA").resize((w, h), Image.BILINEAR)
    cm = card.getchannel("A")
    lay.putalpha(ImageChops.multiply(lay.getchannel("A"), cm))
    _tint_glow(frame, lay, int(cx - w / 2), int(cy - h / 2), (150, 215, 255), 1.2, 3)


def cl_freeze(sc, im, p, k):
    """Chuyển cảnh đóng băng: vân băng giá bò vào từ 4 mép khung phủ trắng xanh, khung hơi nhoè và lạnh màu, rồi tan."""
    if p < 0.02:
        return im
    W, H = sc.W, sc.H
    w, h = W // 3, H // 3
    if not hasattr(sc, "_frz"):
        sc._frz = _frost_tex(w, h, 29)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        sc._frz_d = np.minimum(np.minimum(xx / w, 1 - xx / w), np.minimum(yy / h, 1 - yy / h)) * 2  # 0 ở mép → 1 giữa
    reach = p * 1.1
    cov = np.clip((reach - sc._frz_d + 0.15 * sc._frz) / 0.15, 0, 1)
    a = np.clip(cov * (0.35 + 0.8 * sc._frz), 0, 1) * p
    out = im
    if p > 0.3:
        sm = im.resize((w, h), Image.BILINEAR).filter(ImageFilter.GaussianBlur(1.5 * p))
        out = Image.blend(im, sm.resize((W, H), Image.BILINEAR), 0.5 * p)
    out = Image.blend(out, Image.new("RGB", (W, H), (170, 210, 245)), 0.1 * p).convert("RGBA")
    lay = Image.new("RGBA", (w, h), (230, 245, 255, 0))
    lay.putalpha(Image.fromarray((a * 230).astype(np.uint8), "L"))
    out.alpha_composite(lay.resize((W, H), Image.BILINEAR))
    return out.convert("RGB")


def curtain_card(sc, frame, card, cx, cy, r, t, out=False):
    """Intro: thẻ hiện ra như rèm kéo mở từ giữa sang hai bên — hai nửa trượt ra lộ dần, mép mở có vệt sáng vàng
    lấp lánh, thẻ hơi phóng nhẹ về cỡ thật. Outro (out=True, r: 1 → 0): rèm khép vào giữa rồi tắt."""
    q = r
    if q <= 0.01:
        return
    w, h = card.size
    e = q * q * (3 - 2 * q)
    open_w = int(w * e)
    if open_w < 2:
        return
    x0 = (w - open_w) // 2
    sc_ = 1.05 - 0.05 * e
    piece = card.crop((x0, 0, x0 + open_w, h))
    if abs(sc_ - 1) > 0.002:
        piece = piece.resize((max(1, int(open_w * sc_)), int(h * sc_)), Image.BILINEAR)
    px = int(cx - piece.width / 2)
    py = int(cy - piece.height / 2)
    frame.alpha_composite(scale_alpha(piece, min(1.0, q * 2.2)), (px, py))
    if e < 0.995:  # vệt sáng ở hai mép rèm đang mở
        s = sc.s
        gw = int(26 * s)
        g = Image.new("RGBA", (gw * 2, piece.height), (0, 0, 0, 0))
        gd = ImageDraw.Draw(g)
        for i in range(gw):
            a = int(200 * (1 - i / gw) ** 2 * (1 - e) ** 0.5)
            gd.line([(gw - i, 0), (gw - i, piece.height)], fill=(255, 225, 160, a))
            gd.line([(gw + i, 0), (gw + i, piece.height)], fill=(255, 225, 160, a))
        for xe in (px, px + piece.width):
            frame.alpha_composite(g, (int(xe - gw), py))
            rng = np.random.default_rng(int(t * 30) + xe)
            dl = ImageDraw.Draw(frame)
            for _ in range(10):
                yy = py + rng.uniform(0, piece.height)
                rr = rng.uniform(1.5, 4) * s
                xx = xe + rng.uniform(-8, 8) * s
                dl.ellipse([xx - rr, yy - rr, xx + rr, yy + rr], fill=(255, 240, 205, int(230 * (1 - e))))


def cl_glint(sc, im, p, k):
    """Chuyển cảnh vệt nắng: một dải sáng vàng chéo quét ngang toàn khung, khung sáng bừng nhẹ và hơi nhoè ở đỉnh."""
    if p < 0.02:
        return im
    W, H = sc.W, sc.H
    w, h = W // 4, H // 4
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # vị trí dải theo pha: tìm mốc gần nhất để quét từ trái sang phải
    pos = None
    for s0 in sc.cl_sw:
        if abs(k - s0) < int(0.4 * sc.fps):
            pos = (k - s0) / (0.4 * sc.fps)  # -1 → 1
            break
    if pos is None:
        pos = 0.0
    xc = (pos * 0.5 + 0.5) * 1.6 - 0.3
    d = (xx / w + (yy / h) * 0.35) - xc
    band = np.exp(-(d / 0.12) ** 2) * p
    lay = Image.new("RGBA", (w, h), (255, 228, 170, 0))
    lay.putalpha(Image.fromarray((np.clip(band, 0, 1) * 200).astype(np.uint8), "L"))
    out = im.convert("RGBA")
    if p > 0.5:
        sm = im.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2.5 * (p - 0.5) * 2))
        out = Image.blend(out, sm.resize((W, H), Image.BILINEAR).convert("RGBA"), (p - 0.5) * 0.9)
    out.alpha_composite(lay.resize((W, H), Image.BILINEAR))
    return Image.blend(out.convert("RGB"), Image.new("RGB", (W, H), (255, 236, 200)), 0.12 * p)


def keys_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng phím đàn: hàng phím piano trắng/đen ôm quanh 4 cạnh thẻ; mỗi phím dài ra và sáng xanh theo phổ ở vị trí
    của nó (trầm ở đáy, đối xứng), như phím được nhấn bật sáng; kick làm cả hàng phím bật dài và loé."""
    s = sc.s
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    half = sc.cs * scale / 2 + 12 * s
    R = int(half + 170 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    amp = (95 if lay == 1 else 72) * s * (0.5 + 0.5 * inten)
    M = 15
    kw = 2 * half / M
    for side in range(4):
        u = (np.arange(M) + 0.5) / M
        # vị trí phổ: đáy (side 2) giữa = trầm
        pos = {0: 1 - np.abs(u - 0.5) * 0.4, 1: 0.6 + 0.4 * u, 2: np.abs(u - 0.5) * 0.8, 3: 0.6 + 0.4 * u}[side]
        v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
        for i in range(M):
            L = 10 * s + v[i] ** 1.1 * amp + 14 * b * inten * s
            a0 = -half + i * kw + 1.5 * s
            a1 = a0 + kw - 3 * s
            lit = min(1.0, 0.25 + v[i] * 1.1 + 0.4 * b)
            col = (int(150 + 105 * lit), int(190 + 65 * lit), 255, int(235 * eq_a))
            if side == 0:
                box = [R + a0, R - half - L, R + a1, R - half]
            elif side == 2:
                box = [R + a0, R + half, R + a1, R + half + L]
            elif side == 1:
                box = [R + half, R + a0, R + half + L, R + a1]
            else:
                box = [R - half - L, R + a0, R - half, R + a1]
            dl.rounded_rectangle(box, radius=int(3 * s), fill=col)
            if i % 7 in (0, 1, 3, 4, 5) and i < M - 1:  # phím đen giữa hai phím trắng
                c0 = a1 - 0.2 * kw
                c1 = a1 + 0.2 * kw + 3 * s
                Lb = L * 0.6
                if side == 0:
                    bb = [R + c0, R - half - Lb, R + c1, R - half]
                elif side == 2:
                    bb = [R + c0, R + half, R + c1, R + half + Lb]
                elif side == 1:
                    bb = [R + half, R + c0, R + half + Lb, R + c1]
                else:
                    bb = [R - half - Lb, R + c0, R - half, R + c1]
                dl.rounded_rectangle(bb, radius=int(2 * s), fill=(12, 18, 40, int(240 * eq_a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (90, 150, 255), 1.4 + 1.6 * b * inten, 3)


def notes_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng nốt nhạc: nốt nhạc (nốt đơn, nốt móc đôi) liên tục bay ra từ mép thẻ rồi trôi lên, lắc nhẹ, mờ dần; cỡ và
    độ sáng theo phổ ở chỗ sinh ra, kick làm nốt bật xa hơn. Vành chấm sáng mảnh ôm thẻ nhấp theo nhạc."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    if not hasattr(sc, "nts"):
        rng = np.random.default_rng(51)
        n = 70
        sc.nts = {"th": rng.uniform(0, 2 * math.pi, n), "P": rng.uniform(2.4, 4.2, n), "ph": rng.uniform(0, 5, n),
                  "kind": rng.integers(0, 2, n), "out": rng.uniform(40, 110, n), "wob": rng.uniform(0, 6.3, n)}
    g = sc.nts
    half = sc.cs * scale / 2 + 14 * s
    R = int(half + 230 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    life = ((t + g["ph"]) % g["P"]) / g["P"]
    ex, ey = _sq_xy(g["th"])
    pos = np.abs(((g["th"] / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(len(life)):
        q = life[i]
        d = half + (g["out"][i] * (0.4 + 0.9 * v[i]) + 30 * b * inten) * s * min(1.0, q * 3)
        x = R + ex[i] * d + 8 * s * math.sin(t * 2 + g["wob"][i])
        y = R + ey[i] * d - q * 90 * s
        sz = (9 + 16 * v[i] * (0.5 + 0.5 * inten) + 4 * b) * s
        a = int(230 * eq_a * min(1.0, q * 6) * (1 - q) ** 0.8 * (0.5 + 0.5 * min(1.0, v[i] * 1.4)))
        if a < 8:
            continue
        col = (200, 222, 255, a)
        rx, ry = sz * 0.55, sz * 0.4
        if g["kind"][i] == 0:
            dl.ellipse([x - rx, y - ry, x + rx, y + ry], fill=col)
            dl.line([(x + rx - 1, y), (x + rx - 1, y - sz * 2.2)], fill=col, width=max(1, int(2 * s)))
            dl.line([(x + rx - 1, y - sz * 2.2), (x + rx + sz * 0.7, y - sz * 1.5)], fill=col, width=max(1, int(2.4 * s)))
        else:
            x2 = x + sz * 1.6
            for xx in (x, x2):
                dl.ellipse([xx - rx, y - ry, xx + rx, y + ry], fill=col)
                dl.line([(xx + rx - 1, y), (xx + rx - 1, y - sz * 2.2)], fill=col, width=max(1, int(2 * s)))
            dl.line([(x + rx - 1, y - sz * 2.2), (x2 + rx - 1, y - sz * 2.2)], fill=col, width=max(2, int(4 * s)))
    N = 160
    exx, eyy, poss = _sq_dirs(N)
    vv = 0.8 * _eq_vals(bars, k, nb, poss) + 0.2 * _eq_vals(bars, k, nb, poss, 1)
    for i in range(N):
        dd = half + (4 + 22 * vv[i] + 8 * b * inten) * s
        r = (1.2 + 2.2 * vv[i]) * s
        x, y = R + exx[i] * dd, R + eyy[i] * dd
        dl.ellipse([x - r, y - r, x + r, y + r], fill=(210, 230, 255, int(220 * eq_a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (90, 150, 255), 1.5 + 1.5 * b * inten, 2.5)


def slats_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng nan rèm: các thanh sáng ngang như ánh đèn lọt qua nan rèm, vươn ra từ hai cạnh trái/phải thẻ; dài theo phổ
    (trầm ở giữa, cao ở trên/dưới), đầu thanh sáng trắng ấm nhạt dần ra ngoài; kick làm cả dàn vọt dài."""
    s = sc.s
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    cw = sc.cs * scale
    N = 16
    ys = (np.arange(N) + 0.5) / N - 0.5
    pos = np.abs(ys) * 2
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    amp = (300 if lay == 1 else 220) * s * (0.5 + 0.5 * inten)
    R = int(cw / 2 + 420 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    th = cw / N * 0.42
    for i in range(N):
        y = R + ys[i] * cw
        L = 10 * s + v[i] ** 1.1 * amp + 40 * b * inten * s
        steps = 10
        for side in (-1, 1):
            Ls = min(L, 85 * s + 0.25 * L) if (side == 1 and lay == 0) else L  # bên phải là cột chữ: giữ ngắn
            x0 = R + side * (cw / 2 + 10 * s)
            for j in range(steps):
                f0, f1 = j / steps, (j + 1) / steps
                a = int(235 * eq_a * (1 - f0) ** 1.3 * (0.55 + 0.45 * min(1.0, v[i] * 1.5)))
                if a < 6:
                    break
                xa, xb = x0 + side * Ls * f0, x0 + side * Ls * f1
                col = (255, int(235 - 90 * f0), int(220 - 120 * f0), a)
                dl.rectangle([min(xa, xb), y - th / 2, max(xa, xb), y + th / 2], fill=col)
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 90, 70), 1.6 + 1.6 * b * inten, 3)


def _ecg(x):
    G = lambda m, w: np.exp(-((x - m) / w) ** 2)
    return 0.16 * G(-0.28, 0.05) - 0.22 * G(-0.05, 0.018) + 1.0 * G(0, 0.014) - 0.38 * G(0.045, 0.018) + 0.3 * G(0.27, 0.06)


def heartbeat_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng nhịp tim: đường điện tim mảnh chạy vòng quanh thẻ; 3 nhịp (P-QRS-T) chạy quanh viền, đỉnh nhịp cao theo phổ
    và bật mạnh khi kick; phía sau mỗi nhịp sáng rồi nhạt dần như màn hình theo dõi tim; đường nền rung nhẹ theo nhạc."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    half = sc.cs * scale / 2 + 22 * s
    R = int(half + 260 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    N = 720
    u = np.arange(N) / N
    th = u * 2 * math.pi
    ex, ey = _sq_xy(th)
    nrm = np.hypot(ex, ey)
    nx, ny = ex / nrm, ey / nrm
    pos = np.abs((u + 0.25) % 1.0 - 0.5) * 2
    v = 0.75 * _eq_vals(bars, k, nb, pos) + 0.25 * _eq_vals(bars, k, nb, pos, 1)
    heads = (t * 0.075 + np.arange(3) / 3) % 1.0
    disp = 3 * s * np.sin(u * 2 * math.pi * 48 + t * 9) * (0.3 + v)
    bright = np.full(N, 0.28)
    for h in heads:
        d = (u - h + 0.5) % 1.0 - 0.5
        vh = float(np.interp(abs(((h + 0.25) % 1.0) - 0.5) * 2, np.linspace(0, 1, 8), _eq_vals(bars, k, nb, np.linspace(0, 1, 8))))
        A = (34 + 80 * min(1.0, vh) * (0.5 + 0.5 * inten) + 40 * b * inten) * s
        cap = np.where((ex > 0.92) & (lay == 0), 0.45, 1.0)  # cạnh phải sát cột chữ: nhịp thấp hơn
        disp = disp + A * cap * _ecg(d * 1.6)
        tr = np.where(d <= 0, np.exp(d / 0.12), np.exp(-d / 0.01))
        bright = np.maximum(bright, tr)
    px = R + ex * half + nx * disp
    py = R + ey * half + ny * disp
    w = max(2, int(3 * s))
    for i in range(N):
        j = (i + 1) % N
        a = int(240 * eq_a * bright[i])
        if a < 8:
            continue
        dl.line([(px[i], py[i]), (px[j], py[j])], fill=(255, int(150 + 90 * bright[i]), int(140 + 90 * bright[i]), a), width=w)
    for h in heads:
        i = int(h * N) % N
        r = (5 + 4 * b) * s
        dl.ellipse([px[i] - r, py[i] - r, px[i] + r, py[i] + r], fill=(255, 245, 240, int(255 * eq_a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 60, 50), 1.8 + 1.8 * b * inten, 3)


def _petal_poly(x, y, ln, wd, ang, n=10):
    """Đa giác cánh hoa (hình giọt dài) tâm gốc tại (x,y), hướng ang."""
    ca, sa = math.cos(ang), math.sin(ang)
    pts = []
    for j in range(n + 1):
        u = j / n
        r = wd * math.sin(math.pi * u) * (1 - 0.35 * u)
        pts.append((u * ln, r))
    for j in range(n, -1, -1):
        u = j / n
        r = wd * math.sin(math.pi * u) * (1 - 0.35 * u)
        pts.append((u * ln, -r))
    return [(x + px * ca - py * sa, y + px * sa + py * ca) for px, py in pts]


def petals_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng cánh hoa: cánh hoa lục bình tím hồng liên tục bay ra từ mép thẻ, xoay chậm, trôi xa theo phổ ở chỗ bay ra
    rồi mờ dần; kick làm cả loạt bung xa; mép thẻ có viền chấm hoa nhỏ."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    if not hasattr(sc, "pet"):
        rng = np.random.default_rng(31)
        n = 110
        sc.pet = {"th": rng.uniform(0, 2 * math.pi, n), "P": rng.uniform(1.6, 3.0, n), "ph": rng.uniform(0, 3, n),
                  "sp": rng.uniform(110, 260, n), "rot": rng.uniform(-2.5, 2.5, n), "a0": rng.uniform(0, 6.3, n),
                  "sz": rng.uniform(0.7, 1.3, n), "c": rng.uniform(0, 1, n)}
    g = sc.pet
    half = sc.cs * scale / 2 + 10 * s
    R = int(half + 360 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    q = ((t + g["ph"]) % g["P"]) / g["P"]
    ex, ey = _sq_xy(g["th"])
    nrm = np.hypot(ex, ey)
    pos = np.abs(((g["th"] / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(len(q)):
        qq = q[i]
        sp = g["sp"][i] * (0.4 + 1.1 * v[i] + 0.6 * b * inten) * s
        if lay == 0 and ex[i] > 0.5:
            sp *= 0.35
        dist = sp * (1 - (1 - qq) ** 2) * 1.3
        x = R + ex[i] * half + ex[i] / nrm[i] * dist + 14 * s * math.sin(t * 1.7 + g["a0"][i])
        y = R + ey[i] * half + ey[i] / nrm[i] * dist + qq * 40 * s
        a = int(235 * eq_a * min(1.0, qq * 7) * (1 - qq) ** 0.8 * (0.5 + 0.5 * min(1.0, v[i] * 1.5)))
        if a < 8:
            continue
        ln = (16 + 14 * v[i]) * g["sz"][i] * s
        ang = g["a0"][i] + t * g["rot"][i]
        c = g["c"][i]
        col = (int(205 + 40 * c), int(160 + 40 * (1 - c)), 255, a)
        dl.polygon(_petal_poly(x - math.cos(ang) * ln / 2, y - math.sin(ang) * ln / 2, ln, ln * 0.36, ang), fill=col)
    hh = half - 4 * s
    M = 44
    for j in range(M):  # viền chấm hoa
        th = j / M * 2 * math.pi
        px, py = _sq_xy(np.array([th]))
        r = (2.2 + 2.0 * b * inten) * s
        X, Y = R + px[0] * hh, R + py[0] * hh
        dl.ellipse([X - r, Y - r, X + r, Y + r], fill=(235, 215, 255, int((120 + 110 * b * inten) * eq_a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (190, 140, 255), 1.6 + 1.4 * b * inten, 3)


def _heart_poly(x, y, r, n=28):
    pts = []
    for j in range(n):
        a = j / n * 2 * math.pi
        hx = 16 * math.sin(a) ** 3
        hy = -(13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a))
        pts.append((x + hx * r / 16, y + hy * r / 16))
    return pts


def hearts_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng trái tim: tim nhỏ hồng tím bật ra từ mép thẻ, nảy phồng theo phổ rồi bay lên và tan; kick làm cả loạt bật
    ra và phồng to; quanh thẻ có hàng tim tí hon đập theo nhịp."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    if not hasattr(sc, "hrt"):
        rng = np.random.default_rng(52)
        n = 70
        sc.hrt = {"th": rng.uniform(0, 2 * math.pi, n), "P": rng.uniform(1.4, 2.6, n), "ph": rng.uniform(0, 3, n),
                  "sp": rng.uniform(100, 230, n), "sw": rng.uniform(0, 6.3, n), "sz": rng.uniform(0.7, 1.3, n),
                  "c": rng.uniform(0, 1, n)}
    g = sc.hrt
    half = sc.cs * scale / 2 + 10 * s
    R = int(half + 340 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    q = ((t + g["ph"]) % g["P"]) / g["P"]
    ex, ey = _sq_xy(g["th"])
    nrm = np.hypot(ex, ey)
    pos = np.abs(((g["th"] / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(len(q)):
        qq = q[i]
        sp = g["sp"][i] * (0.4 + 1.0 * v[i] + 0.6 * b * inten) * s
        if lay == 0 and ex[i] > 0.5:
            sp *= 0.35
        dist = sp * (1 - (1 - qq) ** 2) * 1.2
        x = R + ex[i] * half + ex[i] / nrm[i] * dist + 12 * s * math.sin(t * 2.2 + g["sw"][i])
        y = R + ey[i] * half + ey[i] / nrm[i] * dist - qq * qq * 110 * s
        a = int(240 * eq_a * min(1.0, qq * 7) * (1 - qq) ** 0.7 * (0.5 + 0.5 * min(1.0, v[i] * 1.5)))
        if a < 8:
            continue
        r = (7 + 11 * v[i] + 6 * b * inten) * g["sz"][i] * s
        c = g["c"][i]
        dl.polygon(_heart_poly(x, y, r), fill=(255, int(130 + 60 * c), int(200 + 50 * c), a))
    hh = half - 2 * s
    M = 28
    for j in range(M):
        th = (j + 0.5) / M * 2 * math.pi
        px, py = _sq_xy(np.array([th]))
        vv = float(_eq_vals(bars, k, nb, np.array([abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2]))[0])
        r = (3.5 + 5 * vv + 3 * b * inten) * s
        dl.polygon(_heart_poly(R + px[0] * hh, R + py[0] * hh, r), fill=(255, 190, 230, int(200 * eq_a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 120, 200), 1.6 + 1.4 * b * inten, 3)


def lilypad_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng lục bình: vòng hoa lục bình (lá xanh + bông tím) ôm quanh mép thẻ, mỗi bông phồng nở theo phổ ở chỗ nó,
    bồng bềnh lên xuống như trôi trên nước; kick làm cả vòng bung ra và một vòng gợn nước tím lan từ mép thẻ."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    half = sc.cs * scale / 2 + 14 * s
    R = int(half + 300 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    kf = _kicks(sc)
    for kk in kf[(kf <= k) & (kf > k - 1.4 * sc.fps)]:  # vòng gợn theo kick
        p = (k - kk) / (1.4 * sc.fps)
        st = 1.0
        hh = half + (20 + 220 * p) * s
        a = int(150 * (1 - p) ** 1.6 * st * eq_a)
        if a > 6:
            dl.rounded_rectangle([R - hh, R - hh, R + hh, R + hh], radius=int((20 + 60 * p) * s), outline=(200, 170, 255, a), width=max(1, int((3 - 2 * p) * s)))
    N = 26
    ths = (np.arange(N) + 0.5) / N * 2 * math.pi + t * 0.05
    ex, ey = _sq_xy(ths)
    nrm = np.hypot(ex, ey)
    pos = np.abs(((ths / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.75 * _eq_vals(bars, k, nb, pos) + 0.25 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(N):
        vv = float(v[i])
        if lay == 0 and ex[i] > 0.5:
            vv *= 0.55
        off = (10 + 70 * vv + 26 * b * inten) * s
        bob = 5 * s * math.sin(t * 1.6 + i * 1.3)
        x = R + ex[i] * half + ex[i] / nrm[i] * off
        y = R + ey[i] * half + ey[i] / nrm[i] * off + bob
        a = int(235 * eq_a)
        lr = (12 + 10 * vv) * s
        dl.ellipse([x - lr * 1.5, y - lr * 0.55 + lr * 0.5, x + lr * 1.5, y + lr * 0.55 + lr * 0.5], fill=(60, 140, 110, int(a * 0.75)))
        fr = (6 + 14 * vv + 5 * b * inten) * s
        for p in range(6):
            ang = p / 6 * 2 * math.pi + i
            dl.polygon(_petal_poly(x, y, fr, fr * 0.42, ang), fill=(int(195 + 40 * vv), 160, 255, a))
        cr = fr * 0.22
        dl.ellipse([x - cr, y - cr, x + cr, y + cr], fill=(255, 225, 120, a))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (180, 140, 255), 1.5 + 1.5 * b * inten, 3)


def bloom_card(sc, frame, card, cx, cy, r, t, out=False):
    """Intro: thẻ nở ra như bông lục bình — mặt nạ hình hoa 6 cánh xoay nhẹ, nở từ tâm làm thẻ hiện dần, cánh hoa tím
    hồng bung ra từ mép bông; thẻ hơi phóng về cỡ thật. Outro (out=True, r: 1 → 0): bông khép lại, cánh hoa rơi."""
    q = r
    if q <= 0.01:
        return
    s = sc.s
    w, h = card.size
    e = q * q * (3 - 2 * q)
    Rmax = math.hypot(w, h) / 2 * 1.15 + 10 * s
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = np.arctan2(yy - h / 2, xx - w / 2) + (1 - e) * 1.2
    dd = np.hypot(xx - w / 2, yy - h / 2)
    shape = 0.72 + 0.28 * np.abs(np.cos(ang * 3)) ** 0.6  # 6 cánh
    shape = shape * (1 - e) + 1.0 * e
    rad = Rmax * e * shape
    m = np.clip((rad - dd) / (8 * s), 0, 1)
    piece = card.copy()
    al = np.asarray(piece.getchannel("A")).astype(np.float32) * m
    piece.putalpha(Image.fromarray(al.astype(np.uint8), "L"))
    sc_ = 1.08 - 0.08 * e
    if abs(sc_ - 1) > 0.002:
        piece = piece.resize((int(w * sc_), int(h * sc_)), Image.BILINEAR)
    px, py = int(cx - piece.width / 2), int(cy - piece.height / 2)
    frame.alpha_composite(piece, (px, py))
    rim = np.exp(-((dd - rad) / (14 * s)) ** 2) * (1 - e) ** 0.5
    ring = Image.new("RGBA", (w, h), (210, 170, 255, 0))
    ring.putalpha(Image.fromarray((np.clip(rim, 0, 1) * 255).astype(np.uint8), "L"))
    if abs(sc_ - 1) > 0.002:
        ring = ring.resize(piece.size, Image.BILINEAR)
    _tint_glow(frame, ring, px, py, (190, 140, 255), 2.0, 4)
    if e < 0.995:
        rng = np.random.default_rng(7)
        lay_ = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        dl = ImageDraw.Draw(lay_)
        for i in range(60):
            a0 = rng.uniform(0, 2 * math.pi)
            sp = rng.uniform(0.6, 1.4)
            rr = (Rmax * 0.5 + rng.uniform(40, 260) * s) * min(1.0, e * 1.3) * sp
            x = cx + math.cos(a0) * rr
            y = cy + math.sin(a0) * rr + (e if not out else 1 - e) * 60 * s
            ln = rng.uniform(12, 26) * s
            aa = int(230 * (1 - e) ** 0.7 * min(1.0, e * 6))
            if aa < 8:
                continue
            c = rng.uniform(0, 1)
            angp = a0 + t * rng.uniform(-3, 3)
            dl.polygon(_petal_poly(x, y, ln, ln * 0.36, angp), fill=(int(205 + 40 * c), int(160 + 40 * (1 - c)), 255, aa))
        frame.alpha_composite(lay_)


def meteor_card(sc, frame, card, cx, cy, r, t, out=False):
    """Intro: một sao băng lớn lao từ góc trên phải vào giữa thẻ, chạm vào thì loé sáng và thẻ hiện ra từ điểm chạm theo vòng
    sáng lan, bụi sao bung ra. Outro (out=True, r: 1 → 0): thẻ tan thành bụi sao trôi chéo xuống trái rồi tắt."""
    q = r
    s = sc.s
    w, h = card.size
    W, H = frame.size
    lay_ = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    hit = 0.3
    if not out and q < hit:  # sao băng đang lao tới
        u = q / hit
        sx, sy = W * 1.05, -H * 0.1
        x, y = sx + (cx - sx) * u, sy + (cy - sy) * u
        dx, dy = cx - sx, cy - sy
        n_ = math.hypot(dx, dy); dx, dy = dx / n_, dy / n_
        L = 520 * s
        for j in range(18):
            f0, f1 = j / 18, (j + 1) / 18
            m = min(1.0, f0 * 3)
            c = (int(255 * (1 - m) + 150 * m), int(255 * (1 - m) + 180 * m), 255)
            dl.line([(x - dx * L * f0, y - dy * L * f0), (x - dx * L * f1, y - dy * L * f1)], fill=c + (int(255 * (1 - f0) ** 1.3),), width=max(2, int(14 * s * (1 - f0 * 0.85))))
        rr = 12 * s
        dl.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(255, 255, 255, 255))
        _tint_glow(frame, lay_, 0, 0, (200, 210, 255), 2.6, 5)
        return
    e = (q - hit) / (1 - hit) if not out else q
    e = max(0.0, min(1.0, e))
    ee = e * e * (3 - 2 * e)
    Rmax = math.hypot(w, h) / 2 + 12 * s
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dd = np.hypot(xx - w / 2, yy - h / 2)
    if out:
        if not hasattr(sc, "_metnoise"):
            sc._metnoise = np.asarray(Image.fromarray((np.random.default_rng(5).random((h // 16 + 1, w // 16 + 1)) * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32) / 255
        thr = sc._metnoise * 0.6 + (xx / w) * 0.4
        m = np.clip((ee * 1.25 - thr) / 0.06, 0, 1)
    else:
        rad = Rmax * ee
        m = np.clip((rad - dd) / (10 * s), 0, 1)
    piece = card.copy()
    al = np.asarray(piece.getchannel("A")).astype(np.float32) * m
    piece.putalpha(Image.fromarray(al.astype(np.uint8), "L"))
    px, py = int(cx - w / 2), int(cy - h / 2)
    frame.alpha_composite(piece, (px, py))
    if not out:
        rim = np.exp(-((dd - Rmax * ee) / (16 * s)) ** 2) * (1 - ee) ** 0.4
        ring = Image.new("RGBA", (w, h), (230, 220, 255, 0))
        ring.putalpha(Image.fromarray((np.clip(rim, 0, 1) * 255).astype(np.uint8), "L"))
        _tint_glow(frame, ring, px, py, (200, 200, 255), 2.2, 4)
        if e < 0.25:
            fl = (1 - e / 0.25)
            rr = (60 + 200 * e) * s
            dl.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(255, 255, 255, int(200 * fl)))
    if ee < 0.995:
        rng = np.random.default_rng(11)
        for i in range(140):
            a0 = rng.uniform(0, 2 * math.pi)
            if out:
                x = cx + rng.uniform(-0.5, 0.5) * w - (1 - ee) * rng.uniform(150, 520) * s
                y = cy + rng.uniform(-0.5, 0.5) * h + (1 - ee) * rng.uniform(100, 380) * s
                aa = int(255 * (1 - ee) * min(1.0, ee * 4 + 0.2) * rng.uniform(0.4, 1))
            else:
                rr = (Rmax * 0.3 + rng.uniform(60, 420) * s) * ee
                x, y = cx + math.cos(a0) * rr, cy + math.sin(a0) * rr
                aa = int(255 * (1 - ee) ** 0.8 * rng.uniform(0.4, 1))
            if aa < 8:
                continue
            sz = rng.uniform(1.5, 4.5) * s
            c = _duo_col((x - cx) / (w / 2))
            dl.ellipse([x - sz, y - sz, x + sz, y + sz], fill=(min(255, c[0] + 70), min(255, c[1] + 70), min(255, c[2] + 50), aa))
            if i % 7 == 0:
                fl = sz * 4
                dl.line([(x - fl, y), (x + fl, y)], fill=(255, 255, 255, aa), width=max(1, int(2 * s)))
                dl.line([(x, y - fl), (x, y + fl)], fill=(255, 255, 255, aa), width=max(1, int(2 * s)))
    _tint_glow(frame, lay_, 0, 0, (220, 210, 255), 2.0, 4)


def cl_starfall(sc, im, p, k):
    """Chuyển cảnh sao băng: khung tối dần sang tím đêm, một sao băng lớn kèm vài sao nhỏ lao chéo qua cả khung,
    vệt sáng quét theo đuôi."""
    if p < 0.02:
        return im
    W, H = sc.W, sc.H
    s = sc.s
    pos = 0.0
    for s0 in sc.cl_sw:
        if abs(k - s0) < int(0.4 * sc.fps):
            pos = (k - s0) / (0.4 * sc.fps)
            break
    fx = (pos + 1) / 2
    out = Image.blend(im, Image.new("RGB", (W, H), (30, 24, 60)), 0.35 * p).convert("RGBA")
    lay_ = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    dx, dy = -0.8, 0.6
    rng = np.random.default_rng(321)
    for i in range(7):
        big = i == 0
        sx = W * (1.15 + rng.uniform(-0.1, 0.25)) if not big else W * 1.2
        sy = H * (rng.uniform(-0.6, 0.4)) if not big else -H * 0.25
        trav = (W * 1.9) * (fx * (1.0 if big else rng.uniform(0.8, 1.2)))
        x, y = sx + dx * trav, sy + dy * trav
        L = (900 if big else rng.uniform(250, 500)) * s
        w0 = (22 if big else 8) * s
        a = int(255 * p)
        for j in range(16):
            f0, f1 = j / 16, (j + 1) / 16
            m = min(1.0, f0 * 3)
            c = (int(255 * (1 - m) + 170 * m), int(255 * (1 - m) + 170 * m), int(255 * (1 - m) + 240 * m))
            dl.line([(x - dx * L * f0, y - dy * L * f0), (x - dx * L * f1, y - dy * L * f1)], fill=c + (int(a * (1 - f0) ** 1.3),), width=max(2, int(w0 * (1 - f0 * 0.85))))
        rr = w0 * 0.9
        dl.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(255, 255, 255, a))
    sm = lay_.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(6))
    out.alpha_composite(sm.resize((W, H), Image.BILINEAR))
    out.alpha_composite(lay_)
    return out.convert("RGB")


def rainwash_card(sc, frame, card, cx, cy, r, t, out=False):
    """Intro: mưa trút xuống thẻ, thẻ hiện dần từ trên xuống theo mép nước nhỏ giọt, vệt mưa sáng chạy dọc thẻ.
    Outro (out=True, r: 1 → 0): thẻ bị mưa rửa trôi từ trên xuống, mép chảy giọt, còn lại vệt mưa rồi tắt."""
    q = max(0.0, min(1.0, r))
    ee = q * q * (3 - 2 * q)
    s = sc.s
    w, h = card.size
    W, H = frame.size
    if not hasattr(sc, "_rwnoise"):
        rg = np.random.default_rng(77)
        drip = np.asarray(Image.fromarray((rg.random((1, w // 10 + 1)) * 255).astype(np.uint8)).resize((w, 1), Image.BICUBIC), np.float32)[0] / 255
        sc._rwnoise = (drip ** 3, rg.uniform(0, 1, (90, 4)))
    drip, rd = sc._rwnoise
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    edge = ee * (h * 1.35) - drip[None, :] * h * 0.35 * (1 - ee * 0.6)
    m = np.clip((edge - yy) / (8 * s), 0, 1)
    if out:
        m = np.where(yy < ((1 - ee) * h * 1.35 - drip[None, :] * h * 0.35), 0, 1).astype(np.float32) * np.clip(ee * 3, 0, 1)
    piece = card.copy()
    al = np.asarray(piece.getchannel("A")).astype(np.float32) * m
    piece.putalpha(Image.fromarray(al.astype(np.uint8), "L"))
    px, py = int(cx - w / 2), int(cy - h / 2)
    frame.alpha_composite(piece, (px, py))
    lay_ = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    vis = (1 - ee) if not out else ee * (1 - ee) * 4
    vis = max(vis, 0.0)
    if vis > 0.02:
        for i in range(90):
            x = px + rd[i, 0] * w * 1.2 - w * 0.1
            qq = (t * (1.6 + rd[i, 1]) + rd[i, 2]) % 1.0
            y = py - h * 0.2 + qq * h * 1.4
            L = (60 + 120 * rd[i, 3]) * s
            a = int(230 * vis * min(1.0, qq * 5) * min(1.0, (1 - qq) * 5))
            dl.line([(x, y - L), (x, y)], fill=(215, 230, 255, a), width=max(1, int(2 * s)))
    # vệt sáng mép nước
    if 0.02 < ee < 0.98:
        ey = py + (ee if not out else 1 - ee) * h * 1.35 - h * 0.15
        for xq in range(0, w, max(2, int(6 * s))):
            yy0 = ey - drip[xq] * h * 0.35 * (1 - ee * 0.6)
            dl.ellipse([px + xq - 3 * s, yy0 - 3 * s, px + xq + 3 * s, yy0 + 3 * s], fill=(235, 245, 255, int(150 * (1 - abs(ee - 0.5) * 2) + 40)))
    _tint_glow(frame, lay_, 0, 0, (180, 205, 255), 2.0, 4)


def cl_rainsheet(sc, im, p, k):
    """Chuyển cảnh màn mưa: một màn mưa dày quét ngang khung từ trái sang phải, khung tối xanh và nhoè dọc theo vệt mưa."""
    if p < 0.02:
        return im
    W, H = sc.W, sc.H
    s = sc.s
    pos = 0.0
    for s0 in sc.cl_sw:
        if abs(k - s0) < int(0.4 * sc.fps):
            pos = (k - s0) / (0.4 * sc.fps)
            break
    fx = (pos + 1) / 2
    sm = im.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.BoxBlur(0)).resize((W // 4, H // 16)).resize((W, H), Image.BILINEAR)
    out = Image.blend(im, sm, 0.45 * p)
    out = Image.blend(out, Image.new("RGB", (W, H), (14, 22, 44)), 0.35 * p).convert("RGBA")
    lay_ = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    rng = np.random.default_rng(555)
    cxs = -W * 0.3 + fx * W * 1.6
    for i in range(420):
        x = cxs + rng.normal(0, W * 0.16)
        y = rng.uniform(-0.1, 1.1) * H + (k % 30) * 40 * s * rng.uniform(0.6, 1.2)
        y = (y % (H * 1.2)) - H * 0.1
        L = rng.uniform(40, 140) * s
        a = int(255 * p * rng.uniform(0.3, 1.0) * math.exp(-((x - cxs) / (W * 0.22)) ** 2))
        if a < 8:
            continue
        dl.line([(x, y - L), (x - L * 0.08, y)], fill=(215, 230, 255, a), width=max(1, int(rng.uniform(1, 3) * s)))
    g = lay_.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(4))
    out.alpha_composite(g.resize((W, H), Image.BILINEAR))
    out.alpha_composite(lay_)
    return out.convert("RGB")


def cl_petalwind(sc, im, p, k):
    """Chuyển cảnh gió hoa: một cơn gió cánh hoa tím hồng thổi chéo qua cả khung, khung mờ nhẹ và ửng tím ở đỉnh."""
    if p < 0.02:
        return im
    W, H = sc.W, sc.H
    s = sc.s
    pos = 0.0
    for s0 in sc.cl_sw:
        if abs(k - s0) < int(0.4 * sc.fps):
            pos = (k - s0) / (0.4 * sc.fps)
            break
    out = Image.blend(im, Image.new("RGB", (W, H), (60, 40, 110)), 0.25 * p)
    if p > 0.3:
        sm = out.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2 * p))
        out = Image.blend(out, sm.resize((W, H), Image.BILINEAR), 0.5 * p)
    out = out.convert("RGBA")
    lay_ = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    rng = np.random.default_rng(123)
    fx = (pos + 1) / 2  # 0 → 1 qua chuyển cảnh
    for i in range(170):
        y0 = rng.uniform(-0.2, 1.2) * H
        sp = rng.uniform(0.8, 1.4)
        x = (rng.uniform(-0.6, 0.0) + fx * 1.8 * sp) * W
        y = y0 + (x / W) * 0.35 * H
        ln = rng.uniform(14, 34) * s
        a = int(235 * p * rng.uniform(0.5, 1))
        c = rng.uniform(0, 1)
        angp = rng.uniform(0, 6.3) + fx * 8
        dl.polygon(_petal_poly(x, y, ln, ln * 0.36, angp), fill=(int(205 + 40 * c), int(160 + 40 * (1 - c)), 255, a))
    out.alpha_composite(lay_)
    return out.convert("RGB")


# ===== Bộ sóng nonstop (17 kiểu mới) =====
def _ns_base(sc, k, bars, scale, extra=340):
    s = sc.s
    half = sc.cs * scale / 2 + 10 * s
    R = int(half + extra * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    return s, k / sc.fps, len(bars[k]), float(sc.pulse_arr[k]), half, R, lay_, ImageDraw.Draw(lay_)


def _ns_emit(sc, key, n, seed, P=(1.4, 2.6), sp=(120, 260)):
    if not hasattr(sc, key):
        rng = np.random.default_rng(seed)
        setattr(sc, key, {"th": rng.uniform(0, 2 * math.pi, n), "P": rng.uniform(*P, n), "ph": rng.uniform(0, 3, n),
                          "sp": rng.uniform(*sp, n), "r0": rng.uniform(0, 6.3, n), "sz": rng.uniform(0.7, 1.3, n),
                          "c": rng.uniform(0, 1, n), "w": rng.uniform(-2.5, 2.5, n)})
    return getattr(sc, key)


def _ns_particles(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a, key, n, seed, draw, glow, rise=60, P=(1.4, 2.6), sp=(120, 260), extra=340, side_text=False):
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra)
    g = _ns_emit(sc, key, n, seed, P, sp)
    q = ((t + g["ph"]) % g["P"]) / g["P"]
    ex, ey = _sq_xy(g["th"])
    nrm = np.hypot(ex, ey)
    pos = np.abs(((g["th"] / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(n):
        qq = q[i]
        if side_text and lay == 0 and ex[i] > 0.5:
            continue
        d = g["sp"][i] * (0.4 + 1.1 * v[i] + 0.6 * b * inten) * s * (1 - (1 - qq) ** 2) * 1.25
        x = R + ex[i] * half + ex[i] / nrm[i] * d
        y = R + ey[i] * half + ey[i] / nrm[i] * d - qq * qq * rise * s
        a = int(240 * eq_a * min(1.0, qq * 7) * (1 - qq) ** 0.8 * (0.45 + 0.55 * min(1.0, v[i] * 1.5)))
        if a >= 8:
            draw(dl, x, y, a, float(v[i]), g, i, t, s, b * inten, qq)
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), glow, 1.6 + 1.4 * b * inten, 3)


def _star_poly(x, y, r, n=5, inner=0.45, rot=0.0):
    return [(x + math.cos(rot + j * math.pi / n) * (r if j % 2 == 0 else r * inner),
             y + math.sin(rot + j * math.pi / n) * (r if j % 2 == 0 else r * inner)) for j in range(2 * n)]


def radial_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Vòng phổ tròn: 120 thanh bo tròn toả từ một vòng tròn sau thẻ, màu chuyển cầu vồng chậm quanh vòng."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    N = 120
    th = np.arange(N) / N * 2 * math.pi - math.pi / 2
    pos = np.abs((np.arange(N) / N) - 0.5) * 2
    v = 0.75 * _eq_vals(bars, k, nb, pos) + 0.25 * _eq_vals(bars, k, nb, pos, 1)
    r0 = half * 1.42 + 6 * s * b * inten
    for i in range(N):
        L = (6 + 150 * v[i] ** 1.2 + 20 * b * inten) * s
        c, si = math.cos(th[i]), math.sin(th[i])
        hue = (i / N + t * 0.05) % 1.0
        col = tuple(int(150 + 105 * (0.5 + 0.5 * math.cos(2 * math.pi * (hue + o)))) for o in (0, 0.33, 0.66))
        dl.line([(R + c * r0, R + si * r0), (R + c * (r0 + L), R + si * (r0 + L))], fill=col + (int(235 * eq_a),), width=max(2, int(5 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (200, 220, 255), 1.6 + 1.2 * b * inten, 3)


def floorbars_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Thanh sàn phản chiếu: hàng thanh dày đứng dưới đáy thẻ (trầm ở giữa), có bóng phản chiếu mờ phía dưới."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    N = 40
    xs = np.linspace(-1.55, 1.55, N)
    pos = np.abs(xs) / 1.55
    v = 0.75 * _eq_vals(bars, k, nb, pos) + 0.25 * _eq_vals(bars, k, nb, pos, 1)
    y0 = R + half + 30 * s
    bw = 2 * 1.55 * half / N * 0.62
    for i in range(N):
        x = R + xs[i] * half
        L = (8 + 230 * v[i] ** 1.15 + 25 * b * inten) * s
        dl.rounded_rectangle([x - bw / 2, y0 - L, x + bw / 2, y0], radius=int(bw / 2), fill=(255, 200, 120, int(235 * eq_a)))
        dl.rounded_rectangle([x - bw / 2, y0 + 6 * s, x + bw / 2, y0 + 6 * s + L * 0.45], radius=int(bw / 2), fill=(255, 200, 120, int(70 * eq_a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 160, 80), 1.8 + 1.2 * b * inten, 3)


def dotcols_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Cột chấm tròn hai bên thẻ: mỗi cột là chồng chấm tròn sáng lên theo phổ, chấm trên cùng rơi chậm (giữ đỉnh)."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    M = 9
    if not hasattr(sc, "dcpk"):
        sc.dcpk = np.zeros(2 * M)
    pos = np.r_[np.linspace(0, 1, M), np.linspace(0, 1, M)]
    v = _eq_vals(bars, k, nb, pos)
    sc.dcpk = np.maximum(sc.dcpk - 0.02, v)
    step = 22 * s
    for j in range(2 * M):
        side = -1 if j < M else 1
        col_i = j % M
        x = R + side * (half + 40 * s + col_i * step)
        nd = int(2 + v[j] * 16 + 2 * b * inten)
        for d in range(nd):
            y = R + half - d * step
            fr = d / 18
            col = (int(80 + 175 * fr), int(255 - 120 * fr), 220, int(230 * eq_a))
            dl.ellipse([x - 7 * s, y - 7 * s, x + 7 * s, y + 7 * s], fill=col)
        yp = R + half - int(2 + sc.dcpk[j] * 16) * step
        dl.ellipse([x - 7 * s, yp - 7 * s, x + 7 * s, yp + 7 * s], outline=(255, 255, 255, int(220 * eq_a)), width=max(1, int(2 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (120, 255, 220), 1.6 + 1.2 * b * inten, 3)


def wavelines_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Dải sóng ngang: 5 đường sóng mảnh chạy ngang khung sau thẻ, biên độ theo phổ, lệch pha tạo dải lụa sóng."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    lay_ = Image.new("RGBA", (sc.W, sc.H), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    xs = np.linspace(0, sc.W, 160)
    pos = np.abs(xs / sc.W - 0.5) * 2
    v = 0.7 * _eq_vals(bars, k, nb, 1 - pos) + 0.3 * _eq_vals(bars, k, nb, 1 - pos, 2)
    for j in range(5):
        amp = (40 + 220 * v) * s * (1 - 0.15 * j) * (0.6 + 0.4 * inten) + 20 * b * inten * s
        ys = cy + np.sin(xs / sc.W * (6 + j) * math.pi + t * (1.4 + 0.3 * j) + j) * amp
        col = (int(120 + 30 * j), int(180 - 10 * j), 255, int((200 - 30 * j) * eq_a))
        dl.line(list(zip(xs, ys)), fill=col, width=max(1, int((3 - 0.4 * j) * s)))
    _tint_glow(frame, lay_, 0, 0, (130, 170, 255), 1.6 + 1.2 * b * inten, 3)


def stars5_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sao năm cánh: sao vàng trắng bắn ra từ mép thẻ, xoay và nhỏ dần."""
    def draw(dl, x, y, a, v, g, i, t, s, bb, qq):
        r = (8 + 12 * v + 5 * bb) * g["sz"][i] * s * (1 - 0.5 * qq)
        dl.polygon(_star_poly(x, y, r, 5, 0.45, g["r0"][i] + t * g["w"][i]), fill=(255, int(220 + 30 * g["c"][i]), 150, a))
    _ns_particles(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a, "ns_st5", 80, 61, draw, (255, 210, 110))


def _butterfly(dl, x, y, r, ang, flap, col):
    ca, sa = math.cos(ang), math.sin(ang)
    for side in (-1, 1):
        for (lx, ly, rr) in ((0.55, -0.35, 0.62), (0.45, 0.42, 0.42)):
            px, py = side * lx * r * flap, ly * r
            X, Y = x + px * ca - py * sa, y + px * sa + py * ca
            dl.ellipse([X - rr * r * flap, Y - rr * r, X + rr * r * flap, Y + rr * r], fill=col)
    dl.line([(x - 0.5 * r * sa, y + 0.5 * r * ca), (x + 0.5 * r * sa, y - 0.5 * r * ca)], fill=(40, 30, 50, col[3]), width=max(1, int(r * 0.15)))


def butterflies_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Bướm: bướm xanh tím bay ra từ mép thẻ, vỗ cánh theo nhịp, lượn lên."""
    def draw(dl, x, y, a, v, g, i, t, s, bb, qq):
        r = (11 + 12 * v + 4 * bb) * g["sz"][i] * s
        flap = 0.35 + 0.65 * abs(math.sin(t * 9 + g["r0"][i]))
        c = g["c"][i]
        _butterfly(dl, x, y, r, 0.4 * math.sin(t + i), flap, (int(110 + 120 * c), int(150 + 60 * (1 - c)), 255, a))
    _ns_particles(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a, "ns_bf", 46, 62, draw, (150, 170, 255), rise=120, P=(2.4, 3.6))


def lightning_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Tia sét: 10 nhánh sét gấp khúc phóng ra từ cạnh thẻ, dài theo phổ, đổi hình mỗi 2 khung; kick loé trắng."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    rng = np.random.default_rng(k // 2)
    N = 10
    for i in range(N):
        th = (i + 0.5) / N * 2 * math.pi + 0.3
        ex, ey = _sq_xy(np.array([th]))
        pos = abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
        v = float(_eq_vals(bars, k, nb, np.array([pos]))[0])
        L = (30 + 260 * v ** 1.2 + 60 * b * inten) * s
        x, y = R + ex[0] * half, R + ey[0] * half
        dx, dy = math.cos(th), math.sin(th)
        pts = [(x, y)]
        segs = 7
        for j in range(1, segs + 1):
            d = L * j / segs
            off = rng.normal(0, 14 * s)
            pts.append((x + dx * d - dy * off, y + dy * d + dx * off))
        a = int(240 * eq_a * (0.4 + 0.6 * min(1, v * 1.4)))
        dl.line(pts, fill=(200, 220, 255, a), width=max(1, int(3 * s)))
        dl.line(pts, fill=(255, 255, 255, a), width=max(1, int(1.2 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (120, 150, 255), 2.2 + 2.0 * b * inten, 4)


def hexpulse_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Lục giác nhịp: 4 viền lục giác lồng nhau xoay ngược chiều quanh thẻ, giãn theo dải tần riêng; kick bật ra."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    for j in range(4):
        v = float(_eq_vals(bars, k, nb, np.array([j / 3.0]))[0])
        r = half * 1.45 + (20 + 70 * j) * s + 60 * v * s + 18 * b * inten * s
        rot = t * (0.3 if j % 2 == 0 else -0.25) + j * 0.3
        pts = [(R + math.cos(rot + q * math.pi / 3) * r, R + math.sin(rot + q * math.pi / 3) * r) for q in range(6)]
        col = (int(120 + 40 * j), 255 - 30 * j, int(200 + 15 * j), int((230 - 40 * j) * eq_a))
        dl.line(pts + [pts[0]], fill=col, width=max(1, int((4 - 0.7 * j) * s + 3 * v * s)), joint="curve")
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (110, 255, 210), 1.8 + 1.4 * b * inten, 3)


def shards_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Mảnh tam giác: mảnh kính tam giác cyan hồng văng ra từ mép thẻ, xoay lấp lánh."""
    def draw(dl, x, y, a, v, g, i, t, s, bb, qq):
        r = (9 + 13 * v + 4 * bb) * g["sz"][i] * s
        rot = g["r0"][i] + t * g["w"][i] * 1.5
        pts = [(x + math.cos(rot + j * 2.1) * r, y + math.sin(rot + j * 2.1) * r) for j in range(3)]
        c = g["c"][i]
        dl.polygon(pts, fill=(int(120 + 135 * c), int(230 - 100 * c), 255, a))
    _ns_particles(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a, "ns_sh", 90, 63, draw, (180, 150, 255), rise=20)


def leaves_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Lá bay: lá xanh non bay ra từ mép thẻ, lật xoay như gió thổi."""
    def draw(dl, x, y, a, v, g, i, t, s, bb, qq):
        ln = (18 + 16 * v + 5 * bb) * g["sz"][i] * s
        ang = g["r0"][i] + t * g["w"][i]
        c = g["c"][i]
        dl.polygon(_petal_poly(x, y, ln, ln * 0.33 * abs(math.cos(t * 3 + g["r0"][i])) + ln * 0.08, ang),
                   fill=(int(90 + 80 * c), int(200 + 40 * c), int(90 + 40 * c), a))
    _ns_particles(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a, "ns_lf", 90, 64, draw, (140, 255, 140), rise=-40, P=(1.8, 3.0))


def orbits_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Quỹ đạo: 3 vòng elip nghiêng quanh thẻ, trên mỗi vòng có quả cầu sáng chạy kèm đuôi, cỡ theo phổ."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    for j in range(3):
        v = float(_eq_vals(bars, k, nb, np.array([j / 2.0]))[0])
        ax, ay = half * (1.55 + 0.18 * j) + 30 * v * s, half * (0.55 + 0.12 * j)
        tilt = (-0.5 + 0.5 * j)
        ct, st_ = math.cos(tilt), math.sin(tilt)
        def P(u):
            px, py = ax * math.cos(u), ay * math.sin(u)
            return R + px * ct - py * st_, R + px * st_ + py * ct
        pts = [P(u) for u in np.linspace(0, 2 * math.pi, 90)]
        dl.line(pts, fill=(255, 255, 255, int(60 * eq_a)), width=max(1, int(1.5 * s)))
        for q in range(2):
            u0 = t * (1.2 - 0.25 * j) + q * math.pi + j
            for tail in range(14):
                x, y = P(u0 - tail * 0.05)
                r = (6 + 16 * v + 5 * b * inten) * s * (1 - tail / 15)
                col = ((255, 140, 200), (140, 200, 255), (255, 220, 120))[j]
                dl.ellipse([x - r, y - r, x + r, y + r], fill=col + (int(230 * eq_a * (1 - tail / 15)),))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (220, 180, 255), 1.8 + 1.4 * b * inten, 3)


def eqrings_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Vòng tròn đồng tâm: 6 vòng tròn mảnh sau thẻ, mỗi vòng phình theo một dải tần, đứt nét xoay."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    for j in range(6):
        v = float(_eq_vals(bars, k, nb, np.array([j / 5.0]))[0])
        r = half * 1.4 + (18 + 34 * j) * s + 50 * v * s + 10 * b * inten * s
        rot = t * (0.4 - 0.13 * j) * 60
        n_d = 24 + 6 * j
        col = (255, int(120 + 20 * j), int(90 + 25 * j), int((235 - 25 * j) * eq_a))
        for q in range(n_d):
            a0 = rot + q * 360 / n_d
            dl.arc([R - r, R - r, R + r, R + r], a0, a0 + 360 / n_d * (0.35 + 0.5 * v), fill=col, width=max(1, int((3 + 3 * v) * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 150, 100), 1.8 + 1.2 * b * inten, 3)


def comets_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sao chổi: vệt sao chổi dài bay vòng cung từ mép thẻ ra ngoài, đầu sáng trắng đuôi xanh."""
    def draw(dl, x, y, a, v, g, i, t, s, bb, qq):
        ang = g["th"][i] + 0.9
        L = (40 + 60 * v) * s
        dl.line([(x, y), (x - math.cos(ang) * L, y - math.sin(ang) * L)], fill=(140, 220, 255, int(a * 0.6)), width=max(1, int((2 + 3 * v) * s)))
        r = (3 + 4 * v + 2 * bb) * s
        dl.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, a))
    _ns_particles(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a, "ns_cm", 60, 65, draw, (120, 200, 255), rise=0, sp=(180, 320))


def confetti_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Pháo giấy: mảnh giấy chữ nhật nhiều màu bắn ra từ mép thẻ, lật và rơi xuống."""
    pal = ((255, 90, 120), (255, 210, 80), (90, 210, 255), (140, 255, 140), (210, 140, 255))
    def draw(dl, x, y, a, v, g, i, t, s, bb, qq):
        w_, h_ = (8 + 6 * v) * s, (4 + 3 * v) * s * abs(math.cos(t * 6 + g["r0"][i]))
        ang = g["r0"][i] + t * g["w"][i] * 2
        ca, sa = math.cos(ang), math.sin(ang)
        pts = [(x + px * ca - py * sa, y + px * sa + py * ca) for px, py in ((-w_, -h_), (w_, -h_), (w_, h_), (-w_, h_))]
        dl.polygon(pts, fill=pal[i % 5] + (a,))
    _ns_particles(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a, "ns_cf", 110, 66, draw, (255, 255, 255), rise=-90)


def rainbowbars_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Thanh cầu vồng 4 cạnh: thanh mảnh chạy dọc 4 cạnh thẻ hướng ra ngoài, màu cầu vồng trôi quanh thẻ."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    N = 96
    ths = (np.arange(N) + 0.5) / N * 2 * math.pi
    ex, ey = _sq_xy(ths)
    nrm = np.hypot(ex, ey)
    pos = np.abs(((ths / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.75 * _eq_vals(bars, k, nb, pos) + 0.25 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(N):
        x0, y0 = R + ex[i] * (half + 8 * s), R + ey[i] * (half + 8 * s)
        L = (5 + 120 * v[i] ** 1.2 + 15 * b * inten) * s
        hue = (i / N - t * 0.08) % 1.0
        col = tuple(int(140 + 115 * (0.5 + 0.5 * math.cos(2 * math.pi * (hue + o)))) for o in (0, 0.33, 0.66))
        dl.line([(x0, y0), (x0 + ex[i] / nrm[i] * L, y0 + ey[i] / nrm[i] * L)], fill=col + (int(235 * eq_a),), width=max(2, int(4 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 255, 255), 1.3 + 1.2 * b * inten, 3)


def plexus_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Mạng nút: 60 điểm sáng trôi quanh thẻ nối với nhau bằng đường mảnh khi đủ gần; nhạc mạnh điểm đẩy ra xa."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    if not hasattr(sc, "_nsplx"):
        rng = np.random.default_rng(67)
        sc._nsplx = (rng.uniform(0, 2 * math.pi, 60), rng.uniform(1.15, 1.9, 60), rng.uniform(-0.25, 0.25, 60), rng.uniform(0, 6.3, 60))
    th0, rr, w, ph = sc._nsplx
    pos = np.abs(((th0 / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = _eq_vals(bars, k, nb, pos)
    th = th0 + t * w
    ex, ey = _sq_xy(th)
    rad = half * (rr + 0.25 * v + 0.08 * b * inten) + 10 * s * np.sin(t + ph)
    X, Y = R + ex * rad, R + ey * rad
    for i in range(60):
        for j in range(i + 1, 60):
            d = math.hypot(X[i] - X[j], Y[i] - Y[j])
            if d < 150 * s:
                dl.line([(X[i], Y[i]), (X[j], Y[j])], fill=(160, 220, 255, int(160 * eq_a * (1 - d / (150 * s)))), width=max(1, int(1.2 * s)))
    for i in range(60):
        r = (2.5 + 5 * v[i]) * s
        dl.ellipse([X[i] - r, Y[i] - r, X[i] + r, Y[i] + r], fill=(230, 245, 255, int(240 * eq_a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (120, 190, 255), 1.6 + 1.2 * b * inten, 3)


def dotgrid_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Lưới chấm: lưới chấm tròn phủ quanh thẻ, chấm phồng và sáng theo phổ ở khoảng cách tới thẻ, gợn lan theo kick."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=380)
    step = 34 * s
    n = int(R * 2 / step)
    kf = _kicks(sc)
    last = kf[kf <= k]
    age = (k - last[-1]) / sc.fps if len(last) else 9
    for gx in range(n + 1):
        for gy in range(n + 1):
            x, y = gx * step + (2 * R - n * step) / 2, gy * step + (2 * R - n * step) / 2
            dx, dy = abs(x - R), abs(y - R)
            if dx < half + 12 * s and dy < half + 12 * s:
                continue
            d = max(dx, dy) - half
            pos = min(1.0, d / (360 * s))
            v = float(_eq_vals(bars, k, nb, np.array([pos]))[0])
            wave = math.exp(-((d - age * 500 * s) / (40 * s)) ** 2) if age < 1.2 else 0
            r = (1.5 + 6 * v * (1 - pos) + 5 * wave) * s
            a = int(220 * eq_a * (1 - pos) ** 0.8)
            if a > 8:
                dl.ellipse([x - r, y - r, x + r, y + r], fill=(255, 170, 230, a))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 130, 210), 1.6 + 1.2 * b * inten, 3)


NS_EQ = {"radial": radial_eq, "floorbars": floorbars_eq, "dotcols": dotcols_eq, "wavelines": wavelines_eq,
         "stars5": stars5_eq, "butterflies": butterflies_eq, "lightning": lightning_eq, "hexpulse": hexpulse_eq,
         "shards": shards_eq, "leaves": leaves_eq, "orbits": orbits_eq, "eqrings": eqrings_eq, "comets": comets_eq,
         "confetti": confetti_eq, "rainbowbars": rainbowbars_eq, "plexus": plexus_eq, "dotgrid": dotgrid_eq}


# ===== Bộ sóng nonstop đợt 2 (10 kiểu mới) =====
def _hsv(h, s_=0.6, v_=1.0):
    import colorsys
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s_, v_)
    return (int(r * 255), int(g * 255), int(b * 255))


def spiral_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Xoắn ốc chấm: 4 nhánh xoắn chấm sáng quay quanh thẻ, chấm phồng theo phổ."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    M = 26
    for arm in range(4):
        for j in range(M):
            f = j / (M - 1)
            pos = f
            v = float(0.75 * _eq_vals(bars, k, nb, np.array([pos]))[0] + 0.25 * _eq_vals(bars, k, nb, np.array([pos]), 1)[0])
            ang = arm * math.pi / 2 + f * 2.6 + t * 0.6
            r = half * 1.3 + f * 300 * s + 20 * s * b * inten
            x, y = R + math.cos(ang) * r, R + math.sin(ang) * r
            rr = (3 + 11 * v + 3 * b * inten) * s * (1.1 - 0.5 * f)
            col = _hsv(0.55 + 0.25 * f + 0.05 * arm)
            dl.ellipse([x - rr, y - rr, x + rr, y + rr], fill=col + (int(230 * eq_a * (1 - 0.5 * f)),))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (180, 210, 255), 1.6 + 1.3 * b * inten, 3)


def lasers_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Tia laser: 8 chùm tia mảnh bắn ra từ 4 góc thẻ, quét qua lại, dài và sáng theo phổ."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=520)
    cols = [(255, 60, 160), (60, 220, 255), (160, 90, 255), (60, 255, 170)]
    for c_ in range(4):
        sx, sy = (-1 if c_ in (0, 3) else 1), (-1 if c_ < 2 else 1)
        x0, y0 = R + sx * half, R + sy * half
        base = math.atan2(sy, sx)
        for j in range(5):
            pos = (j / 4)
            v = float(_eq_vals(bars, k, nb, np.array([pos]))[0])
            ang = base + (j - 2) * 0.22 + 0.35 * math.sin(t * 0.9 + c_ * 1.3 + j)
            L = (120 + 420 * v + 80 * b * inten) * s
            dl.line([(x0, y0), (x0 + math.cos(ang) * L, y0 + math.sin(ang) * L)], fill=cols[(c_ + j) % 4] + (int(220 * eq_a * (0.4 + 0.6 * v)),), width=max(2, int(3 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (220, 140, 255), 2.0 + 1.4 * b * inten, 4)


def pixels_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Pixel 8-bit: cột ô vuông xếp chồng quanh 4 cạnh thẻ, ô sáng lên theo phổ như màn hình game cũ."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    N = 14
    cell = 2 * half / N
    pal = [(255, 90, 120), (255, 200, 80), (120, 230, 120), (90, 180, 255)]
    for side in range(4):
        for i in range(N):
            pos = abs(i / (N - 1) - 0.5) * 2
            v = float(0.8 * _eq_vals(bars, k, nb, np.array([pos]))[0] + 0.2 * _eq_vals(bars, k, nb, np.array([pos]), 1)[0])
            n_on = int(1 + 7 * v + 2 * b * inten)
            for q in range(n_on):
                off = half + 12 * s + q * cell * 0.9
                u = -half + (i + 0.5) * cell
                if side == 0: x, y = R + u, R - off
                elif side == 1: x, y = R + off, R + u
                elif side == 2: x, y = R - u, R + off
                else: x, y = R - off, R - u
                hw = cell * 0.36
                dl.rectangle([x - hw, y - hw, x + hw, y + hw], fill=pal[min(3, q // 2)] + (int(235 * eq_a * (1 - q / 12)),))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 220, 150), 1.4 + 1.2 * b * inten, 2)


def fireworks_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Pháo hoa: mỗi kick bắn một chùm pháo hoa nổ tung ở quanh thẻ, tàn rơi và tắt dần; vành chấm nhỏ ôm thẻ."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=420)
    kf = _kicks(sc)
    rec = kf[(kf <= k) & (kf > k - int(1.6 * sc.fps))]
    for kk in rec:
        rng = np.random.default_rng(int(kk) * 7 + 3)
        ang = rng.uniform(0, 2 * math.pi)
        ex, ey = _sq_xy(np.array([ang]))
        dist = half + rng.uniform(140, 300) * s
        nrm = math.hypot(ex[0], ey[0])
        bx, by = R + ex[0] / nrm * dist, R + ey[0] / nrm * dist
        age = (k - kk) / sc.fps / 1.6
        col = _hsv(rng.uniform(0, 1), 0.55)
        n = 26
        for j in range(n):
            a2 = j / n * 2 * math.pi + rng.uniform(-0.1, 0.1)
            d = (1 - (1 - age) ** 2.2) * rng.uniform(90, 150) * s
            x, y = bx + math.cos(a2) * d, by + math.sin(a2) * d + age * age * 60 * s
            rr = 3.2 * s * (1 - age * 0.6)
            dl.ellipse([x - rr, y - rr, x + rr, y + rr], fill=col + (int(255 * eq_a * (1 - age) ** 1.2),))
    N = 64
    th = np.arange(N) / N * 2 * math.pi
    ex, ey = _sq_xy(th)
    pos = np.abs((np.arange(N) / N + 0.25) % 1.0 - 0.5) * 2
    v = _eq_vals(bars, k, nb, pos)
    for i in range(N):
        nr = math.hypot(ex[i], ey[i])
        d = (14 + 26 * v[i]) * s
        x, y = R + ex[i] * half + ex[i] / nr * d, R + ey[i] * half + ey[i] / nr * d
        rr = (2 + 3 * v[i]) * s
        dl.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(255, 235, 200, int(200 * eq_a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 210, 160), 1.8 + 1.4 * b * inten, 3)


def neonrain_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Mưa neon: vệt sáng dọc rơi xuống hai bên thẻ, vệt dài và nhanh hơn khi nhạc mạnh."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=460)
    if not hasattr(sc, "_nsrain"):
        rng = np.random.default_rng(91)
        sc._nsrain = (rng.uniform(-1, 1, 70), rng.uniform(0, 1, 70), rng.uniform(0.7, 1.4, 70), rng.uniform(0, 1, 70))
    xs, ph, spd, hue = sc._nsrain
    H2 = 2 * R
    for i in range(70):
        side = 1 if xs[i] >= 0 else -1
        x = R + side * (half + 30 * s + abs(xs[i]) * 380 * s)
        pos = abs(xs[i])
        v = float(_eq_vals(bars, k, nb, np.array([pos]))[0])
        y = ((ph[i] + t * 0.45 * spd[i]) % 1.0) * H2
        L = (40 + 160 * v + 40 * b * inten) * s
        col = _hsv(0.5 + 0.35 * hue[i], 0.55)
        dl.line([(x, y - L), (x, y)], fill=col + (int(230 * eq_a * (0.35 + 0.65 * v)),), width=max(2, int(3 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (160, 200, 255), 1.7 + 1.3 * b * inten, 3)


def helix_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Chuỗi xoắn kép: hai sợi chấm xoắn như ADN chạy dọc hai bên thẻ, nối nhau bằng vạch sáng theo phổ."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    M = 22
    for side in (-1, 1):
        xc = R + side * (half + 120 * s)
        for j in range(M):
            f = j / (M - 1)
            y = R - half * 1.25 + f * half * 2.5
            pos = abs(f - 0.5) * 2
            v = float(0.75 * _eq_vals(bars, k, nb, np.array([pos]))[0] + 0.25 * _eq_vals(bars, k, nb, np.array([pos]), 1)[0])
            amp = (40 + 70 * v + 15 * b * inten) * s
            ph = f * 2 * math.pi * 1.6 + t * 1.8 * side
            x1, x2 = xc + math.sin(ph) * amp, xc - math.sin(ph) * amp
            dl.line([(x1, y), (x2, y)], fill=(170, 240, 255, int(110 * eq_a * (0.4 + v))), width=max(1, int(2 * s)))
            for xx, cc in ((x1, (120, 230, 255)), (x2, (255, 140, 220))):
                rr = (3.5 + 5 * v) * s
                dl.ellipse([xx - rr, y - rr, xx + rr, y + rr], fill=cc + (int(235 * eq_a),))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (180, 200, 255), 1.6 + 1.3 * b * inten, 3)


def glyphs_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Hình học bay: vòng tròn, dấu cộng, tam giác viền trôi ra từ mép thẻ, xoay nhẹ, to lên theo nhạc."""
    def draw(dl, x, y, a, v, g, i, t, s, bb, qq):
        sz = (10 + 16 * v + 6 * bb) * s * g["sz"][i]
        kind = i % 3
        col = _hsv(0.45 + 0.4 * g["c"][i], 0.45) + (a,)
        w = max(2, int(3 * s))
        rot = g["r0"][i] + t * g["w"][i]
        if kind == 0:
            dl.ellipse([x - sz, y - sz, x + sz, y + sz], outline=col, width=w)
        elif kind == 1:
            c, si = math.cos(rot) * sz, math.sin(rot) * sz
            dl.line([(x - c, y - si), (x + c, y + si)], fill=col, width=w)
            dl.line([(x + si, y - c), (x - si, y + c)], fill=col, width=w)
        else:
            pts = [(x + math.cos(rot + j * 2.094) * sz, y + math.sin(rot + j * 2.094) * sz) for j in range(3)]
            dl.polygon(pts, outline=col)
            dl.line(pts + [pts[0]], fill=col, width=w)
    _ns_particles(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a, "_nsglyph", 46, 33, draw, (200, 230, 255), rise=30)


def squares_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Khung vuông lồng nhau: 6 khung viền xoay ngược chiều nhau quanh thẻ, giãn ra theo dải tần và kick."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    for j in range(6):
        pos = j / 5
        v = float(0.75 * _eq_vals(bars, k, nb, np.array([pos]))[0] + 0.25 * _eq_vals(bars, k, nb, np.array([pos]), 1)[0])
        r = half * (1.18 + 0.16 * j) + (30 * v + 14 * b * inten) * s
        rot = t * (0.25 + 0.08 * j) * (1 if j % 2 else -1) + j * 0.3
        pts = [(R + math.cos(rot + q * math.pi / 2 + math.pi / 4) * r * 1.414, R + math.sin(rot + q * math.pi / 2 + math.pi / 4) * r * 1.414) for q in range(4)]
        col = _hsv(0.08 + 0.1 * j, 0.55)
        dl.line(pts + [pts[0]], fill=col + (int(230 * eq_a * (0.35 + 0.65 * v) * (1 - 0.1 * j)),), width=max(2, int((2 + 3 * v) * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 200, 150), 1.6 + 1.3 * b * inten, 3)


def mandala_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Hoa văn mandala: 3 vòng cánh hình giọt quay chậm quanh thẻ, cánh dài ra theo phổ."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    for ring, (N, col, sp) in enumerate(((24, (255, 210, 120), 0.12), (36, (255, 150, 200), -0.08), (48, (170, 200, 255), 0.05))):
        for i in range(N):
            pos = abs(i / N - 0.5) * 2
            v = float(_eq_vals(bars, k, nb, np.array([pos]))[0])
            ang = i / N * 2 * math.pi + t * sp
            r0 = half * (1.3 + 0.12 * ring)
            L = (18 + 60 * v + 15 * b * inten) * s * (1 + 0.3 * ring)
            wd = (6 + 4 * v) * s
            c, si = math.cos(ang), math.sin(ang)
            px, py = -si, c
            pts = [(R + c * r0, R + si * r0), (R + c * (r0 + L * 0.5) + px * wd, R + si * (r0 + L * 0.5) + py * wd),
                   (R + c * (r0 + L), R + si * (r0 + L)), (R + c * (r0 + L * 0.5) - px * wd, R + si * (r0 + L * 0.5) - py * wd)]
            dl.polygon(pts, fill=col + (int(190 * eq_a * (0.4 + 0.6 * v)),))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 210, 180), 1.5 + 1.2 * b * inten, 3)


def scopering_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Vòng dao động ký: đường sóng liền mạch chạy vòng quanh thẻ như màn hình máy đo, 3 lớp màu lệch nhau."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    N = 220
    th = np.arange(N + 1) / N * 2 * math.pi
    pos = np.abs((np.arange(N + 1) / N + 0.25) % 1.0 - 0.5) * 2
    for layer, (col, lag, ph) in enumerate((((80, 255, 200), 0, 0.0), ((80, 160, 255), 2, 1.3), ((255, 90, 200), 4, 2.6))):
        v = _eq_vals(bars, k, nb, pos, lag)
        wob = np.sin(th * 18 + t * 6 + ph) * (0.4 + v)
        ex, ey = _sq_xy(th)
        nr = np.hypot(ex, ey)
        d = (34 + 60 * v * wob + 10 * b * inten) * s + half * 0.12
        pts = [(R + ex[i] * half + ex[i] / nr[i] * d[i], R + ey[i] * half + ey[i] / nr[i] * d[i]) for i in range(N + 1)]
        dl.line(pts, fill=col + (int(220 * eq_a * (1 - 0.2 * layer)),), width=max(2, int(3 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (140, 230, 255), 1.8 + 1.3 * b * inten, 3)


NS_EQ2 = {"spiral": spiral_eq, "lasers": lasers_eq, "pixels": pixels_eq, "fireworks": fireworks_eq, "neonrain": neonrain_eq,
          "helix": helix_eq, "glyphs": glyphs_eq, "squares": squares_eq, "mandala": mandala_eq, "scopering": scopering_eq}


NS_EQ.update(NS_EQ2)


# ===== Bộ sóng nonstop đợt 3 (6 kiểu mới) =====
def cubes3d_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Khối lập phương khung dây: 10 khối viền sáng bay quanh thẻ, tự xoay 3D, to lên theo phổ."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    V = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
    E = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    N = 10
    for j in range(N):
        pos = abs(j / (N - 1) - 0.5) * 2
        v = float(0.75 * _eq_vals(bars, k, nb, np.array([pos]))[0] + 0.25 * _eq_vals(bars, k, nb, np.array([pos]), 1)[0])
        ang = j / N * 2 * math.pi + t * 0.15
        ex, ey = _sq_xy(np.array([ang]))
        nr = math.hypot(ex[0], ey[0])
        d = (110 + 40 * math.sin(t * 0.7 + j)) * s
        ox, oy = R + ex[0] * half + ex[0] / nr * d, R + ey[0] * half + ey[0] / nr * d
        sz = (18 + 26 * v + 8 * b * inten) * s
        a1, a2 = t * (0.6 + 0.1 * j), t * (0.4 + 0.07 * j) + j
        P = []
        for (x, y, z) in V:
            y, z = y * math.cos(a1) - z * math.sin(a1), y * math.sin(a1) + z * math.cos(a1)
            x, z = x * math.cos(a2) + z * math.sin(a2), -x * math.sin(a2) + z * math.cos(a2)
            P.append((ox + x * sz, oy + y * sz))
        col = _hsv(0.55 + 0.07 * j, 0.85, 0.75)
        for e0, e1 in E:
            dl.line([P[e0], P[e1]], fill=col + (int(230 * eq_a * (0.45 + 0.55 * v)),), width=max(2, int(2.5 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (170, 230, 255), 1.7 + 1.3 * b * inten, 3)


def zigzag_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Dải răng cưa neon: 3 đường zigzag chạy ngang trên và dưới thẻ, biên độ từng răng theo phổ."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=560)
    N = 46
    xs = np.linspace(-1, 1, N)
    pos = np.abs(xs)
    for layer, (col, lag) in enumerate((((255, 90, 170), 0), ((90, 220, 255), 2), ((255, 230, 90), 4))):
        v = _eq_vals(bars, k, nb, pos, lag)
        for side in (-1, 1):
            y0 = R + side * (half + (40 + 26 * layer) * s)
            pts = []
            for i in range(N):
                amp = (6 + 70 * v[i] + 12 * b * inten) * s * (1 if i % 2 else -1)
                pts.append((R + xs[i] * (half + 480 * s), y0 + side * amp * 0.5 + amp * 0.5))
            dl.line(pts, fill=col + (int(220 * eq_a * (1 - 0.2 * layer)),), width=max(2, int(3 * s)), joint="curve")
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 170, 220), 1.8 + 1.3 * b * inten, 3)


def daisies_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Hoa cúc bung: hoa cúc trắng nhụy vàng nở ra từ mép thẻ, xoay chậm rồi trôi đi, nở to khi nhạc mạnh."""
    def draw(dl, x, y, a, v, g, i, t, s, bb, qq):
        r = (9 + 15 * v + 5 * bb) * s * g["sz"][i] * min(1.0, qq * 4)
        rot = g["r0"][i] + t * g["w"][i] * 0.4
        for j in range(8):
            aa = rot + j * math.pi / 4
            px, py = x + math.cos(aa) * r, y + math.sin(aa) * r
            dl.ellipse([px - r * 0.42, py - r * 0.42, px + r * 0.42, py + r * 0.42], fill=(255, 255, 250, a))
        dl.ellipse([x - r * 0.45, y - r * 0.45, x + r * 0.45, y + r * 0.45], fill=(255, 200, 60, a))
    _ns_particles(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a, "_nsdaisy", 34, 44, draw, (255, 240, 200), rise=-40)


def balloons_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Bóng bay: bóng nhiều màu có dây bay lên hai bên thẻ, phồng to theo phổ."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=460)
    if not hasattr(sc, "_nsball"):
        rng = np.random.default_rng(57)
        sc._nsball = (rng.uniform(-1, 1, 26), rng.uniform(0, 1, 26), rng.uniform(0.6, 1.2, 26), rng.uniform(0, 1, 26), rng.uniform(0, 6.3, 26))
    xs, ph, spd, hue, wph = sc._nsball
    H2 = 2 * R
    for i in range(26):
        side = 1 if xs[i] >= 0 else -1
        f = ((ph[i] + t * 0.07 * spd[i]) % 1.0)
        y = H2 + 60 * s - f * (H2 + 120 * s)
        x = R + side * (half + 50 * s + abs(xs[i]) * 330 * s) + math.sin(t * 1.3 + wph[i]) * 18 * s
        v = float(_eq_vals(bars, k, nb, np.array([abs(xs[i])]))[0])
        rx = (16 + 16 * v + 5 * b * inten) * s
        ry = rx * 1.2
        col = _hsv(hue[i], 0.55)
        a = int(235 * eq_a * min(1.0, f * 6) * min(1.0, (1 - f) * 6))
        dl.line([(x, y + ry), (x + math.sin(t * 2 + i) * 8 * s, y + ry + 60 * s)], fill=(255, 255, 255, a // 2), width=max(1, int(1.5 * s)))
        dl.ellipse([x - rx, y - ry, x + rx, y + ry], fill=col + (a,))
        dl.ellipse([x - rx * 0.45, y - ry * 0.6, x - rx * 0.1, y - ry * 0.2], fill=(255, 255, 255, a // 2))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 220, 230), 1.2 + 1.0 * b * inten, 2)


def sparkler_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Que pháo bông: 3 đốm sáng chạy vòng quanh viền thẻ, kéo vệt đuôi và toé tia lửa, nhanh hơn khi nhạc mạnh."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    v_all = float(np.mean(_eq_vals(bars, k, nb, np.linspace(0, 1, 8))))
    rng = np.random.default_rng(k)
    for j in range(3):
        head = t * 0.22 + j / 3
        for q in range(40):
            f = q / 40
            th = (head - f * 0.12) * 2 * math.pi
            ex, ey = _sq_xy(np.array([th]))
            nr = math.hypot(ex[0], ey[0])
            d = (26 + 40 * v_all) * s
            x, y = R + ex[0] * half + ex[0] / nr * d, R + ey[0] * half + ey[0] / nr * d
            rr = (7 - 6 * f + 4 * v_all) * s
            col = (255, int(240 - 120 * f), int(200 - 180 * f))
            dl.ellipse([x - rr, y - rr, x + rr, y + rr], fill=col + (int(250 * eq_a * (1 - f) ** 1.3),))
            if q == 0:
                for z in range(int(8 + 30 * v_all + 14 * b * inten)):
                    aa = rng.uniform(0, 2 * math.pi); L = rng.uniform(15, 70 + 80 * v_all) * s
                    dl.line([(x, y), (x + math.cos(aa) * L, y + math.sin(aa) * L)], fill=(255, 230, 160, int(220 * eq_a)), width=max(1, int(1.6 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 210, 140), 2.0 + 1.4 * b * inten, 3)


def gems_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Viên kim cương: hàng hình thoi lấp lánh xếp quanh thẻ, mỗi viên phồng và loé theo dải tần của nó."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    N = 36
    th = np.arange(N) / N * 2 * math.pi
    ex, ey = _sq_xy(th)
    pos = np.abs((np.arange(N) / N + 0.25) % 1.0 - 0.5) * 2
    v = 0.75 * _eq_vals(bars, k, nb, pos) + 0.25 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(N):
        nr = math.hypot(ex[i], ey[i])
        d = (40 + 50 * v[i] + 12 * b * inten) * s
        x, y = R + ex[i] * half + ex[i] / nr * d, R + ey[i] * half + ey[i] / nr * d
        h = (10 + 20 * v[i]) * s; w = h * 0.62
        col = _hsv(0.52 + 0.12 * math.sin(i * 0.7 + t), 0.45)
        a = int(235 * eq_a * (0.5 + 0.5 * v[i]))
        dl.polygon([(x, y - h), (x + w, y), (x, y + h), (x - w, y)], fill=col + (a,))
        dl.polygon([(x, y - h), (x + w * 0.5, y - h * 0.2), (x, y), (x - w * 0.5, y - h * 0.2)], fill=(255, 255, 255, a // 2))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (190, 240, 255), 1.7 + 1.3 * b * inten, 3)


NS_EQ3 = {"cubes3d": cubes3d_eq, "zigzag": zigzag_eq, "daisies": daisies_eq, "balloons": balloons_eq,
          "sparkler": sparkler_eq, "gems": gems_eq}
NS_EQ.update(NS_EQ3)


# ===== Bộ sóng nonstop đợt 4 (7 kiểu mới) =====
def vines_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Dây leo: 8 dây xanh cong vươn ra từ cạnh thẻ, có lá hai bên, dài ra theo phổ và đung đưa."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    for j in range(8):
        pos = abs(j / 7 - 0.5) * 2
        v = float(0.7 * _eq_vals(bars, k, nb, np.array([pos]))[0] + 0.3 * _eq_vals(bars, k, nb, np.array([pos]), 2)[0])
        ang = j / 8 * 2 * math.pi + math.pi / 8
        ex, ey = _sq_xy(np.array([ang]))
        nr = math.hypot(ex[0], ey[0])
        x, y = R + ex[0] * half, R + ey[0] * half
        a0 = math.atan2(ey[0], ex[0])
        L = (90 + 220 * v + 40 * b * inten) * s
        steps = 18
        pts = [(x, y)]
        for q in range(1, steps + 1):
            f = q / steps
            a = a0 + 0.9 * math.sin(f * 3 + t * 1.2 + j) * f
            x += math.cos(a) * L / steps; y += math.sin(a) * L / steps
            pts.append((x, y))
            if q % 3 == 0:
                for sg in (-1, 1):
                    la = a + sg * 1.0
                    lx, ly = x + math.cos(la) * 14 * s, y + math.sin(la) * 14 * s
                    dl.ellipse([lx - 7 * s, ly - 4 * s, lx + 7 * s, ly + 4 * s], fill=(120, 220, 110, int(220 * eq_a)))
        dl.line(pts, fill=(170, 240, 140, int(230 * eq_a)), width=max(2, int(4 * s)), joint="curve")
        dl.ellipse([x - 6 * s, y - 6 * s, x + 6 * s, y + 6 * s], fill=(255, 250, 200, int(240 * eq_a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (200, 255, 170), 1.5 + 1.2 * b * inten, 3)


def koi_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Cá koi: 6 con cá đỏ trắng bơi vòng quanh thẻ, quẫy đuôi; nhạc mạnh bơi nhanh và có vòng gợn nước."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    v_all = float(np.mean(_eq_vals(bars, k, nb, np.linspace(0, 1, 8))))
    if not hasattr(sc, "_nskoi_ph"):
        sc._nskoi_ph = 0.0
    sc._nskoi_ph += (0.004 + 0.012 * v_all) if k != getattr(sc, "_nskoi_k", -1) else 0
    sc._nskoi_k = k
    for j in range(6):
        th = sc._nskoi_ph * (1 if j % 2 else -1) * 2 * math.pi + j / 6 * 2 * math.pi
        rr = half * (1.35 + 0.18 * (j % 3)) + 20 * s * math.sin(t + j)
        x, y = R + math.cos(th) * rr, R + math.sin(th) * rr * 0.85
        hd = th + (math.pi / 2 if j % 2 else -math.pi / 2)
        L = (34 + 18 * v_all) * s
        body = []
        for q in range(12):
            f = q / 11
            wig = math.sin(t * 8 + f * 4 + j) * 6 * s * f
            px, py = x - math.cos(hd) * L * f - math.sin(hd) * wig, y - math.sin(hd) * L * f + math.cos(hd) * wig
            body.append((px, py, (1 - f) ** 0.6 * 11 * s + 2 * s))
        for q, (px, py, w_) in enumerate(body):
            col = (255, 110, 60) if (q // 3) % 2 == 0 else (255, 245, 235)
            dl.ellipse([px - w_, py - w_, px + w_, py + w_], fill=col + (int(240 * eq_a),))
        tx, ty, _ = body[-1]
        dl.polygon([(tx, ty), (tx - math.cos(hd + 0.5) * 16 * s, ty - math.sin(hd + 0.5) * 16 * s), (tx - math.cos(hd - 0.5) * 16 * s, ty - math.sin(hd - 0.5) * 16 * s)], fill=(255, 150, 100, int(200 * eq_a)))
    kf = _kicks(sc)
    for kk in kf[(kf <= k) & (kf > k - int(1.2 * sc.fps))]:
        age = (k - kk) / sc.fps / 1.2
        r = half * (1.05 + 0.7 * age)
        dl.ellipse([R - r, R - r * 0.85, R + r, R + r * 0.85], outline=(210, 255, 245, int(150 * eq_a * (1 - age))), width=max(2, int(3 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 210, 180), 1.3 + 1.0 * b * inten, 2)


def rings3d_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Vành nghiêng 3D: 4 vành elip pastel nghiêng các góc khác nhau quay quanh thẻ, dày và rộng ra theo phổ."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    cols = [(255, 160, 200), (150, 200, 255), (190, 160, 255), (140, 230, 210)]
    for j in range(4):
        v = float(0.75 * _eq_vals(bars, k, nb, np.array([j / 3]))[0] + 0.25 * _eq_vals(bars, k, nb, np.array([j / 3]), 1)[0])
        tilt = j * math.pi / 4 + t * 0.15
        a = half * 1.55 + (30 * v + 14 * b * inten) * s
        bb = a * (0.25 + 0.1 * math.sin(t * 0.7 + j))
        pts = []
        for q in range(73):
            th = q / 72 * 2 * math.pi
            x0, y0 = math.cos(th) * a, math.sin(th) * bb
            pts.append((R + x0 * math.cos(tilt) - y0 * math.sin(tilt), R + x0 * math.sin(tilt) + y0 * math.cos(tilt)))
        dl.line(pts, fill=cols[j] + (int(230 * eq_a * (0.45 + 0.55 * v)),), width=max(2, int((3 + 5 * v) * s)))
        th = t * (0.8 + 0.2 * j) + j
        x0, y0 = math.cos(th) * a, math.sin(th) * bb
        px, py = R + x0 * math.cos(tilt) - y0 * math.sin(tilt), R + x0 * math.sin(tilt) + y0 * math.cos(tilt)
        rr = (6 + 8 * v) * s
        dl.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(255, 255, 255, int(240 * eq_a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (230, 200, 255), 1.5 + 1.2 * b * inten, 3)


def wcbrush_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Vệt cọ màu nước: vệt màu cam hồng quét ra từ mép thẻ như nét cọ, dày và dài theo phổ, đầu vệt có giọt màu."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    N = 28
    th = np.arange(N) / N * 2 * math.pi + 0.1
    ex, ey = _sq_xy(th)
    pos = np.abs((np.arange(N) / N + 0.25) % 1.0 - 0.5) * 2
    v = 0.7 * _eq_vals(bars, k, nb, pos) + 0.3 * _eq_vals(bars, k, nb, pos, 2)
    pal = [(240, 120, 110), (250, 160, 100), (230, 110, 150), (245, 190, 110)]
    for i in range(N):
        nr = math.hypot(ex[i], ey[i])
        dx, dy = ex[i] / nr, ey[i] / nr
        x0, y0 = R + ex[i] * half + dx * 8 * s, R + ey[i] * half + dy * 8 * s
        L = (30 + 170 * v[i] + 30 * b * inten) * s
        bend = 0.35 * math.sin(t * 0.6 + i)
        c = pal[i % 4]
        for q in range(14):
            f = q / 13
            a = math.atan2(dy, dx) + bend * f
            x, y = x0 + math.cos(a) * L * f, y0 + math.sin(a) * L * f
            w_ = (12 * (1 - f) + 3) * s * (0.7 + 0.6 * v[i])
            dl.ellipse([x - w_, y - w_, x + w_, y + w_], fill=c + (int(120 * eq_a * (1 - 0.6 * f)),))
        dl.ellipse([x - 5 * s, y - 5 * s, x + 5 * s, y + 5 * s], fill=c + (int(220 * eq_a),))
    lay_ = lay_.filter(ImageFilter.GaussianBlur(1.2 * s))
    frame.alpha_composite(lay_, (int(cx - R), int(cy - R)))


def birds_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Đàn chim: chim chữ V bay ra từ thẻ thành đàn, vỗ cánh nhanh hơn khi nhạc mạnh, bóng tối trên nền vàng."""
    def draw(dl, x, y, a, v, g, i, t, s, bb, qq):
        sz = (10 + 12 * v + 3 * bb) * s * g["sz"][i]
        fl = math.sin(t * (8 + 6 * v) + g["r0"][i]) * 0.6
        dl.line([(x - sz, y - sz * fl), (x, y), (x + sz, y - sz * fl)], fill=(70, 35, 20, a), width=max(2, int(3 * s)), joint="curve")
    def drawpass(sc_, frame_, *a_, **kw):
        pass
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    g = _ns_emit(sc, "_nsbird", 40, 71, (2.0, 3.4), (200, 360))
    q = ((t + g["ph"]) % g["P"]) / g["P"]
    ex, ey = _sq_xy(g["th"])
    nrm = np.hypot(ex, ey)
    pos = np.abs(((g["th"] / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(40):
        qq = q[i]
        d = g["sp"][i] * (0.5 + 1.0 * v[i] + 0.5 * b * inten) * s * (1 - (1 - qq) ** 2) * 1.3
        x = R + ex[i] * half + ex[i] / nrm[i] * d
        y = R + ey[i] * half + ey[i] / nrm[i] * d - qq * 80 * s
        a = int(235 * eq_a * min(1.0, qq * 6) * (1 - qq) ** 0.6)
        if a >= 8:
            draw(dl, x, y, a, float(v[i]), g, i, t, s, b * inten, qq)
    frame.alpha_composite(lay_, (int(cx - R), int(cy - R)))


def neonsign_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Biển neon: khung ống neon hồng xanh nhiều đoạn ôm thẻ, từng đoạn sáng lên theo phổ, chập chờn ở phách."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    N = 40
    for layer, (col, off, lag) in enumerate((((255, 80, 200), 34, 0), ((80, 220, 255), 58, 2))):
        th = (np.arange(N) + 0.5 * layer) / N * 2 * math.pi
        pos = np.abs((np.arange(N) / N + 0.25) % 1.0 - 0.5) * 2
        v = _eq_vals(bars, k, nb, pos, lag)
        for i in range(N):
            a0, a1 = th[i], th[i] + 2 * math.pi / N * 0.72
            e0x, e0y = _sq_xy(np.array([a0])); e1x, e1y = _sq_xy(np.array([a1]))
            d = (off + 10 * v[i]) * s
            n0, n1 = math.hypot(e0x[0], e0y[0]), math.hypot(e1x[0], e1y[0])
            p0 = (R + e0x[0] * half + e0x[0] / n0 * d, R + e0y[0] * half + e0y[0] / n0 * d)
            p1 = (R + e1x[0] * half + e1x[0] / n1 * d, R + e1y[0] * half + e1y[0] / n1 * d)
            flick = 1.0 if (hash((i, layer, k // 3)) % 13) else 0.35
            a = int(250 * eq_a * min(1.0, 0.2 + 1.3 * v[i]) * flick)
            dl.line([p0, p1], fill=col + (a,), width=max(3, int((4 + 4 * v[i]) * s)))
            dl.line([p0, p1], fill=(255, 255, 255, a // 2), width=max(1, int(1.5 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 140, 230), 2.2 + 1.5 * b * inten, 4)


def lanterns_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Đèn trời: đèn lồng giấy vàng cam bay lên chậm hai bên thẻ, đèn sáng bừng theo phổ."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=460)
    if not hasattr(sc, "_nslant"):
        rng = np.random.default_rng(171)
        sc._nslant = (rng.uniform(-1, 1, 30), rng.uniform(0, 1, 30), rng.uniform(0.5, 1.1, 30), rng.uniform(0.6, 1.3, 30), rng.uniform(0, 6.3, 30))
    xs, ph, spd, sz, wph = sc._nslant
    H2 = 2 * R
    for i in range(30):
        side = 1 if xs[i] >= 0 else -1
        f = (ph[i] + t * 0.045 * spd[i]) % 1.0
        y = H2 + 40 * s - f * (H2 + 80 * s)
        x = R + side * (half + 40 * s + abs(xs[i]) * 360 * s) + math.sin(t * 0.8 + wph[i]) * 14 * s
        v = float(_eq_vals(bars, k, nb, np.array([abs(xs[i])]))[0])
        w_ = 14 * s * sz[i] * (1 - 0.4 * f); h_ = w_ * 1.4
        a = int(240 * eq_a * min(1.0, f * 5) * min(1.0, (1 - f) * 4))
        lit = min(1.0, 0.45 + 1.1 * v + 0.3 * b * inten)
        dl.rounded_rectangle([x - w_, y - h_, x + w_, y + h_], radius=int(w_ * 0.5), fill=(255, int(150 + 80 * lit), int(60 + 60 * lit), a))
        dl.ellipse([x - w_ * 0.5, y + h_ * 0.4, x + w_ * 0.5, y + h_ * 0.9], fill=(255, 250, 200, int(a * lit)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 190, 110), 1.8 + 1.4 * b * inten, 4)


NS_EQ4 = {"vines": vines_eq, "koi": koi_eq, "rings3d": rings3d_eq, "wcbrush": wcbrush_eq, "birds": birds_eq,
          "neonsign": neonsign_eq, "lanterns": lanterns_eq}
NS_EQ.update(NS_EQ4)


# ===== Bộ sóng nonstop đợt 5 (7 kiểu phát sáng) =====
def jelly_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sứa phát quang: 8 con sứa trôi quanh thẻ, chuông co bóp theo nhịp, xúc tu lượn; sáng rực khi nhạc mạnh."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    cols = [(80, 255, 230), (255, 110, 220), (130, 170, 255), (190, 120, 255)]
    for j in range(8):
        v = float(0.7 * _eq_vals(bars, k, nb, np.array([j / 7]))[0] + 0.3 * _eq_vals(bars, k, nb, np.array([j / 7]), 2)[0])
        ang = j / 8 * 2 * math.pi + t * 0.07
        ex, ey = _sq_xy(np.array([ang]))
        nr = math.hypot(ex[0], ey[0])
        d = (120 + 50 * math.sin(t * 0.5 + j * 1.7)) * s
        x, y = R + ex[0] * half + ex[0] / nr * d, R + ey[0] * half + ey[0] / nr * d + math.sin(t * 0.9 + j) * 20 * s
        pulse = 1 + 0.25 * math.sin(t * 5 + j) + 0.5 * v + 0.3 * b * inten
        r = 26 * s * pulse
        c = cols[j % 4]
        a = int(235 * eq_a * (0.45 + 0.55 * min(1.0, v * 1.4)))
        dl.chord([x - r, y - r * 0.8, x + r, y + r * 0.8], 180, 360, fill=c + (a,))
        dl.chord([x - r * 0.6, y - r * 0.5, x + r * 0.6, y + r * 0.3], 180, 360, fill=(255, 255, 255, a // 2))
        for q in range(5):
            x0 = x - r * 0.7 + q * r * 0.35
            pts = [(x0 + math.sin(t * 3 + q + z * 0.6) * 6 * s, y + z * (7 + 6 * v) * s) for z in range(12)]
            dl.line(pts, fill=c + (int(a * 0.7),), width=max(1, int(2 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (150, 230, 255), 2.4 + 1.6 * b * inten, 5)


def plasma_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Vòng plasma: các tia điện tím trắng giật quanh viền thẻ, tia bắn xa và nhiều hơn khi nhạc mạnh."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    rng = np.random.default_rng(k // 2)
    N = 32
    for i in range(N):
        pos = abs(i / N - 0.5) * 2
        v = float(_eq_vals(bars, k, nb, np.array([pos]))[0])
        if v < 0.12 and rng.random() < 0.6:
            continue
        ang = i / N * 2 * math.pi + rng.uniform(-0.05, 0.05)
        ex, ey = _sq_xy(np.array([ang]))
        nr = math.hypot(ex[0], ey[0]); dx, dy = ex[0] / nr, ey[0] / nr
        x, y = R + ex[0] * half, R + ey[0] * half
        L = (40 + 260 * v + 60 * b * inten) * s
        pts = [(x, y)]
        for q in range(1, 9):
            f = q / 8
            j = rng.uniform(-1, 1) * 22 * s * (1 - f * 0.3)
            pts.append((x + dx * L * f - dy * j, y + dy * L * f + dx * j))
        dl.line(pts, fill=(200, 150, 255, int(230 * eq_a)), width=max(2, int(4 * s)))
        dl.line(pts, fill=(255, 255, 255, int(240 * eq_a)), width=max(1, int(1.5 * s)))
    r0 = half + 10 * s
    dl.rounded_rectangle([R - r0, R - r0, R + r0, R + r0], radius=int(30 * s), outline=(190, 140, 255, int(200 * eq_a * (0.4 + 0.6 * b))), width=max(2, int(3 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (190, 130, 255), 2.6 + 1.8 * b * inten, 5)


def goldswirl_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Xoáy bụi vàng: 260 hạt vàng xoáy quanh thẻ, bị hất văng ra theo dải tần và kick, kéo vệt sáng."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    if not hasattr(sc, "_nsgold"):
        rng = np.random.default_rng(321)
        sc._nsgold = (rng.uniform(0, 2 * math.pi, 260), rng.uniform(1.15, 2.1, 260), rng.uniform(0.15, 0.5, 260), rng.uniform(0.6, 1.6, 260))
    th0, rr, sp, sz = sc._nsgold
    pos = np.abs(((th0 / (2 * math.pi)) % 1.0) - 0.5) * 2
    v = 0.75 * _eq_vals(bars, k, nb, pos) + 0.25 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(260):
        th = th0[i] + t * sp[i]
        r = half * rr[i] + (50 * v[i] + 25 * b * inten) * s
        x, y = R + math.cos(th) * r, R + math.sin(th) * r * 0.9
        x2, y2 = R + math.cos(th - 0.08) * r, R + math.sin(th - 0.08) * r * 0.9
        a = int(240 * eq_a * (0.35 + 0.65 * min(1.0, v[i] * 1.3)))
        c = (255, int(200 + 40 * v[i]), int(90 + 80 * v[i]))
        dl.line([(x2, y2), (x, y)], fill=c + (a // 2,), width=max(1, int(1.5 * s * sz[i])))
        q = (1.4 + 2.2 * v[i]) * s * sz[i]
        dl.ellipse([x - q, y - q, x + q, y + q], fill=c + (a,))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 200, 110), 2.2 + 1.5 * b * inten, 4)


def circuit_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Xung bo mạch: đường mạch vuông góc chạy ra từ cạnh thẻ, xung sáng chạy dọc mạch, nhiều và nhanh theo phổ."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    if not hasattr(sc, "_nscirc"):
        rng = np.random.default_rng(555); P = []
        for i in range(36):
            side = i % 4; u_ = rng.uniform(-0.9, 0.9)
            pts = []; L = 0
            if side == 0: x, y, dx, dy = u_, -1, 0, -1
            elif side == 1: x, y, dx, dy = 1, u_, 1, 0
            elif side == 2: x, y, dx, dy = u_, 1, 0, 1
            else: x, y, dx, dy = -1, u_, -1, 0
            pts.append((x, y))
            for q in range(3):
                l = rng.uniform(0.15, 0.45); x += dx * l; y += dy * l; pts.append((x, y))
                if dx == 0: dx, dy = rng.choice([-1, 1]) * 1, 0
                else: dx, dy = 0, (1 if y > 0 else -1)
                dx, dy = (dx, dy) if q < 2 else ((0, -1 if side == 0 else 1) if side in (0, 2) else (1 if side == 1 else -1, 0))
            P.append((pts, rng.uniform(0, 1), abs(u_)))
        sc._nscirc = P
    for idx, (pts, ph, pos) in enumerate(sc._nscirc):
        v = float(_eq_vals(bars, k, nb, np.array([pos]))[0])
        P2 = [(R + px * half * (1.0 + 0.06 * 0) + (np.sign(px) * 14 * s if abs(px) >= 1 else 0), R + py * half + (np.sign(py) * 14 * s if abs(py) >= 1 else 0)) for px, py in pts]
        P2 = [P2[0]] + [(R + (px) * half, R + (py) * half) for px, py in pts[1:]]
        dl.line(P2, fill=(30, 160, 150, int(140 * eq_a)), width=max(1, int(2 * s)))
        ex, ey = P2[-1]
        dl.ellipse([ex - 5 * s, ey - 5 * s, ex + 5 * s, ey + 5 * s], outline=(60, 230, 210, int(200 * eq_a)), width=max(1, int(2 * s)))
        segL = [math.hypot(P2[q + 1][0] - P2[q][0], P2[q + 1][1] - P2[q][1]) for q in range(len(P2) - 1)]
        tot = sum(segL)
        for z in range(1 + int(v * 3)):
            f = (ph + t * (0.3 + 0.9 * v) + z * 0.33) % 1.0
            dd = f * tot; q = 0
            while q < len(segL) - 1 and dd > segL[q]: dd -= segL[q]; q += 1
            fx = P2[q][0] + (P2[q + 1][0] - P2[q][0]) * dd / max(1e-3, segL[q]); fy = P2[q][1] + (P2[q + 1][1] - P2[q][1]) * dd / max(1e-3, segL[q])
            rr = (3 + 5 * v) * s
            dl.ellipse([fx - rr, fy - rr, fx + rr, fy + rr], fill=(170, 255, 240, int(250 * eq_a * (0.5 + 0.5 * v))))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (90, 255, 220), 2.0 + 1.5 * b * inten, 4)


def chromeorbs_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Bi chrome: 12 viên bi kim loại bóng bay vòng quanh thẻ, to lên theo phổ, có điểm phản quang hồng tím."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    items = []
    for j in range(12):
        v = float(0.75 * _eq_vals(bars, k, nb, np.array([abs(j / 11 - 0.5) * 2]))[0] + 0.25 * _eq_vals(bars, k, nb, np.array([abs(j / 11 - 0.5) * 2]), 1)[0])
        th = j / 12 * 2 * math.pi + t * 0.3
        z = math.sin(th)
        r = (14 + 22 * v + 6 * b * inten) * s * (0.75 + 0.25 * (z + 1))
        x, y = R + math.cos(th) * half * 1.6, R + z * half * 0.35 + math.sin(t + j) * 10 * s - half * 0.0
        items.append((z, x, y, r, v))
    for z, x, y, r, v in sorted(items):
        a = int(250 * eq_a)
        dl.ellipse([x - r, y - r, x + r, y + r], fill=(70, 70, 95, a))
        dl.ellipse([x - r * 0.85, y - r * 0.85, x + r * 0.7, y + r * 0.7], fill=(150, 150, 185, a))
        dl.ellipse([x - r * 0.55, y - r * 0.6, x + r * 0.1, y - r * 0.05], fill=(235, 235, 255, a))
        dl.ellipse([x + r * 0.15, y + r * 0.25, x + r * 0.65, y + r * 0.65], fill=(255, 120, 210, int(a * (0.4 + 0.6 * v))))
    frame.alpha_composite(lay_, (int(cx - R), int(cy - R)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 150, 230), 0.6 + 1.0 * b * inten, 3)


def clubbars_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Đèn sân khấu club: dàn thanh sáng nhiều màu đứng hai bên thẻ, đỉnh mỗi thanh bắn tia đèn quét lên trời."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=520)
    cols = [(255, 40, 140), (40, 200, 255), (160, 60, 255), (255, 200, 40), (40, 255, 150)]
    N = 10
    for side in (-1, 1):
        for i in range(N):
            pos = i / (N - 1)
            v = float(0.75 * _eq_vals(bars, k, nb, np.array([pos]))[0] + 0.25 * _eq_vals(bars, k, nb, np.array([pos]), 1)[0])
            x = R + side * (half + 40 * s + i * 34 * s)
            yb = R + half
            h = (30 + 300 * v + 40 * b * inten) * s
            c = cols[i % 5]
            dl.rounded_rectangle([x - 11 * s, yb - h, x + 11 * s, yb], radius=int(6 * s), fill=c + (int(230 * eq_a),))
            ang = -math.pi / 2 + side * (0.25 + 0.35 * math.sin(t * 0.8 + i * 0.7))
            L = (200 + 300 * v) * s
            dl.line([(x, yb - h), (x + math.cos(ang) * L, yb - h + math.sin(ang) * L)], fill=c + (int(110 * eq_a * v),), width=max(2, int(5 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (220, 140, 255), 2.2 + 1.5 * b * inten, 4)


def warpring_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Vòng tăng tốc: vệt sao lao ra từ sau thẻ theo phổ, mỗi kick bắn một vòng sóng xung kích xanh trắng."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=480)
    if not hasattr(sc, "_nswarp"):
        rng = np.random.default_rng(808)
        sc._nswarp = (rng.uniform(0, 2 * math.pi, 140), rng.uniform(0, 1, 140), rng.uniform(0.6, 1.4, 140))
    th, ph, sp = sc._nswarp
    pos = np.abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = _eq_vals(bars, k, nb, pos)
    for i in range(140):
        f = (ph[i] + t * 0.5 * sp[i] * (1 + 1.5 * v[i])) % 1.0
        r0 = half * 1.2 + f * f * 520 * s
        L = (20 + 140 * v[i]) * s * (0.3 + f)
        c, si = math.cos(th[i]), math.sin(th[i])
        dl.line([(R + c * r0, R + si * r0), (R + c * (r0 + L), R + si * (r0 + L))], fill=(200, 220, 255, int(235 * eq_a * min(1.0, f * 4))), width=max(1, int((1 + 2.5 * f) * s)))
    kf = _kicks(sc)
    for kk in kf[(kf <= k) & (kf > k - int(0.9 * sc.fps))]:
        age = (k - kk) / sc.fps / 0.9
        r = half * 1.1 + age * 420 * s
        dl.ellipse([R - r, R - r, R + r, R + r], outline=(150, 200, 255, int(220 * eq_a * (1 - age) ** 1.5)), width=max(2, int((6 - 4 * age) * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (140, 180, 255), 2.2 + 1.5 * b * inten, 4)


NS_EQ5 = {"jelly": jelly_eq, "plasma": plasma_eq, "goldswirl": goldswirl_eq, "circuit": circuit_eq,
          "chromeorbs": chromeorbs_eq, "clubbars": clubbars_eq, "warpring": warpring_eq}
NS_EQ.update(NS_EQ5)


# ===== Bộ sóng nonstop đợt 6 (4 kiểu phát sáng) =====
def dotring_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Vòng chấm phổ: 3 vòng chấm sáng xanh quanh thẻ, mỗi chấm đẩy ra theo dải tần; mỗi kick lan một vòng chấm."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    for ring in range(3):
        N = 72 + ring * 24
        th = np.arange(N) / N * 2 * math.pi + t * (0.1 - 0.07 * ring)
        pos = np.abs(((np.arange(N) / N) + 0.25) % 1.0 - 0.5) * 2
        v = _eq_vals(bars, k, nb, pos, ring)
        for i in range(N):
            r = half * (1.42 + 0.14 * ring) + (60 * v[i] + 12 * b * inten) * s
            x, y = R + math.cos(th[i]) * r, R + math.sin(th[i]) * r
            q = (2 + 4 * v[i]) * s
            dl.ellipse([x - q, y - q, x + q, y + q], fill=(int(90 + 120 * v[i]), 200, 255, int(235 * eq_a * (0.4 + 0.6 * v[i]))))
    kf = _kicks(sc)
    for kk in kf[(kf <= k) & (kf > k - int(1.0 * sc.fps))]:
        age = (k - kk) / sc.fps
        r = half * 1.35 + age * 360 * s
        for i in range(90):
            a_ = i / 90 * 2 * math.pi
            x, y = R + math.cos(a_) * r, R + math.sin(a_) * r
            q = 2.5 * s
            dl.ellipse([x - q, y - q, x + q, y + q], fill=(200, 240, 255, int(220 * eq_a * (1 - age))))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (120, 200, 255), 2.2 + 1.5 * b * inten, 4)


def laserbars_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Cột laser: tia laser mảnh hồng tím bắn thẳng lên từ đường chân trời hai bên thẻ, cao theo phổ, đỉnh loé sáng."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=560)
    N = 22
    for side in (-1, 1):
        for i in range(N):
            pos = i / (N - 1)
            v = float(0.75 * _eq_vals(bars, k, nb, np.array([pos]))[0] + 0.25 * _eq_vals(bars, k, nb, np.array([pos]), 1)[0])
            x = R + side * (half + 30 * s + i * 24 * s)
            yb = R + half * 0.55
            h = (20 + 380 * v + 50 * b * inten) * s
            c = (255, int(60 + 120 * pos), int(200 - 40 * pos))
            dl.line([(x, yb), (x, yb - h)], fill=c + (int(235 * eq_a),), width=max(2, int(4 * s)))
            dl.line([(x, yb), (x, yb - h)], fill=(255, 230, 250, int(200 * eq_a)), width=max(1, int(1.4 * s)))
            dl.ellipse([x - 5 * s, yb - h - 5 * s, x + 5 * s, yb - h + 5 * s], fill=(255, 240, 255, int(240 * eq_a)))
            dl.line([(x, yb), (x, yb + h * 0.35)], fill=c + (int(70 * eq_a),), width=max(2, int(4 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 80, 200), 2.4 + 1.6 * b * inten, 4)


def trispin_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Tam giác xoay: 5 tam giác neon lồng nhau xoay ngược chiều sau thẻ, nở to theo dải tần, kick loé sáng."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=420)
    cols = [(200, 80, 255), (255, 70, 200), (130, 100, 255), (255, 140, 240), (170, 120, 255)]
    for j in range(5):
        v = float(0.75 * _eq_vals(bars, k, nb, np.array([j / 4]))[0] + 0.25 * _eq_vals(bars, k, nb, np.array([j / 4]), 1)[0])
        r = half * (1.6 + 0.28 * j) + (60 * v + 25 * b * inten) * s
        rot = t * (0.2 + 0.06 * j) * (1 if j % 2 else -1) - math.pi / 2
        pts = [(R + math.cos(rot + q * 2.094) * r, R + math.sin(rot + q * 2.094) * r) for q in range(3)]
        dl.line(pts + [pts[0]], fill=cols[j] + (int(235 * eq_a * (0.4 + 0.6 * v)),), width=max(2, int((3 + 5 * v) * s)))
        for px, py in pts:
            q = (5 + 6 * v) * s
            dl.ellipse([px - q, py - q, px + q, py + q], fill=(255, 230, 255, int(230 * eq_a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (210, 120, 255), 2.4 + 1.6 * b * inten, 4)


def databurst_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Bùng dữ liệu: ký tự số hex sáng xanh bắn ra từ mép thẻ, sáng và văng xa theo nhạc rồi tắt dần."""
    if not hasattr(sc, "_nsfont"):
        try:
            sc._nsfont = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", int(26 * sc.s))
        except Exception:
            sc._nsfont = ImageFont.load_default()
    chars = "0123456789ABCDEF"
    def draw(dl, x, y, a, v, g, i, t, s, bb, qq):
        ch = chars[(i * 7 + int(t * 6)) % 16]
        c = (int(120 + 135 * v), 220, 255, a)
        dl.text((x, y), ch, fill=c, font=sc._nsfont, anchor="mm")
    _ns_particles(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a, "_nsdata", 70, 919, draw, (110, 200, 255), rise=0, sp=(140, 320))


NS_EQ6 = {"dotring": dotring_eq, "laserbars": laserbars_eq, "trispin": trispin_eq, "databurst": databurst_eq}
NS_EQ.update(NS_EQ6)


# ===== Bộ sóng nonstop đợt 7 (2 kiểu phát sáng) =====
def lighttrail_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Vệt sáng quỹ đạo: 6 đốm sáng bay vòng quanh thẻ theo quỹ đạo nghiêng, kéo đuôi dài chuyển cyan sang vàng; đuôi dài và sáng theo nhạc."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    for j in range(6):
        v = float(0.75 * _eq_vals(bars, k, nb, np.array([j / 5]))[0] + 0.25 * _eq_vals(bars, k, nb, np.array([j / 5]), 1)[0])
        tilt = j * math.pi / 6
        a = half * (1.45 + 0.1 * (j % 3)) + 20 * s * v; bb = a * 0.42
        sp = 0.55 + 0.1 * j
        L = 0.9 + 1.6 * v + 0.5 * b * inten
        prev = None
        for q in range(36):
            f = q / 35
            th = t * sp * (1 if j % 2 else -1) + j - f * L * (1 if j % 2 else -1)
            x0, y0 = math.cos(th) * a, math.sin(th) * bb
            x, y = R + x0 * math.cos(tilt) - y0 * math.sin(tilt), R + x0 * math.sin(tilt) + y0 * math.cos(tilt)
            c = (int(60 + 195 * f), int(220 - 30 * f), int(255 - 185 * f))
            if prev:
                dl.line([prev, (x, y)], fill=c + (int(250 * eq_a * (1 - f) ** 1.2),), width=max(1, int((6 - 5 * f) * s * (0.8 + 0.6 * v))))
            prev = (x, y)
        hx, hy = R + math.cos(t * sp * (1 if j % 2 else -1) + j) * a * math.cos(tilt) - math.sin(t * sp * (1 if j % 2 else -1) + j) * bb * math.sin(tilt), 0
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (140, 220, 255), 2.4 + 1.6 * b * inten, 4)


def dotglobe_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Quả cầu chấm: quả cầu 3D gồm các chấm sáng xanh xoay chậm bao quanh thẻ, chấm nở theo dải tần, kick làm cầu phồng."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=380)
    if not hasattr(sc, "_nsglobe"):
        n = 420; i_ = np.arange(n) + 0.5
        phi = np.arccos(1 - 2 * i_ / n); th = math.pi * (1 + 5 ** 0.5) * i_
        sc._nsglobe = (np.cos(th) * np.sin(phi), np.cos(phi), np.sin(th) * np.sin(phi), np.abs(np.cos(phi)))
    X, Y, Z, pos = sc._nsglobe
    v = 0.75 * _eq_vals(bars, k, nb, pos) + 0.25 * _eq_vals(bars, k, nb, pos, 1)
    a1, a2 = t * 0.25, 0.4
    x = X * math.cos(a1) + Z * math.sin(a1); z = -X * math.sin(a1) + Z * math.cos(a1)
    y = Y * math.cos(a2) - z * math.sin(a2); z = Y * math.sin(a2) + z * math.cos(a2)
    Rg = half * 1.7 + (14 * b * inten) * s
    order = np.argsort(z)
    for i in order:
        rr = Rg * (1 + 0.12 * v[i])
        px, py = R + x[i] * rr, R + y[i] * rr
        depth = (z[i] + 1) / 2
        q = (2.6 + 5.0 * v[i] + 2.0 * depth) * s
        a = int(255 * eq_a * (0.35 + 0.65 * depth) * (0.65 + 0.35 * min(1.0, v[i] * 1.5)))
        dl.ellipse([px - q, py - q, px + q, py + q], fill=(int(200 + 55 * v[i]), int(225 + 30 * depth), 255, a))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (120, 190, 255), 2.2 + 1.5 * b * inten, 4)


NS_EQ7 = {"lighttrail": lighttrail_eq, "dotglobe": dotglobe_eq}
NS_EQ.update(NS_EQ7)


# ===== Bộ sóng nonstop đợt 8 =====
def planets_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Hành tinh quỹ đạo: 7 hành tinh phát sáng có vành bay quanh thẻ trên quỹ đạo elip mảnh, hành tinh phồng theo dải tần, kick làm quỹ đạo nở."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=380)
    cols = [(120, 200, 255), (255, 200, 120), (190, 150, 255), (120, 255, 220), (255, 150, 190), (160, 220, 255), (255, 230, 160)]
    for j in range(7):
        v = float(0.75 * _eq_vals(bars, k, nb, np.array([j / 6]))[0] + 0.25 * _eq_vals(bars, k, nb, np.array([j / 6]), 1)[0])
        a = half * (1.25 + 0.13 * j) + (10 + 8 * j) * b * inten * s; bb = a * 0.38
        dl.ellipse([R - a, R - bb, R + a, R + bb], outline=(150, 190, 255, int(70 * eq_a)), width=max(1, int(1.5 * s)))
        th = t * (0.6 - 0.06 * j) + j * 2 * math.pi * 3 / 7
        x, y = R + math.cos(th) * a, R + math.sin(th) * bb
        c = cols[j]
        q = (7 + 3 * (j % 3) + 16 * v) * s
        al = int(255 * eq_a)
        dl.ellipse([x - q * 1.9, y - q * 0.55, x + q * 1.9, y + q * 0.55], outline=c + (int(al * 0.7),), width=max(1, int(2 * s)))
        dl.ellipse([x - q, y - q, x + q, y + q], fill=c + (al,))
        dl.ellipse([x - q * 0.45, y - q * 0.6, x + q * 0.1, y - q * 0.1], fill=(255, 255, 255, int(al * 0.5)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (150, 200, 255), 2.4 + 1.6 * b * inten, 4)


NS_EQ8 = {"planets": planets_eq}
NS_EQ.update(NS_EQ8)


# ===== Bộ sóng nonstop đợt 9 =====
def saturnring_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Vành Thổ tinh: dải hạt sáng nghiêng bao quanh thẻ như vành hành tinh, hạt sáng và văng xa theo dải tần, vành lắc nhẹ, kick làm vành nở."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=420)
    if not hasattr(sc, "_nssat"):
        rg = np.random.default_rng(77); n = 900
        sc._nssat = (rg.uniform(0, 2 * math.pi, n), rg.uniform(1.3, 1.75, n), rg.uniform(0, 1, n))
    th0, rr, pos = sc._nssat
    v = 0.75 * _eq_vals(bars, k, nb, pos) + 0.25 * _eq_vals(bars, k, nb, pos, 1)
    th = th0 + t * 0.18 / rr
    tilt = -0.32 + 0.05 * math.sin(t * 0.7)
    rad = half * (rr + 0.25 * v) + 14 * b * inten * s
    x0, y0 = np.cos(th) * rad, np.sin(th) * rad * 0.33
    x = R + x0 * math.cos(tilt) - y0 * math.sin(tilt); y = R + x0 * math.sin(tilt) + y0 * math.cos(tilt)
    front = np.sin(th) > 0
    for i in range(len(th)):
        q = (1.2 + 3.2 * v[i]) * s
        a = int(255 * eq_a * (0.35 + 0.65 * min(1.0, v[i] * 1.4)) * (1.0 if front[i] else 0.55))
        c = (int(170 + 85 * v[i]), int(200 + 40 * pos[i]), 255, a)
        dl.ellipse([x[i] - q, y[i] - q, x[i] + q, y[i] + q], fill=c)
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (150, 200, 255), 2.4 + 1.6 * b * inten, 4)


def hudring_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Vòng HUD: các cung vòng kiểu radar sci-fi xoay ngược chiều quanh thẻ, cung dài ra theo dải tần, vạch chia sáng theo nhạc, có tia quét radar."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=300)
    cy_ = (80, 210, 255)
    for j in range(4):
        rad = half * (1.32 + 0.16 * j) + 10 * b * inten * s
        nseg = 6 + 2 * j
        rot = t * (0.5 - 0.22 * j) * (1 if j % 2 == 0 else -1) * 60
        vals = 0.75 * _eq_vals(bars, k, nb, np.linspace(0, 1, nseg)) + 0.25 * _eq_vals(bars, k, nb, np.linspace(0, 1, nseg), 1)
        for m in range(nseg):
            st = rot + m * 360 / nseg
            ln = 360 / nseg * (0.18 + 0.7 * min(1.0, vals[m]))
            w = max(2, int((3 + 5 * vals[m] + (3 if j == 0 else 0)) * s))
            dl.arc([R - rad, R - rad, R + rad, R + rad], st, st + ln, fill=cy_ + (int(240 * eq_a),), width=w)
    r1 = half * 1.22; nt = 72
    tv = 0.75 * _eq_vals(bars, k, nb, np.linspace(0, 1, nt)) + 0.25 * _eq_vals(bars, k, nb, np.linspace(0, 1, nt), 1)
    for m in range(nt):
        an = m * 2 * math.pi / nt
        r2 = r1 + (6 + 30 * tv[m]) * s
        dl.line([(R + math.cos(an) * r1, R + math.sin(an) * r1), (R + math.cos(an) * r2, R + math.sin(an) * r2)], fill=(150, 230, 255, int(220 * eq_a)), width=max(1, int(2 * s)))
    sw = t * 1.6
    rr = half * 2.0
    for q in range(14):
        an = sw - q * 0.035
        dl.line([(R + math.cos(an) * r1, R + math.sin(an) * r1), (R + math.cos(an) * rr, R + math.sin(an) * rr)], fill=cy_ + (int(120 * eq_a * (1 - q / 14)),), width=max(1, int(3 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (90, 200, 255), 2.4 + 1.6 * b * inten, 4)


NS_EQ9 = {"saturnring": saturnring_eq, "hudring": hudring_eq}
NS_EQ.update(NS_EQ9)


# ===== Sóng bài Không Ai Nói Chia Tay (nắng và bão) =====
def _duo_col(ex):
    f = min(1.0, max(0.0, (ex + 1) / 2))
    return (int(120 + 135 * f), int(165 - 15 * f), int(255 - 175 * f))


def duotone_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Thanh nắng-bão: thanh bo tròn toả ra từ 4 cạnh thẻ, nửa trái xanh lạnh như mây giông, nửa phải cam như hoàng hôn, dài theo phổ, kick vọt ra."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale)
    N = 96
    th = np.arange(N) / N * 2 * math.pi
    ex, ey = _sq_xy(th)
    nrm = np.hypot(ex, ey)
    pos = np.abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.75 * _eq_vals(bars, k, nb, pos) + 0.25 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(N):
        L = (14 + 150 * v[i] + 40 * b * inten) * s
        if lay == 0 and ex[i] > 0.5:
            L *= 0.35
        ux, uy = ex[i] / nrm[i], ey[i] / nrm[i]
        x0, y0 = R + ex[i] * (half + 10 * s), R + ey[i] * (half + 10 * s)
        c = _duo_col(ex[i])
        w = max(3, int(9 * s))
        dl.line([(x0, y0), (x0 + ux * L, y0 + uy * L)], fill=c + (int(235 * eq_a),), width=w)
        r_ = w / 2
        dl.ellipse([x0 + ux * L - r_, y0 + uy * L - r_, x0 + ux * L + r_, y0 + uy * L + r_], fill=(255, 255, 255, int(220 * eq_a)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (200, 170, 220), 2.2 + 1.5 * b * inten, 4)


def rainfall_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Mưa rơi từ thẻ: hạt mưa sáng rơi từ mép dưới và hai cạnh thẻ, rơi nhanh và dài theo phổ, chạm đáy toả gợn; mép trên có hàng tia ngắn như mưa hắt lên."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=380)
    if not hasattr(sc, "_nsrain"):
        rg = np.random.default_rng(91); n = 140
        sc._nsrain = (rg.uniform(-1, 1, n), rg.uniform(0.7, 1.4, n), rg.uniform(0, 1, n), rg.integers(0, 3, n))
    xs, P, ph, side = sc._nsrain
    pos = np.abs(xs) * 0.5 + 0.25 * side
    v = 0.75 * _eq_vals(bars, k, nb, np.clip(pos, 0, 1)) + 0.25 * _eq_vals(bars, k, nb, np.clip(pos, 0, 1), 1)
    floor = half + 300 * s
    for i in range(len(xs)):
        q = ((t / P[i]) + ph[i]) % 1.0
        if side[i] == 0:
            x0 = R + xs[i] * half; y0 = R + half
        else:
            sg = -1 if side[i] == 1 else 1
            if lay == 0 and sg > 0:
                continue
            x0 = R + sg * (half + 6 * s); y0 = R + xs[i] * half
        fall = (floor - (y0 - R)) * q * q
        y = y0 + fall
        L = (30 + 110 * v[i] + 40 * b * inten) * s
        a = int(255 * eq_a * min(1.0, q * 8) * (1 - q) ** 0.3 * (0.65 + 0.35 * min(1.0, v[i] * 1.5)))
        if a < 8:
            continue
        c = _duo_col((x0 - R) / half)
        dl.line([(x0, y - L), (x0, y)], fill=c + (a,), width=max(3, int(6 * s)))
        dl.ellipse([x0 - 4 * s, y - 4 * s, x0 + 4 * s, y + 4 * s], fill=(255, 255, 255, a))
        if q > 0.86:
            rr = (q - 0.86) / 0.14 * 30 * s * (0.6 + v[i])
            dl.ellipse([x0 - rr, R + floor - rr * 0.3, x0 + rr, R + floor + rr * 0.3], outline=c + (int(a * 0.8),), width=max(1, int(2 * s)))
    nt = 40
    tv = 0.75 * _eq_vals(bars, k, nb, np.linspace(0, 1, nt)) + 0.25 * _eq_vals(bars, k, nb, np.linspace(0, 1, nt), 1)
    for m in range(nt):
        x = R - half + (m + 0.5) / nt * 2 * half
        L = (6 + 60 * tv[m] + 20 * b * inten) * s
        c = _duo_col((x - R) / half)
        dl.line([(x, R - half - 8 * s), (x, R - half - 8 * s - L)], fill=c + (int(240 * eq_a),), width=max(3, int(7 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (180, 180, 240), 2.2 + 1.5 * b * inten, 4)


def _cloud_draw(dl, x, y, a, v, g, i, t, s, bi, qq):
    r = (14 + 22 * v) * g["sz"][i] * s * (0.6 + 0.6 * qq)
    c = (int(150 + 100 * g["c"][i]), int(165 - 10 * g["c"][i]), int(255 - 160 * g["c"][i]), a)
    for dx, dy, f in ((-0.7, 0.15, 0.7), (0.7, 0.2, 0.65), (0, -0.1, 1.0), (0.3, -0.45, 0.6)):
        rr = r * f
        dl.ellipse([x + dx * r - rr, y + dy * r - rr, x + dx * r + rr, y + dy * r + rr], fill=c)


def cloudpuff_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Mây bông phát sáng: cụm mây nhỏ bay ra từ mép thẻ, phồng theo phổ rồi tan, màu xanh giông xen cam hoàng hôn."""
    _ns_particles(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a, "_nscloud", 70, 93, _cloud_draw, (210, 190, 230), rise=40, P=(1.8, 3.0), sp=(110, 220), extra=480, side_text=True)


NS_EQ_STORM = {"duotone": duotone_eq, "rainfall": rainfall_eq, "cloudpuff": cloudpuff_eq}
NS_EQ.update(NS_EQ_STORM)


# ===== Sóng bài Không Ai Nói Chia Tay, đợt 2 =====
def droplets_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Giọt nước đọng: giọt nước trong suốt bám quanh thẻ như trên kính, phồng to theo phổ, có viền sáng và đốm loé, chậm chảy xuống rồi đọng lại."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=300)
    if not hasattr(sc, "_nsdrop"):
        rg = np.random.default_rng(57); n = 80
        sc._nsdrop = (rg.uniform(0, 2 * math.pi, n), rg.uniform(20, 210, n), rg.uniform(4, 9, n), rg.uniform(0, 1, n), rg.uniform(0.6, 1.3, n))
    th, dd, P, ph, sz = sc._nsdrop
    ex, ey = _sq_xy(th)
    nrm = np.hypot(ex, ey)
    pos = np.abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.75 * _eq_vals(bars, k, nb, pos) + 0.25 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(len(th)):
        if lay == 0 and ex[i] > 0.5:
            continue
        q = ((t / P[i]) + ph[i]) % 1.0
        slide = (q ** 3) * 120 * s
        d = dd[i] * s + 20 * b * inten * s
        x = R + ex[i] * half + ex[i] / nrm[i] * d
        y = R + ey[i] * half + ey[i] / nrm[i] * d + slide
        r = (6 + 22 * v[i] + 6 * b * inten) * sz[i] * s
        a = int(eq_a * 255 * min(1.0, (1 - q) * 6) * min(1.0, q * 10 + 0.3))
        if a < 8:
            continue
        c = _duo_col((x - R) / half)
        dl.ellipse([x - r, y - r * 1.12, x + r, y + r], fill=c + (int(a * 0.28),), outline=c + (a,), width=max(2, int(3 * s)))
        dl.ellipse([x - r * 0.55, y - r * 0.75, x - r * 0.1, y - r * 0.3], fill=(255, 255, 255, int(a * 0.9)))
        if q > 0.2:
            dl.line([(x, y - slide), (x, y - r)], fill=c + (int(a * 0.25),), width=max(1, int(r * 0.35)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (200, 190, 240), 2.0 + 1.4 * b * inten, 3)


def sparkswirl_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Bụi nắng xoáy hai màu: hàng trăm hạt lấp lánh xoáy quanh thẻ, nửa trái bạc xanh nửa phải vàng cam, hạt to và văng xa theo phổ, có sao 4 cánh loé."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=380)
    if not hasattr(sc, "_nsswirl"):
        rg = np.random.default_rng(63); n = 520
        sc._nsswirl = (rg.uniform(0, 2 * math.pi, n), rg.uniform(1.15, 2.1, n), rg.uniform(0, 1, n), rg.uniform(0.4, 1.0, n))
    th0, rr, pos, sp = sc._nsswirl
    v = 0.75 * _eq_vals(bars, k, nb, pos) + 0.25 * _eq_vals(bars, k, nb, pos, 1)
    th = th0 + t * sp * 0.5 / rr
    rad = half * (rr + 0.35 * v) + 30 * b * inten * s
    x = R + np.cos(th) * rad; y = R + np.sin(th) * rad * 0.92
    for i in range(len(th)):
        if lay == 0 and x[i] - R > half * 1.05:
            continue
        q = (1.3 + 4.0 * v[i]) * s
        a = int(255 * eq_a * (0.35 + 0.65 * min(1.0, v[i] * 1.5)))
        c = _duo_col(math.cos(th[i]))
        c = (min(255, c[0] + 60), min(255, c[1] + 60), min(255, c[2] + 40))
        dl.ellipse([x[i] - q, y[i] - q, x[i] + q, y[i] + q], fill=c + (a,))
        if v[i] > 0.55 and i % 9 == 0:
            L = q * 5
            dl.line([(x[i] - L, y[i]), (x[i] + L, y[i])], fill=(255, 255, 255, a), width=max(1, int(2 * s)))
            dl.line([(x[i], y[i] - L), (x[i], y[i] + L)], fill=(255, 255, 255, a), width=max(1, int(2 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (230, 200, 220), 2.4 + 1.6 * b * inten, 4)


def _scrap_draw(dl, x, y, a, v, g, i, t, s, bi, qq):
    r = (12 + 16 * v) * g["sz"][i] * s
    an = g["r0"][i] + t * g["w"][i]
    sq = 0.55 + 0.45 * abs(math.cos(t * 2.2 + g["r0"][i]))
    pts = []
    for j, (px, py) in enumerate(((-1, -0.8), (0.9, -1), (1.1, 0.7), (-0.8, 0.95))):
        px *= r; py *= r * sq
        pts.append((x + px * math.cos(an) - py * math.sin(an), y + px * math.sin(an) + py * math.cos(an)))
    red = g["c"][i] > 0.6
    dl.polygon(pts, fill=((205, 50, 45, a) if red else (240, 234, 222, a)))
    if not red:
        dl.line([pts[0], pts[1]], fill=(60, 80, 130, a), width=max(1, int(3 * s)))


def scraps_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Giấy xé bay: mảnh giấy trắng ngà và đỏ như bìa sách bay ra từ mép thẻ, lật xoay trong gió, bay xa theo phổ rồi mờ."""
    _ns_particles(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a, "_nsscrap", 80, 97, _scrap_draw, (240, 220, 210), rise=-30, P=(1.8, 3.0), sp=(120, 240), extra=560, side_text=True)


NS_EQ_STORM2 = {"droplets": droplets_eq, "sparkswirl": sparkswirl_eq, "scraps": scraps_eq}
NS_EQ.update(NS_EQ_STORM2)


# ===== Sóng bài Không Ai Nói Chia Tay, đợt 3 =====
def sunbeams_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Chùm tia sáng: tia sáng mảnh dài toả từ sau thẻ ra mọi hướng, mềm và mờ dần ở ngọn, nửa trái trắng xanh nửa phải vàng cam, dài theo phổ, cả chùm xoay rất chậm."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=520)
    N = 72
    th = np.arange(N) / N * 2 * math.pi + t * 0.05
    pos = np.abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.75 * _eq_vals(bars, k, nb, pos) + 0.25 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(N):
        c_, s_ = math.cos(th[i]), math.sin(th[i])
        L = half * 0.9 + (60 + 380 * v[i] + 80 * b * inten) * s
        if lay == 0 and c_ > 0.35:
            L = min(L, half * 1.6)
        col = _duo_col(c_)
        col = (min(255, col[0] + 50), min(255, col[1] + 60), min(255, col[2] + 50))
        segs = 10
        for j in range(segs):
            f0, f1 = j / segs, (j + 1) / segs
            r0, r1 = half * 0.6 + (L - half * 0.6) * f0, half * 0.6 + (L - half * 0.6) * f1
            a = int(255 * eq_a * (1 - f0) ** 1.0 * (0.55 + 0.45 * min(1.0, v[i] * 1.4)))
            w = max(3, int((14 - 9 * f0) * s * (0.7 + 0.6 * v[i])))
            dl.line([(R + c_ * r0, R + s_ * r0), (R + c_ * r1, R + s_ * r1)], fill=col + (a,), width=w)
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (240, 210, 200), 2.6 + 1.6 * b * inten, 5)


def meteors_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Mưa sao băng: sao băng lao chéo từ trên phải xuống dưới trái quanh thẻ, đuôi dài thon dần từ trắng sang xanh/cam,
    có quầng sáng mờ dưới đuôi, đầu sao loé 4 cánh và bụi sáng rơi theo; to nhỏ khác nhau, dài và sáng theo phổ."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=560)
    if not hasattr(sc, "_nsmet2"):
        rg = np.random.default_rng(71); n = 80
        sc._nsmet2 = (rg.uniform(-1.7, 1.7, n), rg.uniform(1.0, 2.0, n), rg.uniform(0, 1, n), rg.uniform(0, 1, n),
                      rg.uniform(0.55, 1.6, n), rg.uniform(-0.08, 0.08, n), rg.uniform(0, 6.3, (n, 5)), rg.uniform(0.15, 0.9, (n, 5)))
    off, P, ph, pos, sz, dang, dph, dpos = sc._nsmet2
    v = 0.75 * _eq_vals(bars, k, nb, pos) + 0.25 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(len(off)):
        q = ((t / P[i]) + ph[i]) % 1.0
        an = 2.5 + dang[i]
        dx, dy = math.cos(an), math.sin(an)
        sx = R + half * 2.0 + off[i] * half * 0.55
        sy = R - half * 2.0 + off[i] * half * 1.25
        trav = half * 4.4 * q
        x, y = sx + dx * trav, sy + dy * trav
        if lay == 0 and x - R > half * 1.05:
            continue
        vv = min(1.0, v[i] * 1.4)
        L = (70 + 300 * v[i] + 70 * b * inten) * s * sz[i]
        a = int(255 * eq_a * min(1.0, q * 6) * min(1.0, (1 - q) * 4) * (0.5 + 0.5 * vv))
        if a < 8:
            continue
        col = _duo_col((x - R) / (half * 1.5))
        W0 = (4 + 3 * vv) * s * sz[i]
        dl.line([(x, y), (x - dx * L * 0.8, y - dy * L * 0.8)], fill=col + (int(a * 0.10),), width=max(3, int(W0 * 2.0)))
        n_ = 16
        for j in range(n_):
            f0, f1 = j / n_, (j + 1) / n_
            m = min(1.0, f0 * 3)
            c = (int(255 * (1 - m) + col[0] * m), int(255 * (1 - m) + col[1] * m), int(255 * (1 - m) + col[2] * m))
            dl.line([(x - dx * L * f0, y - dy * L * f0), (x - dx * L * f1, y - dy * L * f1)],
                    fill=c + (int(a * (1 - f0) ** 1.4),), width=max(1, int(W0 * (1 - f0 * 0.85))))
        for j in range(5):
            f = dpos[i, j]
            jx = math.sin(t * 3 + dph[i, j]) * 6 * s
            px, py = x - dx * L * f + (-dy) * jx, y - dy * L * f + dx * jx + f * 18 * s
            r = 1.6 * s * sz[i]
            dl.ellipse([px - r, py - r, px + r, py + r], fill=(255, 245, 230, int(a * (1 - f) * 0.9)))
        r = (3 + 3 * vv) * s * sz[i]
        dl.ellipse([x - r * 1.8, y - r * 1.8, x + r * 1.8, y + r * 1.8], fill=col + (int(a * 0.35),))
        dl.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, a))
        fl = r * (1.4 + 1.4 * vv) * (0.8 + 0.2 * math.sin(t * 9 + i))
        dl.line([(x - fl, y), (x + fl, y)], fill=(255, 255, 255, int(a * 0.85)), width=max(1, int(2 * s)))
        dl.line([(x, y - fl), (x, y + fl)], fill=(255, 255, 255, int(a * 0.85)), width=max(1, int(2 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (225, 205, 240), 2.6 + 1.8 * b * inten, 5)


def _feather_draw(dl, x, y, a, v, g, i, t, s, bi, qq):
    L = (42 + 40 * v) * g["sz"][i] * s
    an = g["r0"][i] + 0.6 * math.sin(t * 1.6 + g["r0"][i])
    ca, sa = math.cos(an), math.sin(an)
    col = (255, 250, 245, a) if g["c"][i] < 0.55 else (255, 205, 170, a)
    for j in range(9):
        f = j / 8 - 0.5
        px, py = x + ca * f * L, y + sa * f * L
        w = L * 0.32 * (1 - abs(f) * 1.6) if abs(f) < 0.5 else 0
        for sg in (-1, 1):
            ex_, ey_ = px - sa * w * sg + ca * w * 0.4, py + ca * w * sg + sa * w * 0.4
            dl.line([(px, py), (ex_, ey_)], fill=col[:3] + (int(a * 0.9),), width=max(2, int(3 * s)))
    dl.line([(x - ca * L * 0.6, y - sa * L * 0.6), (x + ca * L * 0.5, y + sa * L * 0.5)], fill=col, width=max(1, int(2 * s)))


def feathers_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Lông vũ bay: lông vũ trắng và hồng đào bay ra từ mép thẻ, đung đưa nhẹ, bay xa theo phổ rồi rơi chậm và mờ."""
    _ns_particles(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a, "_nsfeat", 90, 99, _feather_draw, (250, 225, 215), rise=-50, P=(2.2, 3.6), sp=(110, 220), extra=480, side_text=True)


NS_EQ_STORM3 = {"sunbeams": sunbeams_eq, "meteors": meteors_eq, "feathers": feathers_eq}
NS_EQ.update(NS_EQ_STORM3)


# ===== Sóng bài Trót Tin Vào Lời Hứa (tường mưa) =====
def dripbars_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Thanh nhỏ giọt: vạch mảnh trắng xanh mọc ra từ 4 cạnh thẻ dài theo phổ, đầu vạch có giọt nước sáng,
    khi nhạc mạnh giọt rơi khỏi đầu vạch xuống dưới rồi tan."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=420)
    N = 64
    th = np.arange(N) / N * 2 * math.pi
    ex, ey = _sq_xy(th)
    nrm = np.hypot(ex, ey)
    pos = np.abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.7 * _eq_vals(bars, k, nb, pos) + 0.3 * _eq_vals(bars, k, nb, pos, 1)
    if not hasattr(sc, "_nsdrip"):
        sc._nsdrip = np.random.default_rng(91).uniform(0, 1, N)
    ph = sc._nsdrip
    for i in range(N):
        bx, by = R + ex[i] * half, R + ey[i] * half
        if lay == 0 and bx - R > half * 0.95:
            continue
        ux, uy = ex[i] / nrm[i], ey[i] / nrm[i]
        vv = min(1.0, v[i] * 1.3)
        L = (14 + 190 * vv + 40 * b * inten) * s
        tx, ty = bx + ux * L, by + uy * L
        a = int(255 * eq_a * (0.45 + 0.55 * vv))
        dl.line([(bx, by), (tx, ty)], fill=(225, 235, 255, int(a * 0.9)), width=max(1, int(2 * s)))
        r = (2.5 + 3.5 * vv) * s
        dl.ellipse([tx - r, ty - r * 0.9, tx + r, ty + r * 1.3], fill=(240, 248, 255, a))
        q = (t * 0.9 + ph[i]) % 1.0
        if vv > 0.35:
            fy = ty + q * q * 160 * s
            fa = int(a * (1 - q) * vv)
            rr = r * (1 - 0.5 * q)
            dl.line([(tx, fy - rr * 3), (tx, fy)], fill=(200, 220, 255, int(fa * 0.5)), width=max(1, int(2 * s)))
            dl.ellipse([tx - rr, fy - rr, tx + rr, fy + rr * 1.4], fill=(235, 245, 255, fa))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (170, 200, 255), 1.4 + 1.0 * b * inten, 4)


def chalklines_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Nét phấn viết tường: nét phấn trắng run tay vẽ toả ra từ mép thẻ như chữ viết vội lên tường,
    dài và đậm theo phổ, nét cũ mờ dần để lại vệt bụi phấn."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=440)
    N = 40
    th = np.arange(N) / N * 2 * math.pi + 0.03
    ex, ey = _sq_xy(th)
    nrm = np.hypot(ex, ey)
    pos = np.abs(((th / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.6 * _eq_vals(bars, k, nb, pos) + 0.4 * _eq_vals(bars, k, nb, pos, 2)
    if not hasattr(sc, "_nschalk"):
        rg = np.random.default_rng(93)
        sc._nschalk = (rg.uniform(0, 100, (N, 3)), rg.uniform(0.6, 1.3, N), rg.uniform(0, 1, (N, 60, 2)))
    seed, sz, dust = sc._nschalk
    tq = int(t * 6)
    for i in range(N):
        bx, by = R + ex[i] * (half + 6 * s), R + ey[i] * (half + 6 * s)
        if lay == 0 and bx - R > half * 0.95:
            continue
        ux, uy = ex[i] / nrm[i], ey[i] / nrm[i]
        vv = min(1.0, v[i] * 1.35)
        L = (20 + 230 * vv + 50 * b * inten) * s * sz[i]
        a = int(255 * eq_a * (0.35 + 0.65 * vv))
        pts = []
        M = 10
        for j in range(M + 1):
            f = j / M
            jit = (math.sin(f * 11 + seed[i, 0] + tq * 0.7) * 0.6 + math.sin(f * 23 + seed[i, 1]) * 0.4) * 9 * s * f
            pts.append((bx + ux * L * f - uy * jit, by + uy * L * f + ux * jit))
        w = max(2, int((3 + 3 * vv) * s))
        dl.line(pts, fill=(250, 250, 245, a), width=w)
        for j in range(int(6 + 14 * vv)):
            f, o = dust[i, j]
            px, py = pts[int(f * M)]
            px += (o - 0.5) * 14 * s; py += (dust[i, j + 20, 0] - 0.5) * 14 * s
            rr = 1.1 * s
            dl.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(240, 240, 235, int(a * 0.5)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (230, 230, 225), 1.2 + 1.0 * b * inten, 3)


def glassrain_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Màn mưa sáng: các cột mưa thẳng đứng hai bên và trên dưới thẻ, mỗi cột là một dải phổ, vệt mưa rơi
    nhanh hơn, dài và sáng hơn khi tần số đó mạnh; chân cột có gợn nước loé theo kick."""
    s, t, nb, b, half, R, lay_, dl = _ns_base(sc, k, bars, scale, extra=520)
    C = 44
    if not hasattr(sc, "_nsglr"):
        rg = np.random.default_rng(95)
        sc._nsglr = (rg.uniform(0, 1, (C, 4)), rg.uniform(0.8, 1.25, C))
    ph, sp = sc._nsglr
    xs = np.linspace(-1.9, 1.9, C)
    pos = np.abs(xs) / 1.9
    v = 0.7 * _eq_vals(bars, k, nb, pos) + 0.3 * _eq_vals(bars, k, nb, pos, 1)
    top, bot = R - half * 1.55, R + half * 1.45
    for i in range(C):
        x = R + xs[i] * half
        if abs(xs[i]) < 1.08:
            continue
        if lay == 0 and xs[i] > 1.08:
            if xs[i] > 1.6:
                continue
        vv = min(1.0, v[i] * 1.4)
        a0 = eq_a * (0.3 + 0.7 * vv)
        for j in range(4):
            q = (t * (0.55 + 0.9 * vv) * sp[i] + ph[i, j]) % 1.0
            y = top + (bot - top) * q
            L = (40 + 160 * vv) * s
            a = int(255 * a0 * min(1.0, q * 5) * min(1.0, (1 - q) * 5))
            dl.line([(x, y - L), (x, y)], fill=(160, 195, 255, int(a * 0.3)), width=max(3, int(6 * s)))
            dl.line([(x, y - L), (x, y)], fill=(230, 240, 255, a), width=max(1, int(2 * s)))
        rw = (10 + 26 * vv + 18 * b * inten) * s
        ra = int(255 * a0 * 0.8)
        dl.ellipse([x - rw, bot - rw * 0.28, x + rw, bot + rw * 0.28], outline=(210, 228, 255, ra), width=max(1, int(2 * s)))
        rw2 = rw * 0.5
        dl.ellipse([x - rw2, bot - rw2 * 0.28, x + rw2, bot + rw2 * 0.28], outline=(235, 245, 255, ra), width=max(1, int(2 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (175, 205, 255), 2.4 + 1.6 * b * inten, 5)


NS_EQ_RAIN25 = {"dripbars": dripbars_eq, "chalklines": chalklines_eq, "glassrain": glassrain_eq}
NS_EQ.update(NS_EQ_RAIN25)


def embers_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng tàn lửa: tàn lửa cam đỏ liên tục bắn ra từ mép thẻ như đốm thuốc lá bị thổi, kéo vệt ngắn, bay lên và tàn
    dần; tốc độ và độ sáng theo phổ ở chỗ bắn ra, kick làm cả loạt bắn xa và loé. Mép thẻ có viền than hồng mảnh."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    if not hasattr(sc, "emb"):
        rng = np.random.default_rng(77)
        n = 140
        sc.emb = {"th": rng.uniform(0, 2 * math.pi, n), "P": rng.uniform(1.0, 2.2, n), "ph": rng.uniform(0, 3, n),
                  "sp": rng.uniform(120, 300, n), "sw": rng.uniform(0, 6.3, n), "sz": rng.uniform(0.6, 1.4, n)}
    g = sc.emb
    half = sc.cs * scale / 2 + 10 * s
    R = int(half + 340 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    q = ((t + g["ph"]) % g["P"]) / g["P"]
    ex, ey = _sq_xy(g["th"])
    nrm = np.hypot(ex, ey)
    pos = np.abs(((g["th"] / (2 * math.pi)) + 0.25) % 1.0 - 0.5) * 2
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    for i in range(len(q)):
        qq = q[i]
        sp = g["sp"][i] * (0.45 + 1.0 * v[i] + 0.5 * b * inten) * s
        if lay == 0 and ex[i] > 0.5:
            sp *= 0.4  # bên phải là cột chữ: tàn lửa bay gần
        dist = sp * (1 - (1 - qq) ** 2) * 1.2
        def P(dd, qv):
            return (R + ex[i] * half + ex[i] / nrm[i] * dd + 10 * s * math.sin(t * 3 + g["sw"][i]),
                    R + ey[i] * half + ey[i] / nrm[i] * dd - qv * qv * 120 * s)
        x1, y1 = P(dist, qq)
        q0 = max(0.0, qq - 0.06)
        x0, y0 = P(sp * (1 - (1 - q0) ** 2) * 1.2, q0)
        heat = (1 - qq)
        a = int(250 * eq_a * min(1.0, qq * 8) * heat ** 0.7 * (0.45 + 0.55 * min(1.0, v[i] * 1.4)))
        if a < 8:
            continue
        col = (255, int(120 + 120 * heat ** 2), int(50 + 120 * heat ** 3), a)
        wd = max(1, int((1.5 + 2.5 * v[i]) * g["sz"][i] * s))
        dl.line([(x0, y0), (x1, y1)], fill=col, width=wd)
        r = wd * 0.9
        dl.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=(255, 235, 200, a))
    hh = half - 4 * s
    dl.rounded_rectangle([R - hh, R - hh, R + hh, R + hh], radius=int(18 * s), outline=(255, 110, 70, int((90 + 120 * b * inten) * eq_a)), width=max(1, int(2 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (255, 80, 40), 1.8 + 1.6 * b * inten, 3)


def tears_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a):
    """Sóng giọt lệ: hàng dây sáng mảnh rủ xuống từ mép đáy thẻ, dài theo phổ (trầm ở giữa toả ra hai bên), đầu dây là
    giọt nước trong suốt; giọt thỉnh thoảng rơi khỏi dây; mép trên có hàng tia ngắn; kick làm dây vọt dài, giọt loé."""
    s = sc.s
    t = k / sc.fps
    nb = len(bars[k])
    b = float(sc.pulse_arr[k])
    cw = sc.cs * scale
    N = 36
    xs = np.linspace(-0.47, 0.47, N)
    pos = np.abs(xs) * 2
    v = 0.8 * _eq_vals(bars, k, nb, pos) + 0.2 * _eq_vals(bars, k, nb, pos, 1)
    amp = (260 if lay == 1 else 200) * s * (0.5 + 0.5 * inten)
    R = int(cw / 2 + 360 * s)
    lay_ = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay_)
    y0 = R + cw / 2 + 8 * s
    for i in range(N):
        L = 8 * s + v[i] ** 1.15 * amp + 18 * b * inten * s
        x = R + xs[i] * cw
        a = int(220 * eq_a)
        dl.line([(x, y0), (x, y0 + L)], fill=(170, 205, 255, int(a * 0.7)), width=max(1, int(1.8 * s)))
        r = (3 + 4.5 * v[i] + 2.5 * b * inten) * s
        yt = y0 + L
        dl.polygon([(x, yt - r * 1.9), (x + r * 0.95, yt + r * 0.1), (x - r * 0.95, yt + r * 0.1)], fill=(205, 228, 255, a))
        dl.ellipse([x - r, yt - r * 0.9, x + r, yt + r * 1.1], fill=(205, 228, 255, a))
        dl.ellipse([x - r * 0.45, yt - r * 0.4, x - r * 0.05, yt], fill=(255, 255, 255, a))
        ph = (t * 0.6 + i * 0.37) % 1.0  # giọt rơi
        if v[i] > 0.35 and ph < 0.5:
            yf = yt + ph * 160 * s
            rf = r * 0.7 * (1 - ph)
            dl.ellipse([x - rf, yf - rf, x + rf, yf + rf], fill=(205, 228, 255, int(a * (1 - ph * 2))))
    yt0 = R - cw / 2 - 8 * s
    for i in range(N):
        L = 4 * s + v[i] ** 1.2 * amp * 0.35 + 6 * b * inten * s
        x = R + xs[i] * cw
        dl.line([(x, yt0), (x, yt0 - L)], fill=(190, 215, 255, int(200 * eq_a)), width=max(1, int(1.6 * s)))
    _tint_glow(frame, lay_, int(cx - R), int(cy - R), (90, 150, 255), 1.5 + 1.6 * b * inten, 2.5)


def stage_spot_bg(W, H, seed):
    """Nền sân khấu tối: sàn hơi sáng, vũng đèn rọi trên sàn giữa khung, sương xanh mờ (nón đèn vẽ động ở lớp không khí)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / W, yy / H
    cone = np.clip(1 - np.abs(u - 0.5) / (0.06 + 0.22 * v), 0, 1) ** 1.6  # nón đèn tĩnh (người dùng chọn nền này)
    pool = np.exp(-(((u - 0.5) / 0.28) ** 2 + ((v - 0.86) / 0.09) ** 2))
    floor = np.clip((v - 0.62) / 0.38, 0, 1)
    lum = 0.05 + 0.25 * cone + 0.55 * pool + 0.06 * floor
    col = np.stack([70 * lum + 8, 120 * lum + 12, 220 * lum + 25], -1)
    im = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).convert("RGBA")
    rng = np.random.default_rng(19)
    d = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dd = ImageDraw.Draw(d)
    for _ in range(260):  # bụi sáng trong nón đèn
        x, y, r = rng.normal(0.5, 0.12) * W, rng.uniform(0.05, 0.85) * H, rng.uniform(1, 3)
        dd.ellipse([x - r, y - r, x + r, y + r], fill=(200, 225, 255, int(rng.uniform(40, 150))))
    im.alpha_composite(d.filter(ImageFilter.GaussianBlur(0.8)))
    return im.filter(ImageFilter.GaussianBlur(2))


def spotlight_build(sc, cfg, W, H, s, seed):
    """Đèn rọi: nón sáng từ trên xuống lắc rất nhẹ, bụi sáng li ti trôi trong nón đèn; quầng xanh sau thẻ."""
    w, h = W // 3, H // 3
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sc.sp_uv = (xx / w, yy / h)
    sc.dust_small = particles(W, H, 140, seed + 197, (210, 228, 255), sizes=(2, 3), probs=(.75, .25))
    Rh = int(sc.cs * 1.2)
    yy2, xx2 = np.mgrid[0:2 * Rh, 0:2 * Rh].astype(np.float32)
    dd = np.sqrt((xx2 - Rh) ** 2 + (yy2 - Rh) ** 2) / Rh
    halo = Image.new("RGBA", (2 * Rh, 2 * Rh), (90, 150, 255, 0))
    halo.putalpha(Image.fromarray((np.clip(1 - dd, 0, 1) ** 2.4 * 150).astype(np.uint8), "L"))
    sc.halo = halo


def _spot_cone(sc, t, power):
    uu, vv = sc.sp_uv
    xc = 0.5 + 0.015 * math.sin(t * 0.35)
    wd = 0.06 + 0.22 * vv
    cone = np.clip(1 - np.abs(uu - xc - (vv - 0.1) * 0.01 * math.sin(t * 0.5)) / wd, 0, 1) ** 1.6
    return cone * power


def spotlight_render_back(sc, frame, t, k, b, inten, pulse, power=1.0):
    W, H, s = sc.W, sc.H, sc.s
    w, h = W // 3, H // 3
    flare = 0.0
    for k0 in noir_shocks(sc, pulse):  # phách mạnh: đèn bừng lên rồi dịu
        u = (k - k0) / sc.fps
        if 0 <= u < 0.9:
            flare = max(flare, (1 - u / 0.9) ** 2)
    a = np.clip(_spot_cone(sc, t, power) * (0.2 + 0.22 * b * inten + 0.22 * flare), 0, 1)
    lay = Image.new("RGBA", (w, h), (150, 195, 255, 0))
    lay.putalpha(Image.fromarray((a * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(2)))
    frame.alpha_composite(lay.resize((W, H), Image.BILINEAR))
    if not hasattr(sc, "sp_mask"):  # bụi chỉ hiện trong nón đèn
        m = _spot_cone(sc, 0, 1.0)
        sc.sp_mask = Image.fromarray((np.clip(m * 1.6, 0, 1) * 255).astype(np.uint8), "L").resize((W, H), Image.BILINEAR)
    off = int((t * 10 * s) % H)
    d = sc.dust_small.crop((0, off, W, off + H))
    al = ImageChops.multiply(d.getchannel("A"), sc.sp_mask)
    d.putalpha(al)
    frame.alpha_composite(scale_alpha(d, min(1.0, power * (0.7 + 0.3 * flare + 0.3 * b))))


def spot_card(sc, frame, card, cx, cy, r, t, out=False):
    """Intro: sân khấu tối, đèn rọi bật lên (chớp nhẹ như bật công tắc) rồi thẻ sáng dần dưới đèn từ bóng tối.
    Outro (out=True, r: 1 → 0): thẻ tối dần, đèn tắt."""
    q = r
    if q <= 0.01:
        return
    flick = 1.0
    if not out and q < 0.35:  # chớp bật đèn
        flick = 0.55 + 0.45 * abs(math.sin(q * 60))
    lit = min(1.0, max(0.0, (q - 0.15) / 0.85)) * flick
    arr = np.asarray(card).astype(np.float32)
    arr[..., :3] *= 0.15 + 0.85 * lit
    im = Image.fromarray(arr.astype(np.uint8))
    sc_ = 1.03 - 0.03 * q
    if abs(sc_ - 1) > 0.002:
        im = im.resize((int(card.width * sc_), int(card.height * sc_)), Image.BILINEAR)
    frame.alpha_composite(scale_alpha(im, min(1.0, q * 2.5)), (int(cx - im.width / 2), int(cy - im.height / 2)))


def cl_dimout(sc, im, p, k):
    """Chuyển cảnh tắt đèn: cả khung tối sầm (còn vệt đèn rọi giữa khung), hơi nhoè, rồi sáng lại."""
    if p < 0.02:
        return im
    W, H = sc.W, sc.H
    dark = Image.blend(im, Image.new("RGB", (W, H), (2, 4, 10)), 0.78 * p)
    if p > 0.3:
        sm = dark.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2 * p))
        dark = Image.blend(dark, sm.resize((W, H), Image.BILINEAR), 0.6 * p)
    t = k / sc.fps
    c = _spot_cone(sc, t, 1.0) if hasattr(sc, "sp_uv") else None
    if c is not None:
        lay = Image.new("RGBA", (W // 3, H // 3), (170, 210, 255, 0))
        lay.putalpha(Image.fromarray((np.clip(c * 0.5 * p, 0, 1) * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(2)))
        out = dark.convert("RGBA")
        out.alpha_composite(lay.resize((W, H), Image.BILINEAR))
        return out.convert("RGB")
    return dark


def build_cardlyrics_scene(cfg, W, H, fps, n_frames):
    F = cfg["fonts"]
    s = W / 1920
    sc = Scene()
    sc.style = "card-lyrics"
    sc.W, sc.H, sc.fps, sc.s = W, H, fps, s
    sc.n_bars = 48
    th = dict(CL_THEMES.get(cfg.get("theme", "gold"), CL_THEMES["gold"]))
    th.update({k_: cfg[k_] for k_ in th if k_ in cfg})
    sc.atmos, sc.eq_style, sc.transition, sc.intro_reveal = th["atmosphere"], th["eq_style"], th["transition"], th["intro_reveal"]
    sc.glow_col = hex_rgb(th["glow"])
    sc.punch = bool(cfg.get("punch", th.get("punch", False)))
    sc.punch_text = bool(cfg.get("punch_text", th.get("punch_text", True)))  # False: giật theo kick chỉ ở phần ảnh
    sc.bounce = float(cfg.get("bounce", th.get("bounce", 1.0)))
    m = int(90 * s)
    sc.margin = m
    bgsrc = th["background"]
    sc.drift, sc.bg_pulse = 0.8, 1.0
    if bgsrc == "night-rain":
        bg = night_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7))
    elif bgsrc == "moon-lake":
        bg = moon_lake_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7), moon_xy=tuple(cfg.get("moon_xy", (0.14, 0.17))))
        sc.drift, sc.bg_pulse = 0.22, 0.45  # phong cảnh: trôi rất nhẹ, không nháy cả bầu trời
    elif bgsrc in ("mono-smoke", "mono-moon"):
        bg = mono_sky_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7), "moon" if bgsrc == "mono-moon" else "smoke")
        sc.drift, sc.bg_pulse = 0.12, 0.25
    elif bgsrc == "caustic-sea":
        bg = caustic_sea_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7))
        sc.drift, sc.bg_pulse = 0.12, 0.3
    elif bgsrc == "rain-wall":
        bg = rain_wall_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7))
        sc.drift, sc.bg_pulse = 0.1, 0.0  # nền giữ yên, không bừng theo nhạc
    elif bgsrc == "sun-storm":
        bg = sun_storm_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7))
        sc.drift, sc.bg_pulse = 0.1, 0.0  # nền giữ yên, không bừng theo nhạc
    elif bgsrc == "aurora-sky":
        bg = aurora_sky_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7))
        sc.drift, sc.bg_pulse = 0.08, 0.0
    elif bgsrc == "red-smoke":
        bg = red_smoke_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7))
        sc.drift, sc.bg_pulse = 0.1, 0.0  # nền giữ yên, không bừng theo nhạc
    elif bgsrc == "stage-spot":
        bg = stage_spot_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7))
        sc.drift, sc.bg_pulse = 0.08, 0.25
    elif bgsrc == "sheer-curtain":
        bg = sheer_curtain_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7))
        sc.drift, sc.bg_pulse = 0.1, 0.3
    elif bgsrc == "sequin-night":
        bg = sequin_night_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7))
        bg = bg.filter(ImageFilter.GaussianBlur(12 * s)).point(lambda v: int(v * 0.55))  # mềm + tối như bản người dùng chọn
        sc.drift, sc.bg_pulse = 0.12, 0.3
    elif bgsrc == "night-window":
        bg = night_window_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7))
        sc.drift, sc.bg_pulse = 0.12, 0.25
    elif bgsrc == "mono-wall":
        bg = mono_wall_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7))
        sc.drift, sc.bg_pulse = 0.15, 0.3
    elif bgsrc in ("silk-night", "star-night"):
        bg = night_sky_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7), "star" if bgsrc == "star-night" else "silk")
        sc.drift, sc.bg_pulse = 0.2, 0.35
    elif bgsrc == "noir-grunge":
        bg = noir_grunge_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7))
        sc.drift, sc.bg_pulse = 0.25, 0.4
    elif bgsrc == "ember-film":
        bg = ember_film_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7))
        sc.drift, sc.bg_pulse = 0.35, 0.55
    elif bgsrc == "ink-wash":
        bg = ink_wash_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7))
        sc.drift, sc.bg_pulse = 0.3, 0.5
    elif bgsrc in ("amber-city", "crimson-city"):
        sc.tone = "crimson" if bgsrc == "crimson-city" else "amber"
        bg = amber_city_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7), sc.tone)
        sc.drift, sc.bg_pulse = 0.45, 0.8
    elif bgsrc and bgsrc != "marble" and os.path.exists(bgsrc):
        bg = fit_cover(Image.open(bgsrc).convert("RGB"), W + 2 * m, H + 2 * m)
        bg = bg.filter(ImageFilter.GaussianBlur(cfg.get("background_blur", 12) * s))
        bg = bg.point(lambda v: int(v * cfg.get("background_dim", 0.55)))
    else:
        bg = marble_bg(W + 2 * m, H + 2 * m, cfg.get("seed", 7))
    sc.drift = float(cfg.get("bg_drift", sc.drift))
    sc.bg_pulse = float(cfg.get("bg_pulse", sc.bg_pulse))  # 0: nền không bừng theo nhạc
    # lưới chấm li ti phủ nền
    arr = np.asarray(bg, np.float32)
    if sc.atmos == "gold":
        step = max(4, int(6 * s))
        yy, xx = np.mgrid[0:bg.height, 0:bg.width]
        dots = ((xx % step) < max(1, int(1.6 * s))) & ((yy % step) < max(1, int(1.6 * s)))
        arr = arr * np.where(dots, 1.0, 0.86)[..., None] + dots[..., None] * 6
    sc.bg_dark = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    sc.bg_bright = Image.fromarray(np.clip(arr * 1.35 + 8, 0, 255).astype(np.uint8))
    gold = hex_rgb(th["accent"])
    if sc.atmos == "rain":
        sd = cfg.get("seed", 7)
        sc.rain_far = rain_layer(W, H, 260, sd + 21, s, (25, 60), (25, 70), 1)
        sc.rain_near = rain_layer(W, H, 90, sd + 22, s, (70, 150), (40, 110), 2)
        sc.fog = fog_layer(W, H, sd + 23, (150, 165, 215))
        sc.drops = glass_drops(W, H, cfg.get("drops", 220), sd + 24, s)
    sc.accent = gold
    if sc.atmos == "fireflies":
        moon_build(sc, cfg, W, H, s, cfg.get("seed", 7))
    # hạt vàng: 2 lớp (to mờ / nhỏ sắc), dày ở nửa dưới
    sc.dust_big = particles(W, H, cfg.get("particles", 70), cfg.get("seed", 7) + 11, gold,
                            sizes=(4, 6, 9, 13, 18), probs=(.3, .28, .2, .14, .08))
    sc.dust_small = particles(W, H, int(cfg.get("particles", 70) * 1.8), cfg.get("seed", 7) + 12, (255, 236, 200),
                              sizes=(2, 3, 4), probs=(.4, .4, .2))
    # chòm sao (plexus): điểm trôi chậm, nối các điểm gần nhau
    rng = np.random.default_rng(cfg.get("seed", 7) + 13)
    n_pts = cfg.get("plexus_points", 30)
    sc.plx = {"x": rng.uniform(0, W, n_pts), "y": rng.uniform(0, H, n_pts),
              "ax": rng.uniform(40, 140, n_pts) * s, "ay": rng.uniform(30, 110, n_pts) * s,
              "fx": rng.uniform(0.02, 0.07, n_pts), "fy": rng.uniform(0.02, 0.07, n_pts),
              "ph": rng.uniform(0, 6.3, n_pts), "D": 250 * s}
    # thẻ bìa
    cs = int(cfg.get("card_size", 690) * s)
    sc.cs = cs
    sc.card_nt, sc.card_full, sc.card_items, sc.card_mask, radius = cl_card(cfg, cs, s, F)
    P = int(60 * s)
    sh = Image.new("RGBA", (cs + 2 * P, cs + 2 * P), (0, 0, 0, 0))
    blk = Image.new("RGBA", (cs, cs), (0, 0, 0, 0))
    blk.putalpha(sc.card_mask.point(lambda v: v * 200 // 255))
    sh.alpha_composite(blk, (P + int(10 * s), P + int(18 * s)))
    sh = sh.filter(ImageFilter.GaussianBlur(24 * s))
    edge = Image.new("RGBA", sh.size, (0, 0, 0, 0))
    ImageDraw.Draw(edge).rounded_rectangle([P - 2, P - 2, P + cs + 1, P + cs + 1], radius + 2,
                                          outline=gold + (120,), width=max(2, int(3 * s)))
    sh.alpha_composite(edge.filter(ImageFilter.GaussianBlur(3 * s)))
    sc.shadow, sc.shadow_pad = sh, P
    if sc.atmos == "rain-glass":
        amber_build(sc, cfg, W, H, s, cfg.get("seed", 7))
    if sc.atmos == "ink":
        ink_build(sc, cfg, W, H, s, cfg.get("seed", 7))
    if sc.atmos == "ember":
        ember_build(sc, cfg, W, H, s, cfg.get("seed", 7))
    if sc.atmos == "noir":
        noir_build(sc, cfg, W, H, s, cfg.get("seed", 7))
    if sc.atmos == "silk":
        silk_build(sc, cfg, W, H, s, cfg.get("seed", 7))
    if sc.atmos == "blinds":
        blinds_build(sc, cfg, W, H, s, cfg.get("seed", 7))
    if sc.atmos in ("smoke", "moonsky"):
        mono_build(sc, cfg, W, H, s, cfg.get("seed", 7))
    if sc.atmos == "underwater":
        underwater_build(sc, cfg, W, H, s, cfg.get("seed", 7))
    if sc.atmos == "sheer":
        sheer_build(sc, cfg, W, H, s, cfg.get("seed", 7))
    if sc.atmos == "aurora":
        aurora_build(sc, cfg, W, H, s, cfg.get("seed", 7))
    if sc.atmos == "smokedrift":
        smokedrift_build(sc, cfg, W, H, s, cfg.get("seed", 7))
    if sc.atmos == "spotlight":
        spotlight_build(sc, cfg, W, H, s, cfg.get("seed", 7))
    if sc.atmos == "lamp":
        lamp_build(sc, cfg, W, H, s, cfg.get("seed", 7))
    if sc.atmos == "stars":
        stars_build(sc, cfg, W, H, s, cfg.get("seed", 7))
    if sc.eq_style == "scope" and not hasattr(sc, "wav"):
        scope_load(sc, cfg)
    sc.flash_ranges = [tuple(x) for x in cfg.get("flash_ranges", [])]
    # ô pixel cho intro: bìa nhỏ + bản vỡ ô
    sc.rev_size = cs // 2
    rs = sc.rev_size
    sc.rev_sharp = sc.card_nt.resize((rs, rs), Image.LANCZOS)
    g = 12
    sc.rev_pix = sc.rev_sharp.resize((g * 3, g * 3), Image.BILINEAR).resize((rs, rs), Image.NEAREST)
    sc.rev_full = sc.card_full.resize((rs, rs), Image.LANCZOS)
    sc.rev_full_pix = sc.rev_full.resize((g * 3, g * 3), Image.BILINEAR).resize((rs, rs), Image.NEAREST)
    gy, gx = np.mgrid[0:g, 0:g].astype(np.float32)
    dist = np.sqrt((gx - (g - 1) / 2) ** 2 + (gy - (g - 1) / 2) ** 2) / ((g - 1) / 2 * 1.42)
    sc.rev_t = 0.08 + 0.6 * dist + rng.uniform(0, 0.28, (g, g))
    sc.scr_t = rng.uniform(0, 1, len(sc.card_items))
    # sóng nhạc sọc hai bên thẻ
    sc.eq_rows = cfg.get("eq_rows", 13)
    sc.eq_th = int(16 * s)
    sc.eq_max = int(420 * s)
    sc.eq_strip = hatch_strip(sc.eq_max + sc.eq_th, sc.eq_th, s)
    sc.eq_strip_l = sc.eq_strip.transpose(Image.FLIP_LEFT_RIGHT)
    # vị trí thẻ: 0 = có lời (bìa trái), 1 = giữa
    sc.pos = {0: (int(535 * s), H // 2), 1: (W // 2, H // 2)}
    sc.layout_mode = cfg.get("layout", "auto")
    sc.intro_on = cfg.get("intro_anim", True)
    sc.outro_on = cfg.get("outro_anim", sc.intro_on)  # nonstop dựng từng đoạn: chỉ đoạn cuối có outro
    sc.extra_sw = [float(x) for x in cfg.get("extra_transitions", [])]  # mốc (giây) chạy chuyển cảnh, vd. ranh giới bài
    sc.intro_len = 4.8
    sc.outro_len = 4.0
    # chữ bên phải
    tx = int(cfg.get("text_x", 1000) * s)
    maxw = W - tx - int(70 * s)
    sc.text_x, sc.text_maxw = tx, maxw
    title_lines = cfg["title"] if isinstance(cfg.get("title"), list) else [cfg.get("title", "")]
    title_lines = [t.upper() for t in title_lines if t]
    size = int(96 * s)
    while size > 30 and max(font(F["bold"], size, 800).getlength(t) for t in title_lines) > maxw:
        size -= 2
    ft = font(F["bold"], size, 800)
    white = (255, 255, 255)
    els = []  # (ảnh, x, y)
    y = sc.pos[0][1] - cs // 2 + int(30 * s)
    for t in title_lines:
        tile, ox, oy = text_tile(t, ft, white, white, sc.glow_col, int(8 * s), 0.55)
        els.append((tile, tx + ox, y + oy))
        y += int(size * cfg.get("title_leading", 1.26))  # đủ chỗ cho dấu tiếng Việt, dòng dưới không đè dòng trên
    if cfg.get("subtitle"):
        fs = font(F["bold"], int(30 * s), 500)
        tile, ox, oy = text_tile(cfg["subtitle"].upper(), fs, white, white, sc.glow_col, int(6 * s), 0.4)
        y += int(14 * s)
        els.append((tile, tx + ox, y + oy))
        y += int(30 * s * 1.3)
    sc.has_lyrics = bool(cfg.get("lrc") or cfg.get("lyrics"))
    if sc.has_lyrics:
        y += int(24 * s)
        fl = font(F["bold"], int(40 * s), 700)
        lab = Image.new("RGBA", (int(400 * s), int(60 * s)), (0, 0, 0, 0))
        note = music_note(int(40 * s), white + (255,))
        lab.alpha_composite(note, (0, int(4 * s)))
        ImageDraw.Draw(lab).text((int(52 * s), 0), cfg.get("lyrics_label", "LYRICS"), font=fl, fill=white + (255,))
        els.append((lab, tx, y))
        y += int(70 * s)
    sc.text_els = els
    sc.lyr_y = y + int(6 * s)
    sc.lyr_step = int(cfg.get("lyric_step", 60) * s)  # 38 px chữ hoa có dấu cần ≥ 58 px mỗi hàng để không đè nhau
    sc.lyr_font = (F["bold"], int(38 * s))
    sc.lyr_rows = min(cfg.get("lyric_rows", 6.2), (H * cfg.get("lyric_bottom", 0.8 if sc.eq_style == "ridge" else 0.86 if sc.eq_style in ("brush", "dots", "scope") else 0.95) - sc.lyr_y) / sc.lyr_step - 1)  # số hàng lời tối đa
    sc.blocks = lyric_schedule(cfg, n_frames / fps + 1) if sc.has_lyrics else []
    sc.line_cache = {}
    sc.lyric_lead = cfg.get("lyric_lead", 0.35)
    return sc


def cl_schedule(sc):
    """Bố cục theo từng khung: 0 = bìa trái có lời, 1 = bìa giữa (drop). Tính một lần."""
    if hasattr(sc, "cl_lay"):
        return
    n, fps = sc.k_last + 1, sc.fps
    lay = np.zeros(n, np.int8)
    k_free = getattr(sc, "k_first", 0) + int((sc.intro_len + 1.5) * fps) if sc.intro_on else 0
    if sc.layout_mode == "center":
        lay[:] = 1
    elif sc.layout_mode == "auto" and sc.blocks:
        # có lời: đang hát thì bìa trái + lời, khoảng không hát từ 6 s trở lên (intro/drop/outro) thì bìa giữa
        lay[:] = 1
        for blk in sc.blocks:
            lay[max(0, int((blk["start"] - 2.0) * fps)):min(n, int(blk["end"] * fps))] = 0  # chuyển cảnh xong trước khi hát
        k = 0
        while k < n:
            if lay[k] == 1:
                j = k
                while j < n and lay[j] == 1:
                    j += 1
                if j - k < 6 * fps and k > 0 and j < n:
                    lay[k:j] = 0
                k = j
            else:
                k += 1
        lay[:k_free] = lay[min(k_free, n - 1)]
    elif sc.layout_mode == "auto" and getattr(sc, "aux", None):
        sec = sc.aux["section"]
        for d in sorted(sc.aux["drops"]):
            if d < k_free or (d < n and lay[d]):
                continue
            j, low = d + int(6 * fps), 0
            while j < min(n, len(sec)):
                low = low + 1 if sec[j] < 0.3 else 0
                if low >= fps:
                    break
                j += 1
            end = j - low + 1 if low >= fps else n
            lay[d:max(d + 1, end)] = 1
    if sc.intro_on:  # không đổi bố cục trong outro
        ko = max(0, n - int((sc.outro_len + 1.0) * fps))
        lay[ko:] = lay[ko]
    sc.cl_lay = lay
    sc.cl_sw = [k for k in range(1, n) if lay[k] != lay[k - 1]]
    sc.cl_sw = sorted(set(sc.cl_sw + [int(x * fps) for x in getattr(sc, "extra_sw", [])]))


def cl_warp(sc, im, kind, p):
    """Chuyển cảnh: 'twirl' (xoáy + nhoè hướng tâm, vào drop) hoặc 'bulge' (phồng kiểu mắt cá, ra drop)."""
    W, H = sc.W, sc.H
    w, h = W // 2, H // 2
    if not hasattr(sc, "warp_grid"):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        X, Y = (xx - w / 2) / (h / 2), (yy - h / 2) / (h / 2)
        sc.warp_grid = (np.sqrt(X * X + Y * Y), np.arctan2(Y, X))
    r, th = sc.warp_grid
    src = np.asarray(im.resize((w, h), Image.BILINEAR), np.float32)
    if kind == "twirl":
        rr = r * (1 - 0.5 * p)
        th2 = th + p * 4.5 * np.exp(-r * 1.1)
        scales = [1, 1 - 0.07 * p, 1 - 0.14 * p, 1 - 0.21 * p]
    else:
        rr = r * (1 - 0.55 * p * np.exp(-r * r * 1.2)) * (1 - 0.15 * p)
        th2 = th
        scales = [1, 1 - 0.04 * p, 1 - 0.08 * p]
    out = np.zeros_like(src)
    for ci, ca in ((0, 1 + 0.025 * p), (1, 1.0), (2, 1 - 0.025 * p)):  # lệch màu nhẹ
        acc = np.zeros((h, w), np.float32)
        for sk in scales:
            sx = np.clip(w / 2 + rr * sk * ca * np.cos(th2) * h / 2, 0, w - 1).astype(np.int32)
            sy = np.clip(h / 2 + rr * sk * ca * np.sin(th2) * h / 2, 0, h - 1).astype(np.int32)
            acc += src[sy, sx, ci]
        out[..., ci] = acc / len(scales)
    warped = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    return Image.blend(im, warped, min(1.0, p * 3))


def cl_line_tile(sc, text):
    """Ảnh một câu lời; câu dài thì xuống 2 hàng (giữ cỡ chữ). Trả về (ảnh, lệch x, lệch y, số hàng)."""
    t = sc.line_cache.get(text)
    if t is None:
        path, size = sc.lyr_font
        fnt = font(path, size, 700)
        rows = [text]
        if fnt.getlength(text) > sc.text_maxw:
            small = font(path, int(size * 0.88), 700)
            if small.getlength(text) <= sc.text_maxw:
                fnt = small
            else:
                ws = text.split()
                cut = min(range(1, len(ws)), key=lambda i: max(fnt.getlength(" ".join(ws[:i])), fnt.getlength(" ".join(ws[i:]))))
                rows = [" ".join(ws[:cut]), " ".join(ws[cut:])]
                while max(fnt.getlength(r) for r in rows) > sc.text_maxw and size > 18:
                    size -= 2
                    fnt = font(path, size, 700)
        tiles = [text_tile(r, fnt, (255, 255, 255), (255, 255, 255), sc.glow_col, int(6 * sc.s), 0.35) for r in rows]
        if len(tiles) == 1:
            t = tiles[0] + (1,)
        else:
            w = max(tl[0].width for tl in tiles)
            img = Image.new("RGBA", (w, tiles[0][0].height + sc.lyr_step), (0, 0, 0, 0))
            img.alpha_composite(tiles[0][0], (0, 0))
            img.alpha_composite(tiles[1][0], (0, sc.lyr_step))
            t = (img, tiles[0][1], tiles[0][2], 2)
        if len(sc.line_cache) > 64:
            sc.line_cache.clear()
        sc.line_cache[text] = t
    return t


def blur_in(tile, e, s):
    """Chữ hiện từ nhoè sang nét (e: 0..1)."""
    if e >= 0.999:
        return tile
    r = (1 - e) * 12 * s
    if r > 0.5:
        tile = tile.filter(ImageFilter.GaussianBlur(r))
    return scale_alpha(tile, e)


def render_cardlyrics_frame(sc, k, bars, env, pulse):
    W, H, fps, s = sc.W, sc.H, sc.fps, sc.s
    cl_schedule(sc)
    t = k / fps
    b, e = float(pulse[k]), float(env[k])
    inten = intensity(sc, k)
    aux = getattr(sc, "aux", None) or {}
    hi = float(aux["highs"][k]) if aux else 0.5
    kk = min(k, len(sc.cl_lay) - 1)
    lay = int(sc.cl_lay[kk])
    t_in = (k - getattr(sc, "k_first", 0)) / fps
    intro = sc.intro_on and t_in < sc.intro_len
    # nền đá trôi chậm, sáng theo nhạc
    m = sc.margin
    ox = int(m + m * sc.drift * math.sin(2 * math.pi * t / 47))
    oy = int(m + m * sc.drift * math.sin(2 * math.pi * t / 59 + 1.1))
    box = (ox, oy, ox + W, oy + H)
    frame = Image.blend(sc.bg_dark.crop(box), sc.bg_bright.crop(box),
                        min(1.0, (0.08 + 0.25 * e + 0.35 * b * inten) * sc.bg_pulse))
    frame = frame.convert("RGBA")
    if sc.atmos == "fireflies":
        moon_render(sc, frame, t, k, b, hi, inten, pulse, oy - m)
        g = sc.accent
    elif sc.atmos == "rain-glass":
        amber_render_back(sc, frame, t, k, b, inten)
        g = sc.accent
    elif sc.atmos == "ink":
        ink_render_back(sc, frame, t, k, b, inten, pulse, hi)
        g = sc.accent
    elif sc.atmos == "ember":
        ember_render_back(sc, frame, t, k, b, inten, pulse, hi)
        g = sc.accent
    elif sc.atmos == "noir":
        noir_render_back(sc, frame, t, k, b, inten, hi)
        g = sc.accent
    elif sc.atmos == "silk":
        silk_render_back(sc, frame, t, k, b, inten, hi)
        g = sc.accent
    elif sc.atmos == "blinds":
        blinds_render_back(sc, frame, t, k, b, inten, pulse)
        g = sc.accent
    elif sc.atmos in ("smoke", "moonsky"):
        mono_render_back(sc, frame, t, k, b, inten, pulse)
        g = sc.accent
    elif sc.atmos == "underwater":
        underwater_render_back(sc, frame, t, k, b, inten, pulse)
    elif sc.atmos == "sheer":
        sheer_render_back(sc, frame, t, k, b, inten, pulse)
    elif sc.atmos == "aurora":
        aurora_render_back(sc, frame, t, k, b, inten, pulse)
    elif sc.atmos == "smokedrift":
        smokedrift_render_back(sc, frame, t, k, b, inten, pulse)
    elif sc.atmos == "spotlight":
        spotlight_render_back(sc, frame, t, k, b, inten, pulse)
        g = sc.accent
    elif sc.atmos == "lamp":
        lamp_render_back(sc, frame, t, k, b, inten, pulse)
        g = sc.accent
    elif sc.atmos == "stars":
        stars_render_back(sc, frame, t, k, b, inten, hi)
        g = sc.accent
    elif sc.atmos == "rain":  # sương trôi + mưa 2 lớp (gần rơi nhanh, đậm hơn ở đoạn căng)
        fx_ = int((t * 14 * s) % W)
        frame.alpha_composite(sc.fog.crop((fx_, 0, fx_ + W, H)))
        for layer, spd, a in ((sc.rain_far, 900, 0.55 + 0.3 * inten), (sc.rain_near, 1500, 0.5 + 0.5 * inten)):
            off = int((t * spd * s) % H)
            frame.alpha_composite(scale_alpha(layer.crop((0, H - off, W, 2 * H - off)), min(1.0, a)))
        g = sc.accent
    else:
        # hạt vàng bay lên
        for layer, spd, a in ((sc.dust_big, 22, 0.7 + 0.3 * min(1.0, hi)), (sc.dust_small, 38, 0.75 + 0.25 * b)):
            off = int((t * spd * s) % H)
            frame.alpha_composite(scale_alpha(layer.crop((0, H - off, W, 2 * H - off)), a))
        # chòm sao
        P = sc.plx
        xs = P["x"] + P["ax"] * np.sin(2 * math.pi * P["fx"] * t + P["ph"])
        ys = P["y"] + P["ay"] * np.cos(2 * math.pi * P["fy"] * t + P["ph"] * 1.7)
        plx = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(plx)
        g = sc.accent
        amp = 0.45 + 0.55 * min(1.0, 0.5 * hi + 0.6 * b * inten)
        D = P["D"]
        for i in range(len(xs)):
            dx_, dy_ = xs[i + 1:] - xs[i], ys[i + 1:] - ys[i]
            dist = np.sqrt(dx_ * dx_ + dy_ * dy_)
            for j in np.where(dist < D)[0]:
                a = int(230 * amp * (1 - dist[j] / D) ** 1.3)
                if a > 8:
                    d.line([(xs[i], ys[i]), (xs[i + 1 + j], ys[i + 1 + j])], fill=(255, 235, 200, a), width=max(1, int(1.5 * s)))
            rr = 2.5 * s
            d.ellipse([xs[i] - rr, ys[i] - rr, xs[i] + rr, ys[i] + rr], fill=(255, 245, 225, int(255 * amp)))
        glow = plx.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(3))
        gl = Image.new("RGBA", glow.size, g + (0,))
        gl.putalpha(glow.getchannel("A").point(lambda v: min(255, v * 3)))
        frame.alpha_composite(gl.resize((W, H), Image.BILINEAR))
        frame.alpha_composite(plx)

    # vị trí / cỡ / độ nghiêng thẻ
    cs = sc.cs
    tx_, ty_ = sc.pos[lay]
    yaw = pitch = 0.0
    scale = 1 + 0.028 * b * inten * sc.bounce
    eq_a = 1.0
    sc.pulse_arr = pulse
    reveal = scan_r = None
    card = sc.card_full
    drop_u = None
    wipe_p = (1.0, 1.0, 1.0)
    if intro and sc.intro_reveal in ("scan", "drop", "wipe", "paint", "burn", "spot", "blinds", "focus", "surface", "curtain", "stagelight", "ignite", "frost", "bloom", "meteor", "rainwash"):
        cx0, cy0 = W / 2, H / 2
        if t_in < 1.7:  # tia sáng quét từ trên xuống / giọt nước rơi rồi sóng loang làm thẻ hiện ra
            scan_r = ease_io((t_in - 0.2) / 1.4)
            if sc.intro_reveal == "drop":
                scan_r = min(1.0, max(0.0, (t_in - 0.35) / 1.3))
                drop_u = t_in / 0.35 if t_in < 0.35 else None
            elif sc.intro_reveal in ("paint", "burn", "spot", "blinds", "focus", "surface", "curtain", "stagelight", "ignite", "frost", "bloom", "meteor", "rainwash"):  # nét cọ quét thẻ lên / thẻ cháy lộ ra
                scan_r = min(1.0, max(0.0, (t_in - 0.15) / 1.5))
            elif sc.intro_reveal == "wipe":  # kính mờ hiện ra rồi được lau dần
                scan_r = ease_io((t_in - 0.3) / 1.35)
                wipe_p = (scan_r, min(1.0, t_in / 0.3), 1.0)
            scale = 1.0
        elif t_in < 3.6:
            u = ease_io((t_in - 1.7) / 1.9)
            scale = 1.0 + 0.15 * u
            yaw, pitch = 10 * math.sin(math.pi * u), -5 * math.sin(math.pi * u)
        else:
            u = ease_io((t_in - 3.6) / 1.0)
            scale = 1.15 - 0.15 * u
            cx0, cy0 = cx0 + (tx_ - cx0) * u, cy0 + (ty_ - cy0) * u
        tx_, ty_ = cx0, cy0
        eq_a = ease_io((t_in - 4.3) / 0.5)
        if t_in < 1.9:
            card = sc.card_nt
        elif t_in < 3.3:  # chữ trên dải gõ dần từng ký tự
            card = sc.card_nt.copy()
            dd = ImageDraw.Draw(card)
            q = (t_in - 1.9) / 1.4
            for ii, (x, y, ch, fnt) in enumerate(sc.card_items):
                if ii < q * len(sc.card_items):
                    dd.text((x, y), ch, font=fnt, fill=(255, 255, 255, 255))
    elif intro:
        cx0, cy0 = W / 2, H / 2
        if t_in < 1.0:  # bìa hiện từng ô pixel, cỡ nhỏ
            reveal = t_in
            scale = 1.0
        elif t_in < 2.2:
            u = ease_out((t_in - 1.0) / 1.2)
            scale = 0.5 + 0.75 * u
            yaw, pitch = -16 * u, 9 * u
        elif t_in < 3.6:
            u = ease_io((t_in - 2.2) / 1.4)
            scale = 1.25 + 0.05 * u
            yaw, pitch = -16 + 28 * u, 9 - 15 * u
        else:
            u = ease_io((t_in - 3.6) / 1.0)
            scale = 1.3 - 0.3 * u
            yaw, pitch = 12 * (1 - u), -6 * (1 - u)
            cx0, cy0 = cx0 + (tx_ - cx0) * u, cy0 + (ty_ - cy0) * u
        tx_, ty_ = cx0, cy0
        eq_a = ease_io((t_in - 4.3) / 0.5)
        if 2.0 <= t_in < 3.4:  # chữ trên dải hiện lộn xộn
            card = sc.card_nt.copy()
            dd = ImageDraw.Draw(card)
            q = (t_in - 2.0) / 1.4
            for (x, y, ch, fnt), r0 in zip(sc.card_items, sc.scr_t):
                if r0 < q:
                    dd.text((x, y), ch, font=fnt, fill=(255, 255, 255, 255))
        elif t_in < 2.0:
            card = sc.card_nt
    t_out = (getattr(sc, "k_last", 10 ** 9) - 1 - k) / fps
    outro = getattr(sc, "outro_on", sc.intro_on) and t_out < sc.outro_len and not intro
    text_a = 1.0
    reveal_src = (sc.rev_sharp, sc.rev_pix)
    if outro:
        text_a = ease_io((t_out - 3.0) / 0.8)
        eq_a = ease_io((t_out - 2.6) / 0.5)
        if t_out >= 1.8:
            u = ease_io((sc.outro_len - t_out) / (sc.outro_len - 1.8))
            tx_, ty_ = tx_ + (W / 2 - tx_) * u, ty_ + (H / 2 - ty_) * u
            scale = 1 + 0.2 * u
            yaw, pitch = 14 * u, -7 * u
        elif t_out >= 1.0:
            u = ease_io((1.8 - t_out) / 0.8)
            tx_, ty_ = W / 2, H / 2
            scale = 1.2 - 0.7 * u
            yaw, pitch = 14 * (1 - u), -7 * (1 - u)
        else:  # tan thành ô pixel / tia quét ngược lên (ngược intro)
            tx_, ty_ = W / 2, H / 2
            if sc.intro_reveal in ("scan", "drop", "wipe", "paint", "burn", "spot", "blinds", "focus", "surface", "curtain", "stagelight", "ignite", "frost", "bloom", "meteor", "rainwash"):
                scan_r = max(0.0, t_out)
                wipe_p = (1.0, min(1.0, t_out / 0.45), min(1.0, max(0.0, (t_out - 0.45) / 0.55)))
            else:
                reveal = max(0.0, t_out)
                reveal_src = (sc.rev_full, sc.rev_full_pix)
    flash = 0.0
    if any(fa <= t < fb for fa, fb in sc.flash_ranges) and not intro and not outro:  # đoạn rap: thẻ nháy theo phách
        flash = b ** 1.5
        scale *= 1 + 0.06 * flash
    dxs, dys = shake_xy(t, 5 * s * b * inten * (0.4 if sc.punch else 1.0))
    cx, cy = tx_ + dxs, ty_ + dys

    if sc.atmos in ("rain-glass", "ink", "ember", "noir", "silk", "stars", "blinds", "smoke", "moonsky", "lamp", "underwater", "sheer", "spotlight", "smokedrift", "aurora") and reveal is None and scan_r is None:
        amber_halo(sc, frame, cx, cy, scale, b, inten, min(1.0, 0.3 + eq_a))
    # sóng nhạc sọc hai bên thẻ
    if sc.eq_style in ("scope", "scopering") and reveal is None and scan_r is None and not intro and not outro:
        noir_shock(sc, frame, k, cx, cy, scale, pulse)
    if eq_a > 0.01 and sc.eq_style == "brush":  # dải cọ ở đáy, không phụ thuộc thẻ
        brush_eq(sc, frame, bars, k, lay, inten, eq_a)
    elif eq_a > 0.01 and reveal is None and scan_r is None and sc.eq_style in ("bubbles", "pearls", "mirror", "veil", "chandelier", "glitter", "capsule", "bokeh", "flare", "keys", "notes", "tears", "slats", "heartbeat", "embers", "icicles", "snowflakes", "auroraring", "petals", "hearts", "lilypad"):
        {"petals": petals_eq, "hearts": hearts_eq, "lilypad": lilypad_eq, "icicles": icicles_eq, "snowflakes": snowflakes_eq, "auroraring": auroraring_eq, "slats": slats_eq, "heartbeat": heartbeat_eq, "embers": embers_eq, "keys": keys_eq, "notes": notes_eq, "tears": tears_eq, "capsule": capsule_eq, "bokeh": bokeh_eq, "flare": flare_eq, "bubbles": bubbles_eq, "pearls": pearls_eq, "mirror": mirror_eq, "veil": veil_eq, "chandelier": chandelier_eq,
         "glitter": glitter_eq}[sc.eq_style](sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a)
    elif eq_a > 0.01 and reveal is None and scan_r is None and sc.eq_style in NS_EQ:  # bộ sóng nonstop
        NS_EQ[sc.eq_style](sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a)
    elif eq_a > 0.01 and reveal is None and scan_r is None and sc.eq_style == "swarm":  # đom đóm bay quanh thẻ
        swarm_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a)
    elif eq_a > 0.01 and reveal is None and scan_r is None and sc.eq_style in ("rays", "rings"):  # tia / vòng lan quanh thẻ
        (rays_eq if sc.eq_style == "rays" else rings_eq)(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a)
    elif eq_a > 0.01 and reveal is None and scan_r is None and sc.eq_style == "contour":  # viền gợn ôm thẻ
        contour_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a)
    elif eq_a > 0.01 and sc.eq_style == "ridge":  # núi xếp lớp ở đáy
        ridge_eq(sc, frame, bars, k, lay, inten, eq_a)
    elif eq_a > 0.01 and sc.eq_style == "scope":  # dao động ký ở đáy, không phụ thuộc thẻ
        scope_eq(sc, frame, k, lay, inten, eq_a)
    elif eq_a > 0.01 and sc.eq_style == "dots":  # cột chấm ở đáy, không phụ thuộc thẻ
        dots_eq(sc, frame, bars, k, lay, inten, eq_a)
    elif eq_a > 0.01 and reveal is None and scan_r is None and sc.eq_style == "frame":
        frame_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a)
    elif eq_a > 0.01 and reveal is None and scan_r is None and sc.eq_style == "led":
        led_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a)
    elif eq_a > 0.01 and reveal is None and scan_r is None and sc.eq_style == "ribbon":
        ribbon_eq(sc, frame, bars, k, cx, cy, scale, lay, inten, eq_a, t)
    elif eq_a > 0.01 and reveal is None and scan_r is None:
        half = cs * scale / 2
        rows, th = sc.eq_rows, sc.eq_th
        span = cs * scale * 0.78
        gap = (span - rows * th) / max(1, rows - 1)
        maxl = {0: (int(150 * s), int(min(240 * s, sc.text_x - (sc.pos[0][0] + cs / 2) - 40 * s))),
                1: (sc.eq_max, sc.eq_max)}[lay]
        eq = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        nb = len(bars[k])
        lw = max(1, int(2 * s))
        de = ImageDraw.Draw(eq)
        for i in range(rows):
            y = int(cy - span / 2 + i * (th + gap))
            for side in (0, 1):
                c = rows * (0.35 if side == 0 else 0.65)  # trái lệch lên, phải lệch xuống
                idx = min(nb - 1, int(abs(i - c) / rows * nb * 1.1))
                v = float(bars[k][idx]) ** 1.4 * (0.55 + 0.45 * inten)
                L = int(th + v * maxl[side])
                if side == 0:
                    x1 = int(cx - half - 8 * s)
                    eq.alpha_composite(sc.eq_strip_l.crop((sc.eq_strip_l.width - L, 0, sc.eq_strip_l.width, th)), (x1 - L, y))
                    de.line([(x1 - L, y), (x1 - L, y + th - 1)], fill=(255, 255, 255, 235), width=lw)
                    de.line([(x1 - 1, y), (x1 - 1, y + th - 1)], fill=(255, 255, 255, 235), width=lw)
                else:
                    x1 = int(cx + half + 8 * s)
                    eq.alpha_composite(sc.eq_strip.crop((0, 0, L, th)), (x1, y))
                    de.line([(x1 + L, y), (x1 + L, y + th - 1)], fill=(255, 255, 255, 235), width=lw)
                    de.line([(x1, y), (x1, y + th - 1)], fill=(255, 255, 255, 235), width=lw)
        eg = eq.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2.5))
        egl = Image.new("RGBA", eg.size, g + (0,))
        egl.putalpha(eg.getchannel("A").point(lambda v: min(255, v * 2)))
        frame.alpha_composite(scale_alpha(egl.resize((W, H), Image.BILINEAR), eq_a))
        frame.alpha_composite(scale_alpha(eq, eq_a))

    # thẻ bìa
    if drop_u is not None:
        drop_fall(sc, frame, cx, cy, drop_u)
    elif scan_r is not None and sc.intro_reveal == "drop":
        drop_card(sc, frame, card, cx, cy, scan_r, t)
    elif scan_r is not None and sc.intro_reveal == "wipe":
        wipe_card(sc, frame, card, cx, cy, *wipe_p)
    elif scan_r is not None and sc.intro_reveal == "blinds":
        blinds_card(sc, frame, card, cx, cy, scan_r, t, out=outro)
    elif scan_r is not None and sc.intro_reveal == "bloom":
        bloom_card(sc, frame, card, cx, cy, scan_r, t, out=outro)
    elif scan_r is not None and sc.intro_reveal == "meteor":
        meteor_card(sc, frame, card, cx, cy, scan_r, t, out=outro)
    elif scan_r is not None and sc.intro_reveal == "rainwash":
        rainwash_card(sc, frame, card, cx, cy, scan_r, t, out=outro)
    elif scan_r is not None and sc.intro_reveal == "frost":
        frost_card(sc, frame, card, cx, cy, scan_r, t, out=outro)
    elif scan_r is not None and sc.intro_reveal == "ignite":
        ignite_card(sc, frame, card, cx, cy, scan_r, t, out=outro)
    elif scan_r is not None and sc.intro_reveal == "stagelight":
        spot_card(sc, frame, card, cx, cy, scan_r, t, out=outro)
    elif scan_r is not None and sc.intro_reveal == "curtain":
        curtain_card(sc, frame, card, cx, cy, scan_r, t, out=outro)
    elif scan_r is not None and sc.intro_reveal == "surface":
        surface_card(sc, frame, card, cx, cy, scan_r, t, out=outro)
    elif scan_r is not None and sc.intro_reveal == "focus":
        focus_card(sc, frame, card, cx, cy, scan_r, t, out=outro)
    elif scan_r is not None and sc.intro_reveal == "spot":
        spot_card(sc, frame, card, cx, cy, scan_r, t, out=outro)
    elif scan_r is not None and sc.intro_reveal == "burn":
        burn_card(sc, frame, card, cx, cy, scan_r, out=outro)
    elif scan_r is not None and sc.intro_reveal == "paint":
        paint_card(sc, frame, card, cx, cy, scan_r, t, out=outro)
    elif scan_r is not None:
        scan_card(sc, frame, card, cx, cy, scan_r, t)
    elif reveal is not None:
        rs = sc.rev_size
        on = reveal >= sc.rev_t
        fresh = on & (reveal - sc.rev_t < 0.22)
        m_old = Image.fromarray(((on & ~fresh) * 255).astype(np.uint8), "L").resize((rs, rs), Image.NEAREST)
        m_new = Image.fromarray((fresh * 255).astype(np.uint8), "L").resize((rs, rs), Image.NEAREST)
        out = Image.new("RGBA", (rs, rs), (0, 0, 0, 0))
        out.paste(reveal_src[1], (0, 0), m_new)
        out.paste(reveal_src[0], (0, 0), ImageChops.multiply(reveal_src[0].getchannel("A"), m_old))
        frame.alpha_composite(out, (int(cx - rs / 2), int(cy - rs / 2)))
    else:
        if abs(scale - 1) > 0.002:
            sz = max(8, int(cs * scale))
            img = card.resize((sz, sz), Image.BILINEAR)
            shd = sc.shadow.resize((int(sc.shadow.width * scale), int(sc.shadow.height * scale)), Image.BILINEAR)
        else:
            img, shd = card, sc.shadow
        if abs(yaw) + abs(pitch) < 2:
            frame.alpha_composite(shd, (int(cx - shd.width / 2), int(cy - shd.height / 2)))
        if flash > 0.03:  # loé trắng + viền sáng màu nhấn theo phách
            img = img.copy()
            wl = Image.new("RGBA", img.size, (255, 240, 240, 0))
            wl.putalpha(img.getchannel("A").point(lambda v: int(v * 0.45 * flash)))
            img.alpha_composite(wl)
            rim = Image.new("RGBA", (img.width + int(60 * s), img.height + int(60 * s)), (0, 0, 0, 0))
            ImageDraw.Draw(rim).rounded_rectangle([int(30 * s), int(30 * s), int(30 * s) + img.width, int(30 * s) + img.height],
                                                  int(20 * s), outline=sc.accent + (int(255 * flash),), width=max(3, int(8 * s)))
            rim = rim.filter(ImageFilter.GaussianBlur(10 * s))
            frame.alpha_composite(rim, (int(cx - rim.width / 2), int(cy - rim.height / 2)))
        img, (ccx, ccy) = tilt(img, yaw, pitch)
        frame.alpha_composite(img, (int(cx - ccx), int(cy - ccy)))

    # chữ bên phải (chỉ ở bố cục có lời)
    if lay == 0 and not (intro and t_in < 4.4) and text_a > 0.01:
        # mốc bắt đầu đoạn có lời hiện tại
        seg0 = max([sw for sw in sc.cl_sw if sw <= k] + [getattr(sc, "k_first", 0)])
        T0 = seg0 / fps + (4.4 if sc.intro_on and seg0 == getattr(sc, "k_first", 0) else 0.15)
        n_el = len(sc.text_els)
        for i, (tile, x, y) in enumerate(sc.text_els):
            ee = ease_out((t - T0 - 0.08 * i) / 0.4) * text_a
            if ee > 0.01:
                frame.alpha_composite(blur_in(tile, ee, s), (int(x), int(y + (1 - ee) * 14 * s)))
        for blk in sc.blocks:
            lead = sc.lyric_lead
            if not (blk["start"] - lead - 0.05 <= t < blk["end"]):
                continue
            fade = min(1.0, (blk["end"] - t) / 0.3)
            # hiện sớm `lead` giây để ca sĩ cất giọng là chữ đã rõ
            lines = [(txt.upper(), max(tr - lead, T0 + 0.08 * (n_el + j))) for j, (txt, tr) in enumerate(blk["lines"])]
            tiles = [cl_line_tile(sc, txt) for txt, _ in lines]
            rows = [tl[3] for tl in tiles]
            cum = [0]
            for r in rows:
                cum.append(cum[-1] + r + 0.35)  # cách thêm giữa các câu (khác với xuống hàng trong một câu)

            def first_vis(i):  # câu đầu còn hiện khi đã hiện tới câu i (cuộn lên nếu quá khung)
                f = 0
                while cum[i + 1] - cum[f] > sc.lyr_rows and f < i:
                    f += 1
                return f

            last = max([j for j, (_, tr) in enumerate(lines) if tr <= t] + [0])
            f_now, f_prev = first_vis(last), first_vis(max(0, last - 1))
            u = ease_io((t - lines[last][1]) / 0.35)
            off = cum[f_prev] + (cum[f_now] - cum[f_prev]) * u
            for j, (txt, tr) in enumerate(lines):
                if j < f_prev:
                    continue
                ee = ease_out((t - tr) / 0.35) * fade * text_a
                if j < f_now:
                    ee *= 1 - u
                tile, ox, oy, _ = tiles[j]
                y = sc.lyr_y + (cum[j] - off) * sc.lyr_step
                ee *= min(1.0, max(0.0, (y - sc.lyr_y + sc.lyr_step) / sc.lyr_step))  # mờ khi cuộn lên quá mép
                if ee > 0.01:
                    frame.alpha_composite(blur_in(tile, ee, s), (int(sc.text_x + ox), int(y + oy + (1 - ee) * 12 * s)))
            if t >= max(blk["dots_t"], T0):
                tile, ox, oy, _ = cl_line_tile(sc, "...")
                y = sc.lyr_y + (cum[-1] - off) * sc.lyr_step
                frame.alpha_composite(scale_alpha(tile, fade * text_a), (int(sc.text_x + ox), int(y + oy)))
            break

    if sc.atmos == "rain":  # giọt nước đọng trên kính, phủ trước cùng
        frame.alpha_composite(scale_alpha(sc.drops, 0.7))
    elif sc.atmos == "rain-glass":
        amber_render_front(sc, frame, t)
    elif sc.atmos in ("ember", "blinds", "smoke", "moonsky"):
        ember_render_front(sc, frame, t, k)
    im = frame.convert("RGB")
    if sc.punch and not intro and not outro:  # giật ảnh theo kick
        pim = cl_punch(sc, im, float(pulse[k]) ** 2 * (0.3 + 0.7 * inten), k)
        if not sc.punch_text and lay == 0 and pim is not im:  # chỉ giật phần ảnh, giữ yên cột tên bài + lời
            if not hasattr(sc, "_pmask"):
                x0 = sc.text_x - 70 * s
                ramp = np.clip((x0 - np.arange(sc.W)) / (50 * s), 0, 1)
                sc._pmask = Image.fromarray((np.tile(ramp, (sc.H, 1)) * 255).astype(np.uint8), "L")
            pim = Image.composite(pim, im, sc._pmask)
        im = pim
    # chuyển cảnh quanh mốc đổi bố cục
    half_w = int(0.4 * fps)
    for sw in sc.cl_sw:
        if abs(k - sw) < half_w:
            p = 1 - abs(k - sw) / half_w
            if sc.transition == "glitch":
                im = cl_glitch(sc, im, p * p * (3 - 2 * p), k)
            elif sc.transition == "petalwind":
                im = cl_petalwind(sc, im, p * p * (3 - 2 * p), k)
            elif sc.transition == "starfall":
                im = cl_starfall(sc, im, p * p * (3 - 2 * p), k)
            elif sc.transition == "rainsheet":
                im = cl_rainsheet(sc, im, p * p * (3 - 2 * p), k)
            elif sc.transition == "freeze":
                im = cl_freeze(sc, im, p * p * (3 - 2 * p), k)
            elif sc.transition == "smolder":
                im = cl_smolder(sc, im, p * p * (3 - 2 * p), k)
            elif sc.transition == "dimout":
                im = cl_dimout(sc, im, p * p * (3 - 2 * p), k)
            elif sc.transition == "glint":
                im = cl_glint(sc, im, p * p * (3 - 2 * p), k)
            elif sc.transition == "liquid":
                im = cl_liquid(sc, im, p * p * (3 - 2 * p), k)
            elif sc.transition == "defocus":
                im = cl_defocus(sc, im, p * p * (3 - 2 * p))
            elif sc.transition == "flicker":
                im = cl_flicker(sc, im, p * p * (3 - 2 * p), k)
            elif sc.transition == "flare":
                im = cl_flare(sc, im, p * p * (3 - 2 * p))
            elif sc.transition == "leak":
                im = cl_leak(sc, im, p * p * (3 - 2 * p), (k - sw + half_w) / (2 * half_w))
            elif sc.transition == "inkbleed":
                im = cl_inkbleed(sc, im, p * p * (3 - 2 * p))
            elif sc.transition == "whip":
                im = cl_whip(sc, im, p * p * (3 - 2 * p), 1 if sc.cl_lay[sw] == 1 else -1)
            elif sc.transition == "ripple":
                im = cl_ripple(sc, im, p * p * (3 - 2 * p), (k - sw + half_w) / (2 * half_w))
            else:
                im = cl_warp(sc, im, "twirl" if sc.cl_lay[sw] == 1 else "bulge", p * p * (3 - 2 * p))
            break
    return im


# =====================================================================
# kiểu "wide-karaoke": bìa ngang 16:9 soi bóng mặt nước, lá rơi, tia nắng, bokeh,
# sóng nhạc thành đường chân trời, lời karaoke tô màu dần theo câu đang hát
# =====================================================================
WK_LEAF_COLORS = [(226, 142, 48), (190, 84, 34), (238, 188, 84), (152, 98, 46), (206, 112, 40), (168, 136, 62)]


def wk_card(path, w, h, radius, s, img=None):
    """Bìa ngang bo góc + viền sáng mảnh. Trả về (ảnh RGBA, mặt nạ)."""
    if img is not None:
        im = img
    elif path and os.path.exists(path):
        src = Image.open(path).convert("RGB")
        im = fit_cover(src, w, h)
        if src.width < w * 0.9:
            im = im.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2))
    else:
        yy, xx = np.mgrid[0:h, 0:w]
        arr = np.stack([90 + 120 * xx / w, 60 + 50 * yy / h, 30 + 20 * xx / w], -1)
        im = Image.fromarray(arr.astype(np.uint8))
        ImageDraw.Draw(im).text((w // 2, h // 2), "COVER", fill=(255, 255, 255), anchor="mm",
                                font=ImageFont.load_default(h // 6))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius, fill=255)
    card = im.convert("RGBA")
    edge = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(edge).rounded_rectangle([1, 1, w - 2, h - 2], radius, outline=(255, 236, 205, 150),
                                          width=max(2, int(2 * s)))
    card.alpha_composite(edge)
    card.putalpha(mask)
    return card, mask


def wk_leaf(L, color, seed):
    """Một chiếc lá thu (dọc, cuống ở dưới), vẽ phóng 3 lần rồi thu nhỏ cho mịn."""
    rng = np.random.default_rng(seed)
    S = 3
    n = L * S
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    wide = rng.uniform(0.28, 0.4)
    lobes = rng.random() < 0.35
    left, right = [], []
    for i in range(41):
        u = i / 40
        hw = wide * n * math.sin(math.pi * u ** 0.85) ** 0.9
        if lobes:
            hw *= 0.8 + 0.35 * abs(math.sin(u * math.pi * 3.5))
        y = n * 0.92 - u * n * 0.84
        left.append((n / 2 - hw, y))
        right.append((n / 2 + hw, y))
    c = np.array(color, np.float32)
    d.polygon(left + right[::-1], fill=tuple(int(v) for v in c) + (255,))
    dark = tuple(int(v * 0.62) for v in c) + (255,)
    lw = max(1, int(n * 0.022))
    d.line([(n / 2, n * 0.99), (n / 2, n * 0.12)], fill=dark, width=lw)  # gân chính + cuống
    for i in range(2, 9):
        u = i / 10
        y = n * 0.92 - u * n * 0.84
        hw = wide * n * math.sin(math.pi * u ** 0.85) ** 0.9 * 0.75
        for sg in (-1, 1):
            d.line([(n / 2, y), (n / 2 + sg * hw, y - n * 0.07)], fill=dark[:3] + (150,), width=max(1, lw // 2))
    # sáng tối nhẹ theo chiều ngang (cho có khối)
    arr = np.asarray(im, np.float32).copy()
    xx = np.linspace(-1, 1, n)[None, :, None]
    arr[..., :3] *= 1.08 - 0.22 * (xx + 1) / 2
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    return im.resize((L, L), Image.LANCZOS)


def wk_bokeh(W, H, n, seed, s):
    """Lớp đốm sáng bokeh ấm (đĩa mép rõ), cao 2H để cuộn."""
    rng = np.random.default_rng(seed)
    pad = int(160 * s)
    lay = Image.new("RGBA", (W + 2 * pad, H + 2 * pad), (0, 0, 0, 0))
    for _ in range(n):
        r = int(rng.uniform(14, 62) * s)
        col = (255, int(rng.uniform(170, 225)), int(rng.uniform(90, 150)))
        a = int(rng.uniform(22, 70))
        dot = Image.new("RGBA", (r * 2 + 8, r * 2 + 8), (0, 0, 0, 0))
        dd = ImageDraw.Draw(dot)
        dd.ellipse([4, 4, 4 + 2 * r, 4 + 2 * r], fill=col + (a,), outline=col + (min(255, int(a * 1.7)),),
                   width=max(1, int(r * 0.08)))
        dot = dot.filter(ImageFilter.GaussianBlur(max(1, r * 0.1)))
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        for dy in (0, -H, H):
            px, py = int(x - r + pad), int(y - r + dy + pad)
            if 0 <= px <= lay.width - dot.width and 0 <= py <= lay.height - dot.height:
                lay.alpha_composite(dot, (px, py))
    lay = lay.crop((pad, pad, pad + W, pad + H))
    tall = Image.new("RGBA", (W, 2 * H), (0, 0, 0, 0))
    tall.paste(lay, (0, 0))
    tall.paste(lay, (0, H))
    return tall


def wk_rays(W, H, seed, color):
    """Tia nắng xiên từ góc trên trái (RGBA, toàn khung)."""
    rng = np.random.default_rng(seed)
    w, h = W // 4, H // 4
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ox, oy = -0.08 * w, -0.35 * h
    th = np.arctan2(yy - oy, xx - ox)
    r = np.sqrt((xx - ox) ** 2 + (yy - oy) ** 2) / w
    v = np.zeros_like(th)
    for _ in range(7):
        f, ph = rng.uniform(14, 40), rng.uniform(0, 6.3)
        v += np.clip(np.sin(th * f + ph), 0, 1) ** 6 * rng.uniform(0.4, 1)
    v = v / v.max() * np.exp(-r * 1.6) * np.clip((th - 0.15) / 0.3, 0, 1) * np.clip((1.45 - th) / 0.3, 0, 1)
    a = Image.fromarray(np.clip(v * 255, 0, 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(2))
    im = Image.new("RGBA", (W, H), color + (0,))
    im.putalpha(a.resize((W, H), Image.BILINEAR))
    return im


def wk_track(text, fnt, spacing, color, glow=None, glow_r=0):
    """Chữ giãn khoảng cách từng ký tự (hiệu ứng thu dần khoảng cách)."""
    widths = [fnt.getlength(ch) for ch in text]
    asc, desc = fnt.getmetrics()
    pad = int(glow_r * 3) + 2
    w = int(sum(widths) + spacing * max(0, len(text) - 1)) + 2 * pad
    m = Image.new("L", (max(1, w), asc + desc + 2 * pad), 0)
    d = ImageDraw.Draw(m)
    x = pad
    for ch, cw in zip(text, widths):
        d.text((x, pad), ch, font=fnt, fill=255)
        x += cw + spacing
    out = Image.new("RGBA", m.size, color + (0,))
    if glow and glow_r:
        g = Image.new("RGBA", m.size, glow + (0,))
        g.putalpha(m.filter(ImageFilter.GaussianBlur(glow_r)).point(lambda v: min(255, int(v * 1.3))))
        out = g
        layer = Image.new("RGBA", m.size, color + (0,))
        layer.putalpha(m)
        out.alpha_composite(layer)
    else:
        out.putalpha(m)
    return out


WK_THEMES = {
    # mùa thu: ảnh bìa nhoè tông ấm, lá rơi, tia nắng, bokeh; sóng chân trời; intro lát ngang; chuyển dải nắng
    "autumn": {"background": "cover-warm", "falling": "leaves", "rays": True, "sparkle": "bokeh",
               "spectrum": "horizon", "intro_reveal": "slices", "transition": "burn", "shine": "sweep",
               "accent": "#ffb45e", "glow": "#ffbe6e", "lit": "#ffe4be"},
    # hồng & gương vỡ: khói lụa đỏ rượu, cánh hồng rơi, ánh lấp lánh; sóng vạch đối xứng;
    # intro bìa ghép từ mảnh gương; chuyển cảnh vết nứt gương loé sáng
    "rose-mirror": {"background": "smoke", "falling": "petals", "rays": False, "sparkle": "glints",
                    "spectrum": "wave-bars", "intro_reveal": "shatter", "transition": "crack", "shine": "glint",
                    "accent": "#ff8fa8", "glow": "#ff9fb4", "lit": "#ffd9e2"},
    # gương đỏ neon: ảnh bìa nhoè tối giữ màu + khói đỏ mỏng + đèn sân khấu quét; tàn lửa bay lên (không hoa/lá);
    # sóng đường neon soi gương có dư âm; vẫn intro mảnh gương ghép + chuyển cảnh vết nứt
    "neon-mirror": {"background": "cover-dark", "falling": "embers", "rays": False, "sparkle": "none",
                    "spectrum": "neon-line", "intro_reveal": "shatter", "transition": "crack", "shine": "glint",
                    "accent": "#ff4d5e", "glow": "#ff6a78", "lit": "#ffd2d7"},
}
WK_PETAL_COLORS = [(170, 22, 46), (200, 40, 72), (226, 92, 122), (238, 160, 178), (150, 14, 38), (214, 66, 96)]


def wk_compose(path, w, h, s, F, cfg, accent):
    """Ảnh dọc/vuông → bìa ngang 16:9: người bên trái, phông nền kéo dài sang phải, chữ tên bài ở phần trống."""
    src = Image.open(path).convert("RGB")
    sw_, sh_ = src.size
    small = np.asarray(src.resize((64, max(8, int(64 * sh_ / sw_))), Image.BILINEAR), np.float32)
    crop_f = cfg.get("portrait_crop", 0.6)
    edge = (small[:, :4].mean(1) + small[:, -4:].mean(1)) / 2
    rows = edge[: max(2, int(len(edge) * crop_f))]
    grad = np.asarray(Image.fromarray(np.clip(rows[:, None, :], 0, 255).astype(np.uint8)).resize((1, h), Image.BICUBIC),
                      np.float32)
    bg = np.repeat(grad, w, axis=1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg += (np.exp(-((xx - 0.28 * w) / (0.4 * w)) ** 2 - ((yy - 0.35 * h) / (0.7 * h)) ** 2) * 16)[..., None]
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    bg *= np.clip(1 - 0.28 * np.clip(r - 0.55, 0, None), 0, 1)[..., None]
    card = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
    ch = int(sh_ * crop_f)
    xa, xb = cfg.get("portrait_x", (0.12, 0.88))  # cắt bớt phông hai bên người cho chữ có chỗ
    cw_ = int(sw_ * (xb - xa))
    pw = int(cw_ * h / ch)
    portrait = src.crop((int(sw_ * xa), 0, int(sw_ * xa) + cw_, ch)).resize((pw, h), Image.LANCZOS)
    ramp = np.ones(pw, np.float32)
    fe = int(pw * 0.14)
    ramp[:fe] = np.linspace(0, 1, fe)
    ramp[-fe:] = np.linspace(1, 0, fe)
    vr = np.ones(h, np.float32)
    vr[-int(h * 0.12):] = np.linspace(1, 0.85, int(h * 0.12))
    pm = Image.fromarray((np.outer(vr, ramp) * 255).astype(np.uint8), "L")
    px = int(w * 0.03)
    card.paste(portrait, (px, 0), pm)
    # chữ bên phải
    tx0 = px + pw + int(w * 0.02)
    aw = w - tx0 - int(w * 0.05)
    title = cfg["title"] if isinstance(cfg.get("title"), list) else [cfg.get("title", "")]
    lines = []
    for tl in title:
        if tl.strip().lower() == "x":
            lines.append(("x", font(F["script"], int(h * 0.11), 700), accent))
            continue
        size = int(h * 0.095)
        while size > 10 and font(F["bold"], size, 800).getlength(tl.upper()) > aw:
            size -= 1
        lines.append((tl.upper(), font(F["bold"], size, 800), (255, 255, 255)))
    sub = cfg.get("subtitle", "").upper()
    fsub = font(F["bold"], int(h * 0.045), 600)
    hs = [f.getmetrics()[0] + f.getmetrics()[1] for _, f, _ in lines]
    total = sum(hs) + (int(h * 0.09) if sub else 0)
    y = (h - total) / 2
    txt = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(txt)
    for (tl, f, col), hh in zip(lines, hs):
        x = tx0 + (aw - f.getlength(tl)) / 2
        d.text((x, y), tl, font=f, fill=col + (255,))
        y += hh * 0.92
    if sub:
        sp = 4 * s
        ww = sum(fsub.getlength(c) for c in sub) + sp * (len(sub) - 1)
        x = tx0 + (aw - ww) / 2
        y += h * 0.03
        for c in sub:
            d.text((x, y), c, font=fsub, fill=(235, 225, 230, 255))
            x += fsub.getlength(c) + sp
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sh.putalpha(txt.getchannel("A").filter(ImageFilter.GaussianBlur(6 * s)).point(lambda v: int(v * 0.7)))
    out = card.convert("RGBA")
    out.alpha_composite(sh, (int(2 * s), int(3 * s)))
    out.alpha_composite(txt)
    return out.convert("RGB")


def wk_petal(L, color, seed):
    """Cánh hồng: hình giọt tròn, mép trên hơi lõm, sáng ở giữa, tối ở gốc."""
    rng = np.random.default_rng(seed)
    S = 3
    n = L * S
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    pts = []
    wd = rng.uniform(0.36, 0.46)
    for i in range(72):
        a = 2 * math.pi * i / 72
        rr = 0.42 * (1 - 0.18 * math.cos(a) ** 8 * (1 if math.sin(a) < 0 else 0))  # lõm nhẹ phía trên
        x = n / 2 + math.cos(a) * n * wd * (0.75 + 0.25 * math.sin(a))
        y = n / 2 + math.sin(a) * n * rr
        pts.append((x, y))
    msk = Image.new("L", (n, n), 0)
    ImageDraw.Draw(msk).polygon(pts, fill=255)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    rad = np.sqrt(((xx - n / 2) / (n * 0.4)) ** 2 + ((yy - n * 0.45) / (n * 0.42)) ** 2)
    c = np.array(color, np.float32)
    arr = c * (1.18 - 0.38 * np.clip(rad, 0, 1))[..., None]
    arr = arr * (0.75 + 0.25 * np.clip((n - yy) / n * 1.4, 0, 1))[..., None]
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    im.putalpha(msk.filter(ImageFilter.GaussianBlur(S * 0.8)))
    return im.resize((L, int(L * 0.95)), Image.LANCZOS)


def wk_smoke(W, H, seed, col_a, col_b):
    """Khói lụa: nhiễu uốn miền, hai màu, RGBA để chồng lên nền tối."""
    rng = np.random.default_rng(seed)
    w, h = W // 4, H // 4

    def noise(sc_):
        gh, gw = h // sc_ + 3, w // sc_ + 3
        g = Image.fromarray((rng.random((gh, gw)) * 255).astype(np.uint8))
        return np.asarray(g.resize((gw * sc_, gh * sc_), Image.BICUBIC), np.float32)[:h, :w] / 255

    def fbm():
        return noise(80) * 0.55 + noise(40) * 0.28 + noise(20) * 0.12 + noise(10) * 0.05

    wx, wy, base = fbm(), fbm(), fbm()
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ix = np.clip(xx + (wx - 0.5) * 160, 0, w - 1).astype(int)
    iy = np.clip(yy + (wy - 0.5) * 160, 0, h - 1).astype(int)
    v = base[iy, ix]
    v = (v - v.min()) / (v.max() - v.min() + 1e-6)
    silk = np.clip(np.sin(v * 9) * 0.5 + 0.5, 0, 1) ** 3
    a = np.clip(v ** 2 * 0.8 + silk * 0.5, 0, 1)
    mix = np.clip(wx, 0, 1)[..., None]
    rgb = np.array(col_a, np.float32) * (1 - mix) + np.array(col_b, np.float32) * mix
    rgba = np.concatenate([rgb, (a * 190)[..., None]], -1)
    im = Image.fromarray(np.clip(rgba, 0, 255).astype(np.uint8), "RGBA").resize((W, H), Image.BICUBIC)
    return im.filter(ImageFilter.GaussianBlur(3))


def wk_star(size, color):
    """Ánh lấp lánh 4 cánh."""
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = size / 2
    for (dx, dy, L) in ((1, 0, 0.5), (0, 1, 0.5), (0.7, 0.7, 0.22), (0.7, -0.7, 0.22)):
        d.line([(c - dx * size * L, c - dy * size * L), (c + dx * size * L, c + dy * size * L)],
               fill=color + (230,), width=max(1, size // 24))
    g = im.filter(ImageFilter.GaussianBlur(size / 14))
    g.alpha_composite(im)
    d2 = ImageDraw.Draw(g)
    rr = size * 0.06
    d2.ellipse([c - rr, c - rr, c + rr, c + rr], fill=(255, 255, 255, 255))
    return g


def smoothstep(a, b, x):
    x = max(0.0, min(1.0, (x - a) / (b - a)))
    return x * x * (3 - 2 * x)


def wk_shards(card, seed, s=1.0):
    """Gương vỡ thật: vết nứt toả từ điểm va chạm (tia + vòng), mảnh nhỏ ở tâm, to ở rìa.
    Mỗi mảnh phản chiếu lệch nhau (độ sáng, độ dời hình), cạnh vát sáng/tối theo hướng đèn.
    Trả về dict: mảnh, lớp vết nứt, bụi kính, điểm va chạm."""
    rng = np.random.default_rng(seed)
    w, h = card.size
    ix, iy = w * rng.uniform(0.55, 0.68), h * rng.uniform(0.38, 0.52)  # điểm va chạm lệch phải (tránh mặt người)
    R = math.hypot(max(ix, w - ix), max(iy, h - iy)) * 1.05
    na = 15
    base = np.sort(rng.uniform(0, 2 * math.pi, na))
    base = np.linspace(0, 2 * math.pi, na, endpoint=False) * 0.6 + base * 0.4 + rng.uniform(0, 1)
    radii = [0.0]
    r = R * 0.07
    while r < R:
        radii.append(r)
        r *= rng.uniform(1.55, 1.85)
    radii.append(R * 1.02)
    nr = len(radii)
    V = np.zeros((nr, na, 2))
    for k in range(nr):
        for i in range(na):
            th = base[i] + (rng.uniform(-0.12, 0.12) if 0 < k < nr - 1 else 0)
            rr = radii[k] * (rng.uniform(0.85, 1.15) if 0 < k < nr - 1 else 1)
            V[k, i] = (ix + rr * math.cos(th), iy + rr * math.sin(th))
    polys = []
    for k in range(nr - 1):
        for i in range(na):
            j = (i + 1) % na
            if k == 0:
                polys.append([V[0, 0], V[1, i], V[1, j]])
                continue
            q = [V[k, i], V[k, j], V[k + 1, j], V[k + 1, i]]
            if k >= 2 and rng.random() < 0.55:  # mảnh ngoài to: tách chéo thành 2
                if rng.random() < 0.5:
                    polys += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
                else:
                    polys += [[q[0], q[1], q[3]], [q[1], q[2], q[3]]]
            else:
                polys.append(q)
    L = (-0.55, -0.83)  # hướng đèn: trên trái
    ca = card.getchannel("A")
    crack = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    cd = ImageDraw.Draw(crack)
    out = []
    lw = max(1, int(round(1.6 * s)))
    for poly in polys:
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        x0, y0 = int(max(0, min(xs))) - 2, int(max(0, min(ys))) - 2
        x1, y1 = int(min(w, math.ceil(max(xs)))) + 2, int(min(h, math.ceil(max(ys)))) + 2
        x0, y0 = max(0, x0), max(0, y0)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        loc = [(p[0] - x0, p[1] - y0) for p in poly]
        m2 = Image.new("L", ((x1 - x0) * 2, (y1 - y0) * 2), 0)
        ImageDraw.Draw(m2).polygon([(a * 2, b * 2) for a, b in loc], fill=255)
        m = m2.resize((x1 - x0, y1 - y0), Image.LANCZOS)
        m = ImageChops.multiply(m, ca.crop((x0, y0, x1, y1)))
        if m.getbbox() is None:
            continue
        # phản chiếu lệch: dời hình 1–4 px, sáng/tối khác nhau, ánh lạnh của kính
        ox, oy = rng.uniform(-4, 4) * s, rng.uniform(-4, 4) * s
        sx0, sy0 = int(round(x0 + ox)), int(round(y0 + oy))
        src = card.crop((sx0, sy0, sx0 + (x1 - x0), sy0 + (y1 - y0))).convert("RGB")
        f = rng.uniform(0.82, 1.18)
        arr = np.asarray(src, np.float32) * f
        arr = arr * np.array([0.97, 1.0, 1.03]) + rng.uniform(0, 10)
        piece = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
        piece.putalpha(m)
        # cạnh vát: cạnh quay về đèn sáng, cạnh khuất tối, viền trong xanh nhạt của kính
        ov = Image.new("RGBA", piece.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        pcx, pcy = sum(xs) / len(xs) - x0, sum(ys) / len(ys) - y0
        for a_, b_ in zip(loc, loc[1:] + loc[:1]):
            ex, ey = b_[0] - a_[0], b_[1] - a_[1]
            ln = math.hypot(ex, ey) + 1e-6
            nx_, ny_ = ey / ln, -ex / ln
            mx, my = (a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2
            if (mx - pcx) * nx_ + (my - pcy) * ny_ < 0:
                nx_, ny_ = -nx_, -ny_
            d = nx_ * L[0] + ny_ * L[1]
            if d > 0:
                od.line([a_, b_], fill=(255, 255, 255, int(110 + 140 * d)), width=lw + 1)
            else:
                od.line([a_, b_], fill=(0, 0, 0, int(60 - 90 * d)), width=lw)
            ia = (a_[0] + (pcx - a_[0]) * 0.04, a_[1] + (pcy - a_[1]) * 0.04)
            ib = (b_[0] + (pcx - b_[0]) * 0.04, b_[1] + (pcy - b_[1]) * 0.04)
            od.line([ia, ib], fill=(200, 255, 240, 55), width=1)
        ov.putalpha(ImageChops.multiply(ov.getchannel("A"), m.point(lambda v: 255 if v > 8 else 0)))
        piece.alpha_composite(ov)
        cd.line([(p[0], p[1]) for p in poly] + [(poly[0][0], poly[0][1])], fill=(255, 255, 255, 120),
                width=max(1, int(round(1.1 * s))))
        cx_, cy_ = sum(xs) / len(xs), sum(ys) / len(ys)
        dist = math.hypot(cx_ - ix, cy_ - iy) / R
        ang = math.atan2(cy_ - iy, cx_ - ix) + rng.uniform(-0.35, 0.35)
        spd = (1.25 - 0.8 * dist) * w * rng.uniform(0.45, 0.85)
        out.append({"img": piece, "cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2,
                    "vx": math.cos(ang) * spd, "vy": math.sin(ang) * spd - rng.uniform(0.05, 0.25) * w,
                    "vz": rng.uniform(-0.35, 1.1), "rot": rng.uniform(-260, 260) * (1.3 - dist),
                    "flip": rng.uniform(2, 9) * rng.choice([-1, 1]), "ph": rng.uniform(0, 6.28),
                    "delay": 0.22 * dist + rng.uniform(0, 0.05), "dist": dist})
    crack = crack.filter(ImageFilter.GaussianBlur(0.5 * s))
    glow = scale_alpha(crack.filter(ImageFilter.GaussianBlur(3 * s)), 0.6)
    crack.alpha_composite(glow)
    crack.putalpha(ImageChops.multiply(crack.getchannel("A"), ca))
    dust = [{"a": rng.uniform(0, 2 * math.pi), "v": rng.uniform(0.15, 1.0) * w, "r": rng.uniform(0.8, 2.6) * s,
             "tw": rng.uniform(0, 6.28), "up": rng.uniform(0, 0.3) * w} for _ in range(140)]
    return {"pieces": out, "crack": crack, "dust": dust, "impact": (ix, iy)}


def wk_shatter(sc, frame, cx, cy, q, scale=1.0):
    """Gương vỡ: q = 1 bìa lành, q = 0 mảnh đã văng hết. Đi từ 1 → 0 là vỡ (outro);
    0 → 1 là cảnh vỡ tua ngược ghép lại (intro). Pha đầu (gần 1): bìa nguyên nhưng hiện vết nứt."""
    S = sc.shards
    w, h = sc.card_big.size
    W, H = sc.W, sc.H
    p = 1 - max(0.0, min(1.0, q))
    ox0, oy0 = cx - w * scale / 2, cy - h * scale / 2
    ixs, iys = ox0 + S["impact"][0] * scale, oy0 + S["impact"][1] * scale
    CR = 0.16  # phần đầu: chỉ nứt
    if p < CR:
        a = p / CR
        card = sc.card_big if scale == 1.0 else sc.card_big.resize((int(w * scale), int(h * scale)), Image.BILINEAR)
        frame.alpha_composite(card, (int(ox0), int(oy0)))
        # các mảnh đã lệch nhẹ (mặt gương nứt phản chiếu không đều)
        for sd in S["pieces"]:
            if sd["dist"] < 0.9:
                img = sd["img"] if scale == 1.0 else sd["img"].resize(
                    (max(1, int(sd["img"].width * scale)), max(1, int(sd["img"].height * scale))), Image.BILINEAR)
                frame.alpha_composite(scale_alpha(img, a), (int(ox0 + (sd["cx"] * scale - img.width / 2)),
                                                            int(oy0 + (sd["cy"] * scale - img.height / 2))))
        ck = S["crack"] if scale == 1.0 else S["crack"].resize(card.size, Image.BILINEAR)
        frame.alpha_composite(scale_alpha(ck, min(1.0, a * 1.6)), (int(ox0), int(oy0)))
        return
    tau = (p - CR) / (1 - CR)  # 0..1 ≈ 1.4 s cảnh vỡ
    T = tau * 1.4
    g = 1.6 * w
    order = []
    for sd in S["pieces"]:
        tt = max(0.0, T - sd["delay"])
        z = 1 + sd["vz"] * tt
        order.append((z, tt, sd))
    order.sort(key=lambda o: o[0])
    for z, tt, sd in order:
        al = 1 - smoothstep(0.55, 1.15, tt)
        if al <= 0.01 or z <= 0.05:
            continue
        px = sd["cx"] + sd["vx"] * tt
        py = sd["cy"] + sd["vy"] * tt + 0.5 * g * tt * tt
        phi = sd["flip"] * tt
        fx = math.cos(phi)
        img = sd["img"]
        sw_ = max(1, int(img.width * scale * z * max(0.12, abs(fx))))
        sh_ = max(1, int(img.height * scale * z))
        img = img.resize((sw_, sh_), Image.BILINEAR)
        if fx < 0:
            img = ImageOps.mirror(img)
            a0 = img.getchannel("A")
            img = Image.blend(img, Image.new("RGBA", img.size, (40, 40, 46, 255)), 0.25)
            img.putalpha(a0)
        glare = max(0.0, math.sin(phi + sd["ph"])) ** 10
        if glare > 0.05:
            wht = Image.new("RGBA", img.size, (255, 250, 245, 0))
            wht.putalpha(img.getchannel("A").point(lambda v: int(v * 0.75 * glare)))
            img.alpha_composite(wht)
        rot = sd["rot"] * tt
        if abs(rot) > 0.5:
            img = img.rotate(rot, resample=Image.BILINEAR, expand=True)
        if z > 1.35:  # sát ống kính: nhoè
            img = img.filter(ImageFilter.GaussianBlur((z - 1.35) * 5 * sc.s))
        sx = ox0 + px * scale
        sy = oy0 + py * scale
        # phối cảnh: mảnh gần ra xa tâm điểm va chạm hơn
        sx = ixs + (sx - ixs) * z
        sy = iys + (sy - iys) * z
        vx = sd["vx"] * scale * z
        vy = (sd["vy"] + g * tt) * scale * z
        spd = math.hypot(vx, vy)
        if tt > 0 and spd > 250 * sc.s:  # nhoè chuyển động: vệt mờ theo hướng bay
            for kk, ga in ((2, 0.22), (1, 0.38)):
                dt = kk / 60.0
                gx, gy = int(sx - vx * dt - img.width / 2), int(sy - vy * dt - img.height / 2)
                _paste_clip(frame, scale_alpha(img, al * ga), gx, gy)
        _paste_clip(frame, scale_alpha(img, al), int(sx - img.width / 2), int(sy - img.height / 2))
    # bụi kính lấp lánh + chớp ở điểm va chạm
    d = ImageDraw.Draw(frame)
    for pt in S["dust"]:
        tt = T
        r_ = pt["v"] * tt * scale
        x = ixs + math.cos(pt["a"]) * r_
        y = iys + math.sin(pt["a"]) * r_ - pt["up"] * tt * scale + 0.5 * g * 0.6 * tt * tt * scale
        a = (1 - smoothstep(0.3, 1.0, tt)) * (0.55 + 0.45 * math.sin(pt["tw"] + tt * 30))
        if a > 0.04 and 0 <= x < W and 0 <= y < H:
            rr = pt["r"]
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(255, 250, 255, int(230 * a)))
    if T < 0.22:
        fa = 1 - T / 0.22
        if not hasattr(sc, "impact_glow"):
            gsz = int(260 * sc.s)
            gi = Image.new("L", (gsz, gsz), 0)
            ImageDraw.Draw(gi).ellipse([gsz * 0.3, gsz * 0.3, gsz * 0.7, gsz * 0.7], fill=255)
            gi = gi.filter(ImageFilter.GaussianBlur(gsz * 0.12))
            sc.impact_glow = Image.merge("RGBA", (Image.new("L", gi.size, 255), Image.new("L", gi.size, 245),
                                                  Image.new("L", gi.size, 250), gi))
        ig = sc.impact_glow
        _paste_clip(frame, scale_alpha(ig, fa), int(ixs - ig.width / 2), int(iys - ig.height / 2))


def _paste_clip(frame, img, x, y):
    W, H = frame.size
    if x >= W or y >= H or x + img.width <= 0 or y + img.height <= 0:
        return
    frame.alpha_composite(img, dest=(max(0, x), max(0, y)), source=(max(0, -x), max(0, -y)))


def wk_crack_layer(W, H, seed, s, color):
    """Vết nứt gương: tia nứt gãy khúc từ điểm va chạm + vài vòng nối, kèm quầng sáng."""
    rng = np.random.default_rng(seed)
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    ox, oy = W * rng.uniform(0.35, 0.65), H * rng.uniform(0.35, 0.6)
    n = 14
    arms = []
    for i in range(n):
        a = 2 * math.pi * i / n + rng.uniform(-0.15, 0.15)
        pts = [(ox, oy)]
        x, y, L = ox, oy, 0
        while 0 < x < W and 0 < y < H and L < W:
            st = rng.uniform(40, 110) * s
            a += rng.uniform(-0.25, 0.25)
            x, y = x + math.cos(a) * st, y + math.sin(a) * st
            L += st
            pts.append((x, y))
        arms.append(pts)
        d.line(pts, fill=(255, 255, 255, 230), width=max(1, int(2 * s)))
    for ring in (0.12, 0.25, 0.42):
        for i in range(n):
            A, B = arms[i], arms[(i + 1) % n]
            ka, kb = int(len(A) * ring), int(len(B) * ring)
            if 0 < ka < len(A) and 0 < kb < len(B) and rng.random() < 0.75:
                d.line([A[ka], B[kb]], fill=(255, 255, 255, 170), width=max(1, int(1.4 * s)))
    g = lay.filter(ImageFilter.GaussianBlur(5 * s))
    gl = Image.new("RGBA", (W, H), color + (0,))
    gl.putalpha(g.getchannel("A").point(lambda v: min(255, v * 2)))
    gl.alpha_composite(lay)
    return gl


def wk_wavebars(sc, frame, bars_k, cy, amp, hide_l, hide_r, a):
    """Sóng vạch đối xứng trên/dưới quanh một đường ngang (kiểu dạng sóng âm), trầm sát bìa, cao ra mép."""
    W, s = sc.W, sc.s
    nb = len(bars_k)
    step = max(6, int(14 * s))
    xs = np.arange(step / 2, W, step, dtype=np.float32)
    half = max(0.0, (hide_r - hide_l) / 2) if hide_r > hide_l else 0.0
    dd = np.clip((np.abs(xs - W / 2) - half) / max(1.0, W / 2 - half), 0, 1)
    bk = np.asarray(bars_k, np.float32) * (1 + 1.3 * np.arange(nb) / nb)
    v = np.clip(np.interp(dd * (nb - 1), np.arange(nb), bk), 0, 1.2)
    v = np.convolve(np.pad(v, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    fade = np.clip((1 - dd) * 1.6, 0.25, 1)  # nhạt dần ra mép màn hình
    hh = 3 * s + v ** 1.3 * amp
    top = int(cy - amp * 1.3 - 10 * s)
    lay = Image.new("RGBA", (W, int(amp * 2.6 + 20 * s)), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay)
    mid = cy - top
    bw = max(2, int(4 * s))
    acc = np.array(sc.accent, np.float32)
    for x, h_, f_, d_ in zip(xs, hh, fade, dd):
        if hide_l < x < hide_r:
            continue
        col = acc + (255 - acc) * (1 - d_) * 0.7
        dl.rounded_rectangle([x - bw / 2, mid - h_, x + bw / 2, mid + h_], radius=bw / 2,
                             fill=tuple(int(c) for c in col) + (int(230 * f_ * a),))
    g = lay.resize((W // 4, max(1, lay.height // 4)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2))
    gl = Image.new("RGBA", g.size, sc.accent + (0,))
    gl.putalpha(g.getchannel("A").point(lambda q: min(255, q * 2)))
    frame.alpha_composite(gl.resize(lay.size, Image.BILINEAR), (0, max(0, top)), (0, max(0, -top)))
    frame.alpha_composite(lay, (0, max(0, top)), (0, max(0, -top)))


def wk_beam_sprite(W, H, color):
    """Một luồng đèn sân khấu hình nón (nửa độ phân giải): đỉnh hẹp phía trên, loe dần, mờ về cuối."""
    bw, bh = int(W * 0.34), int(H * 1.25)
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    v = yy / bh
    half = 0.04 + 0.46 * v
    d = np.abs(xx / bw - 0.5) / half
    core = np.exp(-(d / 0.55) ** 2) * (d < 1.4)
    a = core * (1 - v) ** 1.2 * (0.35 + 0.65 * np.exp(-v * 2))
    im = Image.new("RGBA", (bw, bh), color + (0,))
    im.putalpha(Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8), "L"))
    return im.filter(ImageFilter.GaussianBlur(4))


def wk_spark_sprites(s, color):
    """Tàn lửa: chấm sáng nóng ở tâm, quầng màu nhấn; vài cỡ."""
    out = []
    for r in (2.0, 3.0, 4.5, 6.5):
        R = int(r * 4 * s) + 4
        im = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.ellipse([R - r * 2.6 * s, R - r * 2.6 * s, R + r * 2.6 * s, R + r * 2.6 * s], fill=color + (70,))
        im = im.filter(ImageFilter.GaussianBlur(r * 1.2 * s))
        d = ImageDraw.Draw(im)
        c = r * 0.6 * s
        d.ellipse([R - c, R - c, R + c, R + c], fill=(255, 236, 220, 255))
        out.append(im.filter(ImageFilter.GaussianBlur(0.5 * s)))
    return out


def wk_neon_build(sc, cfg, W, H, s, seed):
    """Đèn sân khấu quét + khói đỏ + tàn lửa bay lên (thay cho hoa/lá rơi)."""
    rng = np.random.default_rng(seed + 61)
    acc = sc.accent
    sc.beam = wk_beam_sprite(W // 2, H // 2, tuple(int(min(255, c * 1.05)) for c in acc))
    sc.beam_w = wk_beam_sprite(W // 2, H // 2, (255, 200, 205))
    sc.beams = [{"x": f, "a0": a0, "sw": rng.uniform(10, 18), "per": rng.uniform(8, 14), "ph": rng.uniform(0, 6.3),
                 "white": i in (1,)} for i, (f, a0) in enumerate(((0.12, 14), (0.38, 4), (0.62, -4), (0.88, -14)))]
    sc.sparks_spr = wk_spark_sprites(s, acc)
    sc.sparks = []
    for i in range(cfg.get("sparks", 70)):
        front = i % 10 == 9
        z = rng.uniform(0.9, 1.3) if front else rng.uniform(0.3, 0.9)
        sc.sparks.append({"x": rng.uniform(0, W), "y": rng.uniform(0, H), "vy": rng.uniform(35, 110) * z * s,
                          "amp": rng.uniform(10, 60) * s, "f": rng.uniform(0.05, 0.25), "ph": rng.uniform(0, 6.3),
                          "fl": rng.uniform(1.5, 5), "sz": min(3, int(z * 3.2)) if not front else 3,
                          "front": front, "z": z})


def wk_neon_back(sc, frame, t, k, b, inten, lift):
    """Luồng đèn quét chậm qua lại, sáng lên theo phách (vẽ ở nửa độ phân giải rồi phóng)."""
    W, H = sc.W, sc.H
    lay = Image.new("RGBA", (W // 2, H // 2), (0, 0, 0, 0))
    for bm in sc.beams:
        ang = bm["a0"] + bm["sw"] * math.sin(2 * math.pi * t / bm["per"] + bm["ph"])
        src = sc.beam_w if bm["white"] else sc.beam
        spr = src.rotate(ang, resample=Image.BILINEAR, expand=True)
        th_ = math.radians(ang)  # đỉnh nón (giữa mép trên) sau khi xoay quanh tâm
        px = spr.width / 2 - src.height / 2 * math.sin(th_)
        py = spr.height / 2 - src.height / 2 * math.cos(th_)
        ox, oy = int(bm["x"] * W / 2 - px), int(-6 - py)
        al = (0.35 if bm["white"] else 0.65) * (0.45 + 0.55 * lift)
        lay.alpha_composite(scale_alpha(spr, min(1.0, al)), (max(0, ox), max(0, oy)), (max(0, -ox), max(0, -oy)))
    frame.alpha_composite(lay.resize((W, H), Image.BILINEAR))


def wk_neon_sparks(sc, frame, t, k, front, hi):
    W, H = sc.W, sc.H
    M = int(40 * sc.s)
    wind = sc.wind[k] * 0.25
    for sp in sc.sparks:
        if sp["front"] != front:
            continue
        y = H + M - ((sp["y"] + sp["vy"] * t) % (H + 2 * M))
        x = (sp["x"] + sp["amp"] * math.sin(2 * math.pi * sp["f"] * t + sp["ph"]) + wind * sp["z"]) % (W + 2 * M) - M
        fl = 0.55 + 0.45 * math.sin(2 * math.pi * sp["fl"] * t + sp["ph"] * 3)
        life = min(1.0, (H + M - y) / (H * 0.25)) * min(1.0, (y + M) / (H * 0.35))  # mờ khi mới bốc + gần mép trên
        a = fl * life * (0.6 + 0.4 * min(1.0, hi * 1.2))
        if a < 0.05:
            continue
        spr = sc.sparks_spr[sp["sz"]]
        px, py = int(x - spr.width / 2), int(y - spr.height / 2)
        if 0 <= px <= W - spr.width and 0 <= py <= H - spr.height:
            frame.alpha_composite(scale_alpha(spr, a), (px, py))


def wk_neonline(sc, frame, bars, k, cy, amp, hide_l, hide_r, a):
    """Sóng neon soi gương: hai sợi sóng mang đối xứng qua đường ngang (như bóng phản chiếu), biên độ theo phổ
    (trầm sát bìa, cao ra mép), sợi chính sáng + 2 vệt dư âm trễ vài khung, khe giữa đổ màu mờ."""
    W, s = sc.W, sc.s
    nb = len(bars[k])
    t = k / sc.fps
    xs = np.linspace(0, W, 721, dtype=np.float32)
    half = max(0.0, (hide_r - hide_l) / 2) if hide_r > hide_l else 0.0
    dd = np.clip((np.abs(xs - W / 2) - half) / max(1.0, W / 2 - half), 0, 1)
    env = np.clip(np.sin(np.pi * np.clip(dd * 0.94 + 0.06, 0, 1)), 0, 1) ** 0.6
    top = int(cy - amp * 1.3 - 12 * s)
    hgt = int(amp * 2.6 + 24 * s)
    lay = Image.new("RGBA", (W, hgt), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay)
    mid = cy - top
    acc = np.array(sc.accent, np.float32)
    keep = ~((xs > hide_l) & (xs < hide_r))
    segs, cur = [], []
    for i in range(len(xs)):
        if keep[i]:
            cur.append(i)
        elif cur:
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    sgn = np.where(xs < W / 2, -1.0, 1.0)  # sóng chạy từ bìa ra hai mép
    for lag, al, wd in ((8, 0.22, 1.2), (4, 0.4, 1.5), (0, 1.0, 2.4)):
        bk = np.asarray(bars[max(0, k - lag)], np.float32) * (1 + 1.2 * np.arange(nb) / nb)
        v = np.clip(np.interp(dd * (nb - 1), np.arange(nb), bk), 0, 1.2)
        v = np.convolve(np.pad(v, 6, mode="edge"), np.ones(13) / 13, mode="valid")
        tt = t - lag / sc.fps
        u = dd * W / 2 / s
        car = 0.72 * np.sin(u / 26 - tt * 7) + 0.28 * np.sin(u / 11 - tt * 11 + 1.3)
        A = (v ** 1.15 * amp + 3 * s) * env
        y1 = A * car
        col = tuple(int(c) for c in acc + (255 - acc) * (0.6 if lag == 0 else 0.2))
        for sg in segs:
            if len(sg) < 2:
                continue
            up = [(float(xs[i]), float(mid - y1[i])) for i in sg]
            dn = [(float(xs[i]), float(mid + y1[i])) for i in sg]
            if lag == 0:
                env_up = [(float(xs[i]), float(mid - A[i])) for i in sg]
                env_dn = [(float(xs[i]), float(mid + A[i])) for i in sg]
                dl.polygon(env_up + env_dn[::-1], fill=sc.accent + (int(16 * a),))
            dl.line(up, fill=col + (int(240 * al * a),), width=max(1, int(wd * s)), joint="curve")
            dl.line(dn, fill=col + (int(130 * al * a),), width=max(1, int(wd * 0.8 * s)), joint="curve")
    dl.line([(0, mid), (W, mid)], fill=sc.accent + (int(50 * a),), width=max(1, int(1 * s)))
    g = lay.resize((W // 4, max(1, hgt // 4)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(3))
    gl = Image.new("RGBA", g.size, sc.accent + (0,))
    gl.putalpha(g.getchannel("A").point(lambda q: min(255, q * 3)))
    frame.alpha_composite(gl.resize(lay.size, Image.BILINEAR), (0, max(0, top)), (0, max(0, -top)))
    frame.alpha_composite(lay, (0, max(0, top)), (0, max(0, -top)))


def build_widekaraoke_scene(cfg, W, H, fps, n_frames):
    F = cfg["fonts"]
    s = W / 1920
    sc = Scene()
    sc.style = "wide-karaoke"
    sc.W, sc.H, sc.fps, sc.s = W, H, fps, s
    sc.n_bars = 48
    seed = cfg.get("seed", 11)
    th = dict(WK_THEMES.get(cfg.get("theme", "autumn"), WK_THEMES["autumn"]))
    th.update({k_: cfg[k_] for k_ in th if k_ in cfg})
    sc.th = th
    accent = hex_rgb(th["accent"])
    sc.accent = accent
    sc.glow_col, sc.lit_col = hex_rgb(th["glow"]), hex_rgb(th["lit"])
    # nền: ảnh bìa (hoặc ảnh nền riêng) nhoè mạnh, chỉnh ấm, dư lề để trôi chậm
    m = int(80 * s)
    sc.margin = m
    src = cfg.get("background") if cfg.get("background") and os.path.exists(cfg["background"]) else cfg.get("cover")
    if src and os.path.exists(src):
        bg = fit_cover(Image.open(src).convert("RGB"), W + 2 * m, H + 2 * m)
    else:
        bg = Image.new("RGB", (W + 2 * m, H + 2 * m), (60, 40, 25))
    if th["background"] == "smoke":  # nền tối đỏ rượu + 2 lớp khói lụa trôi ngược chiều
        yy = np.linspace(0, 1, H + 2 * m, dtype=np.float32)[:, None, None]
        arr = np.array([12, 6, 10], np.float32) * (1 - yy) + np.array([34, 10, 22], np.float32) * yy
        arr = np.repeat(arr, W + 2 * m, axis=1)
        sc.smoke = [wk_smoke(W + 2 * m, H + 2 * m, seed + 31, (120, 24, 52), (150, 92, 132)),
                    wk_smoke(W + 2 * m, H + 2 * m, seed + 32, (90, 20, 44), (190, 120, 150))]
    elif th["background"] == "cover-dark":  # ảnh bìa nhoè tối, giữ màu gốc + khói mỏng cùng tông màu nhấn
        bg = bg.resize((bg.width // 4, bg.height // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(12 * s))
        bg = bg.resize((W + 2 * m, H + 2 * m), Image.BICUBIC)
        arr = np.asarray(bg, np.float32) * cfg.get("background_dim", 0.4)
        a_ = np.array(accent, np.float32)
        sc.smoke = [wk_smoke(W + 2 * m, H + 2 * m, seed + 31, tuple(int(c * 0.45) for c in a_), tuple(int(c * 0.7) for c in a_)),
                    wk_smoke(W + 2 * m, H + 2 * m, seed + 32, tuple(int(c * 0.3) for c in a_), (170, 120, 125))]
        sc.smoke_a = 0.45
    else:
        bg = bg.resize((bg.width // 4, bg.height // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(9 * s))
        bg = bg.resize((W + 2 * m, H + 2 * m), Image.BICUBIC)
        arr = np.asarray(bg, np.float32)
        lum = arr.mean(-1, keepdims=True)
        warm = np.array([1.12, 0.9, 0.62], np.float32)
        arr = (lum * 0.55 + arr * 0.45) * warm * cfg.get("background_dim", 0.5)
    sc.bg_dark = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    sc.bg_bright = Image.fromarray(np.clip(arr * 1.4 + 6, 0, 255).astype(np.uint8))
    if th["rays"]:
        sc.rays = [wk_rays(W, H, seed + i, (255, 214, 150)) for i in range(2)]
    if th["sparkle"] == "bokeh":
        sc.bokeh = wk_bokeh(W, H, cfg.get("bokeh", 34), seed + 3, s)
    elif th["sparkle"] == "none":
        sc.star = wk_star(int(46 * s), (255, 225, 235))
    else:  # ánh lấp lánh nhấp nháy rải rác
        rg = np.random.default_rng(seed + 4)
        sc.star = wk_star(int(46 * s), (255, 225, 235))
        sc.glints = [(rg.uniform(0, W), rg.uniform(0, H), rg.uniform(0.3, 1.0), rg.uniform(0.15, 0.45), rg.uniform(0, 6.3))
                     for _ in range(cfg.get("glints", 36))]
    # lá rơi: 70% sau bìa (nhỏ, nét), 30% trước bìa (to, nhoè như ở gần ống kính)
    rng = np.random.default_rng(seed + 5)
    sc.leaves = []
    if th["falling"] == "embers":
        wk_neon_build(sc, cfg, W, H, s, seed)
    for i in range(0 if th["falling"] == "embers" else cfg.get("leaves", 26)):
        front = i % 10 >= (9 if th["falling"] == "petals" else 7)  # cánh hoa trước bìa ít hơn để không che mặt
        z = rng.uniform(0.85, 1.25) if front else rng.uniform(0.35, 0.8)
        L = max(12, int(rng.uniform(48, 80) * z * s * (1.5 if front else 1)))
        if th["falling"] == "petals":
            spr = wk_petal(int(L * 0.8), WK_PETAL_COLORS[i % len(WK_PETAL_COLORS)], seed * 100 + i)
        else:
            spr = wk_leaf(L, WK_LEAF_COLORS[i % len(WK_LEAF_COLORS)], seed * 100 + i)
        if front:
            spr = spr.filter(ImageFilter.GaussianBlur(3.5 * s))
        sc.leaves.append({"spr": spr, "front": front, "z": z, "x": rng.uniform(0, W), "y": rng.uniform(0, H),
                          "vy": rng.uniform(45, 85) * z * s, "amp": rng.uniform(30, 90) * s,
                          "fs": rng.uniform(0.08, 0.2), "ph": rng.uniform(0, 6.3), "a0": rng.uniform(0, 360),
                          "spin": rng.uniform(-50, 50), "ff": rng.uniform(0.25, 0.6),
                          "alpha": 0.95 if front else rng.uniform(0.55, 0.9)})
    # bìa: 2 cỡ (giữa / góc khi có lời)
    sc.cw_c = int(cfg.get("card_width", 960) * s)
    sc.cw_w = int(cfg.get("widget_width", 560) * s)
    ch_c = sc.cw_c * 9 // 16
    comp = None
    cov = cfg.get("cover")
    if cov and os.path.exists(cov):
        iw, ih = Image.open(cov).size
        if iw / ih < 1.3:  # ảnh dọc/vuông: tự dựng bìa ngang
            comp = wk_compose(cov, sc.cw_c, ch_c, s, F, cfg, accent)
    sc.card_big, sc.card_mask = wk_card(cov, sc.cw_c, ch_c, int(16 * s), s, img=comp)
    if th["intro_reveal"] == "shatter":
        sc.shards = wk_shards(sc.card_big, seed + 41, s)
    if th["transition"] == "crack":
        sc.cracks = [wk_crack_layer(W, H, seed + 50 + i, s, accent) for i in range(3)]
    sc.card_small = sc.card_big.resize((sc.cw_w, sc.cw_w * 9 // 16), Image.LANCZOS)
    P = int(70 * s)
    gl = Image.new("RGBA", (sc.cw_c + 2 * P, ch_c + 2 * P), (0, 0, 0, 0))
    ImageDraw.Draw(gl).rounded_rectangle([P, P + int(14 * s), P + sc.cw_c, P + ch_c + int(14 * s)], int(18 * s),
                                        fill=(0, 0, 0, 190))
    gl = gl.filter(ImageFilter.GaussianBlur(26 * s))
    rim = Image.new("RGBA", gl.size, (0, 0, 0, 0))
    ImageDraw.Draw(rim).rounded_rectangle([P - 3, P - 3, P + sc.cw_c + 2, P + ch_c + 2], int(19 * s),
                                         outline=accent + (110,), width=max(3, int(4 * s)))
    gl.alpha_composite(rim.filter(ImageFilter.GaussianBlur(9 * s)))
    sc.card_glow = gl
    sc.n_slices = 9
    sc.slice_d = np.random.default_rng(seed + 7).permutation(sc.n_slices) * 0.055
    # vị trí: 1 = bìa giữa (intro/drop), 0 = bìa góc + lời
    sc.pos_c = (W / 2, 425 * s)
    sc.pos_w = (85 * s + sc.cw_w / 2, 75 * s + sc.cw_w * 9 / 32)
    # chữ ở bố cục có lời (cạnh bìa góc)
    title = cfg.get("card_title") or (" ".join(cfg["title"]) if isinstance(cfg.get("title"), list) else cfg.get("title", ""))
    tx = int(85 * s + sc.cw_w + 50 * s)
    maxw = W - tx - int(80 * s)
    size = int(58 * s)
    while size > 24 and font(F["bold"], size, 800).getlength(title.upper()) > maxw:
        size -= 2
    els = []
    y = sc.pos_w[1] - int(105 * s)
    tile, ox, oy = text_tile(title.upper(), font(F["bold"], size, 800), (255, 255, 255), sc.lit_col,
                             sc.glow_col, int(8 * s), 0.5)
    els.append((tile, tx + ox, y + oy))
    y += int(size * 1.25)
    if cfg.get("subtitle"):
        sub = wk_track(cfg["subtitle"].upper(), font(F["bold"], int(30 * s), 600), 6 * s, (255, 236, 214))
        els.append((sub, tx, y))
        y += int(52 * s)
    if cfg.get("edit_by"):
        fs = font(F["script"], int(44 * s), 700)
        txt = f"{cfg.get('edit_label', 'edit by')} {cfg['edit_by']}"
        tile, ox, oy = text_tile(txt, fs, accent, accent, accent, int(6 * s), 0.6)
        els.append((tile, tx + ox, y + oy))
    sc.text_els = els
    # dòng chữ ở bố cục giữa (dưới bóng nước): ca sĩ · edit by
    sc.credit_font = font(F["bold"], int(30 * s), 600)
    sc.credit_text = "   ·   ".join(x for x in [cfg.get("subtitle", "").upper(),
                                                ("EDIT BY " + cfg["edit_by"].upper()) if cfg.get("edit_by") else ""] if x)
    sc.credit_y = H - int(78 * s)
    sc.credit_tile = wk_track(sc.credit_text, sc.credit_font, 7 * s, (255, 240, 220), accent, 5 * s)
    # lời karaoke
    sc.has_lyrics = bool(cfg.get("lrc") or cfg.get("lyrics"))
    sc.blocks = lyric_schedule(cfg, n_frames / fps + 1) if sc.has_lyrics else []
    lines = []
    for blk in sc.blocks:
        for j, (txt, tr) in enumerate(blk["lines"]):
            end = blk["lines"][j + 1][1] if j + 1 < len(blk["lines"]) else blk["end"]
            lines.append((txt, tr, end))
    sc.kl = lines
    sc.kl_t = np.array([tr for _, tr, _ in lines]) if lines else np.zeros(0)
    wmap = parse_lrc_words(cfg["lrc"]) if cfg.get("lrc") else {}
    sc.kl_w = []
    for txt, tr, _ in lines:
        ws = wmap.get(round(tr, 2))
        sc.kl_w.append(ws if ws and len(ws) == len(txt.split()) else None)
    sc.fill_lead = cfg.get("fill_lead", 0.06)  # tô sớm một chút để mắt thấy kịp giọng
    sc.lyr_font = (F["bold"], int(cfg.get("lyric_size", 66) * s))
    sc.lyr_maxw = W - int(260 * s)
    sc.lyr_y = int(cfg.get("lyric_y", 690) * s)
    sc.lyr_slot = int(118 * s)
    sc.kl_cache = {}
    sc.lyric_lead = cfg.get("lyric_lead", 0.35)
    # nền tối mờ sau vùng lời cho dễ đọc
    yy = np.arange(H, dtype=np.float32)
    band = np.exp(-((yy - sc.lyr_y) / (190 * s)) ** 2) * 120
    scrim = Image.new("RGBA", (W, H), (10, 6, 4, 0))
    scrim.putalpha(Image.fromarray(np.repeat(band[:, None], W, 1).astype(np.uint8), "L"))
    sc.scrim = scrim
    # sóng nhạc: dải màu tô dưới đường chân trời
    sc.spec_h = int(210 * s)
    g = np.linspace(1, 0, sc.spec_h, dtype=np.float32) ** 1.4
    sp = Image.new("RGBA", (W, sc.spec_h), accent + (0,))
    sp.putalpha(Image.fromarray(np.repeat((g * 150)[::-1, None], W, 1).astype(np.uint8), "L"))
    sc.spec_fill = sp
    sc.layout_mode = cfg.get("layout", "auto")
    sc.intro_on = cfg.get("intro_anim", True)
    sc.intro_len = 4.8
    sc.outro_len = 4.0
    return sc


def wk_line_tiles(sc, text, big):
    """(ảnh chữ mờ, ảnh chữ sáng) của một câu, cùng kích thước."""
    key = (text, big)
    t = sc.kl_cache.get(key)
    if t is None:
        path, size = sc.lyr_font
        if not big:
            size = int(size * 0.72)
        fnt = font(path, size, 700)
        while fnt.getlength(text) > sc.lyr_maxw and size > 20:
            size -= 2
            fnt = font(path, size, 700)
        s = sc.s
        dim, ox, oy = text_tile(text, fnt, (232, 222, 206), (214, 200, 182), (0, 0, 0), int(9 * s), 0.9)
        dim = scale_alpha(dim, 0.78)
        lit, _, _ = text_tile(text, fnt, (255, 255, 255), sc.lit_col, sc.accent, int(9 * s), 1.1)
        t = (dim, lit, ox, oy, int(fnt.getlength(text)))
        if len(sc.kl_cache) > 48:
            sc.kl_cache.clear()
        sc.kl_cache[key] = t
    return t


def wk_spectrum(sc, frame, bars_k, y0, amp, hide_l, hide_r, a, reflect):
    """Sóng nhạc thành đường chân trời: trầm ở giữa, cao dần ra hai mép; có bóng soi dưới nước."""
    W, s = sc.W, sc.s
    nb = len(bars_k)
    xs = np.arange(0, W + 1, max(4, int(8 * s)), dtype=np.float32)
    half = max(0.0, (hide_r - hide_l) / 2) if hide_r > hide_l else 0.0
    dd = np.clip((np.abs(xs - W / 2) - half) / max(1.0, W / 2 - half), 0, 1)  # trầm sát mép bìa, cao ra mép màn hình
    bk = np.asarray(bars_k, np.float32) * (1 + 1.3 * np.arange(nb) / nb)  # bù dải cao vốn yếu
    v = np.clip(np.interp(dd * (nb - 1), np.arange(nb), bk), 0, 1.2)
    v = np.convolve(np.pad(v, 3, mode="edge"), np.ones(7) / 7, mode="valid")
    hgt = 4 * s + v ** 1.2 * amp
    top = [(float(x), float(y0 - hh)) for x, hh in zip(xs, hgt)]
    msk = Image.new("L", (W, sc.spec_h), 0)
    ImageDraw.Draw(msk).polygon([(0, sc.spec_h)] + [(x, sc.spec_h - (y0 - y)) for x, y in top] + [(W, sc.spec_h)], fill=255)
    if hide_r > hide_l:  # phần sau bìa không cần vẽ
        ImageDraw.Draw(msk).rectangle([hide_l, 0, hide_r, sc.spec_h], fill=0)
    fill = sc.spec_fill.copy()
    fill.putalpha(ImageChops.multiply(fill.getchannel("A"), msk.point(lambda q: int(q * a))))
    lay = Image.new("RGBA", (W, sc.spec_h * 2), (0, 0, 0, 0))
    lay.alpha_composite(fill, (0, 0))
    ln = Image.new("RGBA", (W, sc.spec_h * 2), (0, 0, 0, 0))
    dl = ImageDraw.Draw(ln)
    pts = [(x, sc.spec_h - (y0 - y)) for x, y in top if not (hide_l < x < hide_r)]
    if len(pts) > 1:
        seg = [pts[0]]
        for p in pts[1:]:
            if p[0] - seg[-1][0] > 20 * s:
                dl.line(seg, fill=(255, 236, 200, int(235 * a)), width=max(2, int(2.5 * s)))
                seg = []
            seg.append(p)
        dl.line(seg, fill=(255, 236, 200, int(235 * a)), width=max(2, int(2.5 * s)))
    glow = ln.resize((W // 4, ln.height // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2.5))
    gl = Image.new("RGBA", glow.size, sc.accent + (0,))
    gl.putalpha(glow.getchannel("A").point(lambda q: min(255, q * 3)))
    lay.alpha_composite(gl.resize(ln.size, Image.BILINEAR))
    lay.alpha_composite(ln)
    if reflect > 0.01:
        rf = lay.crop((0, 0, W, sc.spec_h)).transpose(Image.FLIP_TOP_BOTTOM)
        lay.alpha_composite(scale_alpha(rf, 0.3 * reflect), (0, sc.spec_h))
    frame.alpha_composite(lay, (0, int(y0 - sc.spec_h)))


def wk_reflection(sc, card, t, a):
    """Bóng bìa dưới nước: lật dọc, nhạt dần, gợn sóng ngang."""
    w, h = card.size
    rh = int(h * 0.48)
    rf = card.transpose(Image.FLIP_TOP_BOTTOM).crop((0, 0, w, rh))
    arr = np.asarray(rf, np.float32)
    yy = np.arange(rh, dtype=np.float32)
    shift = (np.sin(yy * 0.11 - t * 3.2) * (1.5 + yy / rh * 7 * sc.s)).astype(np.int32)
    idx = (np.arange(w)[None, :] + shift[:, None]) % w
    arr = arr[np.arange(rh)[:, None], idx]
    arr[..., :3] *= np.array([0.95, 0.88, 0.78], np.float32)
    arr[..., 3] *= (np.linspace(0.42, 0, rh, dtype=np.float32) ** 1.3)[:, None] * a
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA").filter(ImageFilter.GaussianBlur(1.2 * sc.s))


def wk_slices(sc, card, q, out_dir):
    """Bìa ghép từ các lát ngang trượt vào (q: 0..1). Trả về ảnh cùng cỡ bìa nhưng rộng hơn để chứa lát đang trượt."""
    w, h = card.size
    n = sc.n_slices
    ext = int(sc.W * 0.55)
    out = Image.new("RGBA", (w + 2 * ext, h), (0, 0, 0, 0))
    for i in range(n):
        y0, y1 = h * i // n, h * (i + 1) // n
        p = ease_out((q - sc.slice_d[i]) / 0.5)
        if p <= 0.001:
            continue
        sl = card.crop((0, y0, w, y1))
        side = 1 if i % 2 else -1
        off = (1 - p) * ext * side * out_dir
        for gk, ga in ((0.0, 1.0), (0.06, 0.35), (0.13, 0.15)) if p < 0.98 else ((0.0, 1.0),):
            gx = off + gk * ext * side * out_dir * (1 - p)
            out.alpha_composite(scale_alpha(sl, ga * min(1.0, p * 1.6)), (int(ext + gx), y0))
    return out, ext


def wk_burn(sc, im, p, t):
    """Chuyển cảnh: nhoè phóng to + dải nắng ấm quét ngang."""
    W, H = sc.W, sc.H
    if p < 0.02:
        return im
    w, h = W // 2, H // 2
    small = im.resize((w, h), Image.BILINEAR)
    acc = np.asarray(small, np.float32).copy()
    n = 1
    for sk in (1 + 0.04 * p, 1 + 0.08 * p, 1 + 0.12 * p):
        zw, zh = int(w * sk), int(h * sk)
        z = small.resize((zw, zh), Image.BILINEAR).crop(((zw - w) // 2, (zh - h) // 2, (zw - w) // 2 + w, (zh - h) // 2 + h))
        acc += np.asarray(z, np.float32)
        n += 1
    acc /= n
    xx = np.arange(w, dtype=np.float32)
    pos = (t % 1.0)
    band = np.exp(-((xx - pos * w * 1.4 + 0.2 * w) / (w * 0.18)) ** 2) * 150 * p
    acc += band[None, :, None] * (np.array(sc.accent, np.float32) / 255)[None, None, :]
    out = Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    return Image.blend(im, out, min(1.0, p * 2))


def render_widekaraoke_frame(sc, k, bars, env, pulse):
    W, H, fps, s = sc.W, sc.H, sc.fps, sc.s
    cl_schedule(sc)
    t = k / fps
    b, e = float(pulse[k]), float(env[k])
    inten = intensity(sc, k)
    aux = getattr(sc, "aux", None) or {}
    hi = float(aux["highs"][k]) if aux else 0.5
    if not hasattr(sc, "wind"):  # gió thổi lá: cộng dồn theo phách để lá giạt mượt
        n = len(pulse)
        sec = np.asarray(aux.get("section", np.ones(n)), np.float32)[:n]
        sec = np.pad(sec, (0, max(0, n - len(sec))), mode="edge")
        sc.wind = np.cumsum((18 + 260 * np.asarray(pulse, np.float32) ** 1.5 * (0.3 + 0.7 * sec)) / fps) * s
    kk = min(k, len(sc.cl_lay) - 1)
    lay = int(sc.cl_lay[kk])
    k0 = getattr(sc, "k_first", 0)
    t_in = (k - k0) / fps
    intro = sc.intro_on and t_in < sc.intro_len
    t_out = (getattr(sc, "k_last", 10 ** 9) - 1 - k) / fps
    outro = sc.intro_on and t_out < sc.outro_len and not intro

    # mm: 0 = bìa giữa, 1 = bìa góc + lời (chuyển mượt 1 s sau mốc đổi bố cục)
    target = 1.0 if lay == 0 else 0.0
    sw = max([x for x in sc.cl_sw if x <= k] + [k0])
    since = (k - sw) / fps
    if sw > k0:
        prev = 1.0 if sc.cl_lay[sw - 1] == 0 else 0.0
        mm = prev + (target - prev) * ease_io(since / 1.0)
    else:
        mm = target
    reveal_q, slice_dir = None, 1
    credit_a = 1 - mm
    if intro:
        mm = target * ease_io((t_in - 3.6) / 1.2)
        reveal_q = (t_in - 0.3) / 1.3
        if sc.th["intro_reveal"] == "shatter":  # cảnh vỡ tua ngược, chậm hơn cho thấy rõ mảnh bay
            reveal_q = (t_in - 0.15) / 2.0
        credit_a = ease_io((t_in - 1.4) / 0.6) * (1 - mm)
    if outro:
        if target > 0:
            mm = ease_io((t_out - 2.9) / 1.1)
        reveal_q, slice_dir = min(1.0, (t_out - 0.4) / 1.2), -1
        if sc.th["intro_reveal"] == "shatter":
            reveal_q = min(1.0, (t_out - 0.3) / 1.9)
        credit_a = ease_io((3.0 - t_out) / 0.6) if target > 0 else 1.0
        credit_a *= ease_io((t_out - 0.2) / 0.5)

    # nền ảnh nhoè trôi chậm, sáng theo nhạc
    m = sc.margin
    ox = int(m + m * 0.85 * math.sin(2 * math.pi * t / 53))
    oy = int(m + m * 0.85 * math.sin(2 * math.pi * t / 67 + 0.9))
    box = (ox, oy, ox + W, oy + H)
    frame = Image.blend(sc.bg_dark.crop(box), sc.bg_bright.crop(box), min(1.0, 0.06 + 0.22 * e + 0.3 * b * inten))
    frame = frame.convert("RGBA")
    lift = 0.35 + 0.65 * min(1.0, 0.5 * e + 0.5 * b * inten)
    if hasattr(sc, "smoke"):  # khói lụa: 2 lớp trôi ngược chiều, đậm lên theo nhạc
        for i, sm in enumerate(sc.smoke):
            sg = 1 if i == 0 else -1
            ox2 = int(m + sg * m * 0.95 * math.sin(2 * math.pi * t / (41 + 12 * i) + i))
            oy2 = int(m + m * 0.8 * math.cos(2 * math.pi * t / (57 - 9 * i) + 2 * i))
            frame.alpha_composite(scale_alpha(sm.crop((ox2, oy2, ox2 + W, oy2 + H)),
                                              min(1.0, (0.55 + 0.45 * lift) * getattr(sc, "smoke_a", 1.0))))
    if hasattr(sc, "beams"):  # đèn sân khấu quét
        wk_neon_back(sc, frame, t, k, b, inten, lift)
    if hasattr(sc, "rays"):  # tia nắng: 2 lớp thay nhau, sáng theo trầm
        ra = 0.25 + 0.2 * math.sin(2 * math.pi * t / 23)
        rb = 0.5 - ra
        frame.alpha_composite(scale_alpha(sc.rays[0], min(1.0, ra * 2 * lift)))
        frame.alpha_composite(scale_alpha(sc.rays[1], min(1.0, rb * 2 * lift)))
    if hasattr(sc, "bokeh"):  # bokeh trôi lên chậm
        off = int((t * 14 * s) % H)
        frame.alpha_composite(scale_alpha(sc.bokeh.crop((0, H - off, W, 2 * H - off)), min(1.0, 0.55 + 0.45 * hi)))
    if hasattr(sc, "glints"):  # ánh lấp lánh nhấp nháy, rộ lên theo âm cao
        for gx, gy, gz, gf, gp in sc.glints:
            tw = max(0.0, math.sin(2 * math.pi * gf * t + gp)) ** 6 * (0.5 + 0.5 * min(1.0, hi * 1.3))
            if tw < 0.05:
                continue
            st = sc.star
            sz = max(4, int(st.width * gz * (0.6 + 0.4 * tw)))
            spr = scale_alpha(st.resize((sz, sz), Image.BILINEAR), tw)
            x, y = int(gx - sz / 2), int(gy - sz / 2)
            if 0 <= x <= W - sz and 0 <= y <= H - sz:
                frame.alpha_composite(spr, (x, y))

    def draw_leaves(front):
        M = int(140 * s)
        for lf in sc.leaves:
            if lf["front"] != front:
                continue
            y = (lf["y"] + lf["vy"] * t) % (H + 2 * M) - M
            x = (lf["x"] + lf["amp"] * math.sin(2 * math.pi * lf["fs"] * t + lf["ph"]) + sc.wind[k] * lf["z"]) % (W + 2 * M) - M
            spr = lf["spr"]
            fl = abs(math.cos(2 * math.pi * lf["ff"] * t + lf["ph"]))
            sw_ = max(2, int(spr.width * (0.25 + 0.75 * fl)))
            img = spr.resize((sw_, spr.height), Image.BILINEAR)
            img = img.rotate(lf["a0"] + lf["spin"] * t + 25 * math.sin(2 * math.pi * lf["fs"] * t + lf["ph"]),
                             resample=Image.BILINEAR, expand=True)
            px, py = int(x - img.width / 2), int(y - img.height / 2)
            if px < -img.width or py < -img.height or px > W or py > H:
                continue
            frame.alpha_composite(scale_alpha(img, lf["alpha"]), dest=(max(0, px), max(0, py)),
                                  source=(max(0, -px), max(0, -py)))

    draw_leaves(False)
    if hasattr(sc, "sparks"):
        wk_neon_sparks(sc, frame, t, k, False, hi)

    # vị trí / cỡ bìa theo mm
    cw = sc.cw_c + (sc.cw_w - sc.cw_c) * mm
    cx = sc.pos_c[0] + (sc.pos_w[0] - sc.pos_c[0]) * mm
    cy = sc.pos_c[1] + (sc.pos_w[1] - sc.pos_c[1]) * mm
    bump = 1 + 0.022 * b * inten * (1 - 0.6 * mm)
    cw *= bump
    chh = cw * 9 / 16
    dxs, dys = shake_xy(t, 4 * s * b * inten * (1 - mm))
    cx, cy = cx + dxs, cy + dys
    # sóng nhạc: chân trời ngang mép dưới bìa (giữa) → sát đáy (có lời)
    y_h = (cy + chh / 2) * (1 - mm) + (H - 34 * s) * mm
    amp = (150 * s * (1 - mm) + 100 * s * mm) * (0.6 + 0.4 * inten)
    if not (intro and t_in < 0.8):
        sp_a = ease_io((t_in - 0.8) / 0.8) if intro else 1.0
        if outro:
            sp_a *= ease_io((t_out - 0.3) / 0.8)
        hl, hr = (cx - cw / 2 + 6 * s, cx + cw / 2 - 6 * s) if mm < 0.5 else (0, 0)  # bìa góc thì sóng chạy hết bề ngang
        if sc.th["spectrum"] == "wave-bars":  # giữa: ngang tâm bìa; có lời: sát đáy
            yc = cy * (1 - mm) + (H - 70 * s) * mm
            amp2 = (120 * s * (1 - mm) + 48 * s * mm) * (0.6 + 0.4 * inten)
            wk_wavebars(sc, frame, bars[k], yc, amp2, hl - 14 * s, hr + 14 * s, sp_a)
        elif sc.th["spectrum"] == "neon-line":
            yc = cy * (1 - mm) + (H - 70 * s) * mm
            amp2 = (130 * s * (1 - mm) + 50 * s * mm) * (0.6 + 0.4 * inten)
            wk_neonline(sc, frame, bars, k, yc, amp2, hl - 14 * s, hr + 14 * s, sp_a)
        else:
            wk_spectrum(sc, frame, bars[k], y_h, amp, hl, hr, sp_a, 1 - mm)
    if mm > 0.01:
        frame.alpha_composite(scale_alpha(sc.scrim, mm))

    # bìa
    if abs(cw - sc.cw_c) < 1:
        card = sc.card_big
    elif abs(cw - sc.cw_w) < 1:
        card = sc.card_small
    else:
        src = sc.card_big if cw > sc.cw_w * 1.4 else sc.card_small
        card = src.resize((int(cw), int(chh)), Image.BILINEAR)
    if reveal_q is not None and reveal_q < 1.0 and hasattr(sc, "shards"):
        if reveal_q > 0:  # ghép lại từ mảnh gương (intro) / vỡ ra (outro)
            wk_shatter(sc, frame, cx, cy, reveal_q, card.width / sc.card_big.width)
    elif reveal_q is not None and reveal_q < 1.0:
        if reveal_q > 0:
            sl, ext = wk_slices(sc, card, reveal_q, slice_dir)
            px = int(cx - card.width / 2 - ext)
            frame.alpha_composite(sl.crop((max(0, -px), 0, min(sl.width, W - px), sl.height)),
                                  (max(0, px), int(cy - card.height / 2)))
    else:
        ga = 1.0
        if abs(cw - sc.cw_c) > 1:
            gsz = (int(sc.card_glow.width * cw / sc.cw_c), int(sc.card_glow.height * cw / sc.cw_c))
            glow = sc.card_glow.resize(gsz, Image.BILINEAR)
        else:
            glow = sc.card_glow
        frame.alpha_composite(scale_alpha(glow, ga * (0.75 + 0.25 * b)), (int(cx - glow.width / 2), int(cy - glow.height / 2)))
        if mm < 0.99:
            rf = wk_reflection(sc, card, t, (1 - mm))
            frame.alpha_composite(rf, (int(cx - card.width / 2), int(cy + card.height / 2 + 6 * s)))
        per = (t % 9.0) / 1.3  # mỗi 9 s một vệt sáng lướt chéo qua bìa (bố cục giữa)
        if sc.th["shine"] == "glint":
            per = 2.0  # kiểu này dùng ánh lấp lánh ở góc bìa (vẽ sau)
        if per < 1 and mm < 0.3:
            if not hasattr(sc, "shine"):
                sc.shine = sweep_streak(sc.card_big.height)
            st = sc.shine
            sx = int(-st.width + (st.width + card.width) * ease_io(per) * 1.0)
            sh_ = Image.new("RGBA", card.size, (0, 0, 0, 0))
            sh_.alpha_composite(st.resize((st.width, card.height)) if st.height != card.height else st,
                                dest=(max(0, sx), 0), source=(max(0, -sx), 0))
            sh_.putalpha(ImageChops.multiply(sh_.getchannel("A"), card.getchannel("A")))
            card = card.copy()
            card.alpha_composite(sh_)
        yaw = 3.5 * math.sin(2 * math.pi * t / 11) * (1 - mm)
        pitch = 1.8 * math.sin(2 * math.pi * t / 13 + 0.7) * (1 - mm)
        img, (ccx, ccy) = tilt(card, yaw, pitch)
        frame.alpha_composite(img, (int(cx - ccx), int(cy - ccy)))
        if sc.th["shine"] == "glint" and mm < 0.5:  # lấp lánh ở mép bìa, lần lượt
            for gi, (fx2, fy2) in enumerate(((0.06, 0.08), (0.94, 0.9), (0.62, 0.03), (0.02, 0.7))):
                ph = ((t + gi * 1.7) % 6.0) / 0.9
                if ph < 1:
                    tw = math.sin(math.pi * ph)
                    sz = max(4, int(sc.star.width * 1.6 * (0.5 + 0.5 * tw)))
                    spr = scale_alpha(sc.star.resize((sz, sz), Image.BILINEAR).rotate(ph * 60), tw)
                    x = int(cx - card.width / 2 + fx2 * card.width - sz / 2)
                    y = int(cy - card.height / 2 + fy2 * card.height - sz / 2)
                    if 0 <= x <= W - sz and 0 <= y <= H - sz:
                        frame.alpha_composite(spr, (x, y))

    # dòng ca sĩ · edit (bố cục giữa), thu khoảng cách chữ ở intro
    if credit_a > 0.01 and sc.credit_text:
        if intro and t_in < 2.6:
            u = ease_out((t_in - 1.4) / 1.2)
            tile = wk_track(sc.credit_text, sc.credit_font, (7 + 26 * (1 - u)) * s, (255, 240, 220), sc.accent, 5 * s)
        else:
            tile = sc.credit_tile
        frame.alpha_composite(scale_alpha(tile, credit_a), (int(W / 2 - tile.width / 2), sc.credit_y))

    # chữ cạnh bìa góc + lời karaoke
    if mm > 0.5 and sc.has_lyrics or (mm > 0.5 and sc.text_els):
        if intro:
            T0 = k0 / fps + 4.4
        elif sw > k0 and lay == 0:
            T0 = sw / fps + 0.85
        else:
            T0 = k0 / fps
        text_a = 1.0
        if outro and target > 0:
            text_a = ease_io((t_out - 3.6) / 0.4)
        if lay == 1:  # đang rời bố cục có lời
            text_a = min(text_a, 1 - ease_io(since / 0.35))
        for i, (tile, x, y) in enumerate(sc.text_els):
            ee = ease_out((t - T0 - 0.08 * i) / 0.4) * text_a
            if ee > 0.01:
                frame.alpha_composite(blur_in(tile, ee, s), (int(x + (1 - ee) * 30 * s), int(y)))
        if len(sc.kl) and text_a > 0.01:
            lead = sc.lyric_lead
            start_eff = sc.kl_t - lead
            cur = int(np.searchsorted(start_eff, t, side="right")) - 1
            if cur >= 0:
                scroll = cur - 1 + ease_io((t - start_eff[cur]) / 0.4)
            else:
                scroll = -1.0
            la = ease_out((t - T0) / 0.4) * text_a
            for j in range(max(0, cur - 2), min(len(sc.kl), cur + 3)):
                txt, tr, end = sc.kl[j]
                sl = j - scroll
                if sl < -1.6 or sl > 1.6:
                    continue
                a = la * max(0.0, 1 - 0.4 * min(1.0, abs(sl)) - max(0.0, abs(sl) - 1) * 0.6 / 0.6)
                if j > cur:  # câu kế: chỉ hiện trước 2.5 s
                    a *= ease_io((2.5 - (tr - lead - t)) / 0.5)
                elif t > end + 0.35:  # câu đã hát xong mà chưa có câu mới (nghỉ): mờ dần
                    a *= 1 - ease_io((t - end - 0.35) / 0.6) * (0.85 if j == cur else 1.0)
                if a < 0.01:
                    continue
                big = abs(sl) < 0.5
                dim, lit, ox, oy, tw = wk_line_tiles(sc, txt.upper(), True)
                zoom = 1 - 0.3 * min(1.0, abs(sl))
                nw = len(txt.split())
                dur = max(0.6, min(end - tr - 0.12, 0.45 * nw + 0.4))
                f = 1.0 if j < cur else min(1.0, max(0.0, (t - tr) / dur)) if j == cur else 0.0
                if j == cur and sc.kl_w[j]:  # có mốc từng chữ: tô bám theo giọng
                    if not hasattr(sc, "fill_font"):
                        sc.fill_font = font(sc.lyr_font[0], sc.lyr_font[1], 700)
                    wf = word_fill(sc.kl_w[j], txt.upper(), t + sc.fill_lead, sc.fill_font)
                    if wf is not None:
                        f = wf
                tile = dim.copy()
                if f > 0:
                    fx_ = int(-ox + tw * f)
                    msk = np.zeros(tile.width, np.float32)
                    feather = int(28 * s)
                    msk[:max(0, fx_ - feather)] = 1
                    if feather:
                        x0 = max(0, fx_ - feather)
                        x1 = min(tile.width, fx_ + feather)
                        msk[x0:x1] = np.linspace(1, 0, x1 - x0) if x1 > x0 else msk[x0:x1]
                    if f >= 1:
                        msk[:] = 1
                    mk = Image.fromarray(np.repeat((msk * 255).astype(np.uint8)[None, :], tile.height, 0), "L")
                    l2 = lit.copy()
                    l2.putalpha(ImageChops.multiply(lit.getchannel("A"), mk))
                    tile.alpha_composite(l2)
                if zoom < 0.999:
                    tile = tile.resize((max(1, int(tile.width * zoom)), max(1, int(tile.height * zoom))), Image.BILINEAR)
                tile = scale_alpha(tile, min(1.0, a))
                y = sc.lyr_y + sl * sc.lyr_slot
                frame.alpha_composite(tile, (int(W / 2 - tile.width / 2), int(y - tile.height / 2)))

    draw_leaves(True)
    if hasattr(sc, "sparks"):
        wk_neon_sparks(sc, frame, t, k, True, hi)
    im = frame.convert("RGB")
    # chuyển cảnh quanh mốc đổi bố cục
    if sw > k0 and since < 0.9 and not intro:
        p = math.sin(math.pi * since / 0.9)
        if hasattr(sc, "cracks"):  # vết nứt gương loé lên rồi tan, kèm tách màu nhẹ
            cr = sc.cracks[sc.cl_sw.index(sw) % len(sc.cracks)] if sw in sc.cl_sw else sc.cracks[0]
            fr2 = im.convert("RGBA")
            fr2.alpha_composite(scale_alpha(cr, min(1.0, p * 0.95)))
            im = fr2.convert("RGB")
            dpx = int(10 * s * p)
            if dpx:
                r_, g_, b_ = im.split()
                im = Image.merge("RGB", (ImageChops.offset(r_, dpx, 0), g_, ImageChops.offset(b_, -dpx, 0)))
            if p > 0.6:
                im = Image.blend(im, Image.new("RGB", (W, H), (255, 235, 240)), 0.1 * ((p - 0.6) / 0.4) ** 2)
        else:
            im = wk_burn(sc, im, p * 0.8, since / 0.9)
    return im


# =====================================================================
# chuyển động mượt + hậu kỳ dùng chung cho mọi kiểu
# =====================================================================
FX_DEFAULT = {"bloom": 0.35, "rgb_split": 4, "leaks": 0.35, "flash": 0.55, "vignette": 0.35, "grain": 0.0,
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
          "center-card": (build_card_scene, render_card_frame),
          "card-lyrics": (build_cardlyrics_scene, render_cardlyrics_frame),
          "wide-karaoke": (build_widekaraoke_scene, render_widekaraoke_frame)}
# mặc định hậu kỳ riêng từng kiểu (config "fx" vẫn ghi đè được)
STYLE_FX = {"card-lyrics": {"intro": 0.3, "outro": 0.8, "flash": 0.3, "leaks": 0.25},
            "wide-karaoke": {"intro": 0.3, "outro": 0.8, "flash": 0.25, "leaks": 0.4, "rgb_split": 2,
                             "vignette": 0.45}}


def build_scene(cfg, W, H, fps, n_frames):
    style = cfg.get("style", "red-lyrics")
    if style not in STYLES:
        raise SystemExit(f"Không có kiểu '{style}'. Chọn một trong: {', '.join(STYLES)}")
    sc = STYLES[style][0](cfg, W, H, fps, n_frames)
    fxc = dict(STYLE_FX.get(style, {}))
    if style == "card-lyrics":  # giao diện có thể tự đặt hậu kỳ riêng
        fxc.update(CL_THEMES.get(cfg.get("theme", "gold"), {}).get("fx", {}))
    fxc.update(cfg.get("fx", {}))
    build_fx(sc, dict(cfg, fx=fxc), getattr(sc, "accent", (255, 150, 120)))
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
            if key == "background" and not os.path.exists(os.path.join(base, cfg[key])):
                continue  # tên nền dựng sẵn (vd. "silk-night"), không phải file ảnh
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
