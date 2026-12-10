"""Flat 2D animated horror short, drawn entirely in code with cairo.

Requires build/segments.json, build/voice.wav, build/subs.ass (made by tts.py).
python anim.py preview 3.0 15.2 ...   -> build/preview.jpg contact sheet of those times
python anim.py render                 -> video_hoathinh.mp4 (voice + subtitles + ambience)
Env: FONT (font family with Vietnamese glyphs), WORKERS (parallel render processes), OUT (output file).
"""
import cairo, math, json, os, sys, subprocess
import numpy as np

W, H, FPS = 1920, 1080, 30
TAU = math.tau
FONT = os.environ.get("FONT") or ("Segoe UI" if sys.platform == "win32" else "Noto Sans")

# ---------- palette ----------
SKY_T = (0.04, 0.05, 0.08); SKY_B = (0.14, 0.16, 0.20)
ROAD = (0.15, 0.16, 0.18); GROUND = (0.06, 0.065, 0.075)
LAMP = (1.0, 0.80, 0.45); ORANGE = (1.0, 0.55, 0.15); BLUE = (0.35, 0.65, 1.0)
PALE = (0.83, 0.82, 0.76); HAIR = (0.06, 0.06, 0.07); PANTS = (0.10, 0.11, 0.14)
JACKET = (0.20, 0.25, 0.32); HELMET = (0.11, 0.13, 0.17); SKIN = (0.86, 0.72, 0.60)
WHITE = (0.93, 0.93, 0.92); GRAY = (0.55, 0.57, 0.62); DARK = (0.03, 0.03, 0.04)

# ---------- helpers ----------
def cl(x, a=0.0, b=1.0): return max(a, min(b, x))
def ease(x): x = cl(x); return x * x * (3 - 2 * x)
def lerp(a, b, t): return a + (b - a) * t
def lerpc(a, b, t): return tuple(lerp(x, y, t) for x, y in zip(a, b))
def mul(c, k): return tuple(v * k for v in c)
def noise(t, s=0.0): return 0.5 * math.sin(t * 1.7 + s) + 0.3 * math.sin(t * 3.1 + s * 2.3) + 0.2 * math.sin(t * 7.3 + s * 0.7)
def hsh(i, s=0): x = math.sin(i * 127.1 + s * 311.7) * 43758.5453; return x - math.floor(x)

def src(c, rgb, a=1.0): c.set_source_rgba(rgb[0], rgb[1], rgb[2], a)
def rect(c, x, y, w, h, rgb, a=1.0): c.rectangle(x, y, w, h); src(c, rgb, a); c.fill()
def circ(c, x, y, r, rgb, a=1.0): c.new_sub_path(); c.arc(x, y, max(r, 0.1), 0, TAU); src(c, rgb, a); c.fill()
def ellpath(c, x, y, rx, ry):
    c.save(); c.translate(x, y); c.scale(max(rx, 0.1), max(ry, 0.1)); c.new_sub_path(); c.arc(0, 0, 1, 0, TAU); c.restore()
def ell(c, x, y, rx, ry, rgb, a=1.0): ellpath(c, x, y, rx, ry); src(c, rgb, a); c.fill()
def poly(c, pts, rgb, a=1.0):
    c.move_to(*pts[0])
    for p in pts[1:]: c.line_to(*p)
    c.close_path(); src(c, rgb, a); c.fill()
def line(c, pts, rgb, w, a=1.0, cap=cairo.LINE_CAP_ROUND):
    c.move_to(*pts[0])
    for p in pts[1:]: c.line_to(*p)
    c.set_line_width(w); c.set_line_cap(cap); c.set_line_join(cairo.LINE_JOIN_ROUND); src(c, rgb, a); c.stroke()
def rrpath(c, x, y, w, h, r):
    r = min(r, w / 2, h / 2); c.new_sub_path()
    c.arc(x + w - r, y + r, r, -TAU / 4, 0); c.arc(x + w - r, y + h - r, r, 0, TAU / 4)
    c.arc(x + r, y + h - r, r, TAU / 4, TAU / 2); c.arc(x + r, y + r, r, TAU / 2, TAU * 3 / 4); c.close_path()
def rr(c, x, y, w, h, r, rgb, a=1.0): rrpath(c, x, y, w, h, r); src(c, rgb, a); c.fill()
def glow(c, x, y, r, rgb, a):
    if r <= 0 or a <= 0: return
    g = cairo.RadialGradient(x, y, 0, x, y, r)
    g.add_color_stop_rgba(0, *rgb, a); g.add_color_stop_rgba(0.4, *rgb, a * 0.35); g.add_color_stop_rgba(1, *rgb, 0)
    c.set_source(g); c.new_sub_path(); c.arc(x, y, r, 0, TAU); c.fill()
def vgrad(c, y0, y1, top, bot, x=0, w=W, a0=1.0, a1=1.0):
    g = cairo.LinearGradient(0, y0, 0, y1); g.add_color_stop_rgba(0, *top, a0); g.add_color_stop_rgba(1, *bot, a1)
    c.rectangle(x, y0, w, y1 - y0); c.set_source(g); c.fill()
def text(c, s, x, y, size, rgb, a=1.0, bold=False, align="left", italic=False):
    c.select_font_face(FONT, cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL,
                       cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(size); e = c.text_extents(s)
    if align == "center": x -= e.x_advance / 2
    elif align == "right": x -= e.x_advance
    c.move_to(x, y); src(c, rgb, a); c.show_text(s)
def star(c, x, y, r, rgb, a=1.0):
    pts = []
    for k in range(10):
        ang = -TAU / 4 + k * TAU / 10; rad = r if k % 2 == 0 else r * 0.45
        pts.append((x + rad * math.cos(ang), y + rad * math.sin(ang)))
    poly(c, pts, rgb, a)
def with_alpha(c, a, fn):
    c.push_group(); fn(); c.pop_group_to_source(); c.paint_with_alpha(cl(a))

# ================= SCENES =================
# Bảng màu bổ sung cho bản chi tiết
MOON = (0.93, 0.93, 0.86); FOG = (0.55, 0.62, 0.70); WINDOW = (1.0, 0.72, 0.36)
AOBABA = (0.86, 0.85, 0.79); AOSHADE = (0.64, 0.66, 0.66); GSKIN = (0.80, 0.84, 0.85)
TREE_FAR = (0.075, 0.09, 0.115); TREE_MID = (0.045, 0.055, 0.07); TREE_NEAR = (0.02, 0.025, 0.032)
SKIN_SH = (0.70, 0.55, 0.46); IRIS = (0.30, 0.20, 0.12); LIP = (0.66, 0.42, 0.38)

# ---------- môi trường dùng chung ----------
def sky(c, y1, t, moon=None, top=SKY_T, bot=SKY_B, stars=70, x0=0, w=W, clouds=True):
    vgrad(c, -200, y1, top, bot, x=x0, w=w)
    for i in range(stars):
        sx = x0 + hsh(i, 11) * w; sy = -100 + hsh(i, 12) * (y1 * 0.8 + 100)
        tw = 0.5 + 0.5 * math.sin(t * (1 + hsh(i, 13) * 3) + i)
        circ(c, sx, sy, 0.8 + 1.7 * hsh(i, 14), WHITE, (0.2 + 0.5 * tw) * cl(1 - sy / y1))
    if moon:
        mx, my, mr = moon
        glow(c, mx, my, mr * 8, (0.55, 0.65, 0.85), 0.16)
        glow(c, mx, my, mr * 2.4, (0.9, 0.92, 0.85), 0.35)
        circ(c, mx, my, mr, MOON)
        for dx, dy, r in [(-0.3, -0.2, 0.22), (0.25, 0.15, 0.16), (0.05, 0.42, 0.12), (0.38, -0.33, 0.09), (-0.4, 0.3, 0.1)]:
            circ(c, mx + dx * mr, my + dy * mr, r * mr, (0.80, 0.81, 0.76), 0.65)
        if clouds:
            for k in range(3):
                cx = mx - 520 + ((t * 14 * (1 + 0.3 * k) + k * 340) % 1040)
                cy = my + (k - 1) * mr * 0.8
                ell(c, cx, cy, mr * 2.8, mr * 0.20, (0.17, 0.19, 0.25), 0.75)
                ell(c, cx + mr * 0.6, cy - mr * 0.12, mr * 1.5, mr * 0.16, (0.20, 0.22, 0.28), 0.6)

def fog(c, y, t, a=0.06, spd=20, spread=80, n=5, col=FOG):
    for k in range(n):
        x = (hsh(k, y) * 2700 + t * spd * (1 + 0.35 * k)) % 2700 - 400
        ell(c, x, y + (hsh(k, y + 1) - 0.5) * spread, 480 + 260 * hsh(k, y + 2), 50 + 40 * hsh(k, y + 3), col, a)

def tree_round(c, x, y, h, col, seed):
    rect(c, x - h * 0.03, y - h * 0.55, h * 0.06, h * 0.55, col)
    for k in range(7):
        circ(c, x + (hsh(k, seed + 1) - 0.5) * h * 0.6, y - h * 0.6 - hsh(k, seed + 2) * h * 0.38, h * (0.15 + 0.12 * hsh(k, seed)), col)

def bamboo(c, x, y, h, col, t, seed):
    src(c, col)
    for k in range(7):
        lean = (hsh(k, seed) - 0.5) * 0.9 + 0.04 * math.sin(t * 0.9 + k + seed)
        L = h * (0.75 + 0.35 * hsh(k, seed + 1))
        tx, ty = x + math.sin(lean) * L, y - math.cos(lean) * L
        bx = x + (k - 3) * h * 0.012
        c.move_to(bx, y); c.curve_to(bx, y - L * 0.5, tx - (tx - bx) * 0.25, ty + L * 0.25, tx, ty)
        c.set_line_width(max(1.2, h * 0.016)); src(c, col); c.stroke()
        for j in range(6):
            u = 0.45 + j * 0.1
            px = bx + (tx - bx) * u ** 1.6; py = y + (ty - y) * u
            sd = 1 if j % 2 else -1
            c.move_to(px, py); c.curve_to(px + sd * h * 0.04, py - h * 0.02, px + sd * h * 0.09, py + h * 0.01, px + sd * h * 0.12, py + h * 0.05)
            c.curve_to(px + sd * h * 0.07, py + h * 0.02, px + sd * h * 0.03, py + h * 0.02, px, py)
            src(c, col); c.fill()

def palm(c, x, y, h, col, t, seed):
    lean = (hsh(seed, 3) - 0.5) * 0.35
    tx, ty = x + h * lean, y - h
    c.move_to(x - h * 0.012, y); c.curve_to(x, y - h * 0.5, tx, ty + h * 0.4, tx, ty)
    c.set_line_width(max(1.5, h * 0.028)); src(c, col); c.stroke()
    for k in range(8):
        a = -math.pi / 2 + (k - 3.5) * 0.48 + 0.06 * math.sin(t * 1.3 + k + seed)
        L = h * 0.38
        ex = tx + math.cos(a) * L; ey = ty + math.sin(a) * L * 0.5 + L * 0.45 * abs(k - 3.5) / 3.5
        c.move_to(tx, ty); c.curve_to(tx + math.cos(a) * L * 0.5, ty + math.sin(a) * L * 0.5 - L * 0.15, ex, ey - L * 0.1, ex, ey + L * 0.12)
        c.curve_to(ex - math.cos(a) * L * 0.2, ey, tx + math.cos(a) * L * 0.3, ty + math.sin(a) * L * 0.3, tx, ty + 2)
        src(c, col); c.fill()

def house(c, x, y, w, h, col, t, seed, lit=True):
    rect(c, x, y - h, w, h, col)
    poly(c, [(x - w * 0.14, y - h + 2), (x + w * 0.5, y - h - h * 0.62), (x + w * 1.14, y - h + 2)], col)
    if lit and hsh(seed, 1) > 0.35:
        fl = 0.85 + 0.15 * noise(t * 3, seed)
        wx, wy, ww, wh = x + w * 0.22, y - h * 0.72, w * 0.24, h * 0.36
        glow(c, wx + ww / 2, wy + wh / 2, w * 0.7, WINDOW, 0.22 * fl)
        rect(c, wx, wy, ww, wh, mul(WINDOW, fl))
        rect(c, wx + ww / 2 - 1, wy, 2, wh, col)

def scenery_layer(c, base, off, scale, col, t, seed, spacing, houses=False):
    P = W + 900
    n = int(P / spacing) + 1
    for i in range(n):
        x = (i * spacing + hsh(i, seed) * spacing * 0.6 - off) % P - 450
        k = hsh(i, seed + 7); h = scale * (0.75 + 0.5 * hsh(i, seed + 3))
        if houses and k < 0.3:
            house(c, x, base, h * 0.6, h * 0.35, col, t, i + seed)
        elif k < 0.6: bamboo(c, x, base, h, col, t, i + seed)
        elif k < 0.82: palm(c, x, base, h * 1.1, col, t, i + seed)
        else: tree_round(c, x, base, h * 0.9, col, i + seed)
    rect(c, -50, base - 2, W + 100, 400, col)

def grass(c, y0, y1, t, col, n=60, seed=0, h=40, off=0.0):
    for i in range(n):
        x = (hsh(i, seed) * (W + 200) - off) % (W + 200) - 100
        y = y0 + hsh(i, seed + 1) * (y1 - y0)
        hh = h * (0.5 + hsh(i, seed + 2)) * (0.6 + 0.4 * (y - y0) / max(1, y1 - y0))
        for j in range(3):
            sw = 0.25 * math.sin(t * 1.4 + i + j) * hh * 0.3
            line(c, [(x + j * 5, y), (x + j * 5 + (j - 1) * hh * 0.25 + sw, y - hh)], col, 2.5)

# ---------- nhân vật ----------
def draw_woman(c, x, y, s, t, aura=0.12, alpha=0.94):
    """Người đàn bà áo bà ba, đứng, cúi mặt. (x, y) = chỗ bàn chân. Cao ~300*s. Không có bóng dưới chân."""
    def body():
        c.save(); c.translate(x, y); c.scale(s, s)
        sw = 1.2 * math.sin(t * 0.9)
        glow(c, 0, -160, 230, (0.7, 0.85, 0.95), aura)
        # quần đen ống rộng
        poly(c, [(-28, -118), (28, -118), (33, -8), (5, -8), (0, -92), (-5, -8), (-33, -8)], PANTS)
        # bàn chân trần, nhợt
        ell(c, -19, -5, 13, 5, GSKIN); ell(c, 19, -5, 13, 5, GSKIN)
        # áo bà ba: thân + tà xẻ hai bên
        c.save(); c.translate(sw, 0)
        poly(c, [(-34, -252), (34, -252), (44, -104), (6, -100), (0, -122), (-6, -100), (-44, -104)], AOBABA)
        poly(c, [(8, -252), (34, -252), (44, -104), (8, -100)], AOSHADE, 0.55)
        line(c, [(-40, -150), (-46, -104)], (0.5, 0.5, 0.5), 2, 0.6)
        line(c, [(40, -150), (46, -104)], (0.5, 0.5, 0.5), 2, 0.6)
        for k in range(5): circ(c, 2, -236 + k * 24, 2.6, (0.45, 0.42, 0.38))
        # tay áo dài, buông thõng
        for sd in (-1, 1):
            poly(c, [(sd * 30, -250), (sd * 44, -246), (sd * 50, -140), (sd * 36, -136)], AOBABA if sd < 0 else mul(AOBABA, 0.85))
            ell(c, sd * 44, -128, 7, 12, GSKIN)
            for f in range(3): line(c, [(sd * (40 + f * 3), -120), (sd * (40 + f * 3), -106)], GSKIN, 3)
        # đầu cúi: thấy đỉnh đầu + tóc rủ che mặt, búi thấp sau gáy
        circ(c, 3, -270, 27, HAIR)
        circ(c, -17, -258, 14, HAIR)
        for k in range(7):
            hx = -12 + k * 6
            line(c, [(hx, -262), (hx + 2 + 1.5 * math.sin(t * 0.8 + k), -222 + 4 * hsh(k, 4))], HAIR, 5)
        line(c, [(-8, -292), (12, -296)], (0.25, 0.27, 0.32), 3, 0.6)  # ánh trăng trên tóc
        c.restore()
        c.restore()
    with_alpha(c, alpha, body)

def draw_bike(c, x, y, t, passenger=0.0, cold=0.0, spin=1.0, rider_look=0.0):
    c.save(); c.translate(x, y)
    bob = 3 * math.sin(t * 13)
    # chùm đèn pha
    g = cairo.LinearGradient(170, 0, 760, 0); g.add_color_stop_rgba(0, *LAMP, 0.26); g.add_color_stop_rgba(1, *LAMP, 0)
    c.move_to(175, -215 + bob); c.line_to(780, -110); c.line_to(780, -340); c.close_path(); c.set_source(g); c.fill()
    ell(c, 0, -2, 300, 14, DARK, 0.6)
    for wx in (-175, 175):
        circ(c, wx, -52, 54, (0.025, 0.025, 0.03))
        circ(c, wx, -52, 40, (0.06, 0.065, 0.075))
        circ(c, wx, -52, 32, (0.32, 0.34, 0.38))
        circ(c, wx, -52, 26, (0.08, 0.085, 0.1))
        for k in range(5):
            a = t * spin * 18 + k * TAU / 5
            line(c, [(wx + 6 * math.cos(a), -52 + 6 * math.sin(a)), (wx + 26 * math.cos(a + 0.25), -52 + 26 * math.sin(a + 0.25))], (0.4, 0.42, 0.46), 5)
        circ(c, wx, -52, 8, (0.5, 0.52, 0.56)); circ(c, wx, -52, 3, (0.1, 0.1, 0.1))
        c.new_sub_path(); c.arc(wx, -52, 47, -TAU * 0.45, -TAU * 0.3); c.set_line_width(2); src(c, (0.5, 0.55, 0.65), 0.4); c.stroke()
    c.translate(0, bob)
    body = (0.17, 0.20, 0.27); body_hi = (0.30, 0.34, 0.42)
    # chắn bùn sau, ống xả
    c.new_sub_path(); c.arc(-175, -52, 64, -TAU * 0.5, -TAU * 0.22); c.set_line_width(12); src(c, body); c.stroke()
    rr(c, -205, -62, 150, 16, 8, (0.35, 0.36, 0.38)); rr(c, -232, -64, 40, 20, 8, (0.22, 0.22, 0.24))
    # thân xe tay ga
    c.move_to(-262, -120); c.curve_to(-262, -175, -200, -178, -120, -170); c.line_to(-30, -150)
    c.curve_to(10, -140, 40, -110, 60, -86); c.line_to(-150, -86); c.curve_to(-220, -86, -262, -95, -262, -120)
    src(c, body); c.fill()
    line(c, [(-245, -150), (-130, -162), (-40, -146)], body_hi, 4, 0.8)
    poly(c, [(-70, -100), (110, -100), (112, -78), (-70, -78)], (0.09, 0.1, 0.13))
    # cổ xe + yếm
    poly(c, [(55, -84), (118, -84), (182, -250), (136, -264)], body)
    line(c, [(70, -100), (150, -250)], body_hi, 4, 0.7)
    c.new_sub_path(); c.arc(175, -52, 62, -TAU * 0.47, -TAU * 0.3); c.set_line_width(12); src(c, body); c.stroke()
    # đèn hậu, biển số
    rr(c, -268, -146, 14, 22, 3, (0.8, 0.1, 0.08)); glow(c, -262, -135, 50, (1, 0.1, 0.05), 0.5)
    rr(c, -258, -118, 34, 22, 3, (0.82, 0.82, 0.78))
    # đèn pha
    ell(c, 172, -218, 13, 17, (1, 0.96, 0.82)); glow(c, 172, -218, 70, LAMP, 0.65)
    # tay lái + gương
    line(c, [(150, -250), (102, -282)], (0.05, 0.05, 0.06), 12)
    line(c, [(128, -268), (140, -330)], (0.12, 0.12, 0.14), 4); ell(c, 142, -338, 13, 9, (0.18, 0.2, 0.25))
    # yên xe
    c.move_to(-215, -178); c.curve_to(-180, -196, -60, -196, -12, -180); c.line_to(-14, -168); c.line_to(-210, -166); c.close_path()
    src(c, (0.03, 0.03, 0.035)); c.fill()
    line(c, [(-200, -184), (-40, -188)], (0.2, 0.2, 0.22), 2, 0.6)
    # chỗ để chân
    rr(c, -150, -82, 50, 8, 3, (0.25, 0.26, 0.28))
    # ---- người ngồi sau (áo bà ba, cúi mặt, chân trần buông thõng không chạm gác chân)
    if passenger > 0:
        def pas():
            glow(c, -160, -270, 220, (0.75, 0.85, 0.95), 0.12)
            line(c, [(-150, -176), (-110, -168), (-112, -112)], PANTS, 30)
            ell(c, -112, -104, 9, 15, GSKIN)  # bàn chân trần lơ lửng
            hem = 6 * math.sin(t * 9)
            poly(c, [(-208, -330), (-132, -326), (-118, -178), (-150, -170), (-170, -150 + hem), (-232, -162 + hem), (-214, -186)], AOBABA)
            poly(c, [(-208, -330), (-180, -330), (-196, -186), (-232, -162 + hem), (-214, -186)], AOSHADE, 0.5)
            for k in range(4): circ(c, -150, -312 + k * 30, 3, (0.45, 0.42, 0.38))
            poly(c, [(-150, -318), (-120, -310), (-102, -222), (-118, -214)], mul(AOBABA, 0.9))
            ell(c, -108, -206, 9, 13, GSKIN)
            circ(c, -160, -356, 32, HAIR); circ(c, -194, -342, 16, HAIR)
            for k in range(6):
                hx = -150 + k * 6
                line(c, [(hx, -350), (hx + 4 + 1.5 * math.sin(t * 0.7 + k), -306 + 3 * hsh(k, 9))], HAIR, 5)
        with_alpha(c, passenger * 0.92, pas)
    # ---- người lái: Hùng
    if cold > 0: glow(c, -60, -260, 240, (0.55, 0.8, 1.0), 0.45 * cold)
    line(c, [(-62, -178), (38, -190), (46, -100)], PANTS, 36)
    rr(c, 26, -108, 60, 24, 10, (0.06, 0.06, 0.06)); rr(c, 26, -92, 64, 8, 4, (0.25, 0.25, 0.25))
    jacket = [(-114, -168), (-26, -168), (-10, -334), (-98, -344)]
    poly(c, jacket, JACKET)
    poly(c, [(-114, -168), (-80, -168), (-70, -340), (-98, -344)], mul(JACKET, 0.75))
    line(c, [(-102, -304), (-30, -194)], ORANGE, 9, 0.95, cairo.LINE_CAP_BUTT)
    line(c, [(-104, -296), (-32, -186)], (1, 0.85, 0.6), 2, 0.5, cairo.LINE_CAP_BUTT)
    rect(c, -114, -178, 90, 12, (0.12, 0.14, 0.18))
    if cold > 0:
        with_alpha(c, cold * 0.55, lambda: poly(c, jacket, (0.7, 0.88, 1.0)))
    line(c, [(-38, -318), (44, -266), (112, -264)], JACKET, 28)
    line(c, [(-30, -312), (40, -272)], mul(JACKET, 1.3), 4, 0.6)
    rr(c, 100, -280, 34, 30, 10, (0.06, 0.06, 0.07))  # găng tay
    rr(c, -70, -356, 54, 26, 8, mul(JACKET, 0.8))      # cổ áo
    hx, hy = -42 + 6 * rider_look, -394
    ell(c, hx + 26, hy + 42, 24, 17, SKIN); ell(c, hx + 22, hy + 50, 14, 8, SKIN_SH)
    circ(c, hx, hy, 54, HELMET)
    c.new_sub_path(); c.arc(hx, hy, 54, -TAU * 0.42, -TAU * 0.08); c.set_line_width(10); src(c, ORANGE); c.stroke()
    g = cairo.LinearGradient(hx + 15, hy - 30, hx + 60, hy + 20)
    g.add_color_stop_rgba(0, 0.45, 0.55, 0.7, 1); g.add_color_stop_rgba(1, 0.12, 0.15, 0.22, 1)
    c.move_to(hx + 16, hy - 26); c.line_to(hx + 56, hy - 14); c.line_to(hx + 60, hy + 18); c.line_to(hx + 20, hy + 16); c.close_path(); c.set_source(g); c.fill()
    line(c, [(hx + 26, hy - 18), (hx + 50, hy - 10)], WHITE, 3, 0.5)
    c.new_sub_path(); c.arc(hx - 8, hy - 8, 40, -TAU * 0.4, -TAU * 0.3); c.set_line_width(5); src(c, WHITE, 0.15); c.stroke()
    c.restore()

def ride_side(c, t, T, passenger=0.0, cold_from=None, speed=1.0, ptime=0.0):
    sky(c, 640, t, moon=(1520, 150, 44), top=(0.025, 0.035, 0.07), bot=(0.12, 0.14, 0.19))
    # núi xa, trôi rất chậm
    off = (t * 10 * speed) % W
    for base in (-off, W - off):
        c.move_to(base, 700)
        for x in range(0, W + 1, 30):
            X = x + off + base
            c.line_to(base + x, 560 - 50 * abs(math.sin(X * 0.002)) - 30 * math.sin(X * 0.0071))
        c.line_to(base + W, 700); c.close_path(); src(c, (0.08, 0.095, 0.125)); c.fill()
    fog(c, 600, t, 0.07, 30)
    scenery_layer(c, 700, t * 90 * speed, 190, TREE_FAR, t, 21, 120, houses=True)
    fog(c, 690, t, 0.06, 60)
    scenery_layer(c, 790, t * 330 * speed, 380, TREE_MID, t, 41, 230)
    sp = 760; off2 = (t * 560 * speed) % sp
    for i in range(-1, 4):
        x = i * sp - off2 + 260
        ell(c, x + 80, 860, 260, 28, LAMP, 0.10)
        g = cairo.LinearGradient(0, 330, 0, 850); g.add_color_stop_rgba(0, *LAMP, 0.12); g.add_color_stop_rgba(1, *LAMP, 0.0)
        c.move_to(x + 90, 330); c.line_to(x - 80, 850); c.line_to(x + 260, 850); c.close_path(); c.set_source(g); c.fill()
    vgrad(c, 780, 935, (0.15, 0.16, 0.18), (0.10, 0.11, 0.13))
    rect(c, 0, 780, W, 4, (0.25, 0.26, 0.28))
    off3 = (t * 950 * speed) % 170
    for i in range(-1, 13): rect(c, i * 170 - off3, 868, 80, 6, PALE, 0.5)
    rect(c, 0, 935, W, H - 935, GROUND)
    grass(c, 945, 1080, t, (0.06, 0.07, 0.065), 50, 5, 60, (t * 1500 * speed) % (W + 200))
    for i in range(-1, 4):
        x = i * sp - off2 + 260
        rect(c, x - 9, 320, 18, 470, (0.035, 0.04, 0.05)); rect(c, x - 3, 320, 4, 470, (0.1, 0.11, 0.13))
        line(c, [(x, 332), (x + 95, 322)], (0.035, 0.04, 0.05), 9)
        c.move_to(x + 70, 322); c.line_to(x + 120, 322); c.line_to(x + 112, 336); c.line_to(x + 78, 336); c.close_path(); src(c, (0.06, 0.06, 0.07)); c.fill()
        glow(c, x + 95, 336, 160, LAMP, 0.55); ell(c, x + 95, 336, 20, 6, (1, 0.93, 0.72))
        # dây điện võng giữa các cột
        c.move_to(x, 300); c.curve_to(x + 250, 360, x + 510, 360, x + sp, 300); c.set_line_width(2); src(c, (0.02, 0.02, 0.03)); c.stroke()
    cold = ease((t - cold_from) / 2.0) if cold_from is not None else 0.0
    draw_bike(c, 860, 885, t, passenger, cold, spin=speed)
    for i in range(8):
        y = 200 + hsh(i, 3) * 600; x = ((hsh(i, 5) * 2400) - t * 1600 * speed) % 2400 - 240
        line(c, [(x, y), (x + 160 + 120 * hsh(i, 7), y)], (0.7, 0.75, 0.8), 2, 0.09)
    if cold > 0:
        for k in range(4):
            p = ((t * 0.7 + k / 4) % 1)
            circ(c, 860 + 25 - p * 180, 885 - 330 + p * 10, 10 + p * 34, (0.8, 0.85, 0.9), 0.20 * (1 - p) * cold)
    # cây sát máy quay, lướt rất nhanh (tiền cảnh mờ)
    xx = (-(t * 2600 * speed) % 3400) + 2200
    if -400 < xx < W + 400:
        c.save(); rect(c, xx, 0, 70, H, (0.01, 0.012, 0.015), 0.9); c.restore()

HZ = 470
def road_forward(c, t, T, speed=1.0):
    sky(c, HZ + 10, t, moon=(1380, 150, 38), top=(0.02, 0.03, 0.06), bot=(0.13, 0.15, 0.20))
    c.move_to(0, HZ)
    for x in range(0, W + 41, 40):
        c.line_to(x, HZ - 10 - 14 * abs(math.sin(x * 0.011) + 0.6 * math.sin(x * 0.047)))
    c.line_to(W, HZ); c.close_path(); src(c, (0.065, 0.075, 0.095)); c.fill()
    for i in range(26):
        x = hsh(i, 31) * W; h = 40 + 50 * hsh(i, 32)
        if abs(x - 960) < 140: continue
        (bamboo if hsh(i, 33) < 0.6 else palm)(c, x, HZ + 4, h, TREE_FAR, t, i)
    vgrad(c, HZ, H, (0.07, 0.08, 0.085), (0.03, 0.035, 0.04))
    def P(d, side): s = 1 / d; return (960 + side * 1150 * s, HZ + 610 * s)
    poly(c, [P(400, -1), P(400, 1), P(0.55, 1), P(0.55, -1)], ROAD)
    for sd in (-0.96, 0.96):
        poly(c, [P(400, sd - .01), P(400, sd + .01), P(0.55, sd + .01), P(0.55, sd - .01)], PALE, 0.25)
    travel = t * speed * 7
    for k in range(60, -2, -1):
        d0 = k * 3 + 0.6 - (travel % 3); d1 = d0 + 1.3
        if d0 < 0.5: continue
        poly(c, [P(d0, -.013), P(d0, .013), P(d1, .013), P(d1, -.013)], PALE, 0.65)
    items = []
    for k in range(14):
        d = k * 5 + 0.6 - (travel % 5)
        if d > 0.55: items.append((d, "lamp", k))
        d2 = k * 5 + 3.1 - (travel % 5)
        if d2 > 0.55: items.append((d2, "tree", k))
    for d, kind, k in sorted(items, key=lambda z: -z[0]):
        s = 1 / d
        for sg in (-1, 1):
            if kind == "tree":
                bx, by = P(d, sg * (1.75 + 0.3 * hsh(k, sg + 5)))
                col = lerpc(TREE_NEAR, (0.07, 0.08, 0.1), cl(d / 40))
                (bamboo if hsh(k, sg + 9) < 0.65 else palm)(c, bx, by, 1150 * s, col, t, k * 3 + sg)
                continue
            bx, by = P(d, sg * 1.22)
            ph = 900 * s; top = by - ph
            px, py = P(d, sg * 0.72)
            ell(c, px, py, 330 * s, 55 * s, LAMP, 0.10)
            line(c, [(bx, by), (bx, top)], (0.04, 0.045, 0.05), max(1.5, 16 * s))
            ax = bx - sg * 190 * s
            line(c, [(bx, top + 12 * s), (ax, top)], (0.04, 0.045, 0.05), max(1.2, 10 * s))
            glow(c, ax, top + 14 * s, 230 * s, LAMP, 0.55)
            ell(c, ax, top + 10 * s, 26 * s, 9 * s, (1, 0.92, 0.7))
    g = cairo.LinearGradient(0, HZ - 120, 0, HZ + 160)
    g.add_color_stop_rgba(0, 0.4, 0.45, 0.5, 0); g.add_color_stop_rgba(0.45, 0.4, 0.45, 0.52, 0.30); g.add_color_stop_rgba(1, 0.4, 0.45, 0.5, 0)
    c.rectangle(0, HZ - 120, W, 280); c.set_source(g); c.fill()
    fog(c, HZ + 60, t, 0.07, 40 * speed)

def bulb(c, t, T):
    """Căn phòng cũ, bóng đèn có thiêu thân bay quanh; cuối cảnh đèn chập chờn rồi tắt, chỉ còn ánh trăng qua cửa sổ."""
    off_t = T - 1.5; tt = t - off_t
    on = 1.0
    if tt > 0: on = (1.0 if (int(tt * 18) % 3) else 0.15) if tt < 0.55 else 0.0
    dim = 0.16 + 0.84 * on
    z = 1 + 0.06 * ease(t / T)
    c.save(); c.translate(960, 540); c.scale(z, z); c.translate(-960, -540)
    vgrad(c, -60, 860, mul((0.20, 0.17, 0.14), dim), mul((0.10, 0.085, 0.07), dim), x=-100, w=W + 200)
    for k in range(-1, 26):  # vân tường vôi
        rect(c, k * 80 + 20 * hsh(k, 2), -60, 3, 920, mul((0.24, 0.21, 0.17), dim), 0.25)
    # cửa sổ: trăng + bụi tre ngoài kia
    wx, wy, ww, wh = 1300, 170, 380, 420
    c.save(); c.rectangle(wx, wy, ww, wh); c.clip()
    sky(c, wy + wh, t, moon=(wx + 250, wy + 110, 40), top=(0.05, 0.07, 0.13), bot=(0.16, 0.2, 0.28), stars=20, x0=wx, w=ww, clouds=False)
    bamboo(c, wx + 60, wy + wh + 10, 330, (0.02, 0.03, 0.04), t, 5)
    bamboo(c, wx + 330, wy + wh + 10, 260, (0.03, 0.04, 0.05), t, 9)
    c.restore()
    for (x, y, w, h) in [(wx - 14, wy - 14, ww + 28, 16), (wx - 14, wy + wh - 2, ww + 28, 18), (wx - 14, wy - 14, 16, wh + 30), (wx + ww - 2, wy - 14, 16, wh + 30)]:
        rect(c, x, y, w, h, mul((0.17, 0.11, 0.07), max(dim, 0.4)))
    for k in range(1, 6): rect(c, wx + k * ww / 6 - 3, wy, 6, wh, (0.05, 0.05, 0.06))
    # rèm bay nhẹ
    sw = 18 * math.sin(t * 1.1)
    c.move_to(wx - 40, wy - 30); c.line_to(wx + 70, wy - 30)
    c.curve_to(wx + 60 + sw, wy + 150, wx + 90 + sw, wy + 300, wx + 50 + sw * 1.4, wy + wh + 40)
    c.line_to(wx - 40, wy + wh + 40); c.close_path(); src(c, mul((0.42, 0.18, 0.12), max(dim, 0.35))); c.fill()
    # sàn gạch
    vgrad(c, 860, H + 60, mul((0.14, 0.09, 0.06), dim), mul((0.05, 0.035, 0.02), dim), x=-100, w=W + 200)
    rect(c, -100, 852, W + 200, 10, mul((0.22, 0.14, 0.08), dim))
    for k in range(-10, 11): line(c, [(960 + k * 60, 862), (960 + k * 260, H + 60)], mul((0.08, 0.05, 0.03), dim), 2)
    for k in range(4): line(c, [(-100, 900 + k * k * 22), (W + 100, 900 + k * k * 22)], mul((0.08, 0.05, 0.03), dim), 2)
    # ánh trăng in xuống sàn
    poly(c, [(1300, 870), (1680, 870), (1560, 1080), (1060, 1080)], (0.5, 0.6, 0.8), 0.06 + 0.06 * (1 - on))
    # bàn + ấm trà + ghế gỗ
    wood = mul((0.16, 0.09, 0.05), max(dim, 0.3))
    rect(c, 380, 690, 420, 22, wood); rect(c, 400, 712, 16, 160, wood); rect(c, 764, 712, 16, 160, wood)
    ell(c, 560, 664, 46, 30, mul((0.55, 0.52, 0.45), max(dim, 0.3))); ell(c, 560, 636, 18, 7, mul((0.4, 0.38, 0.33), max(dim, 0.3)))
    line(c, [(600, 660), (630, 640)], mul((0.55, 0.52, 0.45), max(dim, 0.3)), 8)
    for k in range(2): rr(c, 650 + k * 50, 668, 30, 22, 4, mul((0.6, 0.58, 0.52), max(dim, 0.3)))
    rect(c, 230, 620, 16, 250, wood); rect(c, 230, 760, 140, 14, wood); rect(c, 354, 760, 16, 110, wood)
    for k in range(4): rect(c, 238, 640 + k * 30, 6, 18, (0, 0, 0), 0.0)
    # bóng đèn đung đưa + thiêu thân
    swg = math.sin(t * 1.3) * 0.05
    bx, by = 960 + 450 * math.sin(swg), 450 * math.cos(swg)
    if on > 0.5:
        glow(c, bx, by + 30, 950, LAMP, 0.26); glow(c, bx, by + 30, 230, LAMP, 0.7)
        ell(c, bx, 870, 420, 40, LAMP, 0.10)
    line(c, [(960, -60), (bx, by - 30)], (0.05, 0.05, 0.05), 5)
    rr(c, bx - 22, by - 40, 44, 34, 6, (0.12, 0.12, 0.12))
    circ(c, bx, by + 22, 44, (1, 0.9, 0.65) if on > 0.5 else (0.22, 0.21, 0.2))
    if on > 0.5:
        circ(c, bx, by + 22, 20, (1, 1, 0.92))
        for k in range(4):
            a = t * (3 + k) + k * 1.7
            mx = bx + (90 + 30 * k) * math.cos(a); my = by + 20 + (60 + 20 * k) * math.sin(a * 1.3)
            fl = abs(math.sin(t * 40 + k))
            ell(c, mx - 6, my, 7, 3 + 4 * fl, (0.12, 0.1, 0.08)); ell(c, mx + 6, my, 7, 3 + 4 * fl, (0.12, 0.1, 0.08))
    c.restore()
    if on < 0.5:
        rect(c, 0, 0, W, H, DARK, 0.45)
        glow(c, 1490, 380, 420, (0.5, 0.6, 0.85), 0.10)

def bridge(c, t, T):
    """Cầu Bến Đò: trăng soi sông, con đò, lau sậy; người đàn bà đứng dưới cột đèn duy nhất còn sáng, không có bóng."""
    z = 1 + 0.25 * ease(t / T); fx, fy = 1190, 520
    c.save(); c.translate(fx, fy); c.scale(z, z); c.translate(-fx, -fy)
    sky(c, 560, t, moon=(520, 150, 46), top=(0.02, 0.03, 0.06), bot=(0.11, 0.13, 0.17), x0=-400, w=W + 800)
    scenery_layer(c, 560, 0, 120, TREE_FAR, t, 61, 95, houses=True)
    vgrad(c, 560, H + 300, (0.07, 0.09, 0.12), (0.02, 0.03, 0.04), x=-400, w=W + 800)
    # bóng trăng + bóng đèn dưới sông
    for k in range(24):
        y = 600 + k * 18; wob = 26 * math.sin(t * 1.4 + k * 0.9)
        line(c, [(520 - 50 + wob, y), (520 + 50 + wob, y)], MOON, 4, 0.22 * (1 - k / 24))
    for k in range(26):
        y = 720 + k * 16; wob = 30 * math.sin(t * 1.5 + k)
        line(c, [(1200 - 40 + wob, y), (1200 + 40 + wob, y)], LAMP, 4, 0.28 * (1 - k / 26))
    for k in range(22):
        y = 620 + hsh(k, 2) * 460; x = (hsh(k, 9) * 2400 + t * 25) % 2400 - 300
        line(c, [(x, y), (x + 120, y)], (0.5, 0.6, 0.7), 2, 0.10)
    # con đò neo, bập bềnh
    rk = 4 * math.sin(t * 1.2)
    c.save(); c.translate(250, 860 + rk); c.rotate(0.02 * math.sin(t * 1.2))
    c.move_to(-170, -20); c.curve_to(-120, 30, 120, 30, 170, -24); c.line_to(140, -6); c.curve_to(60, 6, -60, 6, -140, -4); c.close_path()
    src(c, (0.05, 0.045, 0.04)); c.fill()
    c.new_sub_path(); c.arc(0, -8, 60, TAU / 2, TAU); c.close_path(); src(c, (0.09, 0.08, 0.06)); c.fill()
    line(c, [(150, -20), (300, -120)], (0.06, 0.05, 0.04), 4)
    c.restore()
    line(c, [(400, 840), (420, 700)], (0.05, 0.05, 0.05), 6)
    # trụ cầu, mặt cầu, lan can
    for px in (300, 900, 1500):
        poly(c, [(px - 40, 690), (px + 40, 690), (px + 50, H + 300), (px - 50, H + 300)], (0.07, 0.075, 0.09))
        rect(c, px - 40, 690, 12, 500, (0.1, 0.105, 0.12))
    rect(c, -400, 640, W + 800, 56, (0.21, 0.22, 0.25)); rect(c, -400, 690, W + 800, 14, (0.1, 0.1, 0.12))
    rect(c, -400, 640, W + 800, 4, (0.32, 0.33, 0.36))
    # các cột đèn tắt dọc cầu
    for lx2 in (380, 780, 1700):
        rect(c, lx2 - 6, 290, 12, 352, (0.045, 0.05, 0.06)); line(c, [(lx2, 300), (lx2 - 80, 300)], (0.045, 0.05, 0.06), 8)
        ell(c, lx2 - 80, 306, 20, 7, (0.25, 0.25, 0.24))
    # cột đèn sáng + nón sáng (chớp tắt gần cuối)
    lx = 1290
    flick = 1.0 if not (T - 1.6 < t < T - 1.3 or T - 1.15 < t < T - 1.05) else 0.15
    g = cairo.LinearGradient(0, 270, 0, 650); g.add_color_stop_rgba(0, *LAMP, 0.34); g.add_color_stop_rgba(1, *LAMP, 0.05)
    c.save(); c.move_to(1200, 272); c.line_to(1050, 650); c.line_to(1340, 650); c.close_path(); c.clip(); c.set_source(g); c.paint_with_alpha(flick); c.restore()
    ell(c, 1195, 650, 155, 14, LAMP, 0.28 * flick)
    rect(c, lx - 7, 250, 14, 395, (0.04, 0.045, 0.05))
    line(c, [(lx, 262), (1200, 262)], (0.04, 0.045, 0.05), 9)
    glow(c, 1200, 272, 180, LAMP, 0.75 * flick); ell(c, 1200, 270, 26, 9, (1, 0.93, 0.72))
    for k in range(3):  # côn trùng quanh đèn
        a = t * (2.5 + k) + k * 2
        circ(c, 1200 + 40 * math.cos(a), 300 + 25 * math.sin(a * 1.4), 2.5, (0.9, 0.8, 0.6), 0.8 * flick)
    draw_woman(c, 1188, 644, 0.86, t)
    rect(c, -400, 590, W + 800, 7, (0.13, 0.135, 0.15))
    for x in range(-400, W + 400, 64): rect(c, x, 590, 6, 52, (0.13, 0.135, 0.15))
    c.restore()
    # lau sậy tiền cảnh + sương
    for k in range(4):
        x = (hsh(k, 4) * 2600 + t * (30 + 20 * k)) % 2600 - 400
        ell(c, x, 640 + k * 60, 520, 50, (0.6, 0.66, 0.72), 0.05)
    for i in range(46):
        x = -40 + i * 11 + 8 * hsh(i, 1) if i < 23 else W - 300 + (i - 23) * 13
        h = 220 + 200 * hsh(i, 2); sw = 10 * math.sin(t * 1.3 + i * 0.4)
        c.move_to(x, H + 10); c.curve_to(x, H - h * 0.5, x + sw, H - h * 0.8, x + sw * 1.5, H - h)
        c.set_line_width(4); src(c, (0.015, 0.02, 0.025)); c.stroke()
        if i % 3 == 0: ell(c, x + sw * 1.5, H - h - 10, 6, 22, (0.03, 0.035, 0.04))

def mirror(c, t, T):
    rect(c, 0, 0, W, H, (0.04, 0.05, 0.07))
    for i in range(22):
        y = 60 + hsh(i, 1) * 950; x = ((hsh(i, 2) * 2600) - t * 2200) % 2600 - 300
        line(c, [(x, y), (x + 260, y)], LAMP if i % 3 == 0 else (0.4, 0.5, 0.7), 5, 0.14)
    for i in range(8):
        x = ((i * 330) - t * 2600) % 2640 - 300; rect(c, x, 0, 26, H, (0.08, 0.09, 0.11), 0.6)
    line(c, [(1700, 1150), (1330, 720), (1220, 640)], (0.07, 0.07, 0.085), 46)
    line(c, [(1700, 1150), (1330, 720), (1220, 640)], (0.2, 0.21, 0.24), 6, 0.6)
    mx, my, rx, ry = 900, 470, 430, 300
    ell(c, mx + 10, my + 16, rx + 30, ry + 30, (0, 0, 0), 0.5)
    ell(c, mx, my, rx + 26, ry + 26, (0.03, 0.03, 0.035))
    c.save(); ellpath(c, mx, my, rx, ry); c.clip()
    c.save(); c.translate(mx - rx, my - ry); c.scale(2 * rx / W, 2 * ry / H); road_forward(c, t, T, speed=-1.4); c.restore()
    rr(c, 560, 640, 470, 120, 50, (0.02, 0.02, 0.025)); rr(c, 580, 646, 430, 18, 9, (0.2, 0.22, 0.26), 0.8)
    poly(c, [(1180, 330), (1340, 300), (1340, 800), (1150, 800)], JACKET)
    line(c, [(1210, 360), (1280, 700)], ORANGE, 10, 0.9, cairo.LINE_CAP_BUTT)
    pulse = ease((t - T * 0.45) / 1.0) * (0.6 + 0.4 * math.sin(t * 4))
    glow(c, 790, 600, 280, (0.6, 0.8, 1.0), 0.2 * pulse)
    # dấu tay nhợt mờ hiện trên yên trống
    with_alpha(c, 0.35 * pulse, lambda: [ell(c, 760 + k * 22, 652 - abs(k - 1.5) * 6, 9, 20, GSKIN) for k in range(4)])
    g = cairo.LinearGradient(mx - rx, my - ry, mx + rx, my + ry)
    g.add_color_stop_rgba(0.3, 1, 1, 1, 0); g.add_color_stop_rgba(0.42, 1, 1, 1, 0.08); g.add_color_stop_rgba(0.5, 1, 1, 1, 0)
    c.rectangle(0, 0, W, H); c.set_source(g); c.fill()
    rect(c, 0, 0, W, H, (0.3, 0.4, 0.6), 0.08)
    c.restore()
    ellpath(c, mx, my, rx + 12, ry + 12); c.set_line_width(6); src(c, (0.25, 0.26, 0.3)); c.stroke()
    ellpath(c, mx, my, rx + 24, ry + 24); c.set_line_width(3); src(c, (0.12, 0.13, 0.15)); c.stroke()
    poly(c, [(1250, 1080), (1420, 930), (1920, 930), (1920, 1080)], (0.05, 0.05, 0.06))
    rr(c, 1380, 880, 260, 110, 50, (0.08, 0.085, 0.1))
    rr(c, 1420, 850, 150, 100, 36, (0.06, 0.06, 0.07))  # găng tay trên tay lái
    for k in range(3): line(c, [(1440 + k * 40, 860), (1440 + k * 40, 940)], (0.1, 0.1, 0.12), 4)

# ---------- cận mặt ----------
def face_path(c, cx, cy):
    c.move_to(cx, cy - 235)
    c.curve_to(cx + 150, cy - 235, cx + 208, cy - 120, cx + 202, cy + 20)
    c.curve_to(cx + 196, cy + 150, cx + 118, cy + 252, cx, cy + 268)
    c.curve_to(cx - 118, cy + 252, cx - 196, cy + 150, cx - 202, cy + 20)
    c.curve_to(cx - 208, cy - 120, cx - 150, cy - 235, cx, cy - 235); c.close_path()

def hung_face(c, cx, cy, t, mode, look=0.0, cold=0.3):
    # vai + cổ áo khoác
    c.move_to(cx - 420, H + 40); c.curve_to(cx - 400, cy + 330, cx - 220, cy + 280, cx - 120, cy + 270)
    c.line_to(cx + 120, cy + 270); c.curve_to(cx + 220, cy + 280, cx + 400, cy + 330, cx + 420, H + 40); c.close_path()
    src(c, JACKET); c.fill()
    poly(c, [(cx - 120, cy + 250), (cx + 120, cy + 250), (cx + 80, cy + 340), (cx - 80, cy + 340)], SKIN_SH)
    poly(c, [(cx - 150, cy + 262), (cx - 60, cy + 300), (cx - 90, cy + 420), (cx - 200, cy + 330)], mul(JACKET, 0.8))
    poly(c, [(cx + 150, cy + 262), (cx + 60, cy + 300), (cx + 90, cy + 420), (cx + 200, cy + 330)], mul(JACKET, 0.8))
    line(c, [(cx - 330, cy + 420), (cx - 170, cy + 300)], ORANGE, 14, 0.95, cairo.LINE_CAP_BUTT)
    # vỏ mũ bảo hiểm phía sau đầu
    circ(c, cx, cy - 70, 300, HELMET)
    # tai
    for sd in (-1, 1):
        ell(c, cx + sd * 205, cy + 20, 32, 52, SKIN); ell(c, cx + sd * 210, cy + 20, 14, 28, SKIN_SH)
    face_path(c, cx, cy); src(c, SKIN); c.fill()
    # đổ bóng một bên mặt + ánh lạnh
    c.save(); face_path(c, cx, cy); c.clip()
    g = cairo.LinearGradient(cx - 210, 0, cx + 60, 0); g.add_color_stop_rgba(0, *SKIN_SH, 0.9); g.add_color_stop_rgba(1, *SKIN_SH, 0)
    c.rectangle(cx - 220, cy - 240, 300, 520); c.set_source(g); c.fill()
    g = cairo.LinearGradient(0, cy + 120, 0, cy + 270); g.add_color_stop_rgba(0, *SKIN_SH, 0); g.add_color_stop_rgba(1, *SKIN_SH, 0.6)
    c.rectangle(cx - 220, cy + 120, 440, 160); c.set_source(g); c.fill()
    rect(c, cx - 220, cy - 240, 440, 520, (0.55, 0.72, 0.92), cold)
    c.restore()
    # tóc mái lòi ra dưới mũ
    pts = [(cx - 190, cy - 140)]
    for k in range(9): pts.append((cx - 170 + k * 42, cy - 95 - 25 * (k % 2)))
    pts += [(cx + 195, cy - 140), (cx + 195, cy - 200), (cx - 195, cy - 200)]
    poly(c, pts, HAIR)
    # vành mũ + kính lật lên
    c.new_sub_path(); c.arc(cx, cy - 70, 300, -TAU * 0.47, -TAU * 0.03); c.set_line_width(36); src(c, mul(HELMET, 1.4)); c.stroke()
    c.new_sub_path(); c.arc(cx, cy - 70, 300, -TAU * 0.40, -TAU * 0.10); c.set_line_width(22); src(c, ORANGE); c.stroke()
    g = cairo.LinearGradient(0, cy - 330, 0, cy - 170)
    g.add_color_stop_rgba(0, 0.35, 0.45, 0.6, 0.95); g.add_color_stop_rgba(1, 0.08, 0.1, 0.15, 0.95)
    rrpath(c, cx - 240, cy - 250, 480, 72, 34); c.set_source(g); c.fill()
    line(c, [(cx - 180, cy - 232), (cx + 40, cy - 236)], WHITE, 5, 0.35)
    # quai mũ
    for sd in (-1, 1): line(c, [(cx + sd * 190, cy - 20), (cx + sd * 150, cy + 200), (cx + sd * 40, cy + 262)], (0.05, 0.05, 0.06), 9)
    # lông mày
    for sd in (-1, 1):
        ex = cx + sd * 80
        if mode == "ghost": y_in, y_out = cy - 82, cy - 96      # nhướng, sợ
        else: y_in, y_out = cy - 52, cy - 84                    # chau, nghiến
        c.move_to(ex - sd * 48, y_in); c.curve_to(ex - sd * 10, y_in - 14, ex + sd * 20, y_out - 10, ex + sd * 52, y_out)
        c.line_to(ex + sd * 50, y_out + 12); c.curve_to(ex + sd * 10, y_out + 4, ex - sd * 20, y_in + 2, ex - sd * 46, y_in + 14); c.close_path()
        src(c, HAIR); c.fill()
    # mắt
    for sd in (-1, 1):
        ex, ey = cx + sd * 80, cy - 14
        hgt = 34 if mode == "ghost" else 17
        c.save(); c.move_to(ex - 46, ey); c.curve_to(ex - 20, ey - hgt * 1.3, ex + 22, ey - hgt * 1.3, ex + 46, ey - 2)
        c.curve_to(ex + 22, ey + hgt * 1.05, ex - 20, ey + hgt * 1.05, ex - 46, ey); c.close_path()
        src(c, (0.96, 0.95, 0.92)); c.fill_preserve(); c.clip()
        ix = ex - 20 * look + 2 * noise(t * 4, sd)
        circ(c, ix, ey, 22, IRIS); circ(c, ix, ey, 11 if mode == "ghost" else 13, DARK)
        circ(c, ix + 7, ey - 8, 5, WHITE)
        rect(c, ex - 50, ey - hgt * 1.4, 100, 10, (0, 0, 0), 0.25)
        c.restore()
        c.move_to(ex - 48, ey + 1); c.curve_to(ex - 20, ey - hgt * 1.35, ex + 22, ey - hgt * 1.35, ex + 48, ey - 3)
        c.set_line_width(6); src(c, HAIR); c.stroke()
        if mode == "ghost":
            c.move_to(ex - 30, ey + hgt + 14); c.curve_to(ex - 10, ey + hgt + 22, ex + 14, ey + hgt + 22, ex + 32, ey + hgt + 12)
            c.set_line_width(3); src(c, SKIN_SH); c.stroke()
    # mũi
    c.move_to(cx + 8, cy + 10); c.curve_to(cx + 20, cy + 50, cx + 30, cy + 80, cx + 18, cy + 96)
    c.set_line_width(5); src(c, SKIN_SH); c.stroke()
    ell(c, cx - 14, cy + 98, 10, 6, (0.45, 0.32, 0.28)); ell(c, cx + 22, cy + 98, 10, 6, (0.45, 0.32, 0.28))
    c.move_to(cx - 38, cy + 92); c.curve_to(cx - 30, cy + 110, cx + 30, cy + 112, cx + 40, cy + 92)
    c.set_line_width(4); src(c, SKIN_SH); c.stroke()
    # miệng
    if mode == "ghost":
        ell(c, cx, cy + 165, 26 + 3 * math.sin(t * 6), 22, (0.25, 0.08, 0.08))
        rr(c, cx - 18, cy + 146, 36, 9, 3, WHITE, 0.9)
        c.new_sub_path(); c.arc(cx, cy + 165, 28, 0.1, TAU / 2 - 0.1); c.set_line_width(5); src(c, LIP); c.stroke()
    else:
        c.move_to(cx - 80, cy + 160); c.curve_to(cx - 40, cy + 140, cx + 40, cy + 140, cx + 80, cy + 160)
        c.curve_to(cx + 40, cy + 190, cx - 40, cy + 190, cx - 80, cy + 160); c.close_path(); src(c, (0.25, 0.08, 0.08)); c.fill()
        rr(c, cx - 64, cy + 150, 128, 30, 8, WHITE)
        for k in range(1, 6): line(c, [(cx - 64 + k * 21.3, cy + 151), (cx - 64 + k * 21.3, cy + 179)], (0.6, 0.6, 0.6), 2)
        line(c, [(cx - 64, cy + 165), (cx + 64, cy + 165)], (0.6, 0.6, 0.6), 2)
        c.move_to(cx - 82, cy + 160); c.curve_to(cx - 40, cy + 136, cx + 40, cy + 136, cx + 82, cy + 160)
        c.curve_to(cx + 40, cy + 194, cx - 40, cy + 194, cx - 82, cy + 160); c.set_line_width(6); src(c, LIP); c.stroke()
        for sd in (-1, 1):  # cơ hàm gồng
            c.move_to(cx + sd * 150, cy + 120); c.curve_to(cx + sd * 140, cy + 160, cx + sd * 120, cy + 190, cx + sd * 100, cy + 205)
            c.set_line_width(4); src(c, SKIN_SH); c.stroke()
    # giọt mồ hôi chảy
    for k in range(2):
        p = (t * 0.35 + k * 0.5) % 1
        dx = cx + (178 if k == 0 else -150); dy = cy - 60 + p * 220
        c.move_to(dx, dy - 24); c.curve_to(dx + 15, dy, dx + 13, dy + 15, dx, dy + 15); c.curve_to(dx - 13, dy + 15, dx - 15, dy, dx, dy - 24)
        src(c, (0.78, 0.9, 1.0), 0.85 * (1 - p)); c.fill()

def ghost_profile(c, gx, gy, t):
    """Mặt nghiêng của bóng ma (nhìn sang phải), ghé sát tai Hùng."""
    glow(c, gx, gy, 420, (0.6, 0.8, 0.9), 0.18)
    # mái tóc dài phía sau
    c.move_to(gx - 30, gy - 260); c.curve_to(gx - 200, gy - 250, gx - 260, gy - 60, gx - 250, gy + 200)
    c.curve_to(gx - 240, gy + 380, gx - 180, gy + 520, gx - 120, gy + 620)
    c.line_to(gx + 20, gy + 620); c.curve_to(gx - 20, gy + 400, gx - 30, gy + 200, gx - 10, gy + 60); c.close_path()
    src(c, HAIR); c.fill()
    # mặt nghiêng
    c.move_to(gx - 60, gy - 230)
    c.curve_to(gx + 20, gy - 245, gx + 70, gy - 170, gx + 78, gy - 95)     # trán
    c.curve_to(gx + 82, gy - 70, gx + 78, gy - 60, gx + 84, gy - 45)        # gờ mày
    c.curve_to(gx + 100, gy - 10, gx + 118, gy + 20, gx + 112, gy + 30)     # sống mũi -> chóp mũi
    c.curve_to(gx + 104, gy + 38, gx + 92, gy + 40, gx + 86, gy + 46)
    c.curve_to(gx + 96, gy + 58, gx + 94, gy + 66, gx + 86, gy + 72)        # môi trên
    c.curve_to(gx + 94, gy + 80, gx + 90, gy + 92, gx + 80, gy + 96)        # môi dưới
    c.curve_to(gx + 82, gy + 120, gx + 70, gy + 150, gx + 40, gy + 160)     # cằm
    c.curve_to(gx, gy + 170, gx - 30, gy + 180, gx - 40, gy + 700)          # cổ
    c.line_to(gx - 120, gy + 700); c.curve_to(gx - 110, gy + 100, gx - 120, gy - 120, gx - 60, gy - 230); c.close_path()
    src(c, GSKIN); c.fill()
    # hốc mắt thâm + con ngươi nhỏ
    ell(c, gx + 40, gy - 40, 30, 22, (0.35, 0.40, 0.45), 0.8)
    ell(c, gx + 46, gy - 40, 18, 12, (0.03, 0.03, 0.04))
    circ(c, gx + 54, gy - 41, 3.5, (0.95, 0.95, 0.9))
    line(c, [(gx + 20, gy - 62), (gx + 70, gy - 58)], (0.3, 0.33, 0.36), 4)
    # môi tím tái, hé mở
    line(c, [(gx + 72, gy + 66), (gx + 90, gy + 70)], (0.28, 0.25, 0.32), 5)
    # mái tóc phủ đỉnh đầu, vài lọn rủ xuống sau má
    c.move_to(gx - 130, gy - 120); c.curve_to(gx - 120, gy - 250, gx + 10, gy - 280, gx + 62, gy - 150)
    c.curve_to(gx + 20, gy - 190, gx - 40, gy - 170, gx - 60, gy - 60); c.curve_to(gx - 70, gy + 40, gx - 80, gy + 120, gx - 100, gy + 200)
    c.close_path(); src(c, HAIR); c.fill()
    for k in range(3):
        x0 = gx - 60 + k * 14
        c.move_to(x0, gy - 140); c.curve_to(x0 + 10, gy - 40, x0 + 4 * math.sin(t + k), gy + 80, x0 - 14, gy + 230 + 40 * k)
        c.set_line_width(4); src(c, HAIR, 0.85); c.stroke()

def face_close(c, t, T, mode="ghost"):
    vgrad(c, 0, H, (0.05, 0.06, 0.09), (0.02, 0.025, 0.035))
    sp = 1.0 if mode == "ghost" else 2.5
    for i in range(18):
        y = 80 + hsh(i, 5) * 920; x = ((hsh(i, 6) * 2600) - t * 1500 * sp) % 2600 - 300
        line(c, [(x, y), (x + 300, y)], LAMP if i % 4 == 0 else (0.35, 0.45, 0.6), 4, 0.12)
    shake = 6 if mode == "clench" else 1.5
    z = 1 + (0.08 if mode == "ghost" else 0.04) * ease(t / T)
    c.save(); c.translate(960, 540); c.scale(z, z); c.translate(-960, -540)
    cx = 1150 + shake * noise(t * 30, 1); cy = 560 + shake * noise(t * 30, 2)
    look = ease((t - 0.8) / 0.6) if mode == "ghost" else 0.0
    if mode == "ghost":
        ga = ease((t - 0.3) / (T * 0.45)) * 0.85
        gx = 700 + 90 * ease(t / T); gy = 520 + 6 * noise(t * 3, 4)
        with_alpha(c, ga, lambda: ghost_profile(c, gx, gy, t))
    hung_face(c, cx, cy, t, mode, look, 0.32 if mode == "ghost" else 0.12)
    c.restore()
    if mode == "ghost":
        wa = ease((t - (T - 1.6)) / 0.4)
        if wa > 0:
            text(c, "Hùng ơi...", 220, 260, 96, (0.85, 0.9, 0.92), 0.9 * wa, italic=True)

def altar(c, t, T):
    z = 1 + 0.15 * ease(t / T)
    c.save(); c.translate(960, 470); c.scale(z, z); c.translate(-960, -470)
    vgrad(c, -100, 780, (0.13, 0.06, 0.05), (0.06, 0.035, 0.03), x=-200, w=W + 400)
    # liễn đỏ hai bên, hoành phi phía trên
    for x in (560, 1300):
        rect(c, x, 120, 60, 520, (0.42, 0.08, 0.06)); rect(c, x + 8, 130, 44, 500, (0.55, 0.12, 0.08))
        for k in range(6): rect(c, x + 22, 160 + k * 76, 16, 40, (0.85, 0.65, 0.25), 0.7)
    rr(c, 700, 120, 520, 90, 8, (0.35, 0.07, 0.05)); rr(c, 712, 130, 496, 70, 6, (0.5, 0.11, 0.07))
    for k in range(4): rect(c, 760 + k * 115, 148, 60, 34, (0.85, 0.65, 0.25), 0.7)
    for x in (640, 1280):
        fl = 0.85 + 0.15 * noise(t * 6, x)
        glow(c, x, 610, 520 * fl, (1, 0.6, 0.3), 0.22)
    rect(c, 380, 760, 1160, 50, (0.30, 0.16, 0.08)); rect(c, 380, 760, 1160, 6, (0.75, 0.55, 0.2), 0.7)
    rect(c, 420, 810, 1080, 300, (0.16, 0.08, 0.04))
    for k in range(5): rr(c, 470 + k * 205, 850, 170, 180, 10, (0.12, 0.06, 0.03))
    # khung ảnh thờ
    rr(c, 796, 236, 328, 416, 8, (0.22, 0.12, 0.06)); rect(c, 818, 258, 284, 372, (0.75, 0.58, 0.22), 0.85)
    vgrad(c, 268, 620, (0.58, 0.58, 0.57), (0.34, 0.34, 0.35), x=828, w=264)
    # chân dung bà má: tóc búi, áo bà ba tối
    poly(c, [(852, 620), (1068, 620), (1050, 530), (990, 505), (930, 505), (870, 530)], (0.2, 0.2, 0.21))
    poly(c, [(930, 505), (990, 505), (972, 560), (948, 560)], (0.68, 0.68, 0.67))
    for k in range(3): circ(c, 960, 570 + k * 18, 3, (0.5, 0.5, 0.5))
    rect(c, 944, 470, 32, 40, (0.6, 0.6, 0.6))
    circ(c, 960, 392, 70, (0.22, 0.22, 0.23)); circ(c, 960, 334, 30, (0.22, 0.22, 0.23))
    ell(c, 960, 430, 58, 72, (0.72, 0.72, 0.71))
    c.move_to(904, 400); c.curve_to(920, 350, 1000, 350, 1016, 400); c.line_to(1016, 380); c.curve_to(990, 330, 930, 330, 904, 380); c.close_path(); src(c, (0.22, 0.22, 0.23)); c.fill()
    opened = t > T - 1.0
    for sd in (-1, 1):
        ex = 960 + sd * 23
        line(c, [(ex - 14, 406), (ex + 12, 404)], (0.35, 0.35, 0.35), 3)
        if opened:
            ell(c, ex, 424, 11, 8, (0.05, 0.05, 0.05)); circ(c, ex, 424, 2.6, (0.95, 0.3, 0.25))
            glow(c, ex, 424, 22, (1, 0.2, 0.15), 0.5)
        else:
            c.move_to(ex - 11, 424); c.curve_to(ex - 4, 430, ex + 4, 430, ex + 11, 424); c.set_line_width(3); src(c, (0.3, 0.3, 0.3)); c.stroke()
    line(c, [(960, 432), (956, 456), (964, 458)], (0.5, 0.5, 0.5), 3)
    c.move_to(944, 478); c.curve_to(952, 484, 968, 484, 976, 478); c.set_line_width(4); src(c, (0.4, 0.4, 0.4)); c.stroke()
    with_alpha(c, 0.22, lambda: vgrad(c, 268, 620, (0.4, 0.25, 0.1), (0.2, 0.1, 0.05), x=828, w=264))
    # dải khăn tang đen chéo góc ảnh
    poly(c, [(1060, 258), (1102, 258), (1102, 300)], (0.02, 0.02, 0.02)); poly(c, [(818, 590), (818, 630), (858, 630)], (0.02, 0.02, 0.02))
    # nến, bình hoa cúc
    for x in (640, 1280):
        rect(c, x - 20, 640, 40, 120, (0.62, 0.1, 0.07)); rect(c, x - 20, 640, 10, 120, (0.75, 0.2, 0.12)); rect(c, x - 28, 750, 56, 12, (0.7, 0.55, 0.2))
        fl = 1 + 0.18 * noise(t * 9, x); sw = 4 * noise(t * 5, x + 3)
        c.move_to(x, 640); c.curve_to(x - 16, 625, x - 6 + sw, 600 - 20 * fl, x + sw, 590 - 22 * fl)
        c.curve_to(x + 6 + sw, 600 - 20 * fl, x + 16, 625, x, 640); src(c, (1, 0.78, 0.3)); c.fill()
        glow(c, x + sw * 0.5, 615, 70, (1, 0.7, 0.3), 0.7)
    for vx in (500, 1420):
        poly(c, [(vx - 26, 760), (vx + 26, 760), (vx + 34, 690), (vx - 34, 690)], (0.25, 0.35, 0.45))
        for k in range(7):
            fx_ = vx + (k - 3) * 22 + 6 * math.sin(k); fy_ = 600 + 30 * hsh(k, vx)
            line(c, [(vx, 690), (fx_, fy_)], (0.15, 0.3, 0.12), 3)
            circ(c, fx_, fy_, 15, (0.95, 0.75, 0.15)); circ(c, fx_, fy_, 6, (0.8, 0.5, 0.1))
    # bát nhang + khói
    ell(c, 960, 745, 80, 22, (0.5, 0.37, 0.16)); rect(c, 885, 700, 150, 46, (0.45, 0.33, 0.14)); ell(c, 960, 700, 75, 16, (0.25, 0.2, 0.12))
    for k in range(3): rect(c, 905 + k * 45, 712, 22, 26, (0.7, 0.55, 0.2), 0.5)
    tips = [(938, 590), (960, 580), (982, 592)]
    for k, (tx, ty) in enumerate(tips):
        line(c, [(950 + k * 10, 700), (tx, ty)], (0.45, 0.15, 0.1), 5)
        glow(c, tx, ty, 14, (1, 0.35, 0.1), 0.9)
        pts = []
        for j in range(44):
            h = j * 9; amp = 6 + h * 0.09
            pts.append((tx + amp * math.sin(h * 0.03 - t * 1.6 + k * 2), ty - h))
        for j in range(len(pts) - 1):
            line(c, [pts[j], pts[j + 1]], (0.8, 0.8, 0.82), 3, 0.28 * (1 - j / 44))
    for (x, r, col) in [(760, 34, (0.9, 0.5, 0.1)), (800, 30, (0.85, 0.45, 0.1)), (780, 26, (0.4, 0.6, 0.2)), (1160, 34, (0.9, 0.5, 0.1)), (1120, 28, (0.75, 0.2, 0.15))]:
        circ(c, x, 740 - r, r, col); circ(c, x - r * 0.35, 740 - r * 1.35, r * 0.25, WHITE, 0.25)
    c.restore()
    rect(c, 0, 0, W, H, DARK, 0.12)

def room(c, t, T):
    z = 1 + 0.18 * ease(t / T); fx, fy = 700, 790
    c.save(); c.translate(fx, fy); c.scale(z, z); c.translate(-fx, -fy)
    vgrad(c, -200, 760, (0.07, 0.08, 0.11), (0.05, 0.055, 0.07), x=-300, w=W + 600)
    vgrad(c, 760, H + 300, (0.06, 0.06, 0.07), (0.03, 0.03, 0.035), x=-300, w=W + 600)
    fl = 0.9 + 0.1 * noise(t * 2, 7)
    # cửa sổ: con hẻm, cột đèn cam bên ngoài
    c.save(); c.rectangle(1350, 170, 260, 260); c.clip()
    vgrad(c, 170, 430, (0.35, 0.16, 0.06), (0.6, 0.3, 0.1))
    glow(c, 1520, 230, 200, ORANGE, 0.6 * fl)
    rect(c, 1560, 210, 10, 230, (0.08, 0.05, 0.04)); line(c, [(1565, 222), (1515, 222)], (0.08, 0.05, 0.04), 6)
    poly(c, [(1350, 330), (1450, 300), (1450, 430), (1350, 430)], (0.1, 0.06, 0.04))
    c.restore()
    glow(c, 1480, 300, 650, ORANGE, 0.18 * fl)
    for (x, y, w, h) in [(1340, 160, 280, 12), (1340, 428, 280, 12), (1340, 160, 12, 280), (1608, 160, 12, 280), (1474, 160, 10, 280), (1340, 296, 280, 10)]:
        rect(c, x, y, w, h, (0.06, 0.05, 0.05))
    poly(c, [(1350, 780), (1610, 780), (1420, 1080), (1050, 1080)], ORANGE, 0.07 * fl)
    # quạt treo tường quay, móc áo khoác
    fxp, fyp = 300, 300
    circ(c, fxp, fyp, 90, (0.09, 0.1, 0.12)); circ(c, fxp, fyp, 80, (0.05, 0.055, 0.065))
    for k in range(3):
        a = t * 14 + k * TAU / 3
        ell(c, fxp + 45 * math.cos(a), fyp + 45 * math.sin(a), 30, 30, (0.12, 0.13, 0.15), 0.35)
    circ(c, fxp, fyp, 14, (0.15, 0.16, 0.18))
    for k in range(9): line(c, [(fxp, fyp), (fxp + 90 * math.cos(k * TAU / 9), fyp + 90 * math.sin(k * TAU / 9))], (0.12, 0.13, 0.15), 2)
    line(c, [(950, 250), (950, 270)], (0.1, 0.1, 0.1), 6)
    poly(c, [(905, 270), (995, 270), (1010, 520), (890, 520)], JACKET)
    line(c, [(915, 300), (985, 470)], ORANGE, 8, 0.8, cairo.LINE_CAP_BUTT)
    # nệm, gối, màn
    rr(c, 250, 780, 900, 120, 20, (0.19, 0.2, 0.24)); rr(c, 280, 748, 220, 60, 24, (0.25, 0.26, 0.3))
    poly(c, [(620, 790), (1120, 780), (1150, 860), (700, 880)], (0.14, 0.15, 0.19))
    for k in range(10): line(c, [(240 + k * 92, 760), (240 + k * 92 + 6 * math.sin(t + k), 380)], (0.5, 0.55, 0.6), 1.5, 0.12)
    line(c, [(240, 380), (1150, 380)], (0.5, 0.55, 0.6), 2, 0.2)
    c.new_sub_path(); c.arc(1300, 960, 70, TAU / 2, TAU); c.close_path(); src(c, HELMET); c.fill()
    c.new_sub_path(); c.arc(1300, 960, 62, TAU * 0.55, TAU * 0.8); c.set_line_width(8); src(c, ORANGE); c.stroke()
    vib = t > 0.3 and (int(t * 7) % 4) < 2
    ox = (6 * math.sin(t * 90)) if vib else 0
    pp = 0.5 + 0.5 * math.sin(t * 9)
    glow(c, 700 + ox, 790, 260, (0.6, 0.75, 1.0), 0.35 + 0.25 * pp)
    poly(c, [(630 + ox, 800), (760 + ox, 792), (780 + ox, 812), (650 + ox, 822)], (0.02, 0.02, 0.025))
    poly(c, [(640 + ox, 801), (756 + ox, 794), (772 + ox, 809), (655 + ox, 817)], (0.75, 0.85, 1.0), 0.9)
    if vib:
        for k in range(2):
            r = 110 + k * 30
            c.new_sub_path(); c.arc(705 + ox, 805, r, -TAU * 0.20, -TAU * 0.05); c.set_line_width(4); src(c, WHITE, 0.35); c.stroke()
            c.new_sub_path(); c.arc(705 + ox, 805, r, TAU * 0.45, TAU * 0.6); c.set_line_width(4); src(c, WHITE, 0.35); c.stroke()
    c.restore()

def grave(c, x, y, s, col=(0.32, 0.33, 0.34), roof=False, seed=0, t=0.0):
    c.save(); c.translate(x, y); c.scale(s, s)
    ell(c, 0, 0, 120, 26, (0.05, 0.06, 0.07), 0.8)
    c.move_to(-110, 0); c.curve_to(-100, -60, 100, -60, 110, 0); c.close_path(); src(c, mul(col, 0.7)); c.fill()
    rr(c, -120, -14, 240, 22, 6, mul(col, 0.85))
    rr(c, -40, -150, 80, 120, 8, col); rr(c, -30, -138, 60, 90, 4, mul(col, 0.7))
    if roof:
        poly(c, [(-62, -150), (62, -150), (40, -186), (-40, -186)], mul(col, 0.9))
        poly(c, [(-70, -150), (-50, -144), (-58, -162)], mul(col, 0.9)); poly(c, [(70, -150), (50, -144), (58, -162)], mul(col, 0.9))
    if hsh(seed, 3) > 0.4:  # nhang cắm trước mộ
        for k in range(3):
            line(c, [(-14 + k * 14, -10), (-16 + k * 15, -46)], (0.45, 0.15, 0.1), 3)
            glow(c, -16 + k * 15, -46, 10, (1, 0.35, 0.1), 0.9)
            for j in range(10):
                h = j * 10
                circ(c, -16 + k * 15 + (4 + h * 0.15) * math.sin(h * 0.05 - t * 1.4 + k), -50 - h, 2, (0.8, 0.8, 0.82), 0.22 * (1 - j / 10))
    c.restore()

def cemetery(c, t, T):
    """Nghĩa trang Bến Đò dưới trăng: bà đi dần vào giữa hàng mộ rồi tan vào sương."""
    z = 1 + 0.12 * ease(t / T)
    c.save(); c.translate(960, 600); c.scale(z, z); c.translate(-960, -600)
    sky(c, 600, t, moon=(1480, 170, 54), top=(0.02, 0.03, 0.06), bot=(0.12, 0.15, 0.2))
    scenery_layer(c, 600, 0, 210, TREE_FAR, t, 71, 110)
    vgrad(c, 600, H + 120, (0.06, 0.075, 0.08), (0.025, 0.03, 0.035), x=-100, w=W + 200)
    fog(c, 640, t, 0.10, 25, 40, 6)
    rows = [(650, 0.32, 9), (720, 0.46, 7), (820, 0.66, 5), (960, 0.95, 4)]
    for r, (y, s, n) in enumerate(rows):
        for i in range(n):
            x = (i + 0.5) * W / n + (hsh(i, r) - 0.5) * 120
            if r == 2 and abs(x - 1000) < 160: continue
            grave(c, x, y, s, lerpc((0.32, 0.34, 0.36), (0.18, 0.19, 0.2), r / 4), hsh(i, r + 9) > 0.6, i * 7 + r, t)
        fog(c, y + 20, t, 0.06, 20 + 10 * r, 30, 4)
        if r == 1:
            wa = 0.9 * (1 - ease((t - T * 0.55) / (T * 0.4)))
            if wa > 0.01: draw_woman(c, 1000, 752, 0.42, t, 0.18, wa)
    c.restore()
    grass(c, 1000, 1090, t, (0.02, 0.025, 0.03), 70, 3, 90)

def window_tail(c, t, T):
    """Đoạn kết: nhìn ra cửa sổ phòng trọ. Bà đứng dưới cột đèn đầu hẻm; đèn chớp, bà đã đứng sát cổng."""
    near = t > 1.6
    vgrad(c, 0, H, (0.03, 0.035, 0.05), (0.01, 0.012, 0.02))
    wx, wy, ww, wh = 460, 120, 1000, 760
    flick = 0.12 if 1.3 < t < 1.6 else (1.0 if not (0.9 < t < 1.0) else 0.3)
    c.save(); c.rectangle(wx, wy, ww, wh); c.clip()
    sky(c, wy + 330, t, moon=(wx + 820, wy + 90, 30), top=(0.03, 0.035, 0.06), bot=(0.1, 0.11, 0.15), x0=wx, w=ww)
    for k in range(5): house(c, wx + 30 + k * 200, wy + 420, 170, 160, (0.04, 0.045, 0.055), t, k + 3)
    vgrad(c, wy + 420, wy + wh, (0.09, 0.08, 0.07), (0.05, 0.045, 0.04), x=wx, w=ww)
    lx, ly = wx + 640, wy + 120
    rect(c, lx - 6, ly, 12, 330, (0.03, 0.03, 0.035)); line(c, [(lx, ly + 10), (lx - 60, ly + 10)], (0.03, 0.03, 0.035), 6)
    glow(c, lx - 60, ly + 18, 260, ORANGE, 0.55 * flick); ell(c, lx - 60, ly + 16, 16, 6, (1, 0.85, 0.6), flick)
    ell(c, lx - 60, ly + 430, 200, 26, ORANGE, 0.15 * flick)
    rect(c, wx, wy + 620, ww, 30, (0.06, 0.055, 0.05)); rect(c, wx + 420, wy + 520, 160, 110, (0.05, 0.045, 0.04))
    for k in range(6): rect(c, wx + 430 + k * 28, wy + 520, 8, 110, (0.08, 0.07, 0.06))  # cổng sắt
    if flick > 0.2:
        if not near: draw_woman(c, lx - 60, ly + 430, 0.36, t, 0.2)
        else: draw_woman(c, wx + 500, wy + 760, 0.95, t, 0.25)
    c.restore()
    for (x, y, w, h) in [(wx - 26, wy - 26, ww + 52, 28), (wx - 26, wy + wh - 2, ww + 52, 30), (wx - 26, wy - 26, 28, wh + 54), (wx + ww - 2, wy - 26, 28, wh + 54), (wx + ww / 2 - 8, wy, 16, wh)]:
        rect(c, x, y, w, h, (0.06, 0.05, 0.05))
    for k in range(1, 10): rect(c, wx + k * ww / 10 - 3, wy, 6, wh, (0.02, 0.02, 0.025))   # song sắt
    if near: rect(c, 0, 0, W, H, (0.25, 0.02, 0.02), 0.12 * (0.5 + 0.5 * math.sin(t * 20)))


def phone_frame(c, cx, cy, s, screen_fn, t, shake=0.0):
    c.save(); c.translate(cx + shake * noise(t * 40, 1), cy + shake * noise(t * 40, 2)); c.scale(s, s)
    rr(c, -214, -434, 428, 868, 56, (0.02, 0.02, 0.025))
    rrpath(c, -214, -434, 428, 868, 56); c.set_line_width(4); src(c, (0.22, 0.24, 0.28)); c.stroke()
    c.save(); rrpath(c, -196, -414, 392, 828, 40); c.clip()
    rect(c, -196, -414, 392, 828, (0.085, 0.095, 0.12)); screen_fn(c, t); c.restore()
    rr(c, -52, -404, 104, 24, 12, (0, 0, 0))
    c.restore()

def map_bg(c, t, y0=-414, y1=420):
    rect(c, -196, y0, 392, y1 - y0, (0.10, 0.115, 0.14))
    for k in range(9): line(c, [(-220, y0 + 20 + k * 95), (220, y0 + 60 + k * 85)], (0.16, 0.18, 0.21), 7)
    for k in range(6): line(c, [(-170 + k * 75, y0), (-150 + k * 70, y1)], (0.16, 0.18, 0.21), 6)
    rr(c, -150, y0 + 300, 120, 70, 10, (0.12, 0.16, 0.13))

def phone_scene_bg(c, t):
    vgrad(c, 0, H, (0.05, 0.055, 0.075), (0.02, 0.022, 0.03))
    for k in range(7):
        glow(c, 200 + hsh(k, 1) * 1500, 150 + hsh(k, 2) * 700, 90 + 70 * hsh(k, 3), LAMP if k % 2 else (0.5, 0.6, 0.9), 0.10)

def phone_notif(c, t, T):
    phone_scene_bg(c, t)
    def scr(c, tt):
        map_bg(c, tt)
        p = 0.5 + 0.5 * math.sin(tt * 5)
        circ(c, 0, 110, 26 + 16 * p, BLUE, 0.25); circ(c, 0, 110, 13, BLUE)
        text(c, "2:00", -160, -372, 24, WHITE, bold=True)
        y = lerp(-700, -340, ease((tt - 0.35) / 0.45))
        rr(c, -176, y, 352, 250, 24, (0.15, 0.17, 0.21))
        circ(c, -130, y + 50, 22, ORANGE); text(c, "!", -134, y + 59, 26, DARK, bold=True)
        text(c, "Cuốc xe mới", -96, y + 60, 28, WHITE, bold=True)
        text(c, "Điểm đón:", -150, y + 118, 21, GRAY)
        text(c, "Đầu cầu Bến Đò", -150, y + 156, 29, ORANGE, bold=True)
        text(c, "02:00 sáng · 1,2 km", -150, y + 205, 21, GRAY)
        pressed = tt > T - 1.1
        bs = 1 + (0.03 * math.sin(tt * 6) if not pressed else -0.04)
        c.save(); c.translate(0, 330); c.scale(bs, bs)
        rr(c, -170, -42, 340, 84, 42, mul(ORANGE, 0.75 if pressed else 1))
        text(c, "NHẬN CUỐC", 0, 12, 30, DARK, bold=True, align="center"); c.restore()
        if pressed:
            r = (tt - (T - 1.1)) * 500; circ(c, 0, 330, r, WHITE, 0.25 * cl(1 - r / 400))
    phone_frame(c, 960, 490 + 6 * math.sin(t * 1.3), 1.0, scr, t)

def cemetery_icon(c, x, y, a=1.0):
    for k, dx in enumerate((-22, 0, 22)):
        h = 26 + 6 * (k == 1)
        c.new_sub_path(); c.arc(x + dx, y - h + 8, 8, TAU / 2, TAU); c.line_to(x + dx + 8, y); c.line_to(x + dx - 8, y); c.close_path()
        src(c, (0.75, 0.75, 0.72), a); c.fill()

def phone_done(c, t, T, info_at, stars_at=None, msg_at=None, msg_end=None, end_at=None):
    phone_scene_bg(c, t)
    def scr(c, tt):
        map_bg(c, tt, -414, 40)
        route = [(-110, 20), (-110, -70), (30, -70), (30, -190), (110, -280)]
        prog = ease(tt / 1.4)
        segl = [math.dist(route[i], route[i + 1]) for i in range(len(route) - 1)]; tot = sum(segl)
        rem = prog * tot; pts = [route[0]]
        for i, L in enumerate(segl):
            if rem >= L: pts.append(route[i + 1]); rem -= L
            else:
                a, b = route[i], route[i + 1]; pts.append((lerp(a[0], b[0], rem / L), lerp(a[1], b[1], rem / L))); break
        colr = lerpc(BLUE, ORANGE, ease((tt - 1.3) / 0.8))
        line(c, pts, colr, 12)
        hx, hy = pts[-1]; glow(c, hx, hy, 60, colr, 0.6); circ(c, hx, hy, 12, colr)
        cemetery_icon(c, 112, -292, ease((tt - 1.0) / 0.5))
        text(c, "2:47", -160, -372, 24, WHITE, bold=True)
        rr(c, -196, 40, 392, 400, 0, (0.11, 0.12, 0.15))
        k = ease((tt - 0.2) / 0.4)
        if k > 0:
            c.save(); c.translate(0, 95); c.scale(k, k)
            circ(c, 0, 0, 30, (0.25, 0.7, 0.4)); line(c, [(-13, 0), (-3, 11), (15, -10)], WHITE, 7); c.restore()
        text(c, "Chuyến đi đã hoàn thành", 0, 165, 27, WHITE, ease((tt - 0.4) / 0.4), bold=True, align="center")
        ia = ease((tt - info_at) / 0.4)
        text(c, "Điểm đến:", 0, 212, 21, GRAY, ia, align="center")
        text(c, "Nghĩa trang Bến Đò", 0, 252, 31, ORANGE, ia, bold=True, align="center")
        if stars_at is not None:
            for i in range(5):
                f = ease((tt - stars_at - i * 0.22) / 0.2)
                star(c, -100 + i * 50, 300, 19, (0.3, 0.32, 0.36));
                if f > 0:
                    c.save(); c.translate(-100 + i * 50, 300); c.scale(0.6 + 0.4 * f, 0.6 + 0.4 * f); star(c, 0, 0, 19, (0.98, 0.78, 0.25), f); c.restore()
        if msg_at is not None and tt > msg_at - 0.3:
            rr(c, -170, 330, 340, 80, 14, (0.17, 0.19, 0.23))
            text(c, "Lời nhắn của khách:", -150, 360, 18, GRAY)
            msg = "Mai con nhớ đón má nghen."
            n = int(len(msg) * cl((tt - msg_at) / max(0.1, msg_end - msg_at)))
            cur = "|" if int(tt * 3) % 2 and n < len(msg) else ""
            text(c, msg[:n] + cur, -150, 393, 21, WHITE, bold=True)
        if end_at is not None and tt > end_at:
            e = tt - end_at
            if int(e * 14) % 3 == 0: rect(c, -196, -414 + hsh(int(e * 14)) * 700, 392, 40, ORANGE, 0.35)
            rect(c, -196, -414, 392, 828, (0.25, 0.05, 0.02), cl(e / 1.5) * 0.85)
    phone_frame(c, 960, 490 + 5 * math.sin(t * 1.2), 1.0, scr, t)

# ================= TIMELINE =================
segs = json.load(open("build/segments.json", encoding="utf-8"))
S = [s["start"] for s in segs]; E = [s["end"] for s in segs]
def split(i, f): return S[i] + (E[i] - S[i]) * f
c1, c2, c3, c4 = split(2, 0.40), split(8, 0.42), split(9, 0.45), split(9, 0.80)
TAIL = E[10] + 0.9            # sau lời nhắn: cắt sang cửa sổ
END = TAIL + 3.6
TL = [
    (0.0,  S[1], lambda c, t, T: road_forward(c, t, T, 1.0)),
    (S[1], S[2], bulb),
    (S[2], c1,   lambda c, t, T: ride_side(c, t, T)),
    (c1,   S[3], phone_notif),
    (S[3], S[4], bridge),
    (S[4], S[5], lambda c, t, T: ride_side(c, t, T, passenger=1.0, cold_from=(split(4, 0.5) - S[4]))),
    (S[5], S[6], mirror),
    (S[6], S[7], lambda c, t, T: face_close(c, t, T, "ghost")),
    (S[7], S[8], altar),
    (S[8], c2,   lambda c, t, T: face_close(c, t, T, "clench")),
    (c2,   S[9], lambda c, t, T: road_forward(c, t, T, 3.2)),
    (S[9], c3,   room),
    (c3,   c4,   lambda c, t, T: phone_done(c, t, T, info_at=split(9, 0.72) - c3)),
    (c4,   S[10], cemetery),
    (S[10], TAIL, lambda c, t, T: phone_done(c, t + 3.0, T, info_at=0, stars_at=3.4,
                                            msg_at=split(10, 0.55) - S[10] + 3.0, msg_end=E[10] - S[10] + 2.6,
                                            end_at=E[10] - S[10] + 3.5)),
    (TAIL, END, window_tail),
]

_grain = None
def grain_layer(i):
    global _grain
    if _grain is None:
        rng = np.random.default_rng(7); _grain = []
        for k in range(4):
            v = rng.integers(0, 255, (H // 2, W // 2), dtype=np.uint8)
            a = 18
            arr = np.zeros((H // 2, W // 2, 4), np.uint8)
            pm = (v.astype(np.uint16) * a // 255).astype(np.uint8)
            arr[..., 0] = pm; arr[..., 1] = pm; arr[..., 2] = pm; arr[..., 3] = a
            surf = cairo.ImageSurface.create_for_data(memoryview(arr), cairo.FORMAT_ARGB32, W // 2, H // 2)
            _grain.append((surf, arr))
    return _grain[i % 4][0]

def badge(c):
    rr(c, 1640, 40, 240, 78, 14, (0.03, 0.03, 0.04), 0.82)
    rrpath(c, 1640, 40, 240, 78, 14); c.set_line_width(3); src(c, (0.8, 0.16, 0.14)); c.stroke()
    text(c, "ĐỪNG DẠ", 1760, 93, 38, (0.9, 0.2, 0.18), bold=True, align="center")

def render(fi, surf=None):
    tg = fi / FPS
    surf = surf or cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    c = cairo.Context(surf)
    rect(c, 0, 0, W, H, (0, 0, 0))
    for a, b, fn in TL:
        if a <= tg < b or (fn is TL[-1][2] and tg >= a):
            c.save(); fn(c, tg - a, b - a); c.restore(); break
    g = cairo.RadialGradient(960, 540, 300, 960, 540, 1150)
    g.add_color_stop_rgba(0, 0, 0, 0, 0); g.add_color_stop_rgba(1, 0, 0, 0, 0.75)
    c.set_source(g); c.paint()
    c.save(); c.scale(2, 2); c.set_source_surface(grain_layer(fi), 0, 0); c.paint(); c.restore()
    badge(c)
    fade = min(cl(tg / 0.8), cl((END - tg) / 1.2))
    if fade < 1: rect(c, 0, 0, W, H, (0, 0, 0), 1 - fade)
    return surf

def worker(args):
    k, f0, f1 = args
    out = f"build/anim/part{k:02d}.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    for fi in range(f0, f1):
        render(fi, surf); surf.flush(); p.stdin.write(bytes(surf.get_data()))
    p.stdin.close(); p.wait()
    return out

if __name__ == "__main__":
    os.makedirs("build/anim", exist_ok=True)
    if sys.argv[1] == "preview":
        from PIL import Image
        times = [float(x) for x in sys.argv[2:]]
        tiles = []
        for tt in times:
            s = render(int(tt * FPS)); s.flush()
            im = Image.frombuffer("RGBA", (W, H), bytes(s.get_data()), "raw", "BGRA", 0, 1).convert("RGB")
            tiles.append(im.resize((640, 360)))
        cols = 3; rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (640 * cols, 360 * rows))
        for i, im in enumerate(tiles): sheet.paste(im, ((i % cols) * 640, (i // cols) * 360))
        sheet.save("build/preview.jpg", quality=88); print("preview ok", len(tiles))
    elif sys.argv[1] == "render":
        from multiprocessing import Pool
        N = int(round(END * FPS)); P = int(os.environ.get("WORKERS") or os.cpu_count() or 4)
        chunks = [(k, k * N // P, (k + 1) * N // P) for k in range(P)]
        with Pool(P) as pool: parts = pool.map(worker, chunks)
        with open("build/anim/list.txt", "w") as f:
            for p in parts: f.write(f"file '{os.path.basename(p)}'\n")
        subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", "build/anim/list.txt", "-c", "copy", "build/anim/video.mp4"])
        # audio: voice + drone + phone sfx
        ping_t, buzz_t, hit_t = c1 + 0.35, S[9] + 0.3, TAIL + 1.6
        amb = (f"anoisesrc=color=brown:amplitude=0.5:d={END},lowpass=f=180,volume=0.35[n];"
               f"sine=f=55:d={END},volume=0.08[s];[n][s]amix=inputs=2:normalize=0,afade=t=in:d=3,afade=t=out:st={END-3}:d=3[amb];"
               f"sine=f=880:d=0.09,volume=0.25[p1];sine=f=1320:d=0.14,volume=0.25,adelay=110|110[p2];[p1][p2]amix=inputs=2:normalize=0,adelay={int(ping_t*1000)}|{int(ping_t*1000)}[ping];"
               f"sine=f=170:d=2.6,volume=0.35,tremolo=f=9:d=1.0,adelay={int(buzz_t*1000)}|{int(buzz_t*1000)}[buzz];"
               f"anoisesrc=color=pink:amplitude=0.8:d=1.6,lowpass=f=500,afade=t=out:st=0.05:d=1.5,adelay={int(hit_t*1000)}|{int(hit_t*1000)}[hn];"
               f"sine=f=42:d=1.8,volume=0.6,afade=t=out:st=0.1:d=1.7,adelay={int(hit_t*1000)}|{int(hit_t*1000)}[hs];"
               f"[1:a]volume=1.25,apad[voice];[voice][amb][ping][buzz][hn][hs]amix=inputs=6:normalize=0:duration=first,atrim=0:{END},alimiter=limit=0.89[a]")
        subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", "build/anim/video.mp4", "-i", "build/voice.wav", "-filter_complex",
                               f"[0:v]subtitles=build/subs.ass[v];{amb}", "-map", "[v]", "-map", "[a]", "-t", f"{END:.2f}",
                               "-c:v", "libx264", "-crf", "24", "-preset", "slow", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                               os.environ.get("OUT", "video_hoathinh.mp4")])
        print("done", round(END, 1), "s ->", os.environ.get("OUT", "video_hoathinh.mp4"))
