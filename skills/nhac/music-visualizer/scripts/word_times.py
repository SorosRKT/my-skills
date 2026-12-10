"""Dựng LRC có mốc từng chữ (karaoke tô bám giọng) từ LRC theo câu + kết quả nghe của align_lyrics.py.

Khớp lời với mốc chữ Whisper (bỏ dấu để so); chữ không khớp thì nội suy theo thời lượng có giọng;
chữ rơi vào khoảng lặng thì dời tới lúc cất giọng; chữ có khoảng lặng ≥ 0.25 s phía sau thì ghi mốc dừng.
Dùng: word_times.py song.lrc tx.json tx_vocals.wav out.lrc [chinh_tay.json]
chinh_tay.json: {"mốc câu (2 số lẻ)": {"starts": [mốc từng chữ], "end": mốc hết câu}} cho câu Whisper nghe sai."""
import sys, json, re, difflib, subprocess, unicodedata
import numpy as np

def norm(w):
    w = unicodedata.normalize("NFD", w.lower().replace("đ", "d"))
    return "".join(c for c in w if c.isalnum() and unicodedata.category(c) != "Mn")

lrc, txp, voc, outp = sys.argv[1:5]
ovr = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else {}
items = []
for line in open(lrc, encoding="utf-8"):
    m = re.match(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)", line.strip())
    if m:
        items.append((int(m[1]) * 60 + float(m[2]), m[3].strip()))
items.sort()
tw = [(w[0], w[1], w[2].strip()) for s in json.load(open(txp)) for w in s["words"]]
a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", voc, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                 capture_output=True, check=True).stdout, np.float32)
n = len(a) // 160
env = np.sqrt((a[:n * 160].reshape(n, 160) ** 2).mean(1))
env = np.convolve(env / (np.percentile(env, 97) + 1e-9), np.ones(5) / 5, "same")
voiced = env > 0.12
cum = np.concatenate([[0], np.cumsum(voiced)]) * 0.01  # thời lượng có giọng tích luỹ

def vt(t):
    return float(np.interp(t * 100, np.arange(len(cum)), cum))

def vt_inv(v):
    return float(np.interp(v, cum, np.arange(len(cum)) / 100.0))

def voiced_end(t0, t1):
    i0, i1 = int(t0 * 100), int(t1 * 100)
    idx = np.where(voiced[i0:i1])[0]
    return (i0 + idx[-1]) / 100 + 0.05 if len(idx) else t1

out = []
for k, (t, txt) in enumerate(items):
    tag = "[%02d:%05.2f]" % divmod(t, 60)
    if not txt:
        out.append(tag); continue
    e = items[k + 1][0] if k + 1 < len(items) else t + 6
    toks = txt.split()
    N = len(toks)
    key = "%.2f" % t
    if key in ovr:
        st = ovr[key]["starts"]; end = ovr[key]["end"]
        ends = st[1:] + [end]
    else:
        cand = [w for w in tw if t - 0.6 <= w[0] < e - 0.1]
        A, B = [norm(x) for x in toks], [norm(w[2]) for w in cand]
        st = [None] * N; wend = [None] * N
        sm = difflib.SequenceMatcher(None, A, B, autojunk=False)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
                for d in range(i2 - i1):
                    st[i1 + d] = cand[j1 + d][0]; wend[i1 + d] = cand[j1 + d][1]
        if st[0] is None or st[0] < t:
            st[0] = max(t, st[0] or t)
        # cuối câu
        if wend[-1] is not None:
            end = min(wend[-1], e - 0.05)
        else:
            last = max(x for x in st if x is not None)
            end = min(voiced_end(last, e - 0.05), e - 0.05)
        # bỏ mốc lộn xộn (không tăng dần)
        prev = -1
        for i in range(N):
            if st[i] is not None:
                if st[i] <= prev or st[i] >= end:
                    st[i] = None
                else:
                    prev = st[i]
        st[0] = st[0] if st[0] is not None else t
        anchors = [(i, st[i]) for i in range(N) if st[i] is not None] + [(N, end)]
        for (i0, t0), (i1, t1) in zip(anchors, anchors[1:]):
            v0, v1 = vt(t0), vt(t1)
            for i in range(i0 + 1, i1):
                st[i] = vt_inv(v0 + (v1 - v0) * (i - i0) / (i1 - i0))
        ends = []
        for i in range(N):
            nx = st[i + 1] if i + 1 < N else end
            we = wend[i]
            ends.append(min(nx, we) if (we is not None and nx - we > 0.4) else nx)
    # chữ rơi vào khoảng lặng: dời tới lúc giọng cất lên thật
    for i in range(N):
        nx = st[i + 1] if i + 1 < N else end
        i0 = int(st[i] * 100)
        if env[i0:i0 + 12].mean() < 0.15:
            j = np.where(env[i0:int((nx - 0.05) * 100)] > 0.3)[0]
            if len(j):
                st[i] = (i0 + j[0]) / 100
    ends = [min(ends[i], st[i + 1]) if i + 1 < N else ends[i] for i in range(N)]
    ends = [max(ends[i], st[i] + 0.08) for i in range(N)]
    # chữ kết thúc khi giọng ngắt (khoảng lặng ≥ 0.25 s trước chữ sau) → tô dừng đúng lúc ngắt
    for i in range(N):
        nx = st[i + 1] if i + 1 < N else end
        i0, i1 = int((st[i] + 0.1) * 100), int(nx * 100)
        sil = ~voiced[i0:i1]
        run = 0
        for jj, q in enumerate(sil):
            run = run + 1 if q else 0
            if run >= 25:
                ends[i] = min(ends[i], max(st[i] + 0.12, (i0 + jj - 24) / 100 + 0.05))
                break
    if abs(st[0] - t) > 0.3:
        t = st[0] - 0.08
        tag = "[%02d:%05.2f]" % divmod(t, 60)
    body = ""
    for i in range(N):
        body += "<%02d:%05.2f>%s " % (*divmod(st[i], 60), toks[i])
        if i + 1 < N and st[i + 1] - ends[i] > 0.05:
            body += "<%02d:%05.2f> " % divmod(ends[i], 60)  # mốc trống = chữ trước dừng ở đây
    body += "<%02d:%05.2f>" % divmod(end, 60)
    out.append(tag + body)
    print("%7.2f %s" % (t, " ".join("%s@%.2f" % (toks[i], st[i]) for i in range(N))), "| hết %.2f" % end)
open(outp, "w", encoding="utf-8").write("\n".join(out) + "\n")
