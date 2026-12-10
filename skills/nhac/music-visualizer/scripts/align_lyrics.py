#!/usr/bin/env python3
"""Khớp lời có sẵn với bài nhạc → file .lrc có mốc thời gian (cho `lrc` trong config).

Bước: tách giọng hát (Demucs) → nghe lấy mốc từng từ (faster-whisper) → khớp với lời người dùng đưa
(chữ lấy theo lời người dùng, chỉ lấy thời gian) → chèn câu bị sót, ngắt khối theo khổ và khoảng nghỉ.

Cần:  pip install demucs faster-whisper  (dùng torch CPU; lần đầu tải model ~1.5 GB)
Dùng: python3 align_lyrics.py nhac.mp3 loi.txt ra.lrc [--model medium]
loi.txt: mỗi câu một dòng, các khổ cách nhau một dòng trống. Câu quá dài nên tự tách đôi.
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile, unicodedata
from difflib import SequenceMatcher

import numpy as np


def transcribe(vocals, model_size):
    from faster_whisper import WhisperModel
    a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", vocals, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                     capture_output=True, check=True).stdout, np.float32)
    m = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)
    segs, _ = m.transcribe(a, language="vi", vad_filter=True, vad_parameters={"min_silence_duration_ms": 400},
                           beam_size=5, condition_on_previous_text=False, word_timestamps=True)
    res = []
    for s in segs:
        res.append({"start": s.start, "end": s.end, "text": s.text.strip(),
                    "words": [(w.start, w.end, w.word) for w in (s.words or [])]})
        print(f"  {s.start:7.2f} {s.text.strip()}", flush=True)
    return res


def norm(s):
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return " ".join("".join(c if c.isalnum() else " " for c in s).split())


def vocal_onsets(vocals):
    """Mốc giọng bắt đầu cất lên (sau ≥0.25 s im lặng), đo trên bản giọng đã tách. Trả về (mốc, thời gian, năng lượng)."""
    a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", vocals, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                     capture_output=True, check=True).stdout, np.float32)
    hop = 160  # 10 ms
    n = len(a) // hop
    env = np.sqrt((a[:n * hop].reshape(n, hop) ** 2).mean(1))
    env = env / (np.percentile(env, 97) + 1e-9)
    voiced = env > 0.12
    quiet = np.convolve(~voiced, np.ones(25), "full")[:n] >= 25  # 0.25 s im lặng liền trước
    on = [i * 0.01 for i in range(1, n) if voiced[i] and quiet[i - 1]]
    return on


def snap_to_onsets(picked, onsets):
    """Kéo mốc mỗi câu về lúc giọng cất lên. Câu khớp được: mốc cất giọng gần nhất trong 1.2 s trước.
    Câu tự chèn (ước lượng): mốc cất giọng sớm nhất sau câu trước."""
    out, prev = [], -10.0
    for a, b, li, sc in picked:
        if sc > 0:
            c = [o for o in onsets if max(prev + 0.6, a - 1.2) <= o <= a + 0.1]
            na = c[-1] if c else a
        else:
            c = [o for o in onsets if max(prev + 1.5, a - 4.0) <= o <= a + 0.3]
            na = c[0] if c else a
        out.append((na, b, li, sc))
        prev = na
    return out


def align(segments, lyr, per=4, onsets=None):
    stanzas = [[l.strip() for l in b.splitlines() if l.strip()] for b in open(lyr, encoding="utf-8").read().split("\n\n")]
    stanzas = [s for s in stanzas if s]
    lines = []  # (text, stanza, idx in stanza, block id in stanza)
    for si, st in enumerate(stanzas):
        size = math.ceil(len(st) / math.ceil(len(st) / per))
        for j, t in enumerate(st):
            lines.append((t, si, j, j // size))
    words = []
    for seg in segments:
        for a, b, w in seg["words"]:
            for p in norm(w).split():
                words.append((a, b, p))
    cands = []
    for li, (t, *_rest) in enumerate(lines):
        ln = norm(t)
        n = len(ln.split())
        for i in range(len(words)):
            best = (0, 0)
            for L in range(max(1, n - 2), n + 3):
                if i + L > len(words):
                    break
                sc = SequenceMatcher(None, ln, " ".join(w[2] for w in words[i:i + L])).ratio()
                if sc > best[0]:
                    best = (sc, L)
            if best[0] >= 0.7:
                cands.append((best[0], li, i, i + best[1]))
    cands.sort(key=lambda c: c[0] * (0.7 + 0.3 * min(1.0, len(norm(lines[c[1]][0]).split()) / 8)), reverse=True)  # ưu tiên câu dài
    used = [False] * len(words)
    picked = []
    for sc, li, i, j in cands:
        if any(used[i:j]):
            continue
        for x in range(i, j):
            used[x] = True
        for x in range(i, i + max(1, (j - i) // 2)):  # bỏ phần đầu bị nghe lệch xa (khoảng lặng > 2 s)
            if x + 1 < j and words[x + 1][0] - words[x][0] > 6.0:
                i = x + 1
        picked.append((words[i][0], words[j - 1][1], li, sc))
    picked.sort()
    # chèn câu bị sót trong cùng khổ: giữa hai câu đã khớp, hoặc ngay trước câu đầu khớp được của khổ
    extra = []
    for k, (a, b, li, sc) in enumerate(picked):
        t, si, j, bi = lines[li]
        prev = picked[k - 1] if k else None
        pt = lines[prev[2]] if prev else None
        if prev and pt[1] == si and j - pt[2] == 2 and a - prev[1] < 10 and a - prev[0] > 5:
            extra.append(((prev[0] + a) / 2 + (a - prev[0]) * 0.05, (prev[0] + a) / 2 + 3, li - 1, 0))
        elif j >= 1 and (not prev or pt[1] != si or pt[2] >= j) and (not prev or a - prev[1] > 1.0):
            gap = min(j, 2)
            for g in range(gap, 0, -1):
                st = a - 3.6 * g
                if prev:
                    st = max(st, prev[1] + 0.05 + (gap - g) * (a - prev[1]) / gap)
                extra.append((st, st + 2, li - g, 0))
        # câu cuối khổ bị sót: chèn ngay sau câu cuối khớp được của khổ (nếu còn chỗ trước câu kế)
        nxt = picked[k + 1] if k + 1 < len(picked) else None
        nt = lines[nxt[2]] if nxt else None
        size = len(stanzas[si])
        if j + 1 < size and (not nxt or nt[1] != si or nt[2] <= j):
            limit = nxt[0] - 0.5 if nxt else b + 10
            free = [w for x, w in enumerate(words) if not used[x] and b < w[0] < min(limit, b + 7)]
            for g in range(1, min(2, size - 1 - j, len(free) // 3) + 1):  # chỉ chèn khi còn tiếng hát chưa gán
                st = max(b + 0.1 + (g - 1) * 2.6, free[0][0] - 0.1 if g == 1 else 0)
                if st + 1.5 < limit:
                    extra.append((st, st + 2.5, li + g, 0))
    picked = sorted(picked + extra)
    if onsets:
        picked = snap_to_onsets(picked, onsets)
    for e in extra:
        print("  chèn câu sót:", round(e[0], 2), lines[e[2]][0])
    res = []
    for k, (a, b, li, sc) in enumerate(picked):
        t, si, j, bi = lines[li]
        res.append(f"[{int(a // 60):02d}:{a % 60:05.2f}]{t}")
        nxt = picked[k + 1] if k + 1 < len(picked) else None
        if nxt is None or nxt[0] - b > 5:
            e = b + 2.5
            res.append(f"[{int(e // 60):02d}:{e % 60:05.2f}]")
        else:
            t2, si2, j2, bi2 = lines[nxt[2]]
            if (si2, bi2) != (si, bi) or j2 <= j:
                e = nxt[0] - 0.05
                res.append(f"[{int(e // 60):02d}:{e % 60:05.2f}]")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("lyrics")
    ap.add_argument("out")
    ap.add_argument("--model", default="medium", help="model Whisper: small (nhanh) / medium (chuẩn hơn)")
    ap.add_argument("--no-separate", action="store_true", help="bỏ bước tách giọng (nhạc mộc, giọng rõ)")
    ap.add_argument("--save-json", help="lưu kết quả nghe để chạy khớp lại nhanh (--from-json)")
    ap.add_argument("--from-json", help="dùng kết quả nghe đã lưu, bỏ qua tách giọng + nghe")
    ap.add_argument("--vocals", help="file giọng đã tách (dùng với --from-json để chỉnh mốc theo lúc cất giọng)")
    a = ap.parse_args()
    vocals = a.vocals
    if a.from_json:
        segs = json.load(open(a.from_json, encoding="utf-8"))
    else:
        vocals = a.audio
        tmp = tempfile.mkdtemp(prefix="lyr_")
        if not a.no_separate:
            print("tách giọng hát (Demucs)...", flush=True)
            subprocess.run([sys.executable, "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs", "-o", tmp, a.audio], check=True)
            name = os.path.splitext(os.path.basename(a.audio))[0]
            vocals = os.path.join(tmp, "htdemucs", name, "vocals.wav")
        print("nghe lời (Whisper)...", flush=True)
        segs = transcribe(vocals, a.model)
        if a.save_json:
            json.dump(segs, open(a.save_json, "w", encoding="utf-8"), ensure_ascii=False)
            if not a.no_separate:  # giữ lại file giọng để chỉnh lại sau
                keep = os.path.splitext(a.save_json)[0] + "_vocals.wav"
                shutil.copy(vocals, keep)
                print("giữ file giọng:", keep)
    onsets = vocal_onsets(vocals) if vocals and (not a.no_separate or a.vocals) else None
    res = align(segs, a.lyrics, onsets=onsets)
    open(a.out, "w", encoding="utf-8").write("\n".join(res) + "\n")
    print("xong:", a.out, f"({sum(1 for r in res if not r.endswith(']'))} câu)")


if __name__ == "__main__":
    main()
