"""Voice-over + timings + subtitles from a script (one line = one subtitle = one voice clip).

python tts.py [script.txt]  -> build/voice.wav, build/segments.json, build/subs.ass
Env: VOICE (edge-tts voice, default vi-VN-NamMinhNeural; female: vi-VN-HoaiMyNeural), FONT (subtitle font).
Clips already in build/tts/ are reused: delete one to regenerate that line (delete all after editing the script).
"""
import asyncio, json, subprocess, os, sys
import edge_tts, ssl
if os.environ.get("SSL_CERT_FILE"):  # máy sau proxy (cloud): tin thêm chứng chỉ của proxy
    import edge_tts.communicate as _ec
    _ec.SSL_CTX = ssl.create_default_context(cafile=os.environ["SSL_CERT_FILE"])

VOICE = os.environ.get("VOICE", "vi-VN-NamMinhNeural")
TEMPO = 0.93   # slow the voice a little for a storytelling pace
GAP = 0.55     # silence between lines (s)
SUB_FONT = os.environ.get("FONT") or ("Segoe UI" if sys.platform == "win32" else "Noto Sans")
SCRIPT = sys.argv[1] if len(sys.argv) > 1 else "script.txt"
os.makedirs("build/tts", exist_ok=True)
lines = [l.strip() for l in open(SCRIPT, encoding="utf-8") if l.strip()]

def dur(p):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p]).decode().strip())

async def main():
    for i, l in enumerate(lines):
        out = f"build/tts/{i:02d}.mp3"
        if os.path.exists(out) and os.path.getsize(out) > 1000: continue
        for attempt in range(4):
            try:
                await edge_tts.Communicate(l, VOICE).save(out); break  # no pitch/rate args: the service rejects them for vi voices
            except Exception as e:
                print("retry", i, attempt, type(e).__name__); await asyncio.sleep(3)
        else: sys.exit("failed line %d" % i)
    gap = GAP
    t, segs, parts = 0.0, [], []
    for i, l in enumerate(lines):
        p = f"build/tts/{i:02d}.mp3"
        d = dur(p) / TEMPO
        segs.append({"i": i, "start": t, "end": t + d, "text": l})
        parts.append(p)
        t += d + gap
    json.dump(segs, open("build/segments.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # concat with silence gaps
    inputs, filt = [], ""
    for i, p in enumerate(parts):
        inputs += ["-i", p]
        filt += f"[{i}:a]aresample=44100,atempo={TEMPO},apad=pad_dur={gap}[a{i}];"
    filt += "".join(f"[a{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=0:a=1[out]"
    subprocess.check_call(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", filt, "-map", "[out]", "build/voice.wav"])
    write_ass(segs)
    print("total", round(t, 2))
    for s in segs: print(round(s["start"], 1), round(s["end"], 1), s["text"][:40])

def write_ass(segs):
    def ts(x):
        return f"{int(x // 3600)}:{int(x % 3600 // 60):02d}:{x % 60:05.2f}"
    def wrap(s, n=48):  # split long lines into two balanced rows
        if len(s) <= n: return s
        w = s.split(); best = None
        for i in range(1, len(w)):
            a, b = " ".join(w[:i]), " ".join(w[i:]); sc = abs(len(a) - len(b))
            if best is None or sc < best[0]: best = (sc, a, b)
        return best[1] + r"\N" + best[2]
    ass = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,{SUB_FONT},54,&H00F0F0F0,&H000000FF,&H00000000,&HA0000000,0,0,0,0,100,100,0,0,3,14,0,2,200,200,70,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    for s in segs:
        ass += f"Dialogue: 0,{ts(s['start'])},{ts(s['end'] + 0.2)},Sub,,0,0,0,,{wrap(s['text'])}\n"
    open("build/subs.ass", "w", encoding="utf-8").write(ass)

asyncio.run(main())
