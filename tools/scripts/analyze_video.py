"""Analyze a video so Claude can "watch" it.

Produces, in <out>/:
  meta.json        - ffprobe info (resolution, fps, codecs, duration)
  scenes.json      - cut list (start/end seconds + timecode) from PySceneDetect
  frames/          - one keyframe per scene (JPG, 640px wide)
  contact_*.jpg    - contact sheets (grids of keyframes with timestamps)
  silences.json    - silent stretches (ffmpeg silencedetect)
  loudness.json    - integrated loudness / true peak (EBU R128)
  transcript.json  - Whisper transcript with word timestamps (GPU)
  transcript.srt   - subtitles
  report.md        - short human-readable summary

Usage:
  python analyze_video.py input.mp4 [--out DIR] [--lang sr] [--model large-v3-turbo]
                          [--no-transcribe] [--threshold 3] [--max-frames 200]
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def add_cuda_dll_dirs():
    # faster-whisper (CTranslate2) needs cuBLAS/cuDNN; torch cu128 ships them in torch/lib.
    # CTranslate2 is built for CUDA 12, so also add nvidia-cublas-cu12's bin dir.
    try:
        import torch  # noqa: F401
        site = Path(torch.__file__).parent.parent
        dirs = [Path(torch.__file__).parent / "lib"] + sorted((site / "nvidia").glob("*/bin"))
        for lib in dirs:
            if lib.exists() and hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(lib))
                os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")
        return torch.cuda.is_available()
    except Exception:
        return False


def tc(sec, fps=25.0):
    h = int(sec // 3600); m = int(sec % 3600 // 60); s = int(sec % 60)
    f = int(round((sec - int(sec)) * fps))
    return f"{h:02d}:{m:02d}:{s:02d}:{f:02d}"


def srt_ts(sec):
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def probe(path):
    r = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)])
    data = json.loads(r.stdout or "{}")
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})
    fps = 25.0
    if v.get("avg_frame_rate") and v["avg_frame_rate"] != "0/0":
        n, d = v["avg_frame_rate"].split("/")
        fps = float(n) / float(d) if float(d) else fps
    return {
        "duration": float(data.get("format", {}).get("duration", 0) or 0),
        "size_mb": round(int(data.get("format", {}).get("size", 0) or 0) / 1e6, 1),
        "width": v.get("width"), "height": v.get("height"), "fps": round(fps, 3),
        "video_codec": v.get("codec_name"), "pix_fmt": v.get("pix_fmt"),
        "audio_codec": a.get("codec_name"), "sample_rate": a.get("sample_rate"), "channels": a.get("channels"),
        "has_audio": bool(a),
    }


def detect_scenes(path, threshold):
    from scenedetect import AdaptiveDetector, ContentDetector, detect
    scenes = detect(str(path), AdaptiveDetector(adaptive_threshold=threshold), show_progress=False)
    if not scenes:
        scenes = detect(str(path), ContentDetector(), show_progress=False)
    sec = lambda x: float(x.seconds) if hasattr(type(x), "seconds") else x.get_seconds()
    return [(sec(s), sec(e)) for s, e in scenes]


def extract_frames(path, scenes, out, fps, max_frames):
    fdir = out / "frames"; fdir.mkdir(exist_ok=True)
    for old in fdir.glob("scene_*.jpg"):
        old.unlink()
    step = max(1, len(scenes) // max_frames + (1 if len(scenes) % max_frames else 0)) if len(scenes) > max_frames else 1
    items = []
    for i, (s, e) in enumerate(scenes):
        if i % step:
            continue
        t = s + (e - s) / 2
        fp = fdir / f"scene_{i+1:03d}_{t:08.2f}s.jpg"
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
             "-vf", "scale=640:-2", "-q:v", "3", str(fp)])
        if fp.exists():
            items.append({"scene": i + 1, "time": round(t, 2), "timecode": tc(t, fps), "file": str(fp)})
    return items


def contact_sheets(frames, out, per_sheet=20, cols=5):
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return []
    sheets = []
    for n in range(0, len(frames), per_sheet):
        chunk = frames[n:n + per_sheet]
        imgs = [Image.open(f["file"]).convert("RGB") for f in chunk]
        w = 320; h = int(imgs[0].height * w / imgs[0].width)
        rows = (len(imgs) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * w, rows * (h + 22)), (20, 20, 20))
        d = ImageDraw.Draw(sheet)
        for k, (im, f) in enumerate(zip(imgs, chunk)):
            x, y = (k % cols) * w, (k // cols) * (h + 22)
            sheet.paste(im.resize((w, h)), (x, y + 22))
            d.text((x + 4, y + 4), f"#{f['scene']}  {f['timecode']}", fill=(255, 220, 0))
        p = out / f"contact_{n // per_sheet + 1:02d}.jpg"
        sheet.save(p, quality=85)
        sheets.append(str(p))
    return sheets


def silences(path):
    r = run(["ffmpeg", "-hide_banner", "-i", str(path), "-af", "silencedetect=noise=-35dB:d=0.6", "-f", "null", "-"])
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", r.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", r.stderr)]
    return [{"start": round(s, 2), "end": round(e, 2), "dur": round(e - s, 2)} for s, e in zip(starts, ends)]


def loudness(path):
    r = run(["ffmpeg", "-hide_banner", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"])
    tail = r.stderr[-1500:]
    get = lambda pat: (m.group(1) if (m := re.search(pat, tail)) else None)
    return {"integrated_LUFS": get(r"I:\s+(-?[\d.]+) LUFS"), "LRA_LU": get(r"LRA:\s+([\d.]+) LU"),
            "true_peak_dBFS": get(r"Peak:\s+(-?[\d.]+) dBFS")}


def transcribe(path, model_name, lang, cuda):
    from faster_whisper import WhisperModel
    device, ctype = ("cuda", "float16") if cuda else ("cpu", "int8")
    import numpy as np
    # Decode with ffmpeg (avoids PyAV version issues): 16 kHz mono float32
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
                          "-f", "f32le", "-"], capture_output=True).stdout
    audio = np.frombuffer(raw, dtype=np.float32)
    model = WhisperModel(model_name, device=device, compute_type=ctype)
    segs, info = model.transcribe(audio, language=lang, word_timestamps=True, vad_filter=True)
    out = []
    for s in segs:
        out.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(),
                    "words": [{"w": w.word, "s": round(w.start, 2), "e": round(w.end, 2)} for w in (s.words or [])]})
    return {"language": info.language, "prob": round(info.language_probability, 2), "device": device, "segments": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out")
    ap.add_argument("--lang", default=None, help="e.g. sr, en (default: auto-detect)")
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--no-transcribe", action="store_true")
    ap.add_argument("--threshold", type=float, default=3.0, help="adaptive cut sensitivity (lower = more cuts)")
    ap.add_argument("--max-frames", type=int, default=200)
    a = ap.parse_args()

    src = Path(a.input).resolve()
    out = Path(a.out).resolve() if a.out else src.parent / f"{src.stem}_analysis"
    out.mkdir(parents=True, exist_ok=True)
    cuda = add_cuda_dll_dirs()

    print("[1/6] probing"); meta = probe(src)
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("[2/6] detecting scenes"); scenes = detect_scenes(src, a.threshold) or [(0.0, meta["duration"])]
    sc = [{"scene": i + 1, "start": round(s, 2), "end": round(e, 2), "dur": round(e - s, 2),
           "tc_in": tc(s, meta["fps"]), "tc_out": tc(e, meta["fps"])} for i, (s, e) in enumerate(scenes)]
    (out / "scenes.json").write_text(json.dumps(sc, indent=2), encoding="utf-8")

    print(f"[3/6] extracting keyframes ({len(scenes)} scenes)")
    frames = extract_frames(src, scenes, out, meta["fps"], a.max_frames)
    sheets = contact_sheets(frames, out)

    sil, loud = [], {}
    if meta["has_audio"]:
        print("[4/6] audio: silences + loudness"); sil = silences(src); loud = loudness(src)
    (out / "silences.json").write_text(json.dumps(sil, indent=2), encoding="utf-8")
    (out / "loudness.json").write_text(json.dumps(loud, indent=2), encoding="utf-8")

    tr = None
    if meta["has_audio"] and not a.no_transcribe:
        print(f"[5/6] transcribing ({'GPU' if cuda else 'CPU'}, {a.model})")
        tr = transcribe(src, a.model, a.lang, cuda)
        (out / "transcript.json").write_text(json.dumps(tr, indent=2, ensure_ascii=False), encoding="utf-8")
        with open(out / "transcript.srt", "w", encoding="utf-8") as f:
            for i, s in enumerate(tr["segments"], 1):
                f.write(f"{i}\n{srt_ts(s['start'])} --> {srt_ts(s['end'])}\n{s['text']}\n\n")

    print("[6/6] report")
    durs = [s["dur"] for s in sc]
    lines = [f"# Analysis: {src.name}", "",
             f"- Duration: {meta['duration']:.1f}s, {meta['width']}x{meta['height']} @ {meta['fps']} fps, {meta['video_codec']}",
             f"- Scenes: {len(sc)}, avg shot {sum(durs)/len(durs):.2f}s, shortest {min(durs):.2f}s, longest {max(durs):.2f}s",
             f"- Cuts per minute: {len(sc) / max(meta['duration'] / 60, 1e-6):.1f}"]
    if loud:
        lines.append(f"- Loudness: {loud.get('integrated_LUFS')} LUFS, true peak {loud.get('true_peak_dBFS')} dBFS")
    if sil:
        lines.append(f"- Silences >0.6s: {len(sil)} (total {sum(s['dur'] for s in sil):.1f}s)")
    if tr:
        words = sum(len(s['words']) for s in tr['segments'])
        lines.append(f"- Speech: language {tr['language']} ({tr['prob']}), {words} words, "
                     f"{words / max(meta['duration'] / 60, 1e-6):.0f} wpm")
    lines += ["", "Contact sheets:"] + [f"- {p}" for p in sheets]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines)); print(f"\nOutput: {out}")


if __name__ == "__main__":
    sys.exit(main())
