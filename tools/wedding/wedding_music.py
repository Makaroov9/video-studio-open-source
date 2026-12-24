"""Analyze a song for a beat-synced wedding highlight / spot.

  python wedding_music.py <song.mp3|wav> [--out song_grid.json] [--sections 0 (auto)]

Writes <song>_grid.json and <song>_energy.png:
  tempo, beats[], downbeats[] (bar starts, 4/4 assumed), bars[], energy per beat (0..1),
  sections[] {start,end,bars,energy:'low|mid|high', suggested cut length in beats},
  peaks[] (biggest energy rises = drops / chorus entries), quiet[] (good places for vows / speech audio)
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np


def load(path, sr=22050):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32), sr


def main():
    import librosa
    ap = argparse.ArgumentParser()
    ap.add_argument("song"); ap.add_argument("--out"); ap.add_argument("--sections", type=int, default=0)
    a = ap.parse_args()
    src = Path(a.song).resolve()
    y, sr = load(src)
    dur = len(y) / sr
    hop = 512
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo, beat_f = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=hop, units="frames")
    tempo = float(np.atleast_1d(tempo)[0])
    beats = librosa.frames_to_time(beat_f, sr=sr, hop_length=hop)
    if len(beats) < 8:
        raise SystemExit("not enough beats detected")
    # tempo from the actual beat spacing (more exact than the global estimate)
    # slope of beat time vs beat index = beat period (immune to hop-size quantisation jitter)
    period = float(np.polyfit(np.arange(len(beats)), beats, 1)[0])
    tempo = 60.0 / period
    # extend the grid over beat-less intro/outro (pads, rubato) assuming steady tempo
    pre = np.arange(beats[0] - period, -1e-6, -period)[::-1]
    post = np.arange(beats[-1] + period, dur - 0.05, period)
    n_pre = len(pre)
    beats = np.r_[pre, beats, post]
    beat_f = librosa.time_to_frames(beats, sr=sr, hop_length=hop)
    # energy per beat (RMS) and low-frequency (kick) strength per beat
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    low = S[freqs < 150].mean(0)
    bnd = np.r_[beat_f, len(rms)]
    e_beat = np.array([rms[bnd[i]:max(bnd[i] + 1, bnd[i + 1])].mean() for i in range(len(beat_f))])
    low_beat = np.array([low[bnd[i]:min(bnd[i] + 3, len(low))].mean() for i in range(len(beat_f))])
    # downbeat phase: which of the 4 beat positions carries the most kick + onset energy
    on_beat = onset[np.minimum(beat_f, len(onset) - 1)]
    strength = low_beat / (low_beat.max() + 1e-9) + on_beat / (on_beat.max() + 1e-9)
    phase = int(np.argmax([strength[p::4].mean() for p in range(4)]))
    downbeats = beats[phase::4]
    # smoothed energy 0..1
    e_db = 20 * np.log10(e_beat + 1e-6)
    k = 8
    e_s = np.convolve(e_db, np.ones(k) / k, mode="same")
    e_n = (e_s - np.percentile(e_s, 5)) / (np.percentile(e_s, 95) - np.percentile(e_s, 5) + 1e-6)
    e_n = np.clip(e_n, 0, 1)
    # sections: structural segmentation on beat-synchronous chroma + mfcc, snapped to bars
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=hop, n_mfcc=13)
    feat = np.vstack([librosa.util.sync(chroma, beat_f), librosa.util.sync(mfcc, beat_f) / 50])
    nsec = a.sections or int(np.clip(round(dur / 22), 3, 12))
    bounds = librosa.segment.agglomerative(feat, nsec)
    bt = [beats[min(b, len(beats) - 1)] for b in bounds] + [dur]
    snapped = sorted({float(downbeats[np.argmin(np.abs(downbeats - t))]) for t in bt[:-1]} | {0.0})
    snapped = [t for i, t in enumerate(snapped) if i == 0 or t - snapped[i - 1] > 4 * 60 / tempo]
    edges = snapped + [dur]
    sections = []
    for i in range(len(edges) - 1):
        s0, s1 = edges[i], edges[i + 1]
        sel = (beats >= s0) & (beats < s1)
        en = float(e_n[sel].mean()) if sel.any() else 0.0
        level = "high" if en > 0.66 else "mid" if en > 0.38 else "low"
        cut = {"high": 2, "mid": 4, "low": 8}[level]
        if sections and sections[-1]["level"] == level:  # merge neighbours with the same energy level
            prev = sections[-1]; prev["end"] = round(s1, 3)
            sel2 = (beats >= prev["start"]) & (beats < s1)
            prev["energy"] = round(float(e_n[sel2].mean()), 2)
            prev["bars"] = int(((downbeats >= prev["start"]) & (downbeats < s1)).sum())
            continue
        sections.append({"start": round(s0, 3), "end": round(s1, 3), "bars": int(((downbeats >= s0) & (downbeats < s1)).sum()),
                         "energy": round(en, 2), "level": level, "cut_every_beats": cut})
    # peaks: biggest energy rises over 2 bars (drops, chorus entries)
    rise = np.r_[np.zeros(8), e_n[8:] - e_n[:-8]]
    peaks = []
    for i in np.argsort(-rise):
        t = float(beats[i])
        if rise[i] < 0.15 or any(abs(t - p["time"]) < 8 for p in peaks):
            continue
        db = float(downbeats[np.argmin(np.abs(downbeats - t))])
        peaks.append({"time": round(db, 3), "rise": round(float(rise[i]), 2)})
        if len(peaks) >= 5:
            break
    quiet = [{"start": s["start"], "end": s["end"]} for s in sections if s["level"] == "low"]
    grid = {"song": str(src), "duration": round(dur, 3), "tempo": round(tempo, 2), "beat": round(60 / tempo, 4),
            "downbeat_phase": phase, "extrapolated_intro_beats": int(n_pre), "beats": [round(float(b), 3) for b in beats],
            "downbeats": [round(float(b), 3) for b in downbeats], "energy_per_beat": [round(float(x), 3) for x in e_n],
            "sections": sections, "peaks": sorted(peaks, key=lambda p: p["time"]), "quiet": quiet}
    out = Path(a.out) if a.out else src.with_name(src.stem + "_grid.json")
    out.write_text(json.dumps(grid, indent=1), encoding="utf-8")
    # energy plot
    from PIL import Image, ImageDraw
    W, H = 1400, 300
    im = Image.new("RGB", (W, H), (18, 18, 18)); d = ImageDraw.Draw(im)
    X = lambda t: int(t / dur * (W - 20)) + 10
    for s in sections:
        col = {"low": (40, 70, 120), "mid": (120, 100, 40), "high": (150, 50, 50)}[s["level"]]
        d.rectangle([X(s["start"]), 40, X(s["end"]), H - 30], fill=col)
        d.text((X(s["start"]) + 3, 44), f"{s['level']} /{s['cut_every_beats']}b", fill=(230, 230, 230))
    pts = [(X(b), int(H - 30 - e * (H - 80))) for b, e in zip(beats, e_n)]
    d.line(pts, fill=(255, 220, 0), width=2)
    for p in peaks:
        d.line([X(p["time"]), 30, X(p["time"]), H - 30], fill=(255, 255, 255), width=1)
    for t in range(0, int(dur) + 1, 15):
        d.text((X(t), H - 22), f"{t // 60}:{t % 60:02d}", fill=(160, 160, 160))
    d.text((10, 10), f"{src.name}  {tempo:.1f} BPM  {len(sections)} sections  (white = drops/peaks)", fill=(255, 255, 255))
    png = out.with_name(src.stem + "_energy.png"); im.save(png)
    print(f"{src.name}: {dur:.1f}s, {tempo:.1f} BPM, {len(beats)} beats, {len(downbeats)} bars")
    for s in sections:
        print(f"  {s['start']:7.2f}-{s['end']:7.2f}s  {s['bars']:>3} bars  {s['level']:<4} energy {s['energy']:.2f}  -> cut every {s['cut_every_beats']} beats")
    print("  peaks:", [p["time"] for p in grid["peaks"]])
    print(f"grid: {out}\nplot: {png}")


if __name__ == "__main__":
    main()
