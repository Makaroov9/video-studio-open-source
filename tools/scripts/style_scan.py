"""Scan a REFERENCE video into a reusable editing "style recipe" (for cloning its look/pacing).

Runs the normal analysis (scenes, keyframes, contact sheets, loudness, silences, transcript) and adds:
  - transitions/cut_###.jpg  strip of frames around every cut + a guessed transition type
  - hook.jpg                 dense frames of the first 3 seconds (the hook)
  - music beat grid (BPM) and how many cuts land on beats
  - per-shot camera motion (static / pan / zoom in / zoom out / shake) from optical flow
  - per-shot + global colour palette, brightness, saturation, contrast, warm/cool, letterbox
  - recipe.json              all numbers in one file (STYLE.md is then written by Claude)

Usage:
  python style_scan.py <video> --name <style-name> [--lang sr] [--no-transcribe] [--threshold 3]
  python style_scan.py <my_output.mp4> --name <style>-check --compare <style-name>   # QA vs reference
Output: <VIDEOSTUDIO_HOME>/styles/<style-name>/
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze_video as av  # noqa: E402

ROOT = Path(os.environ.get("VIDEOSTUDIO_HOME", Path(__file__).resolve().parents[2]))
STYLES = ROOT / "styles"


# ---------- helpers ----------
def load_audio(path, sr=22050):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32), sr


def hexcol(c):
    return "#%02x%02x%02x" % tuple(int(max(0, min(255, v))) for v in c)


# ---------- beats ----------
def beat_analysis(path, cut_times):
    import librosa
    y, sr = load_audio(path)
    if len(y) < sr:
        return None
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    tempo = float(np.atleast_1d(tempo)[0])
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time", backtrack=False)
    beats = np.asarray(beats); onsets = np.asarray(onsets)

    def near(arr, t):
        return float(np.min(np.abs(arr - t))) if len(arr) else 99.0

    tol = 0.09
    on_beat = [t for t in cut_times if near(beats, t) <= tol]
    on_onset = [t for t in cut_times if near(onsets, t) <= tol]
    beat_len = 60.0 / tempo if tempo > 0 else None
    return {
        "bpm": round(tempo, 1),
        "beat_seconds": round(beat_len, 3) if beat_len else None,
        "beats": [round(float(b), 3) for b in beats],
        "cuts_on_beat_pct": round(100 * len(on_beat) / max(len(cut_times), 1), 1),
        "cuts_on_onset_pct": round(100 * len(on_onset) / max(len(cut_times), 1), 1),
        "tolerance_s": tol,
    }


# ---------- transitions ----------
def classify_window(lums, diffs):
    """lums/diffs: per-frame mean luminance and mean abs diff to previous frame around a cut."""
    lums = np.asarray(lums); diffs = np.asarray(diffs)
    if len(diffs) < 3 or diffs.max() < 1e-6:
        return "unknown"
    edge = np.r_[lums[:2], lums[-2:]].mean()
    if lums.min() < 18 and edge - lums.min() > 25:
        return "fade_through_black"
    if lums.max() > 225 and lums.max() - edge > 35:
        return "flash_white"
    big = int((diffs > 0.35 * diffs.max()).sum())
    if big <= 2:
        return "hard_cut"
    if big >= 4 and diffs.max() < 3.5 * np.median(diffs[diffs > 0]) and diffs.mean() > 6:
        return "motion_transition (whip/zoom/slide)"
    return "dissolve_or_animated"


def transitions(path, cut_times, fps, out, max_strips=120):
    import cv2
    from PIL import Image
    tdir = out / "transitions"; tdir.mkdir(exist_ok=True)
    for old in tdir.glob("cut_*.jpg"):
        old.unlink()
    cap = cv2.VideoCapture(str(path))
    half = max(4, int(round(fps * 0.4)))
    res = []
    for i, t in enumerate(cut_times):
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t - half / fps) * 1000)
        frames = []
        for _ in range(2 * half):
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        if len(frames) < 4:
            continue
        small = [cv2.cvtColor(cv2.resize(f, (96, 54)), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
        lums = [float(s.mean()) for s in small]
        diffs = [0.0] + [float(np.abs(small[k] - small[k - 1]).mean()) for k in range(1, len(small))]
        kind = classify_window(lums, diffs)
        item = {"cut": i + 1, "time": round(t, 3), "timecode": av.tc(t, fps), "type": kind}
        if i < max_strips:
            idx = np.linspace(0, len(frames) - 1, 6).astype(int)
            tiles = [Image.fromarray(cv2.cvtColor(cv2.resize(frames[k], (240, int(240 * f.shape[0] / f.shape[1]))),
                                                  cv2.COLOR_BGR2RGB)) for k in idx for f in [frames[k]]]
            strip = Image.new("RGB", (240 * 6, tiles[0].height), (0, 0, 0))
            for k, im in enumerate(tiles):
                strip.paste(im, (240 * k, 0))
            p = tdir / f"cut_{i+1:03d}_{t:07.2f}s.jpg"
            strip.save(p, quality=80)
            item["strip"] = str(p)
        res.append(item)
    cap.release()
    return res


# ---------- camera motion ----------
def motion(path, scenes, sample_fps=10.0, skip_windows=()):
    """Global camera motion per shot: track corners (LK) and fit a similarity transform with RANSAC,
    so moving subjects (outliers) don't fool it. Rates are per second; translation in % of frame width."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(vfps / sample_fps)))
    W = 320
    samples = []  # (t, dt, log_scale, tx%, ty%, rot_deg, residual%)
    prev, prev_t, n, H = None, None, 0, None
    cuts = [s for s, _ in scenes[1:]]
    while True:
        if not cap.grab():
            break
        if n % step == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            t = n / vfps
            if H is None:
                H = int(W * f.shape[0] / f.shape[1])
            g = cv2.cvtColor(cv2.resize(f, (W, H)), cv2.COLOR_BGR2GRAY)
            in_transition = any(a <= t <= b or a <= prev_t <= b for a, b in skip_windows) if prev_t is not None else False
            if prev is not None and not in_transition and not any(prev_t < c <= t + 1e-6 for c in cuts):
                p0 = cv2.goodFeaturesToTrack(prev, maxCorners=300, qualityLevel=0.01, minDistance=7)
                if p0 is not None and len(p0) >= 12:
                    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, winSize=(21, 21), maxLevel=4)
                    good0, good1 = p0[st == 1], p1[st == 1]
                    if len(good0) >= 10:
                        M, inl = cv2.estimateAffinePartial2D(good0, good1, method=cv2.RANSAC, ransacReprojThreshold=2.0)
                        if M is not None and inl is not None and inl.mean() >= 0.3:
                            sc = float(np.hypot(M[0, 0], M[1, 0]))
                            rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
                            # translation of the frame centre
                            cx, cy = W / 2, H / 2
                            tx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2] - cx
                            ty = M[1, 0] * cx + M[1, 1] * cy + M[1, 2] - cy
                            pred = good0 @ M[:, :2].T + M[:, 2]
                            resid = float(np.median(np.linalg.norm(good1 - pred, axis=1)))
                            samples.append((t, t - prev_t, np.log(max(sc, 1e-3)), 100 * tx / W, 100 * ty / W, rot,
                                            100 * resid / W, float(inl.mean()) if inl is not None else 0.0))
            prev, prev_t = g, t
        n += 1
    cap.release()
    per = []
    for i, (s, e) in enumerate(scenes):
        sm = [x for x in samples if s < x[0] <= e]
        if len(sm) < 2:
            per.append({"scene": i + 1, "move": "n/a (too short)"}); continue
        dt = sum(x[1] for x in sm)
        zoom = sum(x[2] for x in sm) / dt * 100          # % scale change per second
        vx = sum(x[3] for x in sm) / dt                  # % width per second (content motion)
        vy = sum(x[4] for x in sm) / dt
        rot = sum(x[5] for x in sm) / dt
        jit = float(np.std([x[3] / x[1] for x in sm]) + np.std([x[4] / x[1] for x in sm]))
        resid = float(np.mean([x[6] for x in sm])) / max(np.mean([x[1] for x in sm]), 1e-3)
        speed = float(np.hypot(vx, vy))
        moves = []
        if zoom > 2.5:
            moves.append("zoom_in/push")
        elif zoom < -2.5:
            moves.append("zoom_out/pull")
        if abs(vx) > 3 and abs(vx) >= 0.6 * abs(vy):
            moves.append("pan_" + ("right" if vx < 0 else "left"))   # content moves left => camera pans right
        if abs(vy) > 3 and abs(vy) > 0.6 * abs(vx):
            moves.append("tilt_" + ("down" if vy < 0 else "up"))
        if abs(rot) > 3:
            moves.append("roll")
        if jit > max(15, 2.5 * speed):
            moves.append("handheld/shake")
        if not moves:
            moves.append("subject_motion" if resid > 1.0 else "static/locked")
        per.append({"scene": i + 1, "move": " + ".join(moves), "zoom_pct_s": round(zoom, 1),
                    "pan_pct_s": round(vx, 1), "tilt_pct_s": round(vy, 1), "shake": round(jit, 1),
                    "subject_motion": round(resid, 2)})
    return per


# ---------- colour ----------
def colour(frames_meta):
    from PIL import Image
    from sklearn.cluster import KMeans
    pooled, per = [], []
    for f in frames_meta:
        im = Image.open(f["file"]).convert("RGB")
        a = np.asarray(im.resize((96, int(96 * im.height / im.width))), dtype=np.float32)
        px = a.reshape(-1, 3)
        hsv = np.asarray(im.resize((96, int(96 * im.height / im.width))).convert("HSV"), dtype=np.float32).reshape(-1, 3)
        km = KMeans(n_clusters=4, n_init=3, random_state=0).fit(px)
        order = np.argsort(-np.bincount(km.labels_, minlength=4))
        per.append({"scene": f["scene"], "palette": [hexcol(km.cluster_centers_[k]) for k in order],
                    "brightness": round(float(hsv[:, 2].mean() / 2.55), 1),
                    "saturation": round(float(hsv[:, 1].mean() / 2.55), 1),
                    "contrast": round(float(px.mean(1).std() / 2.55), 1),
                    "warmth": round(float((px[:, 0] - px[:, 2]).mean()), 1)})
        pooled.append(px[:: max(1, len(px) // 400)])
    if not per:
        return {}, []
    allpx = np.concatenate(pooled)
    km = KMeans(n_clusters=6, n_init=4, random_state=0).fit(allpx)
    order = np.argsort(-np.bincount(km.labels_, minlength=6))
    g = {k: round(float(np.mean([p[k] for p in per])), 1) for k in ("brightness", "saturation", "contrast", "warmth")}
    g["palette"] = [hexcol(km.cluster_centers_[k]) for k in order]
    g["feel"] = ("warm" if g["warmth"] > 8 else "cool" if g["warmth"] < -8 else "neutral") + \
                (", punchy/saturated" if g["saturation"] > 45 else ", muted/desaturated" if g["saturation"] < 25 else "") + \
                (", high contrast" if g["contrast"] > 28 else ", flat/low contrast" if g["contrast"] < 16 else "") + \
                (", dark/moody" if g["brightness"] < 35 else ", bright/airy" if g["brightness"] > 65 else "")
    return g, per


def letterbox(path, t):
    import cv2
    cap = cv2.VideoCapture(str(path)); cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read(); cap.release()
    if not ok:
        return None
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); h = g.shape[0]
    rows = g.mean(1); bar = 0
    while bar < h // 3 and rows[bar] < 12 and rows[h - 1 - bar] < 12:
        bar += 1
    return round(bar / h * 100, 1)


def hook_sheet(path, out, fps, seconds=3.0, every=0.25):
    from PIL import Image, ImageDraw
    hd = out / "hook"; hd.mkdir(exist_ok=True)
    times = np.arange(0, seconds, every)
    tiles = []
    for t in times:
        p = hd / f"hook_{t:05.2f}.jpg"
        av.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
                "-vf", "scale=320:-2", "-q:v", "3", str(p)])
        if p.exists():
            tiles.append((t, Image.open(p).convert("RGB")))
    if not tiles:
        return None
    w, h = tiles[0][1].size; cols = 6; rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * (h + 20)), (15, 15, 15)); d = ImageDraw.Draw(sheet)
    for k, (t, im) in enumerate(tiles):
        x, y = (k % cols) * w, (k // cols) * (h + 20)
        sheet.paste(im, (x, y + 20)); d.text((x + 4, y + 4), f"{t:.2f}s", fill=(255, 220, 0))
    p = out / "hook.jpg"; sheet.save(p, quality=85)
    return str(p)


# ---------- compare ----------
KEYS = [("duration", "duration_s"), ("shots", "shot_count"), ("cuts/min", "cuts_per_min"),
        ("median shot", "shot_median_s"), ("p10 shot", "shot_p10_s"), ("p90 shot", "shot_p90_s"),
        ("LUFS", "lufs"), ("wpm", "wpm"), ("bpm", "bpm"), ("cuts on beat %", "cuts_on_beat_pct"),
        ("brightness", "brightness"), ("saturation", "saturation"), ("contrast", "contrast"), ("warmth", "warmth")]


def flat(r):
    s = r["summary"]; c = r.get("colour", {}) or {}; b = r.get("beats") or {}
    return {**s, "bpm": b.get("bpm"), "cuts_on_beat_pct": b.get("cuts_on_beat_pct"),
            **{k: c.get(k) for k in ("brightness", "saturation", "contrast", "warmth")}}


def compare(mine, ref):
    a, b = flat(mine), flat(ref)
    print(f"\n{'metric':<16}{'reference':>12}{'this video':>12}")
    for label, k in KEYS:
        print(f"{label:<16}{str(b.get(k)):>12}{str(a.get(k)):>12}")
    ta = mine.get("transition_mix", {}); tb = ref.get("transition_mix", {})
    print("\ntransitions ref:", tb, "\ntransitions this:", ta)


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("--name", required=True)
    ap.add_argument("--lang"); ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--no-transcribe", action="store_true")
    ap.add_argument("--threshold", type=float, default=3.0)
    ap.add_argument("--compare", help="style name to compare against (QA)")
    a = ap.parse_args()

    src = Path(a.input).resolve()
    out = STYLES / a.name; ana = out / "analysis"
    ana.mkdir(parents=True, exist_ok=True)

    # 1) base analysis (reuses analyze_video.py)
    sys.argv = ["analyze_video.py", str(src), "--out", str(ana), "--threshold", str(a.threshold), "--model", a.model]
    if a.lang:
        sys.argv += ["--lang", a.lang]
    if a.no_transcribe:
        sys.argv += ["--no-transcribe"]
    av.main()

    meta = json.loads((ana / "meta.json").read_text(encoding="utf-8"))
    scenes_j = json.loads((ana / "scenes.json").read_text(encoding="utf-8"))
    scenes = [(s["start"], s["end"]) for s in scenes_j]
    cut_times = [s for s, _ in scenes[1:]]
    fps = meta["fps"] or 25.0
    frames_meta = [{"scene": int(p.stem.split("_")[1]), "file": str(p)} for p in sorted((ana / "frames").glob("scene_*.jpg"))]

    print("[style 1/5] transitions"); tr = transitions(src, cut_times, fps, out)
    print("[style 2/5] beats"); beats = beat_analysis(src, cut_times) if meta["has_audio"] else None
    soft = [(t["time"] - 0.6, t["time"] + 0.6) for t in tr if t["type"] != "hard_cut"]
    print("[style 3/5] camera motion"); mot = motion(src, scenes, skip_windows=soft)
    print("[style 4/5] colour"); gcol, pcol = colour(frames_meta)
    print("[style 5/5] hook"); hook = hook_sheet(src, out, fps)

    durs = np.array([e - s for s, e in scenes]); dur = meta["duration"] or float(durs.sum())
    tr_mix = {}
    for t in tr:
        tr_mix[t["type"]] = tr_mix.get(t["type"], 0) + 1
    mv_mix = {}
    for m in mot:
        mv_mix[m["move"]] = mv_mix.get(m["move"], 0) + 1
    transcript = ana / "transcript.json"
    wpm = None
    if transcript.exists():
        tj = json.loads(transcript.read_text(encoding="utf-8"))
        wpm = round(sum(len(s["words"]) for s in tj["segments"]) / max(dur / 60, 1e-6))
    loud = json.loads((ana / "loudness.json").read_text(encoding="utf-8"))
    summary = {
        "duration_s": round(dur, 2), "resolution": f"{meta['width']}x{meta['height']}", "fps": fps,
        "aspect": "vertical 9:16" if meta["height"] and meta["width"] and meta["height"] > meta["width"] else "horizontal",
        "shot_count": len(scenes), "cuts_per_min": round(len(cut_times) / max(dur / 60, 1e-6), 1),
        "shot_mean_s": round(float(durs.mean()), 2), "shot_median_s": round(float(np.median(durs)), 2),
        "shot_p10_s": round(float(np.percentile(durs, 10)), 2), "shot_p90_s": round(float(np.percentile(durs, 90)), 2),
        "lufs": loud.get("integrated_LUFS"), "wpm": wpm,
        "letterbox_pct": letterbox(src, scenes[0][0] + (scenes[0][1] - scenes[0][0]) / 2),
    }
    if beats and beats.get("beat_seconds"):
        summary["shot_median_beats"] = round(summary["shot_median_s"] / beats["beat_seconds"], 2)
    recipe = {
        "source": str(src), "style": a.name, "summary": summary,
        "shot_lengths_s": [round(float(d), 2) for d in durs],
        "transition_mix": tr_mix, "transitions": tr,
        "camera_motion_mix": mv_mix, "camera_motion": mot,
        "beats": {k: v for k, v in (beats or {}).items() if k != "beats"} | ({"beats_first_30": beats["beats"][:30]} if beats else {}),
        "colour": gcol, "colour_per_shot": pcol,
        "files": {"hook": hook, "contact_sheets": sorted(str(p) for p in ana.glob("contact_*.jpg")),
                  "transcript": str(ana / "transcript.srt") if (ana / "transcript.srt").exists() else None,
                  "analysis_dir": str(ana)},
    }
    (out / "recipe.json").write_text(json.dumps(recipe, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== STYLE RECIPE:", a.name, "===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    if beats:
        print(f"  music: {beats['bpm']} BPM, cuts on beat {beats['cuts_on_beat_pct']}%")
    print("  transitions:", tr_mix); print("  camera:", mv_mix)
    if gcol:
        print("  colour:", gcol.get("feel"), gcol.get("palette"))
    print(f"\nFolder: {out}\nNext: Read hook.jpg, analysis/contact_*.jpg and some transitions/*.jpg, then write STYLE.md")

    if a.compare:
        ref = STYLES / a.compare / "recipe.json"
        if ref.exists():
            compare(recipe, json.loads(ref.read_text(encoding="utf-8")))
        else:
            print("compare: no recipe at", ref)


if __name__ == "__main__":
    main()
