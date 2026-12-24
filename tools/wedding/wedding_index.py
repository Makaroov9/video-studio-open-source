"""Wedding footage indexer - turns hours of multi-camera footage into a searchable index.

  python wedding_index.py init <project_dir> --src "A=E:\\Svadba\\Kamera1" --src "B=E:\\Svadba\\Kamera2" [--src "ZOOM=E:\\Svadba\\Zvuk"] [--lang sr]
  python wedding_index.py run  <project_dir> [--stages all|scan,frames,audio,vision,quality,faces,clap,transcribe,sync,report]
                                             [--skip-transcribe-cams B] [--workers 3]

Stages (each is resumable - finished files are skipped):
  scan        ffprobe every file: camera, duration, fps, resolution, clock time
  frames      1 frame/s at 640px (GPU decode, keyframe-fast when the GOP allows)
  audio       16 kHz mono wav + loudness per second + onset envelope (for sync)
  vision      SigLIP2 embeddings per frame + wedding-moment / shot-type scores
  quality     sharpness, exposure, clipping, change per frame
  faces       YuNet detect + SFace embed, then clustering into people (galleries to name bride/groom)
  clap        audio events per 2 s (applause, laughter, cheering, music, speech, bells...)
  transcribe  Whisper large-v3 (GPU, batched) with word timestamps
  sync        audio cross-correlation -> every clip on one global day timeline (multi-cam + recorders)
  report      auto chapters of the day, contact sheets, summary.json, report.html
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import shutil
import threading
import time
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
from wcommon import (AUDIO_EXT, AUDIO_LABELS, CLAP_ID, MODELS, MOMENT_LABELS, SHOT_LABELS, VIDEO_EXT, WHISPER_ID,  # noqa: E402
                     Proj, clock, contact_sheet, cuda_dlls, load_json, parse_time, progress, prompts, run, save_json,
                     siglip_images, siglip_scale_bias, siglip_text, zscore)

ENV_HZ = 50  # onset-envelope rate used for sync


# ====================================================================== init
def cmd_init(a):
    P = Proj(a.project)
    c = P.cfg()
    c.setdefault("name", P.root.name)
    c["lang"] = a.lang or c.get("lang", "sr")
    c["fps"] = a.fps or c.get("fps", 1.0)
    srcs = c.get("sources", [])
    for s in a.src or []:
        m = re.match(r"^([^\\/:=]+)=(.+)$", s)
        cam, path = (m.group(1), m.group(2)) if m else (None, s)
        path = str(Path(path).resolve())
        cam = cam or Path(path).name
        srcs = [x for x in srcs if x["path"] != path] + [{"cam": cam, "path": path}]
    c["sources"] = srcs
    c.setdefault("faces", {})
    P.save_cfg(c)
    print(f"Project: {P.root}")
    for s in srcs:
        print(f"  cam {s['cam']}: {s['path']}")


# ====================================================================== scan
def probe(path):
    r = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)])
    try:
        d = json.loads(r.stdout or "{}")
    except Exception:
        return None
    fmt = d.get("format", {})
    tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    vs = [s for s in d.get("streams", []) if s.get("codec_type") == "video"
          and not (s.get("disposition") or {}).get("attached_pic")]
    v = vs[0] if vs else None
    au = next((s for s in d.get("streams", []) if s.get("codec_type") == "audio"), None)
    fps = None
    if v:
        rate = v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/0"
        n, dd = rate.split("/")
        fps = round(float(n) / float(dd), 3) if float(dd) else None
    vt = {k.lower(): val for k, val in ((v or {}).get("tags") or {}).items()}
    rot = 0
    try:
        rot = int(vt.get("rotate", 0))
        for sd in (v or {}).get("side_data_list", []) or []:
            if "rotation" in sd:
                rot = int(sd["rotation"])
    except Exception:
        pass
    created = tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time") or vt.get("creation_time")
    tc = tags.get("timecode") or vt.get("timecode")
    return {
        "duration": float(fmt.get("duration") or (v or au or {}).get("duration") or 0),
        "has_video": bool(v), "has_audio": bool(au),
        "width": v.get("width") if v else None, "height": v.get("height") if v else None, "fps": fps,
        "vcodec": v.get("codec_name") if v else None, "acodec": au.get("codec_name") if au else None,
        "channels": au.get("channels") if au else None, "rotation": rot,
        "created": created, "timecode": tc, "make": tags.get("com.apple.quicktime.make") or tags.get("make"),
        "model": tags.get("com.apple.quicktime.model") or tags.get("model"),
    }


def stage_scan(P, a):
    cfg = P.cfg()
    old = {m["path"]: m for m in P.media()}
    media = []
    files = []
    for s in cfg.get("sources", []):
        root = Path(s["path"])
        it = [root] if root.is_file() else sorted(root.rglob("*"))
        for f in it:
            if f.is_file() and f.suffix.lower() in VIDEO_EXT | AUDIO_EXT and not f.name.startswith("._"):
                files.append((s["cam"], f))
    t0 = time.time()
    for i, (cam, f) in enumerate(files, 1):
        key = str(f)
        st = f.stat()
        if key in old and old[key].get("size") == st.st_size:
            media.append(old[key]); progress(i, len(files), t0, "scan"); continue
        info = probe(f)
        if not info or info["duration"] <= 0.5:
            progress(i, len(files), t0, "scan"); continue
        h = hashlib.sha1(key.lower().encode()).hexdigest()[:6]
        mid = re.sub(r"[^A-Za-z0-9]+", "_", f"{cam}_{f.stem}")[:40] + "_" + h
        clk = parse_time(info["created"])
        clk_src = "metadata"
        if clk is None:
            clk = parse_time(time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime))) - info["duration"]
            clk_src = "file_mtime"
        kind = "video" if info["has_video"] and f.suffix.lower() in VIDEO_EXT else "audio"
        media.append({"id": mid, "cam": cam, "path": key, "name": f.name, "kind": kind, "size": st.st_size,
                      "clock_start": clk, "clock_source": clk_src, **info})
        progress(i, len(files), t0, "scan")
    media.sort(key=lambda m: (m["clock_start"] or 0, m["cam"]))
    P.save_media(media)
    tot = sum(m["duration"] for m in media if m["kind"] == "video") / 3600
    cams = sorted({m["cam"] for m in media})
    print(f"scan: {len(media)} files, {tot:.2f} h video, cams {cams}")


# ====================================================================== frames
def keyframe_interval(path):
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+20",
             "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", str(path)])
    ks = []
    for line in r.stdout.splitlines():
        p = line.split(",")
        if len(p) >= 2 and "K" in p[-1] and p[0] not in ("", "N/A"):
            try:
                ks.append(float(p[0]))
            except ValueError:
                pass
    return float(np.median(np.diff(ks))) if len(ks) >= 2 else 99.0


def extract_frames(m, out, fps, width=640):
    marker = out / ".done"
    if marker.exists():
        return "skip"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    gop = keyframe_interval(m["path"])
    fast = gop <= 1.05 / fps
    vf = f"fps={fps},scale={width}:-2"
    attempts = []
    if fast:
        attempts.append(["-skip_frame", "nokey", "-hwaccel", "cuda"])
    attempts += [["-hwaccel", "cuda"], []]
    for pre in attempts:
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"] + pre + ["-i", m["path"], "-vf", vf, "-q:v", "4",
                                                                               str(out / "%06d.jpg")]
        r = run(cmd)
        n = len(list(out.glob("*.jpg")))
        expect = int(m["duration"] * fps)
        if r.returncode == 0 and n >= max(1, expect * 0.9):
            marker.write_text(json.dumps({"n": n, "mode": " ".join(pre) or "cpu", "gop": gop}))
            return f"{n} frames ({' '.join(pre) or 'cpu'})"
        for f in out.glob("*.jpg"):
            f.unlink()
    return "FAILED"


def stage_frames(P, a):
    fps = P.cfg().get("fps", 1.0)
    vids = [m for m in P.media() if m["kind"] == "video"]
    t0 = time.time(); done = [0]; lock = threading.Lock(); fails = []

    def job(m):
        res = extract_frames(m, P.frames_dir(m["id"]), fps)
        with lock:
            done[0] += 1
            if res == "FAILED":
                fails.append(m["name"])
            progress(done[0], len(vids), t0, "frames")
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(job, vids))
    if fails:
        print("  frame extraction failed for:", fails)


# ====================================================================== audio
def stage_audio(P, a):
    import librosa
    import soundfile as sf
    med = [m for m in P.media() if m["has_audio"]]
    t0 = time.time()
    for i, m in enumerate(med, 1):
        wav = P.idx / "audio" / f"{m['id']}.wav"
        env_p = P.idx / "audio" / f"{m['id']}_env.npy"
        if not wav.exists():
            r = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", m["path"], "-vn", "-ac", "1", "-ar", "16000",
                     "-c:a", "pcm_s16le", str(wav)])
            if r.returncode != 0:
                print("\n  audio failed:", m["name"], r.stderr[-200:]); continue
        if not env_p.exists():
            y, sr = sf.read(str(wav), dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            n = len(y) // sr
            rms = np.array([np.sqrt(np.mean(y[k * sr:(k + 1) * sr] ** 2) + 1e-12) for k in range(max(n, 1))])
            np.save(P.idx / "audio" / f"{m['id']}_rms.npy", (20 * np.log10(rms + 1e-9)).astype(np.float32))
            env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=sr // ENV_HZ)
            np.save(env_p, env.astype(np.float32))
        progress(i, len(med), t0, "audio")


# ====================================================================== vision
def stage_vision(P, a):
    from PIL import Image
    cuda_dlls()
    labels = list(MOMENT_LABELS) + list(SHOT_LABELS)
    save_json(P.idx / "labels.json", labels)
    T = siglip_text(prompts(MOMENT_LABELS) + prompts(SHOT_LABELS))
    np.save(P.idx / "label_text_emb.npy", T.astype(np.float16))
    scale, bias = siglip_scale_bias()
    save_json(P.idx / "siglip_scale_bias.json", [scale, bias])
    vids = [m for m in P.media() if m["kind"] == "video"]
    total = sum(len(P.frame_files(m["id"])) for m in vids); done = 0; t0 = time.time()
    pool = cf.ThreadPoolExecutor(max_workers=6)
    for m in vids:
        ep = P.idx / "emb" / f"{m['id']}.npy"
        files = P.frame_files(m["id"])
        if ep.exists() or not files:
            done += len(files); continue
        embs = []
        B = 48
        for k in range(0, len(files), B):
            imgs = list(pool.map(lambda p: Image.open(p).convert("RGB"), files[k:k + B]))
            embs.append(siglip_images(imgs))
            done += len(imgs)
            progress(done, total, t0, "vision")
        E = np.concatenate(embs).astype(np.float32)
        np.save(ep, E.astype(np.float16))
        np.save(P.idx / "emb" / f"{m['id']}_tags.npy", (E @ T.T * scale + bias).astype(np.float16))
    pool.shutdown()
    print(f"\nvision: {total} frames embedded")


# ====================================================================== quality
def frame_quality(p, prev):
    import cv2
    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return [0, 0, 0, 0, 0], None
    g = cv2.resize(img, (320, int(320 * img.shape[0] / img.shape[1])))
    sharp = float(np.log1p(cv2.Laplacian(g, cv2.CV_64F).var()))
    bright = float(g.mean() / 255)
    hi = float((g > 250).mean()); lo = float((g < 8).mean())
    change = float(np.abs(g.astype(np.float32) - prev.astype(np.float32)).mean() / 255) if prev is not None and prev.shape == g.shape else 0.0
    return [sharp, bright, hi, lo, change], g


def stage_quality(P, a):
    vids = [m for m in P.media() if m["kind"] == "video"]
    t0 = time.time(); lock = threading.Lock(); done = [0]

    def job(m):
        qp = P.idx / "quality" / f"{m['id']}.npy"
        if not qp.exists():
            rows, prev = [], None
            for f in P.frame_files(m["id"]):
                r, prev = frame_quality(f, prev)
                rows.append(r)
            np.save(qp, np.array(rows, dtype=np.float32).reshape(-1, 5))
        with lock:
            done[0] += 1; progress(done[0], len(vids), t0, "quality")
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(job, vids))


# ====================================================================== faces
_tl = threading.local()


def face_models():
    import cv2
    if not hasattr(_tl, "det"):
        _tl.det = cv2.FaceDetectorYN.create(str(MODELS / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.8, 0.3, 5000)
        _tl.rec = cv2.FaceRecognizerSF.create(str(MODELS / "face_recognition_sface_2021dec.onnx"), "")
    return _tl.det, _tl.rec


def faces_in_media(P, m):
    import cv2
    out = P.idx / "faces" / f"{m['id']}.npz"
    if out.exists():
        return
    det, rec = face_models()
    fr, box, sc, sz, ft = [], [], [], [], []
    for k, f in enumerate(P.frame_files(m["id"])):
        img = cv2.imread(str(f))
        if img is None:
            continue
        h, w = img.shape[:2]
        det.setInputSize((w, h))
        _, faces = det.detect(img)
        if faces is None:
            continue
        for row in faces:
            if row[3] < 34:  # too small to recognise
                continue
            feat = rec.feature(rec.alignCrop(img, row)).flatten()
            fr.append(k); box.append(row[:4]); sc.append(row[-1]); sz.append(row[3] / h); ft.append(feat)
    np.savez_compressed(out, frame=np.array(fr, np.int32), box=np.array(box, np.float32).reshape(-1, 4),
                        score=np.array(sc, np.float32), size=np.array(sz, np.float32),
                        feat=np.array(ft, np.float32).reshape(-1, 128))


def stage_faces(P, a):
    from sklearn.cluster import HDBSCAN
    vids = [m for m in P.media() if m["kind"] == "video"]
    t0 = time.time(); lock = threading.Lock(); done = [0]

    def job(m):
        faces_in_media(P, m)
        with lock:
            done[0] += 1; progress(done[0], len(vids), t0, "faces")
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(job, vids))

    # ---- cluster into people
    rows = []
    for mi, m in enumerate(vids):
        z = np.load(P.idx / "faces" / f"{m['id']}.npz")
        for j in range(len(z["frame"])):
            rows.append((mi, int(z["frame"][j]), z["box"][j], float(z["score"][j]), float(z["size"][j]), z["feat"][j]))
    if not rows:
        print("faces: no faces found"); save_json(P.idx / "faces" / "clusters.json", []); return
    F = np.stack([r[5] for r in rows]); F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-9
    size = np.array([r[4] for r in rows]); score = np.array([r[3] for r in rows])
    seed = np.where((size >= 0.10) & (score >= 0.88))[0]
    if len(seed) < 30:
        seed = np.arange(len(rows))
    rng = np.random.default_rng(0)
    if len(seed) > 15000:
        seed = rng.choice(seed, 15000, replace=False)
    lab = HDBSCAN(min_cluster_size=max(8, len(seed) // 400), min_samples=4, copy=True).fit_predict(F[seed])
    groups = [[c] for c in np.unique(lab) if c >= 0]
    # merge clusters of the same person (HDBSCAN over-splits by pose/zoom/lighting)
    def cent(g):
        v = F[seed][np.isin(lab, g)].mean(0); return v / (np.linalg.norm(v) + 1e-9)
    while len(groups) > 1:
        C = np.stack([cent(g) for g in groups]); S = C @ C.T; np.fill_diagonal(S, -1)
        i, j = np.unravel_index(np.argmax(S), S.shape)
        if S[i, j] < 0.45:
            break
        groups[i] = groups[i] + groups[j]; del groups[j]
    ids = list(range(len(groups)))
    cents = np.stack([cent(g) for g in groups]) if groups else np.zeros((0, 128))
    sim = F @ cents.T if len(cents) else np.zeros((len(F), 0))
    assign = np.where(sim.max(1) > 0.45, sim.argmax(1), -1) if len(cents) else -np.ones(len(F), int)
    counts = np.bincount(assign[assign >= 0], minlength=len(ids))
    order = np.argsort(-counts)
    remap = {old: new for new, old in enumerate(order)}
    assign = np.array([remap.get(c, -1) for c in assign])
    np.savez_compressed(P.idx / "faces" / "assign.npz", media=np.array([r[0] for r in rows], np.int32),
                        frame=np.array([r[1] for r in rows], np.int32), cluster=assign.astype(np.int32),
                        box=np.stack([r[2] for r in rows]).astype(np.float32), size=size.astype(np.float32),
                        score=score.astype(np.float32))
    save_json(P.idx / "faces" / "media_order.json", [m["id"] for m in vids])
    # ---- galleries
    from PIL import Image
    gal = P.idx / "faces" / "gallery"; gal.mkdir(exist_ok=True)
    clusters, overview = [], []
    for c in range(len(ids)):
        idx = np.where(assign == c)[0]
        if len(idx) < 5:
            continue
        best = idx[np.argsort(-(size[idx] * score[idx]))]
        # spread picks over different media/times
        picks, seen = [], set()
        for j in best:
            key = (rows[j][0], rows[j][1] // 20)
            if key in seen:
                continue
            seen.add(key); picks.append(j)
            if len(picks) >= 12:
                break
        items = []
        for j in picks:
            mi, fk, b = rows[j][0], rows[j][1], rows[j][2]
            m = vids[mi]
            fp = P.frame_files(m["id"])[fk]
            im = Image.open(fp).convert("RGB")
            x, y, w, h = b
            cx = x + w / 2
            crop = im.crop((max(0, cx - w * 1.6), max(0, y - h * 0.6), min(im.width, cx + w * 1.6), min(im.height, y + h * 3.2)))
            cp = gal / f"c{c:02d}_{len(items):02d}.jpg"
            crop.resize((240, int(240 * crop.height / max(crop.width, 1)))).save(cp, quality=85)
            items.append((str(cp), f"{m['cam']} {clock((P.sync().get('media', {}).get(m['id'], {}) or {}).get('global_start', m['clock_start']) + fk / P.cfg().get('fps', 1))}"))
        sheet = contact_sheet(items, P.idx / "faces" / f"cluster_{c:02d}.jpg", cols=6, tile_w=240,
                              title=f"person #{c}: {len(idx)} appearances in {len(set(rows[j][0] for j in idx))} clips")
        clusters.append({"id": c, "count": int(len(idx)), "clips": int(len(set(rows[j][0] for j in idx))), "sheet": sheet})
        if len(overview) < 48:
            overview.append((items[0][0], f"#{c}  x{len(idx)}"))
    save_json(P.idx / "faces" / "clusters.json", clusters)
    contact_sheet(overview, P.idx / "faces" / "overview.jpg", cols=8, tile_w=200, title="People (#id x appearances) - name them: wedding_query.py name-face <id> <name>")
    print(f"faces: {len(rows)} faces, {len(clusters)} people -> {P.idx / 'faces' / 'overview.jpg'}")


# ====================================================================== clap
def stage_clap(P, a):
    import soundfile as sf
    import soxr
    import torch
    from transformers import ClapModel, ClapProcessor
    cuda_dlls()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ClapModel.from_pretrained(CLAP_ID).to(dev).eval()
    proc = ClapProcessor.from_pretrained(CLAP_ID)
    with torch.no_grad():
        ti = proc(text=[f"the sound of {v}" for v in AUDIO_LABELS.values()], return_tensors="pt", padding=True).to(dev)
        tf = model.get_text_features(**ti)
        tf = getattr(tf, "pooler_output", tf) if not isinstance(tf, torch.Tensor) else tf
        tf = torch.nn.functional.normalize(tf.float(), dim=-1)
    save_json(P.idx / "clap_labels.json", {"labels": list(AUDIO_LABELS), "win": 4.0, "hop": 2.0})
    med = [m for m in P.media() if m["has_audio"]]
    t0 = time.time()
    for i, m in enumerate(med, 1):
        out = P.idx / "clap" / f"{m['id']}.npy"
        wav = P.idx / "audio" / f"{m['id']}.wav"
        if out.exists() or not wav.exists():
            progress(i, len(med), t0, "clap"); continue
        y, sr = sf.read(str(wav), dtype="float32")
        y48 = soxr.resample(y, sr, 48000)
        win, hop = 4 * 48000, 2 * 48000
        chunks = [y48[s:s + win] for s in range(0, max(len(y48) - win, 0) + 1, hop)] or [y48]
        chunks = [np.pad(c, (0, win - len(c))) for c in chunks]
        sims = []
        for k in range(0, len(chunks), 32):
            batch = chunks[k:k + 32]
            try:
                ai = proc(audio=batch, sampling_rate=48000, return_tensors="pt")
            except TypeError:
                ai = proc(audios=batch, sampling_rate=48000, return_tensors="pt")
            ai = {kk: v.to(dev) for kk, v in ai.items()}
            with torch.no_grad():
                af = model.get_audio_features(**ai)
                af = getattr(af, "pooler_output", af) if not isinstance(af, torch.Tensor) else af
                af = torch.nn.functional.normalize(af.float(), dim=-1)
                sims.append((af @ tf.T).cpu().numpy())
        np.save(out, np.concatenate(sims).astype(np.float16))
        progress(i, len(med), t0, "clap")


# ====================================================================== transcribe
def stage_transcribe(P, a):
    import soundfile as sf
    cuda = cuda_dlls()
    from faster_whisper import BatchedInferencePipeline, WhisperModel
    cfg = P.cfg()
    skip = set((a.skip_transcribe_cams or "").split(",")) | set(cfg.get("skip_transcribe_cams", []))
    med = [m for m in P.media() if m["has_audio"] and m["cam"] not in skip]
    todo = [m for m in med if not (P.idx / "transcripts" / f"{m['id']}.json").exists()]
    if not todo:
        print("transcribe: nothing to do"); return
    model = WhisperModel(WHISPER_ID, device="cuda" if cuda else "cpu", compute_type="float16" if cuda else "int8")
    pipe = BatchedInferencePipeline(model=model)
    t0 = time.time()
    for i, m in enumerate(todo, 1):
        wav = P.idx / "audio" / f"{m['id']}.wav"
        if not wav.exists():
            continue
        y, _ = sf.read(str(wav), dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        segs, info = pipe.transcribe(y, batch_size=12, language=cfg.get("lang") or None, word_timestamps=True,
                                     condition_on_previous_text=False)
        out = []
        for s in segs:
            if not s.text.strip():
                continue
            out.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(),
                        "no_speech": round(getattr(s, "no_speech_prob", 0) or 0, 2),
                        "words": [{"w": w.word, "s": round(w.start, 2), "e": round(w.end, 2), "p": round(w.probability, 2)}
                                  for w in (s.words or [])]})
        save_json(P.idx / "transcripts" / f"{m['id']}.json", {"language": info.language, "segments": out})
        progress(i, len(todo), t0, "transcribe")


# ====================================================================== sync
def _norm_env(e):
    e = np.log1p(np.maximum(e, 0))
    e = e - np.median(e)
    return np.clip(e / (np.std(e) + 1e-6), -3, 8).astype(np.float32)


def _track(items, hz=ENV_HZ):
    """items: list of (start_seconds, env). Returns (t0, track)."""
    t0 = min(s for s, _ in items); t1 = max(s + len(e) / hz for s, e in items)
    tr = np.zeros(int((t1 - t0) * hz) + 2, np.float32)
    for s, e in items:
        k = int(round((s - t0) * hz)); tr[k:k + len(e)] += e[: len(tr) - k]
    return t0, tr


def _peak(corr, lags):
    i = int(np.argmax(corr))
    excl = np.abs(lags - lags[i]) > 2 * ENV_HZ
    rest = corr[excl] if excl.any() else corr
    z = (corr[i] - np.median(rest)) / (np.std(rest) + 1e-9)
    frac = 0.0
    if 0 < i < len(corr) - 1:
        a_, b_, c_ = corr[i - 1], corr[i], corr[i + 1]
        den = a_ - 2 * b_ + c_
        frac = 0.5 * (a_ - c_) / den if den != 0 else 0.0
    return lags[i] + frac, float(z)


def stage_sync(P, a):
    from scipy.signal import correlate
    media = P.media()
    env = {}
    for m in media:
        p = P.idx / "audio" / f"{m['id']}_env.npy"
        if p.exists():
            env[m["id"]] = _norm_env(np.load(p))
    cams = sorted({m["cam"] for m in media})
    dur_by_cam = {c: sum(m["duration"] for m in media if m["cam"] == c and m["id"] in env) for c in cams}
    cfg = P.cfg()
    vid_cams = [c for c in cams if any(m["cam"] == c and m["kind"] == "video" for m in media)]
    ref = cfg.get("sync_ref") or max(vid_cams or cams, key=lambda c: dur_by_cam.get(c, 0))
    res = {"ref": ref, "cams": {ref: {"offset": 0.0, "z": None}}, "media": {}}
    ref_items = [(m["clock_start"], env[m["id"]]) for m in media if m["cam"] == ref and m["id"] in env]
    if not ref_items:
        print("sync: reference camera has no audio - using clocks only")
    else:
        r0, R = _track(ref_items)
    for c in cams:
        if c == ref:
            continue
        items = [(m["clock_start"], env[m["id"]]) for m in media if m["cam"] == c and m["id"] in env]
        if not items or not ref_items:
            res["cams"][c] = {"offset": 0.0, "z": None, "note": "no audio - clock only"}; continue
        c0, C = _track(items)
        corr = correlate(R, C, mode="full", method="fft")
        lags = np.arange(-(len(C) - 1), len(R))
        lag, z = _peak(corr, lags)
        off = r0 - c0 + lag / ENV_HZ
        ok = z >= 6
        res["cams"][c] = {"offset": float(off) if ok else 0.0, "z": round(z, 1),
                          "note": "audio match" if ok else "weak audio match - clock only"}
        print(f"sync: cam {c} vs {ref}: offset {off:+.2f}s  z={z:.1f} {'OK' if ok else 'WEAK'}")
    for m in media:
        c = m["cam"]; off = res["cams"].get(c, {}).get("offset", 0.0)
        g = (m["clock_start"] or 0) + off
        method = "ref_clock" if c == ref else ("cam_offset" if res["cams"][c].get("z") and res["cams"][c]["z"] >= 6 else "clock")
        conf = None
        if c != ref and ref_items and m["id"] in env:  # refine per clip against the reference track
            e = env[m["id"]]
            k0 = int(round((g - r0 - 6) * ENV_HZ))
            k1 = k0 + len(e) + 12 * ENV_HZ
            if k1 > 0 and k0 < len(R):
                seg = R[max(k0, 0):min(k1, len(R))]
                if len(seg) > len(e) // 3 and np.abs(seg).sum() > 0:
                    corr = correlate(seg, e, mode="full", method="fft")
                    lags = np.arange(-(len(e) - 1), len(seg))
                    lag, z = _peak(corr, lags)
                    if z >= 5:
                        g = r0 + (max(k0, 0) + lag) / ENV_HZ
                        method, conf = "clip_xcorr", round(z, 1)
        res["media"][m["id"]] = {"global_start": g, "method": method, "conf": conf}
    save_json(P.idx / "sync.json", res)
    meth = {}
    for v in res["media"].values():
        meth[v["method"]] = meth.get(v["method"], 0) + 1
    print("sync:", meth)


# ====================================================================== report
def load_frame_table(P):
    """Per-frame arrays across all video media (global time, tags z-scored, quality)."""
    media = [m for m in P.media() if m["kind"] == "video"]
    sync = P.sync().get("media", {})
    fps = P.cfg().get("fps", 1.0)
    rows_m, rows_k, gt, tags, qual = [], [], [], [], []
    for mi, m in enumerate(media):
        tp = P.idx / "emb" / f"{m['id']}_tags.npy"
        qp = P.idx / "quality" / f"{m['id']}.npy"
        if not tp.exists():
            continue
        T = np.load(tp).astype(np.float32)
        Q = np.load(qp) if qp.exists() else np.zeros((len(T), 5), np.float32)
        n = min(len(T), len(Q))
        g0 = sync.get(m["id"], {}).get("global_start", m["clock_start"]) or 0
        rows_m += [mi] * n; rows_k += list(range(n)); gt += [g0 + k / fps for k in range(n)]
        tags.append(T[:n]); qual.append(Q[:n])
    if not tags:
        return media, None
    return media, {"m": np.array(rows_m), "k": np.array(rows_k), "t": np.array(gt), "tags": np.concatenate(tags),
                   "q": np.concatenate(qual)}


def stage_report(P, a):
    labels = load_json(P.idx / "labels.json", [])
    media, FT = load_frame_table(P)
    if FT is None:
        print("report: no vision data yet"); return
    nm = len(MOMENT_LABELS)
    Z = zscore(FT["tags"])
    sharp_z = zscore(FT["q"][:, 0]).reshape(-1)
    order = np.argsort(FT["t"])
    t = FT["t"][order]; Zm = Z[order, :nm]
    # 60 s bins of the global day
    BIN = 60.0
    b = np.floor((t - t[0]) / BIN).astype(int)
    nb = b.max() + 1
    acc = np.zeros((nb, nm)); cnt = np.zeros(nb)
    np.add.at(acc, b, Zm); np.add.at(cnt, b, 1)
    has = cnt > 0
    lab = np.full(nb, -1)
    lab[has] = np.argmax(acc[has] / cnt[has, None], 1)
    # mode filter (5 bins) to remove flicker
    sm = lab.copy()
    for i in range(nb):
        win = lab[max(0, i - 2):i + 3]; win = win[win >= 0]
        if len(win):
            sm[i] = np.bincount(win).argmax()
    chapters, cur = [], None
    for i in range(nb):
        if not has[i]:
            continue
        start = t[0] + i * BIN
        if cur and (sm[i] == cur["li"] and start - cur["end"] <= 10 * 60):
            cur["end"] = start + BIN
        else:
            if cur:
                chapters.append(cur)
            cur = {"li": int(sm[i]), "start": start, "end": start + BIN}
    if cur:
        chapters.append(cur)
    # merge chapters shorter than 3 min into neighbours with the same label or the previous one
    merged = []
    for ch in chapters:
        if merged and (ch["end"] - ch["start"] < 180 or ch["li"] == merged[-1]["li"]) and ch["start"] - merged[-1]["end"] <= 10 * 60:
            merged[-1]["end"] = ch["end"]
        else:
            merged.append(ch)
    fps = P.cfg().get("fps", 1.0)
    out = []
    for ci, ch in enumerate(merged):
        sel = np.where((FT["t"] >= ch["start"]) & (FT["t"] < ch["end"]))[0]
        if not len(sel):
            continue
        li = ch["li"]
        score = Z[sel, li] + 0.5 * (sharp_z[sel] if np.ndim(sharp_z) else 0)
        slices = np.array_split(sel[np.argsort(FT["t"][sel])], min(18, len(sel)))
        picks = [s[np.argmax(Z[s, li] + 0.5 * sharp_z[s])] for s in slices if len(s)]
        items = []
        for j in picks:
            m = media[FT["m"][j]]
            items.append((P.frame_files(m["id"])[FT["k"][j]], f"{clock(FT['t'][j])} {m['cam']}\n{m['id']} @{FT['k'][j] / fps:.0f}s"))
        sheet = contact_sheet(items, P.idx / "sheets" / f"chapter_{ci + 1:02d}.jpg", cols=6,
                              title=f"Chapter {ci + 1}: {labels[li]}  {clock(ch['start'])} - {clock(ch['end'])}")
        mids = sorted({media[FT["m"][j]]["id"] for j in sel})
        out.append({"chapter": ci + 1, "guess": labels[li], "start": ch["start"], "end": ch["end"],
                    "clock": f"{clock(ch['start'])}-{clock(ch['end'])}", "minutes": round((ch["end"] - ch["start"]) / 60, 1),
                    "clips": len(mids), "media": mids, "sheet": sheet, "best_score": float(score.max())})
    # transcripts overview
    speech = 0
    for m in P.media():
        tj = load_json(P.idx / "transcripts" / f"{m['id']}.json")
        if tj:
            speech += sum(len(s["text"].split()) for s in tj["segments"])
    cams = {}
    for m in P.media():
        cams.setdefault(m["cam"], {"files": 0, "hours": 0.0})
        cams[m["cam"]]["files"] += 1; cams[m["cam"]]["hours"] = round(cams[m["cam"]]["hours"] + m["duration"] / 3600, 2)
    summ = {"project": str(P.root), "cams": cams, "frames": int(len(FT["t"])), "day": f"{clock(t[0])} - {clock(t[-1])}",
            "words_transcribed": speech, "chapters": out, "faces": load_json(P.idx / "faces" / "clusters.json", []),
            "named_faces": P.cfg().get("faces", {}), "sync": {k: v for k, v in P.sync().get("cams", {}).items()}}
    save_json(P.root / "summary.json", summ)
    # html
    h = [f"<html><head><meta charset='utf-8'><title>{P.root.name}</title><style>body{{background:#111;color:#eee;font-family:sans-serif;margin:20px}}img{{max-width:100%;border-radius:6px}}h2{{margin-top:40px}}</style></head><body>",
         f"<h1>{P.root.name}</h1><p>Day {summ['day']} - cams {cams} - {speech} words transcribed</p>"]
    fo = P.idx / "faces" / "overview.jpg"
    if fo.exists():
        h.append(f"<h2>People</h2><img src='{fo.relative_to(P.root).as_posix()}'>")
    for ch in out:
        h.append(f"<h2>{ch['chapter']}. {ch['guess']} - {ch['clock']} ({ch['minutes']} min, {ch['clips']} clips)</h2>")
        h.append(f"<img src='{Path(ch['sheet']).relative_to(P.root).as_posix()}'>")
    h.append("</body></html>")
    (P.root / "report.html").write_text("\n".join(h), encoding="utf-8")
    print(f"report: {len(out)} chapters -> {P.root / 'summary.json'} and report.html")
    for ch in out:
        print(f"  {ch['chapter']:>2}. {ch['clock']}  {ch['guess']:<16} {ch['minutes']:>5} min  {ch['clips']} clips")


# ====================================================================== main
STAGES = ["scan", "frames", "audio", "vision", "quality", "sync", "faces", "clap", "transcribe", "report"]
FUN = {"scan": stage_scan, "frames": stage_frames, "audio": stage_audio, "vision": stage_vision, "quality": stage_quality,
       "faces": stage_faces, "clap": stage_clap, "transcribe": stage_transcribe, "sync": stage_sync, "report": stage_report}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init"); i.add_argument("project"); i.add_argument("--src", action="append")
    i.add_argument("--lang"); i.add_argument("--fps", type=float)
    r = sub.add_parser("run"); r.add_argument("project"); r.add_argument("--stages", default="all")
    r.add_argument("--workers", type=int, default=3); r.add_argument("--skip-transcribe-cams")
    a = ap.parse_args()
    if a.cmd == "init":
        return cmd_init(a)
    P = Proj(a.project)
    if not P.cfg().get("sources"):
        sys.exit("No sources. Run: wedding_index.py init <project> --src CAM=PATH")
    stages = STAGES if a.stages == "all" else [s.strip() for s in a.stages.split(",")]
    order = [s for s in STAGES if s in stages]  # sync runs before faces so galleries show the global clock
    for s in order:
        print(f"=== {s} ===")
        t0 = time.time()
        FUN[s](P, a)
        print(f"    ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
