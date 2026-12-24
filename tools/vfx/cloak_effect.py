"""
Invisible cloak (glass / Predator) effect - fully automatic.

    python cloak_effect.py <video> [--object car] [--start S --end E] [--reveal auto|S|none]

Pipeline (no manual masking, no manual tracking):
  1. GroundingDINO finds the object from a text prompt ("car", "person", ...).
  2. SAM2.1 video tracks its mask through the whole clip (forward + backward).
  3. Clean plate per frame: the hidden background is taken from other frames
     (aligned with SIFT homographies, so camera moves are handled), leftover holes
     are filled with LaMa (once, then re-used/warped for stability).
  4. Glass render: the plate is refracted by a height map built from the object's
     own luminance + mask edges, chromatic aberration (rainbow edges), light, blur.
  5. Optional reveal: animated noise eats the cloak away in patches (default: right
     after the strongest motion / speed-ramp peak).

Outputs in <out>/ : <name>_cloak.mp4 (with original audio), mask/ (PNG alpha),
plate/ (JPG clean plate), params.json, qa_sheet.jpg. Use cloak_resolve.py to get an
editable Fusion comp in DaVinci Resolve built from these layers.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[1]
LAMA_PATH = TOOLS / "models" / "lama" / "big-lama.pt"
DINO_ID = "IDEA-Research/grounding-dino-base"
SAM_ID = "facebook/sam2.1-hiera-large"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def ffmpeg_bin():
    return shutil.which("ffmpeg") or "ffmpeg"


# --------------------------------------------------------------------------- IO
def read_frames(path, start=0.0, end=None, scale=1.0):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    frames = []
    while True:
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if end is not None and t >= end - 1e-3:
            break
        ok, f = cap.read()
        if not ok:
            break
        if scale != 1.0:
            f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frames.append(f)
    cap.release()
    return frames, fps


# --------------------------------------------------------------------- detect
def detect_object(frames, prompt, pick="salient", samples=10):
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    proc = AutoProcessor.from_pretrained(DINO_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID).to(DEV).eval()
    text = prompt.strip().lower()
    if not text.endswith("."):
        text += "."
    n = len(frames)
    idxs = sorted(set(np.linspace(0, n - 1, min(samples, n)).astype(int).tolist()))
    h, w = frames[0].shape[:2]
    best = None
    for i in idxs:
        img = Image.fromarray(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB))
        inp = proc(images=img, text=text, return_tensors="pt").to(DEV)
        with torch.no_grad():
            out = model(**inp)
        res = proc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=0.3, text_threshold=0.25, target_sizes=[(h, w)]
        )[0]
        for box, score in zip(res["boxes"].tolist(), res["scores"].tolist()):
            x1, y1, x2, y2 = box
            area = max(1.0, (x2 - x1) * (y2 - y1)) / (w * h)
            if area < 0.005 or area > 0.95:
                continue
            cx, cy = (x1 + x2) / 2 / w - 0.5, (y1 + y2) / 2 / h - 0.5
            dist = math.hypot(cx, cy) / 0.7071
            if pick == "score":
                rank = score
            elif pick == "largest":
                rank = area
            else:  # salient: confident, big, central
                rank = score * math.sqrt(area) * (1.0 - 0.6 * dist)
            if best is None or rank > best["rank"]:
                best = dict(frame=i, box=[x1, y1, x2, y2], score=score, rank=rank)
    del model
    torch.cuda.empty_cache()
    return best


# ----------------------------------------------------------------------- SAM2
def track_masks(frames, frame_idx, box):
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    proc = Sam2VideoProcessor.from_pretrained(SAM_ID)
    model = Sam2VideoModel.from_pretrained(SAM_ID).to(DEV, dtype=torch.bfloat16).eval()
    rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
    n = len(frames)
    store = "cpu" if n > 240 else DEV
    sess = proc.init_video_session(
        video=rgb, inference_device=DEV, video_storage_device=store,
        processing_device=DEV, dtype=torch.bfloat16,
    )
    proc.add_inputs_to_inference_session(
        inference_session=sess, frame_idx=frame_idx, obj_ids=1,
        input_boxes=[[[float(v) for v in box]]],
    )
    H, W = frames[0].shape[:2]
    probs = [None] * n
    with torch.no_grad():
        model(inference_session=sess, frame_idx=frame_idx)
        for reverse in (False, True):
            for o in model.propagate_in_video_iterator(sess, start_frame_idx=frame_idx, reverse=reverse):
                m = proc.post_process_masks([o.pred_masks], original_sizes=[[H, W]], binarize=False)[0]
                p = torch.sigmoid(m[:, 0].float()).max(0).values.cpu().numpy()
                probs[o.frame_idx] = p.astype(np.float32)
    del model, sess
    torch.cuda.empty_cache()
    for i in range(n):
        if probs[i] is None:
            probs[i] = np.zeros((H, W), np.float32)
    return probs


def clean_mask(p, diag):
    m = (p > 0.5).astype(np.uint8)
    k = max(3, int(diag * 0.004)) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k * 3, k * 3)))
    # keep the largest blobs only (drops stray specks)
    num, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if num > 2:
        keep = np.zeros(num, bool)
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep[1:] = areas >= max(areas.max() * 0.08, 50)
        m = keep[lab].astype(np.uint8)
    # solid body: fill interior holes (windows, logos, reflections)
    inv = (1 - m).astype(np.uint8)
    ff = inv.copy()
    cv2.floodFill(ff, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 2)
    m = np.where(ff == 1, 1, m).astype(np.uint8)
    return m


# -------------------------------------------------------------- clean plate
class Aligner:
    def __init__(self, frames, masks, work_w=960):
        self.s = min(1.0, work_w / frames[0].shape[1])
        self.sift = cv2.SIFT_create(nfeatures=4000)
        self.kd = []
        for f, m in zip(frames, masks):
            g = cv2.cvtColor(cv2.resize(f, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            mm = cv2.resize(m.astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
            mm = cv2.dilate(mm, np.ones((15, 15), np.uint8))
            kp, des = self.sift.detectAndCompute(g, ((1 - mm) * 255).astype(np.uint8))
            self.kd.append((kp, des))
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.cache = {}

    def H(self, j, i):
        """Homography mapping frame j pixels -> frame i (full res)."""
        key = (j, i)
        if key in self.cache:
            return self.cache[key]
        (kj, dj), (ki, di) = self.kd[j], self.kd[i]
        Hf = None
        if dj is not None and di is not None and len(kj) >= 12 and len(ki) >= 12:
            ms = self.matcher.knnMatch(dj, di, k=2)
            good = [a for a, b in (p for p in ms if len(p) == 2) if a.distance < 0.75 * b.distance]
            if len(good) >= 24:
                src = np.float32([kj[g.queryIdx].pt for g in good])
                dst = np.float32([ki[g.trainIdx].pt for g in good])
                Hs, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.5)
                if Hs is not None and inl.sum() >= 20:
                    S = np.diag([self.s, self.s, 1.0])
                    Hf = np.linalg.inv(S) @ Hs @ S
        self.cache[key] = Hf
        return Hf


SDXL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"


def _crop_box(hole, pad_frac=0.35, min_pad=48):
    ys, xs = np.nonzero(hole)
    H, W = hole.shape
    pad = int(max(np.ptp(ys), np.ptp(xs)) * pad_frac) + min_pad
    return max(0, ys.min() - pad), min(H, ys.max() + pad + 1), max(0, xs.min() - pad), min(W, xs.max() + pad + 1)


class Inpainter:
    """LaMa (fast, structure) + optional SDXL inpaint refine (big holes, realistic texture)."""

    def __init__(self, obj="object", use_sdxl=True):
        self.lama = torch.jit.load(str(LAMA_PATH), map_location=DEV).eval() if LAMA_PATH.exists() else None
        self.obj = obj
        self.pipe = None
        self.use_sdxl = use_sdxl

    def _lama(self, img, hole):
        if self.lama is None:
            return cv2.inpaint(img, hole.astype(np.uint8) * 255, 9, cv2.INPAINT_TELEA)
        y1, y2, x1, x2 = _crop_box(hole, 0.6, 32)
        crop, cm = img[y1:y2, x1:x2], hole[y1:y2, x1:x2].astype(np.uint8)
        ch, cw = crop.shape[:2]
        sc = min(1.0, 512 / max(ch, cw))
        nw, nh = max(8, int(round(cw * sc / 8)) * 8), max(8, int(round(ch * sc / 8)) * 8)
        im = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        mk = cv2.dilate(cv2.resize(cm, (nw, nh), interpolation=cv2.INTER_NEAREST), np.ones((7, 7), np.uint8))
        t_im = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().div(255).to(DEV)
        t_mk = torch.from_numpy(mk)[None, None].float().to(DEV)
        with torch.no_grad():
            out = self.lama(t_im, t_mk)[0].permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()
        out = cv2.resize(cv2.cvtColor(out, cv2.COLOR_RGB2BGR), (cw, ch), interpolation=cv2.INTER_CUBIC)
        res = img.copy()
        sel = cm.astype(bool)
        res[y1:y2, x1:x2][sel] = out[sel]
        return res

    def _load_sdxl(self):
        if self.pipe is None and self.use_sdxl:
            try:
                from diffusers import AutoPipelineForInpainting
                self.pipe = AutoPipelineForInpainting.from_pretrained(SDXL_ID, torch_dtype=torch.float16, variant="fp16")
                self.pipe.to(DEV)
                self.pipe.set_progress_bar_config(disable=True)
            except Exception as e:  # model missing / no diffusers -> LaMa only
                log(f"SDXL inpaint unavailable ({type(e).__name__}: {e}); using LaMa only")
                self.use_sdxl = False
        return self.pipe

    def __call__(self, img, hole):
        base = self._lama(img, hole)
        area = hole.mean()
        if area < 0.01 or not self._load_sdxl():
            return base
        from PIL import Image
        # a blobby, wider mask so the model does not redraw the object's silhouette
        d = max(9, int(math.hypot(*hole.shape) * 0.03)) | 1
        big = cv2.dilate(hole.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
        big = cv2.morphologyEx(big, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d * 3, d * 3)))
        y1, y2, x1, x2 = _crop_box(big.astype(bool), 0.25, 32)
        crop, cm = base[y1:y2, x1:x2], big[y1:y2, x1:x2]
        keep = hole[y1:y2, x1:x2].astype(np.uint8)
        ch, cw = crop.shape[:2]
        sc = 1024 / max(ch, cw)
        nw, nh = max(512, int(round(cw * sc / 8)) * 8), max(512, int(round(ch * sc / 8)) * 8)
        im = Image.fromarray(cv2.cvtColor(cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
        mk = cv2.dilate(cv2.resize(cm, (nw, nh), interpolation=cv2.INTER_NEAREST), np.ones((15, 15), np.uint8))
        g = torch.Generator(DEV).manual_seed(1234)
        with torch.no_grad():
            out = self.pipe(
                prompt="empty scene, bare floor and wall continue naturally, nothing in the middle, photorealistic photo, same lighting and perspective",
                negative_prompt=f"{self.obj}, vehicle, car, person, people, animal, object, furniture, bag, box, bench, sign, poster, screen, text, logo, icon, watermark, blurry, distorted",
                image=im, mask_image=Image.fromarray(mk * 255), width=nw, height=nh,
                strength=0.97, num_inference_steps=30, guidance_scale=5.0, generator=g,
            ).images[0]
        out = cv2.resize(cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR), (cw, ch), interpolation=cv2.INTER_AREA)
        feather = cv2.GaussianBlur(cv2.dilate(keep, np.ones((d, d), np.uint8)).astype(np.float32), (0, 0), d / 3)[..., None]
        res = base.copy()
        res[y1:y2, x1:x2] = (out * feather + crop * (1 - feather)).astype(np.uint8)
        return res


def _ring_error(warped, frame, hole, valid, width):
    ring = cv2.dilate(hole.astype(np.uint8), np.ones((width, width), np.uint8)).astype(bool) & ~hole & valid
    if ring.sum() < 200:
        return 999.0
    a = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.median(np.abs(a - b)[ring]))


def build_plates(frames, masks, obj="object", use_sdxl=True, max_cands=28, max_err=14.0):
    n = len(frames)
    H, W = frames[0].shape[:2]
    diag = math.hypot(W, H)
    dil = max(5, int(diag * 0.008)) | 1
    holes = [cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil, dil))).astype(bool) for m in masks]
    ring_w = max(9, int(diag * 0.015))
    log("plate: aligning frames (SIFT)")
    al = Aligner(frames, holes)
    inp = Inpainter(obj, use_sdxl)
    offs = [o for k in (1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 200, 256, 320)
            for o in (k, -k)]
    plates, ref = [], None  # ref = (frame_idx, fully filled plate) from the last AI inpaint
    ones = np.ones((H, W), np.uint8)
    stats = dict(temporal=0, ref_reuse=0, ai_inpaint=0, rejected=0)
    for i in range(n):
        hole = holes[i]
        plate = frames[i].copy()
        if hole.any():
            hole_px = max(1, int(hole.sum()))
            done = False
            tried = 0
            # 1) one other frame that saw the whole background behind the object (no patchwork)
            for o in offs:
                j = i + o
                if not (0 <= j < n):
                    continue
                tried += 1
                Hm = al.H(j, i)
                if Hm is not None:
                    valid = cv2.warpPerspective((~holes[j]).astype(np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST)
                    valid = cv2.erode(valid, np.ones((5, 5), np.uint8)).astype(bool)
                    cov = (hole & valid).sum() / hole_px
                    if cov >= 0.97:
                        warped = cv2.warpPerspective(frames[j], Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                        if _ring_error(warped, frames[i], hole, valid, ring_w) > max_err:
                            stats["rejected"] += 1
                        else:
                            plate[hole] = warped[hole]
                            rest = hole & ~valid
                            if rest.any():
                                plate = cv2.inpaint(plate, rest.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
                            stats["temporal"] += 1
                            done = True
                            break
                if tried >= max_cands:
                    break
            # 2) the last AI-filled plate, warped into this frame (stable, no flicker)
            if not done and ref is not None:
                Hm = al.H(ref[0], i)
                if Hm is not None:
                    valid = cv2.erode(cv2.warpPerspective(ones, Hm, (W, H), flags=cv2.INTER_NEAREST),
                                      np.ones((5, 5), np.uint8)).astype(bool)
                    if (hole & ~valid).sum() < 20:
                        warped = cv2.warpPerspective(ref[1], Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                        plate[hole] = warped[hole]
                        stats["ref_reuse"] += 1
                        done = True
            # 3) AI inpaint of the whole hole
            if not done:
                log(f"plate: AI inpaint on frame {i} (hole {hole.mean() * 100:.1f}% of frame)")
                plate = inp(frames[i].copy(), hole)
                ref = (i, plate.copy())
                stats["ai_inpaint"] += 1
            blend = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.5)[..., None]
            plate = (plate * blend + frames[i] * (1 - blend)).astype(np.uint8)
        plates.append(plate)
        if i % 25 == 0:
            log(f"plate {i + 1}/{n}")
    log(f"plate stats: {stats}")
    del inp
    torch.cuda.empty_cache()
    return plates


# ---------------------------------------------------------------- motion/reveal
def motion_curve(frames):
    prev, mags = None, []
    for f in frames:
        g = cv2.cvtColor(cv2.resize(f, (320, int(320 * f.shape[0] / f.shape[1]))), cv2.COLOR_BGR2GRAY)
        if prev is None:
            mags.append(0.0)
        else:
            fl = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mags.append(float(np.median(np.linalg.norm(fl, axis=2))))
        prev = g
    m = np.array(mags)
    if len(m) > 5:
        m = np.convolve(m, np.ones(5) / 5, mode="same")
    return m


def auto_reveal_time(frames, fps):
    m = motion_curve(frames)
    n = len(m)
    if n < 10:
        return None, m
    lo, hi = int(n * 0.15), int(n * 0.85)
    pk = int(np.argmax(m[lo:hi])) + lo
    if m[pk] > 1.6 * max(1e-3, np.median(m)) and pk < n - 0.4 * fps:
        # first frame after the peak where motion has dropped to 60% of the peak
        after = np.nonzero(m[pk:] < 0.6 * m[pk])[0]
        f = pk + (int(after[0]) if len(after) else 2)
        return min(f, n - int(0.6 * fps)) / fps, m
    return 0.65 * n / fps, m


class Noise:
    """Animated fractal value noise in [0,1] (Fast Noise look: detail/scale/seethe)."""

    def __init__(self, H, W, scale=6.0, detail=5, seethe=0.2, seed=7):
        self.H, self.W = H, W
        rng = np.random.default_rng(seed)
        self.oct = []
        for o in range(detail):
            cells = max(2, int(scale * (2 ** o) * 0.5))
            gh, gw = cells + 2, int(cells * W / H) + 2
            self.oct.append((rng.random((gh, gw)).astype(np.float32), rng.random((gh, gw)).astype(np.float32), 0.5 ** o))
        self.seethe = seethe

    def __call__(self, t):
        acc, tot = np.zeros((self.H, self.W), np.float32), 0.0
        for a, b, amp in self.oct:
            ph = (math.sin(t * self.seethe * 2 * math.pi) + 1) / 2
            g = a * (1 - ph) + b * ph
            acc += cv2.resize(g, (self.W, self.H), interpolation=cv2.INTER_CUBIC) * amp
            tot += amp
        acc /= tot
        lo, hi = np.percentile(acc, 1), np.percentile(acc, 99)
        return np.clip((acc - lo) / max(1e-6, hi - lo), 0, 1)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------------- render
def render_glass(frame, plate, soft, a):
    H, W = soft.shape
    diag = math.hypot(W, H)
    f = frame.astype(np.float32) / 255
    luma = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    # height map: object's own detail (luminance) + rounded body from the mask
    body = cv2.GaussianBlur(soft, (0, 0), diag * 0.012)
    detail = cv2.GaussianBlur(luma * soft, (0, 0), diag * 0.0025)
    h = body * 1.0 + detail * a["detail"]
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=5) / 32
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=5) / 32
    amt = a["refraction"] * diag * 0.045
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    out = np.empty_like(f)
    ab = a["aberration"]
    for c, k in zip((2, 1, 0), (1 + ab, 1.0, 1 - ab)):  # R, G, B
        out[..., c] = cv2.remap(plate[..., c], X + gx * amt * k, Y + gy * amt * k,
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32) / 255
    # light: specular-ish highlight along slopes facing the light
    ang = math.radians(a["light_angle"])
    nrm = np.sqrt(gx * gx + gy * gy) + 1e-6
    facing = np.clip((gx * math.cos(ang) - gy * math.sin(ang)) / nrm, 0, 1) * np.clip(nrm * 40, 0, 1)
    edge = np.clip(cv2.Sobel(body, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(body, cv2.CV_32F, 0, 1) ** 2, 0, None)
    edge = np.clip(np.sqrt(edge) * diag * 0.02, 0, 1)
    out += (facing * a["light_power"] * 0.5 + edge * a["edge_glow"])[..., None]
    if a["blur"] > 0:
        out = cv2.GaussianBlur(out, (0, 0), a["blur"] * diag * 0.004)
    return np.clip(out, 0, 1), f


def main():
    ap = argparse.ArgumentParser(description="Automatic invisible-cloak effect")
    ap.add_argument("video")
    ap.add_argument("--object", default="car", help='what to cloak, e.g. "car", "person", "motorcycle"')
    ap.add_argument("--pick", default="salient", choices=["salient", "largest", "score"])
    ap.add_argument("--box", help="manual box x1,y1,x2,y2 (skips detection)")
    ap.add_argument("--box-frame", type=int, default=0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float)
    ap.add_argument("--hide", default="0", help="seconds (clip-relative) when the cloak turns on, default 0 (from start)")
    ap.add_argument("--reveal", default="auto", help="'auto' (after speed-ramp peak), seconds, or 'none'")
    ap.add_argument("--transition", type=float, default=1.0, help="hide/reveal duration in seconds")
    ap.add_argument("--refraction", type=float, default=0.9)
    ap.add_argument("--light-power", type=float, default=0.3)
    ap.add_argument("--light-angle", type=float, default=135.0)
    ap.add_argument("--aberration", type=float, default=0.3)
    ap.add_argument("--blur", type=float, default=0.1)
    ap.add_argument("--detail", type=float, default=1.0, help="how much the object's own detail bends the glass")
    ap.add_argument("--edge-glow", type=float, default=0.12)
    ap.add_argument("--noise-scale", type=float, default=6.0)
    ap.add_argument("--out", help="output folder (default: <video>_cloak next to the video)")
    ap.add_argument("--sdxl", action="store_true", help="refine big clean-plate holes with SDXL inpaint (more texture, but may invent objects - check qa_sheet)")
    ap.add_argument("--no-layers", action="store_true", help="do not write mask/plate sequences")
    args = ap.parse_args()

    src = Path(args.video).resolve()
    out = Path(args.out) if args.out else src.with_name(src.stem + "_cloak")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    log(f"reading {src.name}")
    frames, fps = read_frames(src, args.start, args.end)
    n = len(frames)
    H, W = frames[0].shape[:2]
    diag = math.hypot(W, H)
    log(f"{n} frames {W}x{H} @ {fps:.3f}")

    if args.box:
        det = dict(frame=args.box_frame, box=[float(v) for v in args.box.split(",")], score=1.0)
    else:
        log(f'detecting "{args.object}"')
        det = detect_object(frames, args.object, args.pick)
        if det is None:
            sys.exit(f'No "{args.object}" found. Try another --object word or pass --box.')
    log(f"object on frame {det['frame']} box {[round(v) for v in det['box']]} score {det['score']:.2f}")

    log("tracking mask (SAM2.1)")
    probs = track_masks(frames, det["frame"], det["box"])
    masks = [clean_mask(p, diag) for p in probs]
    cover = [m.mean() for m in masks]
    log(f"mask coverage min {min(cover):.3f} max {max(cover):.3f}")

    log("building clean plates")
    plates = build_plates(frames, masks, args.object, args.sdxl)

    hide_t = float(args.hide)
    if args.reveal == "none":
        reveal_t = None
    elif args.reveal == "auto":
        reveal_t, _ = auto_reveal_time(frames, fps)
    else:
        reveal_t = float(args.reveal)
    log(f"cloak on at {hide_t:.2f}s, reveal at {reveal_t if reveal_t is None else round(reveal_t, 2)}s")

    a = dict(refraction=args.refraction, light_power=args.light_power, light_angle=args.light_angle,
             aberration=args.aberration, blur=args.blur, detail=args.detail, edge_glow=args.edge_glow)
    noise = Noise(H, W, scale=args.noise_scale)

    if not args.no_layers:
        for d in ("mask", "plate"):
            if (out / d).exists():
                shutil.rmtree(out / d)
            (out / d).mkdir()

    final = out / f"{src.stem}_cloak.mp4"
    dur = n / fps
    enc = ["-c:v", "h264_nvenc", "-preset", "p6", "-cq", "17", "-b:v", "0"]
    cmd = [ffmpeg_bin(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", f"{fps}", "-i", "-", "-ss", f"{args.start}", "-t", f"{dur}", "-i", str(src),
           "-map", "0:v", "-map", "1:a?", *enc, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k",
           "-shortest", str(final)]
    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    qa_i = int(np.argmax(cover))
    qa = None
    log("rendering")
    for i in range(n):
        t = i / fps
        soft = cv2.GaussianBlur(masks[i].astype(np.float32), (0, 0), max(1.0, diag * 0.0012))
        # cloak amount map: 1 = invisible, 0 = normal
        nz = None
        amount = 1.0
        tr = max(1e-3, args.transition)
        if t < hide_t:
            amount = 0.0
        elif t < hide_t + tr and hide_t > 0:
            nz = noise(t)
            p = (t - hide_t) / tr
            amount = smoothstep(1.05 - p * 1.1 - 0.06, 1.05 - p * 1.1 + 0.06, nz)
        if reveal_t is not None and t >= reveal_t:
            p = min(1.0, (t - reveal_t) / tr)
            nz = noise(t) if nz is None else nz
            amount = np.minimum(amount, smoothstep(p * 1.2 - 0.1, p * 1.2 - 0.02, nz))
        alpha = soft * amount
        if np.max(alpha) > 0.001:
            glass, f = render_glass(frames[i], plates[i], soft, a)
            res = f * (1 - alpha[..., None]) + glass * alpha[..., None]
            img = (res * 255 + 0.5).astype(np.uint8)
        else:
            img = frames[i]
        pipe.stdin.write(img.tobytes())
        if not args.no_layers:
            cv2.imwrite(str(out / "mask" / f"mask_{i:05d}.png"), (soft * 255).astype(np.uint8))
            cv2.imwrite(str(out / "plate" / f"plate_{i:05d}.jpg"), plates[i], [cv2.IMWRITE_JPEG_QUALITY, 96])
        if i == qa_i:
            qa = (frames[i], (np.dstack([soft] * 3) * 255).astype(np.uint8), plates[i], img)
        if i % 25 == 0:
            log(f"render {i + 1}/{n}")
    pipe.stdin.close()
    pipe.wait()

    if qa:
        tw = 640
        tiles = [cv2.resize(x, (tw, int(tw * H / W))) for x in qa]
        for tile, lab in zip(tiles, ("original", "mask (SAM2)", "clean plate", "result")):
            cv2.putText(tile, lab, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        cv2.imwrite(str(out / "qa_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

    params = dict(source=str(src), start=args.start, end=args.end, fps=fps, frames=n, width=W, height=H,
                  object=args.object, detection=det, hide=hide_t, reveal=reveal_t, transition=args.transition,
                  look=a, noise_scale=args.noise_scale, output=str(final),
                  mask_seq=str(out / "mask" / "mask_00000.png"), plate_seq=str(out / "plate" / "plate_00000.jpg"))
    (out / "params.json").write_text(json.dumps(params, indent=2))
    log(f"done in {time.time() - t0:.0f}s -> {final}")


if __name__ == "__main__":
    main()
