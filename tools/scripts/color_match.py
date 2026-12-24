"""Match the colour of one camera / clip to a reference and bake a 3D LUT (.cube) for DaVinci Resolve.

  # cam B -> cam A using the synced wedding index (pairs of frames of the SAME moments = most accurate)
  python color_match.py --wedding <work> --src-cam B --ref-cam A --name camB_to_A
  # any footage / stills -> any reference (e.g. a frame from a reference video for a look)
  python color_match.py --src clipB.mp4 [more...] --ref clipA.mp4 ref.jpg --name myLook [--strength 0.8]
  # apply to the current Resolve timeline: every item whose file is in this folder gets the LUT on node 1
  python color_match.py --apply camB_to_A --path-contains "E:\\Svadba\\Kamera2"

Method: Oklab colour space; lightness via monotone histogram matching, chroma (a,b) via
Monge-Kantorovich linear transfer (fixes casts and saturation together). Writes
C:\\ProgramData\\Blackmagic Design\\DaVinci Resolve\\Support\\LUT\\VideoStudio\\<name>.cube plus a before/after sheet.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

LUT_DIR = Path(r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\LUT\VideoStudio")
ROOT = Path(os.environ.get("VIDEOSTUDIO_HOME", Path(__file__).resolve().parents[2]))
OUT_DIR = ROOT / "luts"


# ---------------- colour maths
def srgb_to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0, None)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
               [0.0883024619, 0.2817188376, 0.6299787005]])
M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
               [0.0259040371, 0.7827717662, -0.8086757660]])


def rgb_to_oklab(rgb):
    lms = srgb_to_lin(rgb) @ M1.T
    return np.cbrt(lms) @ M2.T


def oklab_to_rgb(lab):
    lms = (lab @ np.linalg.inv(M2).T) ** 3
    return lin_to_srgb(lms @ np.linalg.inv(M1).T)


def mkl(A, B):
    """Monge-Kantorovich linear map T with T A_cov T' = B_cov."""
    Ca, Cb = np.cov(A.T) + 1e-6 * np.eye(A.shape[1]), np.cov(B.T) + 1e-6 * np.eye(A.shape[1])
    Da, Ua = np.linalg.eigh(Ca)
    Ca_h = Ua @ np.diag(np.sqrt(np.maximum(Da, 1e-12))) @ Ua.T
    Ca_ih = Ua @ np.diag(1 / np.sqrt(np.maximum(Da, 1e-12))) @ Ua.T
    C = Ca_h @ Cb @ Ca_h
    Dc, Uc = np.linalg.eigh(C)
    C_h = Uc @ np.diag(np.sqrt(np.maximum(Dc, 0))) @ Uc.T
    return Ca_ih @ C_h @ Ca_ih


class Transfer:
    def __init__(self, src_px, ref_px, strength=1.0):
        S, R = rgb_to_oklab(src_px), rgb_to_oklab(ref_px)
        qs = np.linspace(0, 1, 257)
        self.Lx = np.quantile(S[:, 0], qs); self.Ly = np.quantile(R[:, 0], qs)
        self.Lx = np.maximum.accumulate(self.Lx + np.arange(257) * 1e-7)  # strictly increasing
        self.mu_s, self.mu_r = S[:, 1:].mean(0), R[:, 1:].mean(0)
        self.T = mkl(S[:, 1:], R[:, 1:])
        self.k = strength

    def __call__(self, rgb):
        lab = rgb_to_oklab(rgb)
        out = lab.copy()
        out[:, 0] = np.interp(lab[:, 0], self.Lx, self.Ly)
        out[:, 1:] = (lab[:, 1:] - self.mu_s) @ self.T.T + self.mu_r
        out = lab + self.k * (out - lab)
        return np.clip(oklab_to_rgb(out), 0, 1)


# ---------------- sampling
def frames_from(path, n=24, width=480):
    p = Path(path)
    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"):
        return [np.asarray(Image.open(p).convert("RGB").resize((width, int(width * Image.open(p).height / Image.open(p).width))), np.float32) / 255]
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                               capture_output=True, text=True).stdout or 0)
    out = []
    for t in np.linspace(dur * 0.05, dur * 0.95, n):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(p), "-frames:v", "1", "-vf", f"scale={width}:-2",
                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        if raw:
            h = len(raw) // (width * 3)
            out.append(np.frombuffer(raw, np.uint8).reshape(h, width, 3).astype(np.float32) / 255)
    return out


def pairs_from_wedding(work, src_cam, ref_cam, max_pairs=60):
    """Frames of the same global moments seen by both cameras (thanks to audio sync)."""
    sys.path.insert(0, str(Path(__file__).parents[1] / "wedding"))
    from wcommon import Proj
    P = Proj(work); fps = P.cfg().get("fps", 1.0); sync = P.sync().get("media", {})
    vids = [m for m in P.media() if m["kind"] == "video"]
    g = lambda m: (sync.get(m["id"]) or {}).get("global_start", m["clock_start"])
    S, R = [], []
    for ms in [m for m in vids if m["cam"] == src_cam]:
        for mr in [m for m in vids if m["cam"] == ref_cam]:
            a0, a1 = max(g(ms), g(mr)), min(g(ms) + ms["duration"], g(mr) + mr["duration"])
            if a1 - a0 < 2:
                continue
            fs, fr = P.frame_files(ms["id"]), P.frame_files(mr["id"])
            for t in np.linspace(a0 + 0.5, a1 - 0.5, min(10, int(a1 - a0))):
                ks, kr = int((t - g(ms)) * fps), int((t - g(mr)) * fps)
                if ks < len(fs) and kr < len(fr):
                    S.append(np.asarray(Image.open(fs[ks]).convert("RGB"), np.float32) / 255)
                    R.append(np.asarray(Image.open(fr[kr]).convert("RGB"), np.float32) / 255)
    if not S:  # no overlap: fall back to all frames of each cam
        for cam, acc in ((src_cam, S), (ref_cam, R)):
            fl = [f for m in vids if m["cam"] == cam for f in P.frame_files(m["id"])]
            for f in fl[:: max(1, len(fl) // max_pairs)][:max_pairs]:
                acc.append(np.asarray(Image.open(f).convert("RGB"), np.float32) / 255)
        print(f"note: cams {src_cam}/{ref_cam} never overlap in time - matching overall distributions")
    idx = np.linspace(0, len(S) - 1, min(max_pairs, len(S))).astype(int)
    return [S[i] for i in idx], [R[i] for i in np.linspace(0, len(R) - 1, min(max_pairs, len(R))).astype(int)]


def pixels(frames, n=400000):
    px = np.concatenate([f.reshape(-1, 3) for f in frames])
    if len(px) > n:
        px = px[np.random.default_rng(0).choice(len(px), n, replace=False)]
    return px


# ---------------- LUT
def write_cube(fn, tr, size=33, title="VideoStudio match"):
    g = np.linspace(0, 1, size)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")  # .cube: red changes fastest
    rgb = np.stack([r.ravel(), gg.ravel(), b.ravel()], 1)
    out = tr(rgb)
    with open(fn, "w", encoding="ascii") as f:
        f.write(f'TITLE "{title}"\nLUT_3D_SIZE {size}\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n')
        for v in out:
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")


def stats(frames):
    lab = rgb_to_oklab(pixels(frames, 200000))
    return lab.mean(0), lab.std(0)


def delta(a, b):
    (ma, sa), (mb, sb) = stats(a), stats(b)
    return float(np.linalg.norm(ma - mb) * 100), float(np.linalg.norm(sa - sb) * 100)


def apply_resolve(name, contains):
    os.environ["RESOLVE_SCRIPT_API"] = r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting"
    os.environ["RESOLVE_SCRIPT_LIB"] = r"C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll"
    sys.path.append(os.environ["RESOLVE_SCRIPT_API"] + r"\Modules")
    import DaVinciResolveScript as dvr
    r = dvr.scriptapp("Resolve")
    proj = r.GetProjectManager().GetCurrentProject(); proj.RefreshLUTList()
    tl = proj.GetCurrentTimeline()
    lut_abs = str(LUT_DIR / f"{name}.cube"); lut_rel = f"VideoStudio/{name}.cube"
    n_ok, n = 0, 0
    for t in range(1, tl.GetTrackCount("video") + 1):
        for it in tl.GetItemListInTrack("video", t) or []:
            mpi = it.GetMediaPoolItem()
            fp = (mpi.GetClipProperty("File Path") if mpi else "") or ""
            if contains.lower() not in fp.lower():
                continue
            n += 1
            g = it.GetNodeGraph()
            if g and (g.SetLUT(1, lut_rel) or g.SetLUT(1, lut_abs)):
                n_ok += 1
    print(f"Resolve: LUT {name} applied to {n_ok}/{n} items on '{tl.GetName()}'")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="*"); ap.add_argument("--ref", nargs="*")
    ap.add_argument("--wedding"); ap.add_argument("--src-cam"); ap.add_argument("--ref-cam")
    ap.add_argument("--name"); ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--apply"); ap.add_argument("--path-contains")
    a = ap.parse_args()
    if a.apply:
        return apply_resolve(a.apply, a.path_contains or "")
    if a.wedding:
        S, R = pairs_from_wedding(a.wedding, a.src_cam, a.ref_cam)
    else:
        S = [f for p in a.src for f in frames_from(p)]
        R = [f for p in a.ref for f in frames_from(p)]
    if not S or not R:
        sys.exit("no frames")
    tr = Transfer(pixels(S), pixels(R), a.strength)
    LUT_DIR.mkdir(parents=True, exist_ok=True); OUT_DIR.mkdir(parents=True, exist_ok=True)
    name = a.name or "match"
    for d in (LUT_DIR, OUT_DIR):
        write_cube(d / f"{name}.cube", tr, title=name)
    matched = [tr(f.reshape(-1, 3)).reshape(f.shape) for f in S]
    before, after = delta(S, R), delta(matched, R)
    print(f"colour difference to reference (Oklab x100)  mean: {before[0]:.2f} -> {after[0]:.2f}   spread: {before[1]:.2f} -> {after[1]:.2f}")
    # before/after sheet: ref | src | matched for up to 4 frames
    rows = []
    for i in np.linspace(0, len(S) - 1, min(4, len(S))).astype(int):
        ri = R[min(i, len(R) - 1)]
        h = 220
        tiles = [Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8)).resize((int(h * x.shape[1] / x.shape[0]), h)) for x in (ri, S[i], matched[i])]
        row = Image.new("RGB", (sum(t.width for t in tiles), h)); xo = 0
        for t in tiles:
            row.paste(t, (xo, 0)); xo += t.width
        rows.append(row)
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)))
    yo = 0
    for r_ in rows:
        sheet.paste(r_, (0, yo)); yo += r_.height
    sp = OUT_DIR / f"{name}_compare.jpg"; sheet.save(sp, quality=85)
    print(f"LUT: {LUT_DIR / (name + '.cube')}  (copy in {OUT_DIR})\ncompare (reference | source | matched): {sp}")
    json.dump({"name": name, "before": before, "after": after, "strength": a.strength}, open(OUT_DIR / f"{name}.json", "w"))


if __name__ == "__main__":
    main()
