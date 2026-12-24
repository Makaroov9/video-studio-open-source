"""Shared helpers for the wedding pipeline (index / query / music / build)."""
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

MODELS = Path(__file__).resolve().parents[1] / "models"
VIDEO_EXT = {".mp4", ".mov", ".mxf", ".mts", ".m2ts", ".avi", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv", ".3gp", ".insv"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".wma", ".aif", ".aiff"}

SIGLIP_ID = "google/siglip2-so400m-patch14-384"
CLAP_ID = "laion/larger_clap_general"
WHISPER_ID = "large-v3"

# ---------------------------------------------------------------- labels
# Visual moments of a (Serbian) wedding day. key -> SigLIP prompt
MOMENT_LABELS = {
    "bride_prep": "a bride getting her makeup or hair done",
    "dress": "a white wedding dress hanging or being put on",
    "details": "close-up of wedding rings, shoes, perfume, jewelry or invitation details",
    "groom_prep": "a groom getting dressed in a suit, tying his tie or putting on cufflinks",
    "home_party": "family and guests celebrating at a family house before the wedding",
    "brass_band": "a brass band of trumpet players playing music",
    "apple_shooting": "a man shooting at an apple on a tree, a wedding tradition",
    "cars": "decorated wedding cars driving in a convoy",
    "church": "an orthodox church wedding ceremony with a priest and crowns",
    "civil": "a civil wedding ceremony with an officiant at a table and signing documents",
    "rings": "putting a wedding ring on a finger",
    "kiss": "a bride and groom kissing",
    "ceremony_couple": "bride and groom standing together at the altar during the ceremony",
    "exit_confetti": "guests throwing rice, petals or confetti at the newlyweds",
    "couple_shoot": "romantic portrait of the bride and groom posing outdoors in nature",
    "venue_exterior": "exterior of a wedding venue or restaurant",
    "venue_decor": "decorated wedding reception hall with tables, flowers and candles",
    "entrance": "the bride and groom entering the reception hall with guests clapping",
    "first_dance": "the bride and groom slow dancing alone on the dance floor",
    "kolo": "guests dancing in a circle holding hands, serbian folk dance kolo",
    "party_dance": "a crowd of guests dancing at a wedding party",
    "band_stage": "a live music band or singer performing on stage",
    "speech_toast": "a person giving a speech with a microphone or raising a glass for a toast",
    "cake": "the bride and groom cutting a wedding cake",
    "bouquet": "the bride throwing the bouquet to a group of women",
    "guests_tables": "guests sitting at tables eating and talking",
    "fireworks": "fireworks, sparklers or cold sparks at night",
    "drone": "aerial drone view from high above",
    "emotional": "people crying with emotion and wiping tears",
    "laughing": "people laughing happily",
    "hug": "people hugging each other",
}
SHOT_LABELS = {
    "closeup": "a close-up shot of a person's face",
    "medium": "a medium shot of people from the waist up",
    "wide": "a wide establishing shot of a large space",
    "cinematic": "a beautiful cinematic wedding film still with shallow depth of field",
    "bad": "a blurry, dark, out of focus accidental shot of the floor, sky or a lens cap",
}
AUDIO_LABELS = {
    "speech": "a person speaking",
    "speech_mic": "a person speaking into a microphone through loudspeakers",
    "applause": "applause, people clapping",
    "cheering": "a crowd cheering and shouting",
    "laughter": "people laughing",
    "music": "music playing",
    "brass": "a brass band with trumpets playing",
    "singing": "people singing",
    "choir": "choir or church chanting",
    "bells": "church bells ringing",
    "crying": "a person crying or sobbing",
    "gunshot": "gunshots or firecrackers",
    "wind": "wind noise on a microphone",
    "silence": "silence, quiet room tone",
}


# ---------------------------------------------------------------- project paths
class Proj:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.idx = self.root / "index"
        for d in ("frames", "emb", "quality", "faces", "audio", "clap", "transcripts", "sheets", "queries"):
            (self.idx / d).mkdir(parents=True, exist_ok=True)
        self.cfg_path = self.root / "wedding.json"

    def cfg(self):
        return json.loads(self.cfg_path.read_text(encoding="utf-8")) if self.cfg_path.exists() else {}

    def save_cfg(self, c):
        self.cfg_path.write_text(json.dumps(c, indent=2, ensure_ascii=False), encoding="utf-8")

    def media(self):
        p = self.idx / "media.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []

    def save_media(self, m):
        (self.idx / "media.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")

    def sync(self):
        p = self.idx / "sync.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def frames_dir(self, mid):
        return self.idx / "frames" / mid

    def frame_files(self, mid):
        return sorted(self.frames_dir(mid).glob("*.jpg"))


def load_json(p, default=None):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else default


def save_json(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- utils
def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)


def hms(sec):
    sec = max(0.0, float(sec))
    return f"{int(sec // 3600):02d}:{int(sec % 3600 // 60):02d}:{sec % 60:05.2f}"


def clock(epoch):
    """Wall-clock HH:MM:SS of a global time (epoch seconds, camera clock)."""
    if epoch is None:
        return "--:--:--"
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc).strftime("%H:%M:%S")


def parse_clock(s, day_epoch):
    """'14:35' or '14:35:20' -> epoch on the same (UTC) day as day_epoch."""
    parts = [int(x) for x in s.split(":")]
    while len(parts) < 3:
        parts.append(0)
    d = datetime.fromtimestamp(day_epoch, tz=timezone.utc).replace(hour=parts[0], minute=parts[1], second=parts[2], microsecond=0)
    return d.timestamp()


def parse_time(s):
    """Camera timestamp -> 'wall clock' epoch: the written date/time components are used as-is (timezone dropped),
    so every camera lives on one local-time axis. Remaining per-camera clock errors are fixed by audio sync."""
    if not s:
        return None
    s = s.strip().replace(" ", "T")
    s = re.sub(r"Z$", "+00:00", s)
    for fmt in (None, "%Y:%m:%dT%H:%M:%S%z", "%Y:%m:%dT%H:%M:%S"):
        try:
            d = datetime.fromisoformat(s) if fmt is None else datetime.strptime(s, fmt)
            return datetime(d.year, d.month, d.day, d.hour, d.minute, d.second, d.microsecond,
                            tzinfo=timezone.utc).timestamp()
        except Exception:
            continue
    return None


def progress(i, n, t0, label=""):
    el = time.time() - t0
    eta = el / max(i, 1) * (n - i)
    sys.stdout.write(f"\r  {label} {i}/{n}  {el/60:.1f} min elapsed, ~{eta/60:.1f} min left   ")
    sys.stdout.flush()
    if i >= n:
        sys.stdout.write("\n")


def cuda_dlls():
    """Make CUDA 12 cuBLAS (for CTranslate2) and torch libs loadable on Windows."""
    try:
        import torch
        site = Path(torch.__file__).parent.parent
        for lib in [Path(torch.__file__).parent / "lib"] + sorted((site / "nvidia").glob("*/bin")):
            if lib.exists():
                os.add_dll_directory(str(lib))
                os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")
        return torch.cuda.is_available()
    except Exception:
        return False


# ---------------------------------------------------------------- models
_siglip = {}


def siglip():
    if "m" not in _siglip:
        import torch
        from transformers import AutoModel, AutoProcessor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = AutoModel.from_pretrained(SIGLIP_ID, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
        p = AutoProcessor.from_pretrained(SIGLIP_ID)
        _siglip.update(m=m, p=p, dev=dev)
    return _siglip["m"], _siglip["p"], _siglip["dev"]


def _feat(x):
    import torch
    if isinstance(x, torch.Tensor):
        return x
    return getattr(x, "pooler_output", None) if getattr(x, "pooler_output", None) is not None else x[0]


def siglip_text(texts):
    import torch
    m, p, dev = siglip()
    with torch.no_grad():
        inp = p(text=[t.lower() for t in texts], padding="max_length", max_length=64, return_tensors="pt").to(dev)
        f = _feat(m.get_text_features(**inp)).float()
    f = torch.nn.functional.normalize(f, dim=-1)
    return f.cpu().numpy()


def siglip_images(pil_list):
    import torch
    m, p, dev = siglip()
    with torch.no_grad():
        inp = p(images=pil_list, return_tensors="pt")
        pv = inp["pixel_values"].to(dev, dtype=next(m.parameters()).dtype)
        f = _feat(m.get_image_features(pixel_values=pv)).float()
    f = torch.nn.functional.normalize(f, dim=-1)
    return f.cpu().numpy()


def siglip_scale_bias():
    m, _, _ = siglip()
    return float(m.logit_scale.exp().item()), float(m.logit_bias.item())


def prompts(d):
    return [f"this is a photo of {v}." for v in d.values()]


# ---------------------------------------------------------------- contact sheets
def contact_sheet(items, out, cols=6, tile_w=320, title=None):
    """items: list of (image_path, caption). Writes a JPG grid and returns its path."""
    from PIL import Image, ImageDraw
    items = [(Path(p), c) for p, c in items if p and Path(p).exists()]
    if not items:
        return None
    first = Image.open(items[0][0])
    tile_h = int(tile_w * first.height / first.width)
    cap_h = 34
    rows = (len(items) + cols - 1) // cols
    top = 30 if title else 0
    sheet = Image.new("RGB", (cols * tile_w, top + rows * (tile_h + cap_h)), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    if title:
        d.text((8, 8), title, fill=(255, 255, 255))
    for k, (p, cap) in enumerate(items):
        x, y = (k % cols) * tile_w, top + (k // cols) * (tile_h + cap_h)
        im = Image.open(p).convert("RGB").resize((tile_w, tile_h))
        sheet.paste(im, (x, y + cap_h))
        for j, line in enumerate(str(cap).split("\n")[:2]):
            d.text((x + 4, y + 3 + j * 15), line[:52], fill=(255, 220, 0) if j == 0 else (200, 200, 200))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=85)
    return str(out)


def zscore(a, axis=0):
    a = np.asarray(a, dtype=np.float32)
    mu = np.nanmean(a, axis=axis, keepdims=True)
    sd = np.nanstd(a, axis=axis, keepdims=True) + 1e-6
    return (a - mu) / sd
