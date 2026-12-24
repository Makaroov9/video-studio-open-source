"""Explore an indexed wedding (run wedding_index.py first). Every visual answer is also written as a contact sheet
JPG (path printed) so Claude can Read it and actually look.

  summary                                  cams, day range, chapters, people
  search "<text>" [--top 24] [--cam A] [--face mlada] [--from 14:00] [--to 15:30] [--chapter 3] [--closeup]
  best <moment|all> [--top 12]             best frames for a moment label (see labels)  e.g. best first_dance
  labels                                   list moment / shot / audio labels
  faces                                    people clusters + names ; sheet: index/faces/overview.jpg
  name-face <ids> <name>                   e.g. name-face 0,3 mlada   (several clusters can be one person)
  who <name> [--top 24] [--from] [--to]    best frames of a named person (big, sharp faces first)
  speech [--grep REGEX] [--from] [--to] [--cam] [--min-words 3]   sentences with clock time (dedup across cams)
  audio <label> [--top 15]                 strongest audio events (applause, laughter, cheering, bells...)
  at <HH:MM[:SS]> [--span 60]              everything around a moment of the day: clips covering it, frames, speech
  sheet <media_id> [--from s] [--to s] [--every 2]   frames of one clip
  clip <media_id>                          clip info (path, cam, fps, global start, duration)
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from wcommon import (AUDIO_LABELS, MOMENT_LABELS, SHOT_LABELS, Proj, clock, contact_sheet, load_json, parse_clock,  # noqa: E402
                     save_json, siglip_text, zscore)
from wedding_index import load_frame_table  # noqa: E402


class W:
    def __init__(self, project):
        self.P = Proj(project)
        self.cfg = self.P.cfg()
        self.fps = self.cfg.get("fps", 1.0)
        self.media_all = self.P.media()
        self.by_id = {m["id"]: m for m in self.media_all}
        self.sync = self.P.sync().get("media", {})
        self._ft = None

    def gstart(self, mid):
        return (self.sync.get(mid) or {}).get("global_start", self.by_id[mid]["clock_start"]) or 0

    @property
    def day0(self):
        return min(self.gstart(m["id"]) for m in self.media_all)

    def ft(self):
        if self._ft is None:
            media, FT = load_frame_table(self.P)
            self.vmedia = media
            self._ft = FT
        return self._ft

    def frame_path(self, mi, k):
        return self.P.frame_files(self.vmedia[mi]["id"])[k]

    def time_mask(self, t, a):
        m = np.ones(len(t), bool)
        if getattr(a, "from_", None):
            m &= t >= parse_clock(a.from_, self.day0)
        if getattr(a, "to", None):
            m &= t <= parse_clock(a.to, self.day0)
        if getattr(a, "chapter", None):
            ch = next(c for c in load_json(self.P.root / "summary.json", {})["chapters"] if c["chapter"] == a.chapter)
            m &= (t >= ch["start"]) & (t < ch["end"])
        return m

    def face_index(self):
        """(media_idx, frame) -> list of (person_name_or_#id, size)."""
        z = self.P.idx / "faces" / "assign.npz"
        if not z.exists():
            return {}, {}
        A = np.load(z)
        order = load_json(self.P.idx / "faces" / "media_order.json", [])
        names = {}
        for name, ids in self.cfg.get("faces", {}).items():
            for i in (ids if isinstance(ids, list) else [ids]):
                names[int(i)] = name
        vm = {m["id"]: i for i, m in enumerate(self.vmedia)}
        idx = {}
        for j in range(len(A["frame"])):
            c = int(A["cluster"][j])
            if c < 0:
                continue
            mi = vm.get(order[A["media"][j]])
            if mi is None:
                continue
            idx.setdefault((mi, int(A["frame"][j])), []).append((names.get(c, f"#{c}"), float(A["size"][j])))
        return idx, names

    def caption(self, mi, k, extra=""):
        m = self.vmedia[mi]
        g = self.gstart(m["id"]) + k / self.fps
        return f"{clock(g)} {m['cam']} {extra}".strip() + f"\n{m['id']} @{k / self.fps:.0f}s"

    def emit(self, picks, name, title, scores=None, faces=None):
        items, rows = [], []
        for r, (mi, k) in enumerate(picks):
            m = self.vmedia[mi]
            g = self.gstart(m["id"]) + k / self.fps
            who = ",".join(sorted({n for n, _ in (faces or {}).get((mi, k), [])})) if faces else ""
            sc = f"{scores[r]:.2f}" if scores is not None else ""
            items.append((self.frame_path(mi, k), self.caption(mi, k, f"{sc} {who}")))
            rows.append({"rank": r + 1, "clock": clock(g), "global": round(g, 2), "media": m["id"], "cam": m["cam"],
                         "t": round(k / self.fps, 1), "score": float(scores[r]) if scores is not None else None, "faces": who,
                         "path": m["path"]})
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:50] or "q"
        sheet = contact_sheet(items, self.P.idx / "queries" / f"{slug}.jpg", cols=6, title=title)
        save_json(self.P.idx / "queries" / f"{slug}.json", rows)
        for r in rows:
            print(f"{r['rank']:>3}. {r['clock']}  {r['cam']:<5} {r['media']:<42} t={r['t']:>7.1f}s  {r['score'] if r['score'] is None else round(r['score'], 2)}  {r['faces']}")
        print(f"\nsheet: {sheet}")
        return rows


def dedupe(order_idx, FT, gap):
    picked, last = [], {}
    for j in order_idx:
        mi, t = FT["m"][j], FT["t"][j]
        if any(abs(t - x) < gap for x in last.get(mi, [])):
            continue
        last.setdefault(mi, []).append(t)
        picked.append(j)
    return picked


def quality_bonus(FT):
    q = FT["q"]
    sharp = zscore(q[:, 0]).reshape(-1)
    bright = q[:, 1]
    pen = np.where((bright < 0.08) | (bright > 0.92), -2.0, 0.0) - 3 * np.clip(q[:, 2] - 0.15, 0, 1) - 3 * np.clip(q[:, 3] - 0.3, 0, 1)
    return 0.6 * sharp + pen


# ------------------------------------------------------------------ commands
def c_summary(w, a):
    s = load_json(w.P.root / "summary.json")
    if not s:
        sys.exit("run wedding_index.py run <project> first (report stage)")
    print(f"Project {w.P.root}\nDay {s['day']}  cams {s['cams']}  frames {s['frames']}  words {s['words_transcribed']}")
    print("Sync:", s.get("sync"))
    print("Named people:", w.cfg.get("faces", {}))
    print(f"People clusters: {len(s['faces'])}  (sheet: {w.P.idx / 'faces' / 'overview.jpg'})")
    print("\nChapters (automatic guess - verify by looking at the sheets):")
    for c in s["chapters"]:
        print(f"  {c['chapter']:>2}. {c['clock']}  {c['guess']:<16} {c['minutes']:>5} min  {c['clips']:>3} clips  {c['sheet']}")


def c_labels(w, a):
    print("moments:", ", ".join(MOMENT_LABELS)); print("shots:", ", ".join(SHOT_LABELS)); print("audio:", ", ".join(AUDIO_LABELS))


def c_search(w, a):
    FT = w.ft()
    E = np.concatenate([np.load(w.P.idx / "emb" / f"{m['id']}.npy").astype(np.float32) for m in w.vmedia
                        if (w.P.idx / "emb" / f"{m['id']}.npy").exists()])
    scale, bias = load_json(w.P.idx / "siglip_scale_bias.json", [100.0, -10.0])
    q = siglip_text([f"this is a photo of {a.text}."])[0]
    s = E @ q * scale + bias
    s = s + 0.25 * quality_bonus(FT)
    labels = load_json(w.P.idx / "labels.json")
    if a.closeup:
        s = s + 0.5 * zscore(FT["tags"][:, labels.index("closeup")]).reshape(-1)
    mask = w.time_mask(FT["t"], a)
    if a.cam:
        mask &= np.array([w.vmedia[i]["cam"] == a.cam for i in FT["m"]])
    faces, _ = w.face_index()
    if a.face:
        mask &= np.array([any(n == a.face for n, _ in faces.get((FT["m"][j], FT["k"][j]), [])) for j in range(len(s))])
    idx = np.where(mask)[0]
    idx = idx[np.argsort(-s[idx])]
    picks = dedupe(idx, FT, a.gap)[: a.top]
    w.emit([(FT["m"][j], FT["k"][j]) for j in picks], "search_" + a.text, f"search: {a.text}", s[picks], faces)


def c_best(w, a):
    FT = w.ft()
    labels = load_json(w.P.idx / "labels.json")
    Z = zscore(FT["tags"])
    qb = quality_bonus(FT)
    faces, _ = w.face_index()
    todo = list(MOMENT_LABELS) if a.label == "all" else [a.label]
    for lab in todo:
        if lab not in labels:
            sys.exit(f"unknown label {lab}; see: labels")
        li = labels.index(lab)
        s = Z[:, li] + 0.3 * qb - 0.5 * Z[:, labels.index("bad")] + 0.2 * Z[:, labels.index("cinematic")]
        mask = w.time_mask(FT["t"], a)
        idx = np.where(mask)[0]; idx = idx[np.argsort(-s[idx])]
        n = a.top if a.label != "all" else 3
        picks = dedupe(idx, FT, a.gap)[:n]
        if a.label == "all":
            print(f"[{lab}] " + "  ".join(f"{clock(FT['t'][j])} {w.vmedia[FT['m'][j]]['id']}@{FT['k'][j] / w.fps:.0f}s ({s[j]:.1f})" for j in picks))
        else:
            w.emit([(FT["m"][j], FT["k"][j]) for j in picks], "best_" + lab, f"best: {lab}", s[picks], faces)


def c_faces(w, a):
    cl = load_json(w.P.idx / "faces" / "clusters.json", [])
    _, names = w.face_index() if w.ft() is not None else ({}, {})
    for c in cl:
        print(f"#{c['id']:<3} {names.get(c['id'], ''):<14} {c['count']:>6} appearances  {c['clips']:>4} clips  {c['sheet']}")
    print(f"\noverview: {w.P.idx / 'faces' / 'overview.jpg'}")


def c_name_face(w, a):
    ids = [int(x) for x in a.ids.split(",")]
    cfg = w.P.cfg()
    faces = cfg.setdefault("faces", {})
    for n in list(faces):
        faces[n] = [i for i in (faces[n] if isinstance(faces[n], list) else [faces[n]]) if i not in ids]
        if not faces[n]:
            del faces[n]
    faces.setdefault(a.name, [])
    faces[a.name] = sorted(set(faces[a.name]) | set(ids))
    w.P.save_cfg(cfg)
    print("faces:", faces)


def c_who(w, a):
    FT = w.ft()
    faces, _ = w.face_index()
    qb = quality_bonus(FT)
    lookup = {(int(FT["m"][j]), int(FT["k"][j])): j for j in range(len(FT["t"]))}
    cand = []
    for key, lst in faces.items():
        for n, size in lst:
            if n == a.name and key in lookup:
                j = lookup[key]
                cand.append((j, size * 10 + 0.3 * qb[j]))
    if not cand:
        sys.exit(f"no frames with '{a.name}'. Name a cluster first: name-face <id> {a.name}")
    js = np.array([c[0] for c in cand]); sc = np.array([c[1] for c in cand])
    mask = w.time_mask(FT["t"][js], a)
    js, sc = js[mask], sc[mask]
    order = js[np.argsort(-sc)]
    picks = dedupe(order, FT, a.gap)[: a.top]
    scm = {j: s for j, s in zip(js, sc)}
    w.emit([(FT["m"][j], FT["k"][j]) for j in picks], "who_" + a.name, f"who: {a.name}", np.array([scm[j] for j in picks]), faces)


def sentences(words, pause=0.7):
    out, cur = [], []
    for wd in words:
        if cur and (wd["s"] - cur[-1]["e"] > pause or re.search(r"[.!?]$", cur[-1]["w"].strip())):
            out.append(cur); cur = []
        cur.append(wd)
    if cur:
        out.append(cur)
    return [(c[0]["s"], c[-1]["e"], "".join(x["w"] for x in c).strip(), float(np.mean([x.get("p", 1) for x in c]))) for c in out]


def c_speech(w, a):
    rows = []
    for m in w.media_all:
        tj = load_json(w.P.idx / "transcripts" / f"{m['id']}.json")
        if not tj or (a.cam and m["cam"] != a.cam):
            continue
        g0 = w.gstart(m["id"])
        for seg in tj["segments"]:
            ws = seg.get("words") or [{"w": seg["text"], "s": seg["start"], "e": seg["end"], "p": 1}]
            for s, e, text, p in sentences(ws):
                rows.append((g0 + s, g0 + e, m, s, e, text, p))
    rows.sort(key=lambda r: r[0])
    t = np.array([r[0] for r in rows]) if rows else np.array([])
    mask = w.time_mask(t, a) if len(t) else []
    kept = []
    for r, ok in zip(rows, mask):
        if not ok or len(r[5].split()) < a.min_words:
            continue
        if a.grep and not re.search(a.grep, r[5], re.I):
            continue
        # same speech heard by several cams/recorders (overlapping in global time) -> keep the best version
        def overlap(x, y):
            return max(0.0, min(x[1], y[1]) - max(x[0], y[0])) / max(1e-6, min(x[1] - x[0], y[1] - y[0]))
        dup = next((k for k in kept if overlap(k, r) > 0.5), None)
        if dup:
            better = (r[6] * len(r[5].split())) > (dup[6] * len(dup[5].split()))
            if better:
                kept[kept.index(dup)] = r
            continue
        kept.append(r)
    for g, ge, m, s, e, text, p in kept:
        print(f"{clock(g)}  {m['cam']:<5} {m['id']:<42} {s:8.2f}-{e:8.2f}s  p={p:.2f}  {text}")
    print(f"\n{len(kept)} sentences")


def c_audio(w, a):
    meta = load_json(w.P.idx / "clap_labels.json")
    if not meta:
        sys.exit("no clap stage yet")
    labs = meta["labels"]
    if a.label not in labs:
        sys.exit(f"audio labels: {labs}")
    li = labs.index(a.label)
    rows = []
    allv = []
    for m in w.media_all:
        p = w.P.idx / "clap" / f"{m['id']}.npy"
        if p.exists():
            S = np.load(p).astype(np.float32)
            allv.append(S)
            for k in range(len(S)):
                rows.append((m, k * meta["hop"], S[k]))
    Z = zscore(np.stack([r[2] for r in rows]))
    sc = Z[:, li] - 0.5 * Z.mean(1)
    order = np.argsort(-sc)
    out, used = [], []
    for j in order:
        m, t0, _ = rows[j]
        g = w.gstart(m["id"]) + t0
        if any(abs(g - u) < 8 for u in used):
            continue
        used.append(g); out.append((g, m, t0, sc[j]))
        if len(out) >= a.top:
            break
    for g, m, t0, s in sorted(out, key=lambda x: x[0]):
        print(f"{clock(g)}  {m['cam']:<5} {m['id']:<42} {t0:8.1f}-{t0 + meta['win']:.1f}s  score={s:.2f}")


def c_at(w, a):
    FT = w.ft()
    g = parse_clock(a.time, w.day0)
    print(f"Around {clock(g)} (+-{a.span}s):")
    for m in w.media_all:
        g0 = w.gstart(m["id"])
        if g0 - a.span <= g <= g0 + m["duration"] + a.span:
            print(f"  {m['cam']:<5} {m['id']:<42} local {g - g0:8.1f}s of {m['duration']:.0f}s  ({m['kind']})")
    sel = np.where(np.abs(FT["t"] - g) <= a.span)[0]
    sel = sel[np.argsort(FT["t"][sel])]
    step = max(1, len(sel) // 24)
    picks = [(FT["m"][j], FT["k"][j]) for j in sel[::step]][:24]
    faces, _ = w.face_index()
    if picks:
        w.emit(picks, f"at_{a.time}", f"around {clock(g)}", None, faces)
    a.from_ = clock(g - a.span); a.to = clock(g + a.span); a.grep = None; a.cam = None; a.min_words = 1; a.chapter = None
    c_speech(w, a)


def c_sheet(w, a):
    m = w.by_id[a.media]
    files = w.P.frame_files(m["id"])
    k0 = int((a.from_s or 0) * w.fps); k1 = int((a.to_s or m["duration"]) * w.fps)
    step = max(1, int(a.every * w.fps))
    ks = list(range(k0, min(k1, len(files)), step))[:48]
    g0 = w.gstart(m["id"])
    items = [(files[k], f"{clock(g0 + k / w.fps)} @{k / w.fps:.0f}s") for k in ks]
    print("sheet:", contact_sheet(items, w.P.idx / "queries" / f"sheet_{m['id']}_{k0}_{k1}.jpg", cols=6, title=f"{m['id']} {k0 / w.fps:.0f}-{k1 / w.fps:.0f}s"))


def c_clip(w, a):
    m = w.by_id[a.media]
    print(json_dump({**m, "global_start": w.gstart(m["id"]), "global_clock": clock(w.gstart(m["id"])), "sync": w.sync.get(m["id"])}))


def json_dump(o):
    import json
    return json.dumps(o, indent=2, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, top=24):
        p.add_argument("--top", type=int, default=top); p.add_argument("--from", dest="from_")
        p.add_argument("--to"); p.add_argument("--chapter", type=int); p.add_argument("--gap", type=float, default=4.0)
        return p
    sub.add_parser("summary"); sub.add_parser("labels"); sub.add_parser("faces")
    s = common(sub.add_parser("search")); s.add_argument("text"); s.add_argument("--cam"); s.add_argument("--face")
    s.add_argument("--closeup", action="store_true")
    b = common(sub.add_parser("best"), 12); b.add_argument("label")
    n = sub.add_parser("name-face"); n.add_argument("ids"); n.add_argument("name")
    wh = common(sub.add_parser("who")); wh.add_argument("name")
    sp = sub.add_parser("speech"); sp.add_argument("--grep"); sp.add_argument("--from", dest="from_"); sp.add_argument("--to")
    sp.add_argument("--cam"); sp.add_argument("--min-words", type=int, default=3); sp.add_argument("--chapter", type=int)
    au = sub.add_parser("audio"); au.add_argument("label"); au.add_argument("--top", type=int, default=15)
    at = sub.add_parser("at"); at.add_argument("time"); at.add_argument("--span", type=float, default=60)
    sh = sub.add_parser("sheet"); sh.add_argument("media"); sh.add_argument("--from", dest="from_s", type=float)
    sh.add_argument("--to", dest="to_s", type=float); sh.add_argument("--every", type=float, default=2)
    cl = sub.add_parser("clip"); cl.add_argument("media")
    a = ap.parse_args()
    w = W(a.project)
    {"summary": c_summary, "labels": c_labels, "search": c_search, "best": c_best, "faces": c_faces,
     "name-face": c_name_face, "who": c_who, "speech": c_speech, "audio": c_audio, "at": c_at, "sheet": c_sheet,
     "clip": c_clip}[a.cmd](w, a)


if __name__ == "__main__":
    main()
