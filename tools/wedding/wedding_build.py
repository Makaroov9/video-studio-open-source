"""Build a DaVinci Resolve timeline from an edit plan (JSON written by Claude).

  python wedding_build.py plan.json [--dry-run] [--otio out.otio] [--preview preview.mp4]

  --dry-run   validate + print the edit (durations, gaps, missing media) without touching Resolve
  --otio      also write an OpenTimelineIO file (import in Resolve: File > Import > Timeline) - fallback path
  --preview   quick 960px ffmpeg render of V1 + audio for QA (no Resolve needed)

Plan format:
{
  "project": "My Wedding",          Resolve project (created if missing, otherwise opened)
  "timeline": "Film v1",                    new timeline (a numeric suffix is added if the name exists)
  "fps": 25, "width": 3840, "height": 2160, applied only when the project is new
  "wedding": "C:/work/my-wedding",   wedding index (to resolve media ids)
  "music_grid": "C:/.../song_grid.json",    optional, enables at_beat / beats
  "items": [
    {"media": "A_C0001_ab12cd", "in": 12.0, "out": 18.5, "track": 1, "at": 0.0},          video+audio (linked)
    {"media": "B_MVI_0101_xx", "in": 5, "out": 9, "track": 2, "audio": false},             video only, after previous on V2
    {"media": "A_C0002_xx", "in": 30, "beats": 4, "at_beat": 16, "track": 1, "audio": false},   beat-synced cut
    {"media": "A_C0003_xx", "in": 40, "out": 52, "track": 1, "audio": false, "audio_from": "ZOOM_ZOOM0001_xx", "audio_track": 2},
                                              picture from cam A, sound from the synced recorder (aligned automatically)
    {"audio_file": "C:/music/song.wav", "in": 0, "out": 210, "at": 0, "audio_track": 4, "gain_db": -6},
    {"media": "A_C0007_xx", "in": 20, "out": 23, "track": 1, "speed": 50},     slow motion: 3 s source -> 6 s, Speed Warp, audio muted
    {"media": "B_MVI_0110_xx", "in": 4, "out": 8, "track": 1, "zoom": 1.15}     15 % punch-in
  ],
Item options: "speed" percent (50 = half speed; Speed Warp optical flow is applied automatically below 100, disable with
"speedwarp": false), "zoom" (1.0-2.0), "gain_db" (audio level), "audio": false (video only), "name".
  "markers": [{"at": 0, "name": "Spremanje mlade", "color": "Blue", "note": "", "duration": 1}],
  "multicam": [{"name": "Ceremonija", "media": ["A_..", "B_..", "ZOOM_.."], "at": 900, "track": 1, "smart_switch": true}]
}
Times are seconds. "at" = timeline position; when omitted the item goes right after the previous item on the same track.
"in"/"out" = source clip time (seconds from the start of that file) - the values wedding_query.py prints as t=.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from wcommon import Proj, load_json  # noqa: E402

RESOLVE_API = r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting"
RESOLVE_LIB = r"C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll"


# ------------------------------------------------------------------ plan resolution
class Plan:
    def __init__(self, path):
        self.path = Path(path)
        self.p = json.loads(self.path.read_text(encoding="utf-8-sig"))
        self.fps = float(self.p.get("fps", 25))
        self.W = Proj(self.p["wedding"]) if self.p.get("wedding") else None
        self.media = {m["id"]: m for m in (self.W.media() if self.W else [])}
        self.sync = (self.W.sync().get("media", {}) if self.W else {})
        self.grid = load_json(self.p["music_grid"]) if self.p.get("music_grid") else None
        self.items = []
        self.errors = []
        self.resolve_items()

    def gstart(self, mid):
        return (self.sync.get(mid) or {}).get("global_start", self.media[mid]["clock_start"])

    def media_info(self, ref):
        if ref in self.media:
            return self.media[ref]
        p = Path(ref)
        if p.exists():
            return {"id": p.stem, "path": str(p), "fps": None, "duration": None, "kind": "file", "has_audio": True}
        self.errors.append(f"unknown media: {ref}")
        return None

    def beat_time(self, k):
        b = self.grid["beats"]
        if k < len(b):
            return b[int(k)] + (k - int(k)) * self.grid["beat"]
        return b[-1] + (k - len(b) + 1) * self.grid["beat"]

    def resolve_items(self):
        cursor = {}
        for n, it in enumerate(self.p.get("items", [])):
            it = dict(it)
            src = it.get("media") or it.get("audio_file")
            m = self.media_info(src)
            if not m:
                continue
            kind = "audio" if it.get("audio_file") or m.get("kind") == "audio" else "video"
            track = int(it.get("audio_track" if kind == "audio" else "track", 1))
            key = (kind, track)
            if "at_beat" in it:
                if not self.grid:
                    self.errors.append(f"item {n}: at_beat needs music_grid"); continue
                at = self.beat_time(it["at_beat"])
            else:
                at = float(it.get("at", cursor.get(key, 0.0)))
            src_in = float(it.get("in", 0.0))
            spd = float(it.get("speed", 100.0)) / 100.0  # percent, like Resolve (50 = half speed slow motion)
            if spd <= 0:
                self.errors.append(f"item {n}: speed must be > 0"); continue
            if "beats" in it:
                if not self.grid:
                    self.errors.append(f"item {n}: beats needs music_grid"); continue
                k0 = it.get("at_beat")
                dur = (self.beat_time(k0 + it["beats"]) - at) if k0 is not None else it["beats"] * self.grid["beat"]
                src_out = src_in + dur * spd
            else:
                src_out = float(it["out"])
            dur_tl = (src_out - src_in) / spd
            if m.get("duration") and src_out > m["duration"] + 0.05:
                self.errors.append(f"item {n}: out {src_out:.2f}s > clip length {m['duration']:.2f}s ({m['id']})")
            if src_in < 0 or src_out <= src_in:
                self.errors.append(f"item {n}: bad in/out {src_in}-{src_out}"); continue
            rec = {"n": n, "kind": kind, "path": m["path"], "mid": m["id"], "src_fps": m.get("fps") or self.fps,
                   "in": src_in, "out": src_out, "at": at, "dur": dur_tl, "track": track,
                   "link_audio": kind == "video" and it.get("audio", spd >= 0.999) and not it.get("audio_from") and m.get("has_audio", True),
                   "gain_db": it.get("gain_db"), "name": it.get("name"), "speed": spd * 100,
                   "speedwarp": bool(it.get("speedwarp", spd < 1.0)), "zoom": it.get("zoom")}
            self.items.append(rec)
            cursor[key] = at + dur_tl
            if kind == "video" and rec["link_audio"]:
                cursor[("audio", track)] = at + dur_tl
            if it.get("audio_from"):  # sound from another synced source (recorder / other cam)
                am = self.media_info(it["audio_from"])
                if am and am["id"] in self.media and m["id"] in self.media:
                    off = self.gstart(m["id"]) - self.gstart(am["id"])
                    a_in, a_out = src_in + off, src_out + off
                    if a_in < 0 or (am.get("duration") and a_out > am["duration"]):
                        self.errors.append(f"item {n}: audio_from {am['id']} does not cover {a_in:.1f}-{a_out:.1f}s")
                    else:
                        at_tr = int(it.get("audio_track", 1))
                        self.items.append({"n": n, "kind": "audio", "path": am["path"], "mid": am["id"],
                                           "src_fps": am.get("fps") or self.fps, "in": a_in, "out": a_out, "at": at,
                                           "dur": dur_tl, "track": at_tr, "link_audio": False, "gain_db": it.get("gain_db")})
                        cursor[("audio", at_tr)] = at + dur_tl

    def report(self):
        tracks = {}
        for r in self.items:
            tracks.setdefault((r["kind"], r["track"]), []).append(r)
        total = max((r["at"] + r["dur"] for r in self.items), default=0)
        print(f"plan: {len(self.items)} items, timeline length {total / 60:.1f} min ({total:.1f}s)")
        for (k, t), rs in sorted(tracks.items()):
            rs.sort(key=lambda r: r["at"])
            gaps = sum(1 for a, b in zip(rs, rs[1:]) if b["at"] - (a["at"] + a["dur"]) > 0.05)
            over = sum(1 for a, b in zip(rs, rs[1:]) if (a["at"] + a["dur"]) - b["at"] > 0.05)
            print(f"  {k[0].upper()}{t}: {len(rs)} clips, {sum(r['dur'] for r in rs) / 60:.1f} min, gaps {gaps}, overlaps {over}")
        for e in self.errors:
            print("  ERROR:", e)
        return total


# ------------------------------------------------------------------ resolve
def connect():
    os.environ["RESOLVE_SCRIPT_API"] = RESOLVE_API
    os.environ["RESOLVE_SCRIPT_LIB"] = RESOLVE_LIB
    sys.path.append(os.path.join(RESOLVE_API, "Modules"))
    import DaVinciResolveScript as dvr
    r = dvr.scriptapp("Resolve")
    if not r:
        sys.exit("Cannot connect to DaVinci Resolve - is it running with External scripting = Local?")
    return r


def walk_clips(folder):
    for c in folder.GetClipList() or []:
        yield c
    for sub in folder.GetSubFolderList() or []:
        yield from walk_clips(sub)


def build_resolve(plan):
    resolve = connect()
    pm = resolve.GetProjectManager()
    name = plan.p["project"]
    proj = pm.CreateProject(name)
    new = proj is not None
    if not new:
        cur = pm.GetCurrentProject()
        proj = cur if cur and cur.GetName() == name else pm.LoadProject(name)
    if not proj:
        sys.exit(f"cannot create/open project {name}")
    if new:
        fps = plan.p.get("fps", 25)
        proj.SetSetting("timelineFrameRate", str(fps))
        proj.SetSetting("timelinePlaybackFrameRate", str(fps))
        proj.SetSetting("timelineResolutionWidth", str(plan.p.get("width", 3840)))
        proj.SetSetting("timelineResolutionHeight", str(plan.p.get("height", 2160)))
    fps = float(proj.GetSetting("timelineFrameRate"))
    if abs(fps - plan.fps) > 0.01:
        print(f"note: project runs at {fps} fps (plan says {plan.fps}); using {fps}")
    mp = proj.GetMediaPool()
    root = mp.GetRootFolder()
    have = {}
    for c in walk_clips(root):
        fp = c.GetClipProperty("File Path")
        if fp:
            have[os.path.normcase(fp)] = c
    # import missing media into bins per camera
    need = {}
    for r in plan.items:
        if os.path.normcase(r["path"]) not in have:
            cam = plan.media.get(r["mid"], {}).get("cam", "Music" if r["kind"] == "audio" else "Other")
            need.setdefault(cam, set()).add(r["path"])
    for cam, paths in need.items():
        sub = next((f for f in root.GetSubFolderList() if f.GetName() == cam), None) or mp.AddSubFolder(root, cam)
        mp.SetCurrentFolder(sub)
        for c in mp.ImportMedia(sorted(paths)) or []:
            have[os.path.normcase(c.GetClipProperty("File Path"))] = c
    mp.SetCurrentFolder(root)
    missing = [r["path"] for r in plan.items if os.path.normcase(r["path"]) not in have]
    if missing:
        print("WARNING: could not import:", sorted(set(missing)))
    # timeline
    tl_name = plan.p.get("timeline", "Timeline")
    existing = {proj.GetTimelineByIndex(i + 1).GetName() for i in range(proj.GetTimelineCount())}
    base, k = tl_name, 2
    while tl_name in existing:
        tl_name = f"{base} ({k})"; k += 1
    tl = mp.CreateEmptyTimeline(tl_name)
    proj.SetCurrentTimeline(tl)
    start = tl.GetStartFrame()
    vt = max([r["track"] for r in plan.items if r["kind"] == "video"] or [1])
    at_ = max([r["track"] for r in plan.items if r["kind"] == "audio" or r["link_audio"]] or [1])
    while tl.GetTrackCount("video") < vt:
        tl.AddTrack("video")
    while tl.GetTrackCount("audio") < at_:
        tl.AddTrack("audio", "stereo")
    infos, meta = [], []
    for r in sorted(plan.items, key=lambda r: (r["at"], r["kind"])):
        c = have.get(os.path.normcase(r["path"]))
        if not c:
            continue
        cfps = float(c.GetClipProperty("FPS") or r["src_fps"] or fps) if r["kind"] == "video" else fps
        if r["kind"] == "audio" and plan.media.get(r["mid"], {}).get("kind") == "video":
            cfps = float(c.GetClipProperty("FPS") or fps)
        # Resolve treats endFrame as exclusive (verified: 0..200 -> 200 frames).
        # Speed changes keep the item's timeline length and show less/more source (verified 21.1), so for a speed item
        # we place a source range as long as the wanted timeline duration; SetSpeed then shows exactly in..out.
        end_s = r["out"] if abs(r.get("speed", 100) - 100) < 0.01 else r["in"] + r["dur"]
        dur_clip = plan.media.get(r["mid"], {}).get("duration")
        if dur_clip and end_s > dur_clip:
            print(f"note: item {r['n']} slow-motion needs {end_s:.2f}s of source but clip has {dur_clip:.2f}s - item will be shorter")
            end_s = dur_clip
        info = {"mediaPoolItem": c, "startFrame": int(round(r["in"] * cfps)), "endFrame": int(round(end_s * cfps)),
                "trackIndex": r["track"], "recordFrame": start + int(round(r["at"] * fps))}
        if r["kind"] == "audio":
            info["mediaType"] = 2
        elif not r["link_audio"]:
            info["mediaType"] = 1
        infos.append(info); meta.append(r)
    placed, fx_fail = 0, []
    for i in range(0, len(infos), 150):
        res = mp.AppendToTimeline(infos[i:i + 150]) or []
        placed += len([x for x in res if x])
        for r, item in zip(meta[i:i + 150], res):
            if not item:
                continue
            if r.get("gain_db") is not None:
                if not (item.SetProperty("AudioVolumeEnabled", True) and item.SetProperty("AudioVolume", float(r["gain_db"]))):
                    fx_fail.append(f"gain on item {r['n']}")
            if r["kind"] == "video" and abs(r.get("speed", 100) - 100) > 0.01:
                ok = item.SetSpeed({"Percentage": float(r["speed"]), "PitchCorrection": True})
                if r.get("speedwarp"):
                    item.SetProperty("RetimeAndScalingEnabled", True)
                    item.SetProperty("RetimeProcess", resolve.RETIME_OPTICAL_FLOW)
                    item.SetProperty("MotionEstimation", resolve.MOTION_EST_SPEED_WARP_BETTER)
                if not ok:
                    fx_fail.append(f"speed on item {r['n']}")
            if r.get("zoom"):  # e.g. 1.15 = 15 % punch-in
                item.SetProperty("ZoomX", float(r["zoom"])); item.SetProperty("ZoomY", float(r["zoom"]))
    if fx_fail:
        print("note: could not apply:", fx_fail)
    for mk in plan.p.get("markers", []):
        tl.AddMarker(int(round(float(mk["at"]) * fps)), mk.get("color", "Blue"), mk.get("name", ""), mk.get("note", ""),
                     int(mk.get("duration", 1)), "")
    # multicam sections (Resolve syncs angles by waveform, then SmartSwitch picks angles)
    for mc in plan.p.get("multicam", []):
        clips = [have.get(os.path.normcase(plan.media[x]["path"])) for x in mc["media"] if x in plan.media]
        clips = [c for c in clips if c]
        if len(clips) < 2:
            print("multicam skipped (need >= 2 clips):", mc.get("name")); continue
        opts = {"name": mc.get("name", "Multicam"), "angleSyncMode": resolve.MULTICAM_ANGLE_SYNC_AUDIO,
                "multicamAudioMode": resolve.MULTICAM_AUDIO_SOURCE, "useFullClipExtents": True}
        made = mp.CreateMulticamClip(clips, opts) or []
        if not made:
            print("multicam creation failed:", mc.get("name")); continue
        mcc = made[0] if isinstance(made, list) else made
        res = mp.AppendToTimeline([{"mediaPoolItem": mcc, "trackIndex": int(mc.get("track", 1)),
                                    "recordFrame": start + int(round(float(mc.get("at", 0)) * fps))}]) or []
        if res and mc.get("smart_switch", True):
            # video-analysis modes need the AI SmartSwitch Extras download; audio-only always works (tested 21.1)
            base = {"minEditDuration": float(mc.get("min_edit", 2.0)), "editChangeDelay": float(mc.get("delay", 0.3))}
            tries = [("auto (video+audio)", {**base, "isAutoDetectWideAngle": True}),
                     ("audio only", {**base, "analysisMode": resolve.SMART_SWITCH_ANALYSIS_MODE_AUDIO_ONLY})]
            used = None
            for label, st in tries:
                if res[0].PerformMulticamSmartSwitch(st):
                    used = label; break
            print(f"multicam {mc.get('name')}: SmartSwitch {used or 'FAILED'}")
    print(f"Resolve: project '{name}' timeline '{tl_name}': placed {placed}/{len(infos)} items, {len(plan.p.get('markers', []))} markers")
    return proj, tl


# ------------------------------------------------------------------ otio
def write_otio(plan, out):
    import opentimelineio as otio
    fps = plan.fps
    tl = otio.schema.Timeline(name=plan.p.get("timeline", "Timeline"))
    tracks = {}
    for r in sorted(plan.items, key=lambda r: r["at"]):
        kinds = ["video", "audio"] if r["kind"] == "video" and r["link_audio"] else [r["kind"]]
        for kd in kinds:
            key = (kd, r["track"])
            if key not in tracks:
                tracks[key] = otio.schema.Track(name=f"{kd[0].upper()}{r['track']}",
                                                kind=otio.schema.TrackKind.Video if kd == "video" else otio.schema.TrackKind.Audio)
                tracks[key].metadata["end"] = 0.0
            tr = tracks[key]
            gap = r["at"] - tr.metadata["end"]
            if gap > 1e-3:
                tr.append(otio.schema.Gap(source_range=otio.opentime.TimeRange(otio.opentime.RationalTime(0, fps), otio.opentime.RationalTime(round(gap * fps), fps))))
            ref = otio.schema.ExternalReference(target_url=Path(r["path"]).as_uri())
            sr = otio.opentime.TimeRange(otio.opentime.RationalTime(round(r["in"] * fps), fps), otio.opentime.RationalTime(round(r["dur"] * fps), fps))
            tr.append(otio.schema.Clip(name=Path(r["path"]).name, media_reference=ref, source_range=sr))
            tr.metadata["end"] = r["at"] + r["dur"]
    for key in sorted(tracks, key=lambda k: (k[0] != "video", k[1])):
        tl.tracks.append(tracks[key])
    otio.adapters.write_to_file(tl, str(out))
    print("otio:", out)


# ------------------------------------------------------------------ preview
def preview(plan, out, width=960):
    v1 = sorted([r for r in plan.items if r["kind"] == "video" and r["track"] == 1], key=lambda r: r["at"])
    if not v1:
        sys.exit("preview: no V1 items")
    tmp = Path(tempfile.mkdtemp(prefix="wprev_"))
    parts = []
    t = 0.0
    for i, r in enumerate(v1):
        if r["at"] - t > 0.05:  # black gap
            g = tmp / f"g{i:04d}.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=black:s={width}x{int(width * 9 / 16) // 2 * 2}:r={plan.fps}:d={r['at'] - t:.3f}",
                            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-shortest", "-c:v", "h264_nvenc", "-c:a", "aac", str(g)])
            parts.append(g)
        p = tmp / f"p{i:04d}.mp4"
        spd = r.get("speed", 100) / 100.0
        H = int(width * 9 / 16) // 2 * 2
        vf = (f"setpts=PTS/{spd:.4f}," if abs(spd - 1) > 1e-3 else "") + \
             f"scale={width}:{H}:force_original_aspect_ratio=decrease,pad={width}:{H}:(ow-iw)/2:(oh-ih)/2,fps={plan.fps},format=yuv420p"
        if r.get("zoom"):
            z = float(r["zoom"]); vf = f"scale=iw*{z}:ih*{z},crop=iw/{z}:ih/{z}," + vf
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{r['in']:.3f}", "-t", f"{r['out'] - r['in']:.3f}", "-i", r["path"],
                        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-vf", vf, "-t", f"{r['dur']:.3f}",
                        "-map", "0:v", "-map", "0:a?" if r["link_audio"] else "1:a", "-shortest", "-ar", "48000", "-ac", "2",
                        "-c:v", "h264_nvenc", "-c:a", "aac", str(p)])
        parts.append(p)
        t = r["at"] + r["dur"]
    total = max(r["at"] + r["dur"] for r in plan.items)
    if total - t > 0.05:  # black tail while music/recorder audio continues
        g = tmp / "tail.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=black:s={width}x{int(width * 9 / 16) // 2 * 2}:r={plan.fps}:d={total - t:.3f}",
                        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-shortest", "-c:v", "h264_nvenc", "-c:a", "aac", str(g)])
        parts.append(g)
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{x.as_posix()}'\n" for x in parts), encoding="utf-8")
    video_only = tmp / "v.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(video_only)])
    # mix in audio-track items (music, recorder) on top
    aud = [r for r in plan.items if r["kind"] == "audio"]
    if aud:
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(video_only)]
        fl = []
        for i, r in enumerate(aud):
            cmd += ["-ss", f"{r['in']:.3f}", "-t", f"{r['dur']:.3f}", "-i", r["path"]]
            g = 10 ** ((r.get("gain_db") or 0) / 20)
            fl.append(f"[{i + 1}:a]volume={g:.3f},adelay={int(r['at'] * 1000)}:all=1[a{i}]")
        mix = "".join(f"[a{i}]" for i in range(len(aud)))
        fc = ";".join(fl) + f";[0:a]{mix}amix=inputs={len(aud) + 1}:normalize=0:duration=first[aout]"
        cmd += ["-filter_complex", fc, "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", str(out)]
        subprocess.run(cmd)
    else:
        os.replace(video_only, out)
    print("preview:", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--otio"); ap.add_argument("--preview")
    a = ap.parse_args()
    plan = Plan(a.plan)
    plan.report()
    if plan.errors and not a.dry_run:
        print("Fix the errors above first (or run with --dry-run to inspect)."); sys.exit(1)
    if a.otio:
        write_otio(plan, a.otio)
    if a.preview:
        preview(plan, a.preview)
    if not a.dry_run and not a.otio and not a.preview:
        build_resolve(plan)


if __name__ == "__main__":
    main()
