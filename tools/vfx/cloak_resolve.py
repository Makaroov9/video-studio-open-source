"""
Invisible cloak, straight from the DaVinci Resolve timeline - zero manual work.

    python cloak_resolve.py run [--object car] [any cloak_effect.py option]
        Takes the clip under the playhead (current timeline, topmost video item),
        renders exactly that segment as it plays on the timeline (speed ramps,
        grade and all; other video tracks are muted for that render), runs the
        cloak effect on it, imports the result into the "Cloak" bin and lays it on
        a free video track directly above the original, frame-aligned.

    python cloak_resolve.py place <video> --record-frame N [--track T]
        Only import + place an already rendered file.

    python cloak_resolve.py info
        Show what clip is under the playhead.

Resolve Studio must be running with Preferences > General > External scripting = Local.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = Path(sys.executable)
ROOT = Path(os.environ.get("VIDEOSTUDIO_HOME", Path(__file__).resolve().parents[2]))
WORK = Path(os.environ.get("CLOAK_WORK", ROOT / "projects" / "cloak"))

os.environ.setdefault("RESOLVE_SCRIPT_API", r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting")
os.environ.setdefault("RESOLVE_SCRIPT_LIB", r"C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll")
sys.path.append(os.path.join(os.environ["RESOLVE_SCRIPT_API"], "Modules"))


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def connect():
    import DaVinciResolveScript as dvr

    resolve = dvr.scriptapp("Resolve")
    if resolve is None:
        sys.exit("Resolve is not reachable. Start DaVinci Resolve Studio and set External scripting = Local.")
    project = resolve.GetProjectManager().GetCurrentProject()
    if project is None:
        sys.exit("No project open in Resolve.")
    tl = project.GetCurrentTimeline()
    if tl is None:
        sys.exit("No timeline open in Resolve.")
    return resolve, project, tl


def clip_under_playhead(tl):
    item = tl.GetCurrentVideoItem()
    if item is None:
        sys.exit("No video clip under the playhead. Put the playhead on the clip you want to cloak.")
    ttype, tidx = item.GetTrackTypeAndIndex()
    mpi = item.GetMediaPoolItem()
    path = mpi.GetClipProperty("File Path") if mpi else ""
    return dict(item=item, name=item.GetName(), start=int(item.GetStart()), end=int(item.GetEnd()),
                track=int(tidx), file=path, fps=float(tl.GetSetting("timelineFrameRate") or 25))


def render_segment(project, tl, info, out_dir):
    """Render [start, end) of the timeline with only the clip's track enabled."""
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"src_{info['start']}"
    n_tracks = tl.GetTrackCount("video")
    enabled = {i: tl.GetIsTrackEnabled("video", i) for i in range(1, n_tracks + 1)}
    try:
        for i in range(1, n_tracks + 1):
            if i != info["track"] and enabled[i]:
                tl.SetTrackEnable("video", i, False)
        if not project.SetCurrentRenderFormatAndCodec("mov", "ProRes422HQ"):
            project.SetCurrentRenderFormatAndCodec("mp4", "H264")
        project.SetRenderSettings({
            "SelectAllFrames": False, "MarkIn": info["start"], "MarkOut": info["end"] - 1,
            "TargetDir": str(out_dir), "CustomName": name, "ExportVideo": True, "ExportAudio": True,
        })
        job = project.AddRenderJob()
        if not job:
            sys.exit("Resolve refused the render job (check the Deliver page settings).")
        log("Resolve: rendering the segment")
        project.StartRendering([job], False)
        while project.IsRenderingInProgress():
            time.sleep(1)
        st = project.GetRenderJobStatus(job)
        project.DeleteRenderJob(job)
        if st.get("JobStatus") not in ("Complete", "Completed"):
            sys.exit(f"Render failed: {st}")
    finally:
        for i, e in enabled.items():
            tl.SetTrackEnable("video", i, e)
    files = sorted(out_dir.glob(name + ".*"), key=lambda p: p.stat().st_mtime)
    if not files:
        sys.exit("Rendered file not found.")
    return files[-1]


def free_track_above(tl, start, end, base_track):
    n = tl.GetTrackCount("video")
    for t in range(base_track + 1, n + 1):
        busy = any(not (it.GetEnd() <= start or it.GetStart() >= end) for it in (tl.GetItemListInTrack("video", t) or []))
        if not busy:
            return t
    tl.AddTrack("video")
    return tl.GetTrackCount("video")


def place(project, tl, video, record_frame, base_track, end=None):
    mp = project.GetMediaPool()
    root = mp.GetRootFolder()
    prev = mp.GetCurrentFolder()
    folder = next((f for f in (root.GetSubFolderList() or []) if f.GetName() == "Cloak"), None) or mp.AddSubFolder(root, "Cloak")
    mp.SetCurrentFolder(folder)
    items = mp.ImportMedia([str(video)])
    mp.SetCurrentFolder(prev)
    if not items:
        sys.exit(f"Import failed: {video}")
    mpi = items[0]
    frames = int(float(mpi.GetClipProperty("Frames") or 0)) or ((end - record_frame) if end else 0)
    end = end or record_frame + frames
    track = free_track_above(tl, record_frame, end, base_track)
    res = mp.AppendToTimeline([{"mediaPoolItem": mpi, "startFrame": 0, "endFrame": frames - 1,
                                "trackIndex": track, "recordFrame": record_frame, "mediaType": 1}])
    if not res:
        sys.exit("Could not place the clip on the timeline.")
    log(f"placed {Path(video).name} on V{track} at frame {record_frame}")
    return track


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    r = sub.add_parser("run")
    r.add_argument("--keep", action="store_true", help="keep the rendered source segment")
    p = sub.add_parser("place")
    p.add_argument("video")
    p.add_argument("--record-frame", type=int, required=True)
    p.add_argument("--track", type=int, default=1)
    args, extra = ap.parse_known_args()

    resolve, project, tl = connect()
    if args.cmd == "info":
        info = clip_under_playhead(tl)
        info.pop("item")
        print(json.dumps(dict(project=project.GetName(), timeline=tl.GetName(), **info), indent=2))
        return
    if args.cmd == "place":
        place(project, tl, Path(args.video).resolve(), args.record_frame, args.track)
        return

    info = clip_under_playhead(tl)
    log(f"clip under playhead: {info['name']} V{info['track']} frames {info['start']}-{info['end']}")
    job_dir = WORK / f"{time.strftime('%Y%m%d_%H%M%S')}_{Path(info['name']).stem}"
    src = render_segment(project, tl, info, job_dir)
    log(f"segment: {src}")
    cmd = [str(PY), "-I", str(HERE / "cloak_effect.py"), str(src), "--out", str(job_dir / "cloak"), *extra]
    log("cloak: " + " ".join(cmd[3:]))
    if subprocess.call(cmd) != 0:
        sys.exit("cloak_effect.py failed")
    result = json.loads((job_dir / "cloak" / "params.json").read_text())["output"]
    place(project, tl, Path(result), info["start"], info["track"], info["end"])
    if not args.keep:
        try:
            src.unlink()
        except OSError:
            pass
    log(f"done. files in {job_dir}")


if __name__ == "__main__":
    main()
