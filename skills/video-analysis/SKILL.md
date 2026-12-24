---
name: video-analysis
description: Watch and analyze a video file locally - scene cuts, keyframes/contact sheets, pacing, loudness, silences, and a GPU Whisper transcript with word timestamps. Use when the user asks to analyze, review, "watch", critique, summarize, transcribe, subtitle, or study the editing/pacing of a video (their own or a reference video, including a YouTube/TikTok URL).
---

# Video analysis (local, GPU)

Everything runs locally on an NVIDIA GPU. No API keys.

## 1. Get the video
- Local file: use it directly.
- URL (YouTube, TikTok, Instagram...): download first
  `yt-dlp -f "bv*[height<=1080]+ba/b" --merge-output-format mp4 -o "$env:VIDEOSTUDIO_HOME\projects\refs\%(title)s.%(ext)s" "<URL>"`

## 2. Run the analyzer
```powershell
& $env:VIDEOSTUDIO_HOME\tools\py\Scripts\python.exe $env:VIDEOSTUDIO_HOME\tools\scripts\analyze_video.py "<video>" [--lang sr|en] [--no-transcribe] [--threshold 3] [--model large-v3-turbo]
```
Output goes to `<video folder>\<name>_analysis\`:
- `report.md` - summary (duration, shot count, avg shot length, cuts/min, LUFS, wpm)
- `scenes.json` - every cut with seconds + timecode
- `contact_XX.jpg` - grids of keyframes with timecodes -> **Read these images to actually see the video**
- `frames\scene_###_<t>s.jpg` - one frame per shot (Read individual ones for detail)
- `transcript.json` / `transcript.srt` - Whisper with word timestamps
- `silences.json`, `loudness.json`, `meta.json`

Tips: lower `--threshold` (e.g. 2) catches more subtle cuts; `--lang sr` for Serbian speech improves accuracy.
For one exact moment: `ffmpeg -ss 00:01:23.5 -i "<video>" -frames:v 1 -vf scale=960:-2 out.jpg` then Read it.

## 3. What to report
Pacing (shot length distribution, where it drags), hook strength in the first 3s, visual variety, text/graphics usage, audio (loudness vs -14 LUFS YouTube / -16 podcasts, silences to cut), transcript highlights. Give concrete timecoded suggestions the user can apply in DaVinci Resolve.

## Related tools
- Remove silences automatically: `$env:VIDEOSTUDIO_HOME\tools\py\Scripts\auto-editor.exe "<video>" --margin 0.2s` (or `--export resolve` for a DaVinci timeline XML)
- Kinocut MCP (`kinocut` server) also has analysis/edit tools; DaVinci MCP servers can import the SRT as subtitles.
