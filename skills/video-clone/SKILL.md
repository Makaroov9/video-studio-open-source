---
name: video-clone
description: Clone the style of a reference video - the user gives an example video (file or YouTube/TikTok/Instagram link) and wants a new video made "like this one" / "po ovom uzorku" / "u ovom stilu" / "isto kao ovaj". Scans the reference (pacing, cuts on beat, transitions, camera moves, zooms, colour grade, captions/text style, hook, audio), writes a reusable STYLE.md, then rebuilds a new video in that style with DaVinci Resolve, Remotion, Kinocut or OpenMotion, and QA-compares the result to the reference. Also use when the user says "napravi u stilu <name>" for a style saved earlier.
---

# Video clone (reference -> style -> new video)

Answer in the user's language. Styles live in `$env:VIDEOSTUDIO_HOME\styles\<name>\`.
Python: `$env:VIDEOSTUDIO_HOME\tools\py\Scripts\python.exe` (below: `$py`).

## 0. Existing style?
If the user names a style, or one in `styles\` obviously matches, read its `STYLE.md` + `recipe.json` and skip to step 4.

## 1. Get the reference
- Link: `yt-dlp -f "bv*[height<=1080]+ba/b" --merge-output-format mp4 -o "$env:VIDEOSTUDIO_HOME\projects\refs\%(title).80s.%(ext)s" "<URL>"`
- Pick a short kebab-case style name (e.g. `alex-hormozi-shorts`, `travel-cinematic`).

## 2. Scan it
```powershell
& $py $env:VIDEOSTUDIO_HOME\tools\scripts\style_scan.py "<ref.mp4>" --name <style> [--lang sr|en]
```
Produces in `styles\<style>\`: `recipe.json` (all numbers), `hook.jpg` (first 3 s every 0.25 s), `transitions\cut_###.jpg` (6 frames across each cut + guessed type), `analysis\contact_*.jpg`, `analysis\frames\`, `analysis\transcript.srt/json`.
Measured: shot lengths (mean/median/p10/p90, full sequence), cuts/min, BPM + % cuts on beat, transition mix (hard cut / fade through black / flash / dissolve / motion transition), camera motion per shot (static, pan, tilt, zoom in/out, roll, shake, subject motion, with % per second), colour palette + brightness/saturation/contrast/warmth, letterbox, LUFS, words per minute.
Validated on a synthetic ground-truth clip: cuts, transition types, BPM, pan speed and zoom all detected correctly. Real footage is messier, so always confirm with your eyes.

## 3. Look and write STYLE.md
You cannot play video; you CAN look at frames. Read `hook.jpg`, every `analysis\contact_*.jpg`, the transition strips of every non-hard cut plus 3-4 hard cuts, and individual frames where text/graphics appear. For animated text, extract a dense burst:
`ffmpeg -ss <t> -i ref.mp4 -t 1 -vf "fps=12,scale=480:-2,tile=6x2" -frames:v 1 burst.jpg` and Read it.

Write `styles\<style>\STYLE.md` with these sections (concrete numbers, not adjectives):
1. **Format**: resolution, aspect, fps, duration, safe areas, letterbox.
2. **Structure**: hook (0-3 s: what happens, text, motion), body beats, CTA/outro, with timestamps from the transcript.
3. **Pacing**: median/p10/p90 shot length, cuts/min, rhythm pattern (e.g. "2-beat cuts, 1-beat bursts at drops"), cuts on beat %.
4. **Transitions**: mix with % and how each looks (direction, duration in frames, motion blur, SFX whoosh?).
5. **Camera & zoom**: punch-ins (how much %, how fast, on what words), Ken Burns, shake, speed ramps.
6. **Text & captions**: font look -> closest Google Font, weight, case, size (% of frame height), position (safe area), colours (hex from palette), stroke/shadow/box, words per caption, highlight colour for the active word, entrance animation (pop/scale/slide/typewriter, duration in frames).
7. **Colour grade**: palette hex, warm/cool, contrast, saturation, black level; how to match it in Resolve (lift/gamma/gain, saturation, curves) or a LUT.
8. **Graphics/overlays**: emojis, arrows, progress bars, b-roll frequency, split screens, stickers.
9. **Audio**: music genre/BPM/energy, VO wpm, ducking, SFX on cuts, LUFS target.
10. **Recipe for rebuilding**: the exact tool plan (step 5) for this style.

**Verify the text style**: render one Remotion still of a caption in your chosen font/size/colours at the same resolution, put it next to a reference frame (`magick ref.jpg mine.png +append cmp.jpg`) and Read it. Adjust until it matches, then write the final values into STYLE.md.

## 4. Get the new material
Ask (briefly, in one message) only what is missing: the user's footage/folder or topic + script, music (own file or no music), language, length, platform. If they have no footage, propose a fully generated video (Remotion/OpenMotion motion graphics).

## 5. Rebuild in the style
Choose by what the reference is:
- **Real footage edit** (vlog, talking head, travel, product) -> DaVinci Resolve via MCP (`davinci-resolve` structured tools; `resolve-native` run_script for anything missing):
  1. Analyze the user's footage: `analyze_video.py` per clip (transcript, best moments, silences). Remove dead air with auto-editor if the style is fast (`auto-editor in.mp4 --margin 0.15s --export resolve`).
  2. If music: beat grid via `librosa` (`$py -c "import librosa;..."`) and plan cut points on beats using the reference's shot-length-in-beats pattern.
  3. Build the timeline: new project/timeline at the reference format, append clips with in/out points per the plan (V1 main, V2 b-roll), apply zoom punch-ins (Transform/Dynamic Zoom keyframes) where STYLE.md says, transitions per the mix.
  4. Titles/captions: render them in Remotion as transparent ProRes 4444 (`npx remotion render <Comp> out.mov --codec=prores --prores-profile=4444 --pixel-format=yuva444p10le`) and place on V3, or import the SRT as subtitles when the style is plain.
  5. Grade to the STYLE.md colour section; music on A2 ducked under VO; SFX on transitions.
  6. Render (H.264/HEVC, platform preset) via the render queue.
- **Motion graphics / kinetic text / explainer / ad** -> Remotion project at `$env:VIDEOSTUDIO_HOME\projects\remotion-studio` (use the remotion-* skills; `@remotion/transitions`, motion-blur, google-fonts, captions are installed), or OpenMotion (`openmotion` skill -> openmotion-recreate workflow) when the user wants an editable template from the reference.
- **Quick social cut** (reels/shorts from existing clips, no Resolve needed) -> Kinocut MCP or ffmpeg (`xfade` transitions, `h264_nvenc`).

## 6. QA against the reference
```powershell
& $py $env:VIDEOSTUDIO_HOME\tools\scripts\style_scan.py "<new.mp4>" --name <style>-check --compare <style> --no-transcribe
```
Compare the table (shot lengths, cuts/min, cuts on beat, transitions, colour, LUFS) and put `hook.jpg` of both side by side (`magick a\hook.jpg b\hook.jpg -append hooks.jpg`) and Read it. Fix the biggest differences, re-render, re-check. Report what matches and what deliberately differs. Delete the `-check` folder when done.

## Notes
- Do not copy the reference's footage, music, logos or exact text: clone the style, make new content.
- Keep each style folder: next time "napravi u stilu <name>" reuses it instantly.
- Resolve must be running (External scripting = Local). Encoding: prefer NVENC.
