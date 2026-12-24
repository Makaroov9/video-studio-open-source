---
name: video-studio
description: Map of the user's local video production setup (DaVinci Resolve Studio MCP, Kinocut FFmpeg MCP, Remotion animations, Manim, transitions, AI tools, GPU encoding). Use whenever the user wants to make, edit, animate, add transitions/effects/titles/captions to, color, render, upscale, or otherwise produce a video, or asks what video tools they have.
---

# Video Studio setup (Windows, NVIDIA GPU)

Root: `$env:VIDEOSTUDIO_HOME` (`tools\` = installed tools, `projects\` = work).
Python tools env: `$env:VIDEOSTUDIO_HOME\tools\py\Scripts\python.exe` (torch CUDA 13, use it for every Python video task).

## MCP servers (user scope)
| Server | What it does |
|---|---|
| `resolve-native` | Blackmagic's built-in ResolveMCP (Resolve 21.1 Studio). Runs scripts inside Resolve - full scripting API. |
| `davinci-resolve` | samuelgursky/davinci-resolve-mcp - structured tools: projects, media pool, timelines, clips, markers, color, Fusion, render queue. |
| `kinocut` | FFmpeg editing MCP: trim, concat, transitions, text animations, counters/progress mograph, color, audio, captions, stems (demucs), upscale (Real-ESRGAN). |

DaVinci needs Resolve **running** and Preferences > System > General > External scripting = **Local**.

## Pick the right tool
- Edit/assemble/color/render a real project -> DaVinci MCPs.
- Quick cuts, conversions, social versions, burn-in captions, batch jobs -> Kinocut or ffmpeg directly.
- Animated titles, lower thirds, kinetic typography, intros, data/explainer animations, captions with word highlight -> **Remotion** (`$env:VIDEOSTUDIO_HOME\projects\remotion-studio`, React). Remotion agent skills are installed globally (remotion-best-practices, remotion-create, remotion-render, remotion-captions...). Preview: `npm run dev` in that folder; render: `npx remotion render <CompId> out\video.mp4`.
  Installed packages: transitions, motion-blur, noise, shapes, paths, lottie, captions, google-fonts, media-utils, layout-utils, animation-utils, three, gif, install-whisper-cpp, tailwind.
- Math / diagram / explainer animations -> Manim: `$env:VIDEOSTUDIO_HOME\tools\py\Scripts\manim.exe -qh scene.py SceneName`
- Watch/analyze a video -> `video-analysis` skill.
- **Wedding / long multi-camera event (svadba, krštenje, rođendan...) -> film + spot + teaser + reels** -> `wedding-edit` skill (tools in `$env:VIDEOSTUDIO_HOME\tools\wedding\`: index, query, music, build).
- **Make a video "like this example" (clone a reference's style)** -> `video-clone` skill (style_scan.py -> STYLE.md -> rebuild -> QA). Saved styles: `$env:VIDEOSTUDIO_HOME\styles\`.
- Reference -> editable motion-graphics template / brand-kit motion videos -> `openmotion` skill (OpenMotion Studio + MCP, `$env:VIDEOSTUDIO_HOME\tools\openmotion`).
- Template-driven explainer/demo videos (voiceover, music, brands) -> `$env:VIDEOSTUDIO_HOME\tools\claude-code-video-toolkit` (open Claude there, `/setup`, `/video`; AI voice/music tools need a RunPod or Modal account).

- Promo / product / social motion graphics, kinetic captions, lower thirds, overlays, slideshows -> `hyperframes` skills (HTML -> video; ~450 ready blocks in `hyperframes-registry`: transitions, titles, glitch, film grain, charts, captions). Remotion remains the React alternative.
- Match colours between cameras/phones/drone or to a reference look -> `$env:VIDEOSTUDIO_HOME\tools\scripts\color_match.py` (Oklab histogram + MKL transfer -> 33-point .cube in Resolve's LUT folder `VideoStudio/`, `--apply <name> --path-contains <folder>` puts it on node 1 of matching timeline items). Tested: colour difference -90 %.
- Slow motion in Resolve: TimelineItem `SetSpeed({"Percentage": 50})` + `RetimeProcess` optical flow + `MotionEstimation` Speed Warp (done automatically by `wedding_build.py` items with `"speed"`).

## Transitions
- Resolve: built-in + Reactor packages (Fusion page / Effects library). With Reactor installed, install atoms without the GUI (and without GitLab rate limits) via `$env:VIDEOSTUDIO_HOME\tools\py\Scripts\python.exe $env:VIDEOSTUDIO_HOME\tools\scripts\reactor_install.py list --grep <word>` / `install <atom ids>` / `installed`; Resolve must be restarted to load new Fuses/Macros. Suggested set: XGlow, FastExpoGlow, ExponentialGlow, Star Glow, Fine Shine, Flare Tools, LFTools, GlitchTools, ChromaticDisplacement, XfChroma, ml_FastChroma, FilmicBlur, Directional Blur Gamma, se_YATS (tilt-shift), Haze, VolumeHaze, ml_ReGrain, VHS, Grade, ml_ColorMatcher, Chroma Compress, Tintensity, TonemappingTools, SkinCorrector, ml_SpotRemover, ml_Twitch (camera shake), Echo, Linger (trails), StraightenUp, ml_TrackerTool, HeatDistortion, Blitz FX Lite, CapCut Caption Pack (8 animated caption titles + Poppins font), Follower In Time, Resolve Essentials, Real Shadow, NBV-Lightwrap.
- FFmpeg `xfade` (Kinocut wraps it): fade, fadeblack, fadewhite, dissolve, wipeleft/right/up/down, slideleft/right/up/down, smoothleft/right/up/down, circlecrop, rectcrop, circleopen/close, vertopen/close, horzopen/close, radial, pixelize, zoomin, hblur, distance, squeezeh/v, hlslice, hrslice, diagtl/tr/bl/br, wipetl/tr/bl/br, coverleft..., revealleft....
  Example: `ffmpeg -i a.mp4 -i b.mp4 -filter_complex "[0][1]xfade=transition=smoothleft:duration=0.6:offset=4.4" -c:v h264_nvenc out.mp4`
- Remotion: `@remotion/transitions` (fade, slide, wipe, flip, clockWipe, iris, none) with spring/linear timing.

## Other tools on PATH
ffmpeg 9.1 full (NVENC: h264_nvenc, hevc_nvenc, av1_nvenc - prefer these for speed), ffprobe, yt-dlp, ImageMagick (`magick`), git, node 26, uv, Python 3.12.
In the tools env: auto-editor (silence cutting, `--export resolve`), rembg (background removal, GPU), faster-whisper, PySceneDetect, OpenCV, demucs, Real-ESRGAN, Pillow, librosa.

## Rendering defaults
YouTube: 1080p/4K H.264 or HEVC, -14 LUFS. Shorts/Reels/TikTok: 1080x1920, 30/60 fps. Use NVENC unless max quality CPU x264 is requested.
