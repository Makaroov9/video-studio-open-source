# Video Studio Open Source

Local, GPU-accelerated video tools for DaVinci Resolve, plus the Claude Code skills that drive them. Footage is processed on your own computer.

*Alati za montažu videa: svadbe i drugi događaji sa više kamera, analiza i kloniranje stila, usklađivanje boja i efekat nevidljivog plašta.*

## What is inside

| Path | What it does |
|---|---|
| `tools/wedding/` | Turns hours of multi-camera event footage into a searchable index (moments, faces, speech, audio events, camera sync), then builds Resolve timelines from a JSON plan |
| `tools/vfx/cloak_effect.py` | Automatic invisible-cloak / glass effect on a car, person or other object |
| `tools/vfx/cloak_resolve.py` | Runs the cloak effect on the clip under the Resolve playhead and puts the result back on the timeline |
| `tools/scripts/analyze_video.py` | Scene cuts, keyframes, contact sheets, loudness, silences and a Whisper transcript |
| `tools/scripts/style_scan.py` | Measures the editing style of a reference video: pacing, beats, transitions, camera motion, colour |
| `tools/scripts/color_match.py` | Matches one camera to another, or to a reference look, and writes a `.cube` LUT |
| `tools/scripts/reactor_install.py` | Installs Reactor atoms for Fusion/Resolve from the command line |
| `skills/` | Claude Code skills: `wedding-edit`, `cloak-effect`, `video-analysis`, `video-clone`, `video-studio` |

## Requirements

- Windows and Python 3.12. The Resolve scripts use the default Windows install paths.
- An NVIDIA GPU. Developed on a card with 12 GB of VRAM.
- [FFmpeg](https://ffmpeg.org/) on `PATH`, built with NVENC.
- DaVinci Resolve Studio 21.1 for the Resolve scripts, running, with *Preferences > System > General > External scripting* set to *Local*.
- Optional: [uv](https://docs.astral.sh/uv/), [yt-dlp](https://github.com/yt-dlp/yt-dlp), ImageMagick.

## Setup (PowerShell)

```powershell
git clone https://github.com/Makaroov9/video-studio-open-source.git
cd video-studio-open-source

# tell the tools and skills where this folder is (open a new terminal afterwards)
setx VIDEOSTUDIO_HOME "$PWD"

# Python environment
uv venv tools\py --python 3.12
uv pip install --python tools\py\Scripts\python.exe torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
uv pip install --python tools\py\Scripts\python.exe -r requirements.txt

# face models (wedding index)
mkdir tools\models\lama
curl.exe -L -o tools\models\face_detection_yunet_2023mar.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl.exe -L -o tools\models\face_recognition_sface_2021dec.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx

# LaMa inpainting model (cloak effect, about 205 MB)
curl.exe -L -o tools\models\lama\big-lama.pt https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt

# Claude Code skills (optional)
Copy-Item -Recurse skills\* "$env:USERPROFILE\.claude\skills\"
```

Other models (SigLIP2, CLAP, Whisper, GroundingDINO, SAM 2.1, SDXL inpainting) download from Hugging Face the first time they are needed. Set `HF_HOME` to keep them in a folder of your choice.

If `VIDEOSTUDIO_HOME` is not set, the scripts use the folder they are in. The skills need the variable.

## Quick start

```powershell
$py = "tools\py\Scripts\python.exe"

# analyze a video
& $py tools\scripts\analyze_video.py input.mp4

# index an event shot with two cameras and a sound recorder
& $py tools\wedding\wedding_index.py init work\event --src "A=E:\Footage\CamA" --src "B=E:\Footage\CamB" --src "ZOOM=E:\Footage\Audio" --lang en
& $py tools\wedding\wedding_index.py run work\event
& $py tools\wedding\wedding_query.py work\event summary

# make a car invisible
& $py tools\vfx\cloak_effect.py clip.mp4 --object car
```

The docstring at the top of each script lists its options. The plan format for building timelines is in `tools/wedding/wedding_build.py`.

## Status and limits

- The wedding pipeline has mostly been tested on synthetic footage. Check the camera sync and the chapter labels before you rely on them.
- Moment labels are written for weddings, some of them Serbian customs. Edit `MOMENT_LABELS` in `tools/wedding/wcommon.py` for other events.
- The index stores faces and transcripts of the people in your footage. Keep the work folder private.
- The `video-studio` and `video-clone` skills mention tools that are not included here, such as Kinocut, OpenMotion, HyperFrames and Remotion. Install the ones you want from their own projects.

## Related projects

[davinci-resolve-mcp](https://github.com/samuelgursky/davinci-resolve-mcp) · [OpenMotion](https://github.com/nexu-io/openmotion) · [Reactor](https://gitlab.com/WeSuckLess/Reactor) · [Remotion](https://www.remotion.dev)

## License

The code and skills in this repository are under the [MIT License](LICENSE). Models and tools you download separately have their own licenses.
