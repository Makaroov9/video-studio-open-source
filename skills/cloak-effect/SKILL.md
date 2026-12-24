---
name: cloak-effect
description: Invisible cloak / glass / Predator effect on a car, person or any object in a video - fully automatic (AI mask + AI clean plate + glass refraction + noise reveal after the speed ramp). Use when the user says "plašt", "nevidljivi plašt", "invisible cloak", "stakleni auto", "glass effect", "predator efekat", "da auto bude providan/nevidljiv", or shares a reel of this effect and wants it on their clip. The user does no manual masking or tracking.
---

# Invisible cloak effect (zero manual work)

Scripts: `$env:VIDEOSTUDIO_HOME\tools\vfx\cloak_effect.py` (the effect) and `cloak_resolve.py` (Resolve round-trip).
Python: always `$env:VIDEOSTUDIO_HOME\tools\py\Scripts\python.exe -I`.
Run long jobs in the background; a 5 s 1080p clip takes ~1-2 min on an RTX 3080 Ti.

## What it does (replaces the manual Fusion tutorial)
1. GroundingDINO finds the object from a word (`--object car|person|motorcycle|...`), picks the most salient one.
2. SAM2.1 video tracks the mask over the whole clip (= Magic Mask + track, but automatic), interior holes filled.
3. Clean plate per frame (= "remove the car with AI" + planar tracker): background taken from another frame that saw it (SIFT homography, one source only, ring-consistency check); else LaMa inpaint once and re-used/warped for later frames (stable, no flicker). `--sdxl` refines with SDXL inpaint but can invent objects - only use it if the LaMa plate looks bad, and check `qa_sheet.jpg`.
4. Glass: refraction (Displace-like, from object luminance + body shape), chromatic aberration (Prism Blur rainbow edges), light, edge glow, small blur.
5. Reveal: animated fractal noise eats the cloak in patches (Fast Noise + Brightness/Contrast clip trick). `--reveal auto` = right after the strongest motion (speed-ramp peak) between 15-85 % of the clip; else 65 %.

## Typical calls
From a file:
```powershell
& $env:VIDEOSTUDIO_HOME\tools\py\Scripts\python.exe -I $env:VIDEOSTUDIO_HOME\tools\vfx\cloak_effect.py "<clip>" --object car
```
From the Resolve timeline (clip under the playhead; renders that segment with its speed ramp, other video tracks muted, then puts the result on a free track above, frame-aligned, in bin "Cloak"):
```powershell
& $env:VIDEOSTUDIO_HOME\tools\py\Scripts\python.exe -I $env:VIDEOSTUDIO_HOME\tools\vfx\cloak_resolve.py run --object car
```
`cloak_resolve.py info` shows what is under the playhead. Work files go to `$env:VIDEOSTUDIO_HOME\projects\cloak\<date>_<clip>\`.
Note: `run` changes the project's Deliver render settings (format/codec/in-out) - tell the user.

## Options (cloak_effect.py)
- Timing: `--start/--end` (seconds in the file), `--hide S` (cloak turns on at S, with noise transition; default 0 = from the start), `--reveal auto|S|none`, `--transition 1.0`.
- Look (tutorial defaults): `--refraction 0.9 --light-power 0.3 --light-angle 135 --aberration 0.3 --blur 0.1`, plus `--detail 1.0` (how much the object's own shape shows through), `--edge-glow 0.12`, `--noise-scale 6`.
  - "more invisible" -> `--detail 0.4 --refraction 0.6 --edge-glow 0.06`
  - "more glass / Predator" -> `--detail 1.8 --refraction 1.2 --aberration 0.5`
- Object choice: `--pick salient|largest|score`, or `--box x1,y1,x2,y2 --box-frame N` if the wrong object is picked.

## Outputs (`<clip>_cloak\` or `--out`)
`<name>_cloak.mp4` (NVENC, original audio), `mask\mask_#####.png`, `plate\plate_#####.jpg` (layers for Fusion/compositing), `params.json`, `qa_sheet.jpg` (original / mask / plate / result on the frame with the biggest mask).

## QA - always do this before saying it is done
Read `qa_sheet.jpg` and grab 2-3 frames of the result (`ffmpeg -ss T -i out.mp4 -frames:v 1 -vf scale=960:-2 f.jpg`):
- mask covers the whole object (not a neighbour) -> else `--pick` / `--box`.
- plate has no invented objects or staircase seams -> else try `--sdxl` or a different `--start`.
- reveal starts where the user expects -> else `--reveal S`.

Models: GroundingDINO base + SAM2.1 large + SDXL inpaint in `$env:VIDEOSTUDIO_HOME\models\huggingface`, LaMa at `$env:VIDEOSTUDIO_HOME\tools\models\lama\big-lama.pt` (from github.com/Sanster/models release add_big_lama; download it once, see README).
