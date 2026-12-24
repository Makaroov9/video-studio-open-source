---
name: wedding-edit
description: Edit a wedding (svadba / venčanje) or any long multi-camera event - krštenje, rođendan, punoletstvo, matura, proslava, koncert, konferencija - from hours of raw footage into a long film (1.5-3 h) and/or a highlight spot (3-5 min), teaser (~60 s) and vertical reels. Indexes all footage locally on the GPU (scenes, moments, faces, speech, audio events, quality), syncs 1-3 cameras + audio recorders, plans the story, and builds the timelines in DaVinci Resolve (multicam + SmartSwitch, beat-synced cuts, recorder audio). Use whenever the user gives a folder of event footage and asks for a film, spot, highlight, teaser or reel.
---

# Wedding / event edit pipeline

Answer in the user's language. Tools: `$env:VIDEOSTUDIO_HOME\tools\wedding\`.
`$py = $env:VIDEOSTUDIO_HOME\tools\py\Scripts\python.exe` (CUDA). Resolve Studio 21.1 must be running (External scripting = Local).
Work folder per event: `$env:VIDEOSTUDIO_HOME\projects\<event-name>\` (index, plans, previews). Footage stays where it is (never copied/moved).

## 0. Brief (ask once, only what is missing)
Footage folders and which camera each is (A = main/tele, B = second/wide, ZOOM/TASCAM/lav = recorders), names of the couple (+ kumovi if relevant), deliverables (film length, spot length, teaser, reels 9:16), music files for spot/teaser (the user's licensed tracks), language of speech (sr), any reference video for style (-> `video-clone` skill), deadline priorities.

## 1. Index the footage (background, resumable)
```powershell
& $py $env:VIDEOSTUDIO_HOME\tools\wedding\wedding_index.py init "<work>" --src "A=E:\Svadba\Kamera1" --src "B=E:\Svadba\Kamera2" --src "ZOOM=E:\Svadba\Zvuk" --lang sr
& $py $env:VIDEOSTUDIO_HOME\tools\wedding\wedding_index.py run "<work>"      # run_in_background; re-run continues where it stopped
```
Measured on an RTX 3080 Ti with 4K HEVC 10-bit 50p: frames ~3 min per footage hour (short or long GOP), vision ~2.5 min/h, quality/faces ~1 min/h, CLAP ~1 min/h, Whisper large-v3 ~2 min per hour of speech. A 10 h wedding is roughly 1.5 h total. Skip transcribing duplicate audio with `--skip-transcribe-cams B` when cam B never has better sound.
Check `sync` output: every cam should say `audio match` (z >= 6) and clips `clip_xcorr`. A cam with `clock only` (no shared audio, e.g. drone) is placed by its clock - check it visually.

## 2. Understand the day
```powershell
$q = "$env:VIDEOSTUDIO_HOME\tools\wedding\wedding_query.py"
& $py $q "<work>" summary            # chapters (auto guesses), cams, sync, people
```
- Read `index\faces\overview.jpg`, then the biggest clusters' sheets. Bride = white dress, groom = next to her in a suit. Name them: `name-face 0,4 mlada`, `name-face 1 mladozenja`, also `kum`, `kuma`, `majka_mlade`... (several clusters can be one person). Confirm with the user if unsure.
- Read every `index\sheets\chapter_XX.jpg` - the automatic chapter labels are guesses; correct them by looking.
- Use the tools to find the key moments (each prints rows + writes a contact sheet JPG to Read):
  - `best <label>` / `best all` - labels: `labels` (rings, kiss, first_dance, cake, bouquet, kolo, entrance, exit_confetti, speech_toast, emotional, fireworks, ...)
  - `search "<any english description>" [--face mlada] [--closeup] [--from 14:00 --to 15:00]`
  - `who mlada` - best frames of a person (big sharp faces)
  - `speech --grep "da|uzimam|volim|živeli|hvala"` - vows, "da", toasts with clock time
  - `audio applause|laughter|cheering|bells|crying` - emotional peaks
  - `at 16:42 --span 90` - everything around a moment: covering clips (with local times), frames, speech
  - `sheet <media> --from 30 --to 90 --every 1` - inspect one clip closely
- Write `<work>\day_map.md`: verified chronological chapters with clock times, the clips covering each, and the key moments (clock, media id, local t, why it matters, who is in it).

## 3. Story
**Long film (1.5-3 h), chronological, chapter markers:**
1. Uvod (2-4 min): best-of montage of the day on music + a vow/toast line as voice-over.
2. Spremanje mlade: details (venčanica, cipele, prsten, parfem), šminka/frizura, oblačenje, roditelji, first look with father/mother.
3. Spremanje mladoženje i svatovi: odelo, kravata, trubači, kolo, gađanje jabuke, polazak.
4. Dolazak po mladu: otkup, izvođenje mlade, blagoslov roditelja, polazak kolone.
5. Crkveno venčanje: nearly complete, multicam (SmartSwitch), clean recorder audio; trim waiting.
6. Građansko venčanje: matičar, "da", potpisi, kumovi, prstenje, poljubac.
7. Izlazak i čestitanja: pirinač/latice, grljenje, zajednička slika.
8. Fotosešn mladenaca: cinematic montage on music (slow motion if shot 50/60p).
9. Restoran: dolazak, ulazak mladenaca, prvi ples (complete), zdravice/govori (complete, multicam), torta, bidermajer, kolo i žurka (montage + some real-time), ponoćni program/vatromet.
10. Odjava: slow ending + names, date, thanks.
Rules: never cut inside a sentence of vows/speeches; keep reactions (parents crying, laughter); between events use 2-6 min music montages; remove dead time, repeated walking, camera fumbling; J/L cuts on transitions; one marker per chapter.

**Spot / highlight (3-5 min), driven by the music** (`wedding_music.py song.mp3` -> sections, peaks, quiet parts, `_energy.png`):
- Intro (low energy): atmosphere, details, prep, a strong vow/letter line from the recorder (`audio_from`), music low under it.
- Build (mid): arrival, first look, emotions; cut every 4 beats.
- Peak (high / drop - first `peaks` time): ceremony climax (rings, "da", kiss), exit confetti, couple shoot; cut every 2 beats, strongest shots on downbeats.
- Break (low): one more spoken line (toast / vow), slow shots.
- Final chorus (high): first dance, kolo, party, fireworks; fastest cuts.
- Ending: slow couple shot, names + date title; music fade.
Teaser 45-75 s = intro + peak + end. Reels 9:16 15-30 s: hook in 1 s, best 6-10 shots on beats; after building the 16:9 version run Resolve Smart Reframe or crop.
Shot rules: each shot used once, prefer high `score`, sharp, faces of the couple, alternate wide/close and cameras, no two similar shots back to back, slow motion clips (50/60p) for the emotional parts.

## 4. Build
Write a plan JSON (schema in `wedding_build.py` docstring - read it) in `<work>\plans\`. Media ids, local `in`/`out` (the `t=` values from the query tool), `track`, `at` (or sequential), `audio_from` (recorder audio aligned automatically by the sync), `music_grid` + `at_beat`/`beats` for beat-synced cuts, `markers` per chapter, `multicam` for ceremony/speeches (Resolve syncs by waveform + SmartSwitch).
Tracks: V1 main, V2 cutaways/b-roll; A1 camera sound, A2 recorder (vows/speeches), A3-A4 music (`gain_db` -8..-14 under speech).
Slow motion: `"speed": 50` (Speed Warp AI retime is applied automatically, audio muted); punch-ins: `"zoom": 1.15`. Both verified in Resolve 21.1.
Colour: match cam B (and phones/drone) to cam A with `$env:VIDEOSTUDIO_HOME\tools\scripts\color_match.py` -> .cube LUT, then apply it to that camera's clips in Resolve.
```powershell
& $py $env:VIDEOSTUDIO_HOME\tools\wedding\wedding_build.py plan.json --dry-run          # errors, gaps, overlaps
& $py $env:VIDEOSTUDIO_HOME\tools\wedding\wedding_build.py plan.json --preview prev.mp4  # quick check without Resolve
& $py $env:VIDEOSTUDIO_HOME\tools\wedding\wedding_build.py plan.json                    # build in Resolve
```
QA the preview: `$env:VIDEOSTUDIO_HOME\tools\scripts\analyze_video.py prev.mp4 --no-transcribe` then Read its contact sheets; for the spot also check cuts vs beats with `style_scan.py prev.mp4 --name <x>-check` (cuts on beat %). Fix, rebuild.
Separate Resolve projects for film and spot if you conform high-fps clips for slow motion (clip FPS changes are project-wide).
In Resolve via MCP (`davinci-resolve` / `resolve-native`) you can then: NormalizeAudioLevel, Voice Isolation on speech, apply a LUT/CDL per camera, CreateSubtitlesFromAudio, Stabilize, SmartReframe for reels, add render jobs (YouTube 4K/1080p, Instagram 1080x1920).

## 5. Hand-off
Tell the user: what was built (projects/timelines, lengths, chapters), what to review first (choices that need taste: music edit points, slow-mo picks, speech trims), and anything uncertain (unsynced cams, missing moments). Iterate on their notes by editing the plan and rebuilding as a new timeline version (v2, v3...).

## Other event types
Same pipeline for krštenje, rođendan, punoletstvo, promo/korporativni eventi: the moment labels are wedding-oriented, so use `search "<description>"` for event-specific moments (blowing candles, cake, gifts, stage, product, speaker on stage). Short promo/social edits from a few clips usually don't need indexing - use `video-clone` / Kinocut / Remotion instead.
