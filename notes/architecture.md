# GauHuman Text-to-Avatar Pipeline — Architecture

> Written: 2026-07-23 00:14 PST
> Branch: `gstream-arch` (commit `c8f11b3`, "feat: gstreamer")

## Overview

This document describes the end-to-end pipeline that turns a text (or spoken)
prompt into a rendered 3D Gaussian-avatar video, and how GStreamer fits in as
the final "live delivery" stage. The pipeline spans three separate conda
environments (`mdm`, `gauhuman`, `gstreamer`) and two repositories
(`motion-diffusion-model` and this `GauHuman` repo), orchestrated by one
Python script.

Entry points:
- `text_to_gauhuman.sh` — thin bash wrapper, takes a prompt or audio file path
- `scripts/run_text2gauhuman.py` — the actual 6-stage orchestrator
- `scripts/stream_rtsp.py` — the GStreamer RTSP server (stage 7 / optional)

## Simple flowchart (with model/framework per step)

```mermaid
flowchart LR
    A["🎤 / ⌨️\nSpeech or Text"] --> B["Whisper\n(speech → text)"]
    B --> C["Ollama llama3.2\n(clean up the prompt)"]
    C --> D["MDM\n(text → motion)"]
    D --> E["SMPL\n(motion → body pose params)"]
    E --> F["GauHuman\n3D Gaussian Splatting\n(pose → rendered avatar)"]
    F --> G["FFmpeg / libx264\n(frames → mp4)"]
    G --> H["GStreamer\n(mp4 → live RTSP stream)"]
```

| Step | What happens, in plain terms | Model / Framework |
|------|-------------------------------|--------------------|
| 1. Listen | Turn spoken audio into text | **Whisper** (OpenAI, runs locally) |
| 2. Understand | Clean up / normalize the text into a clear motion prompt | **Ollama** running **llama3.2** |
| 3. Imagine motion | Turn the text prompt into a 3D human motion sequence | **MDM** (Motion Diffusion Model), PyTorch |
| 4. Describe the body | Convert that motion into standard body-pose numbers per frame | **SMPL** body model (pose/shape params) |
| 5. Draw the avatar | Apply that motion to a pre-trained 3D avatar and render each frame | **GauHuman** (3D Gaussian Splatting), PyTorch |
| 6. Make a video | Stitch rendered frames into one mp4 file | **FFmpeg** (libx264 encoder) |
| 7. Go live (optional) | Serve the finished mp4 as a live stream anyone can connect to | **GStreamer** (`gst-rtsp-server`) |

## System design flow (input → model → output)

This is the node-by-node data flow: what goes in, which model/framework
processes it, and what comes out — annotated against the actual code
(`run_text2gauhuman.py`, `anim.py`, `stream_rtsp.py`).

```mermaid
flowchart LR
    IN["🎤 Audio\n(wav/mp3/mic/browser)"]
    IN -- audio --> STT["STT\nWhisper"]
    STT -- text --> LLM["LLM Input Generator\nOllama (llama3.2)"]
    LLM -- text --> MG["Motion Generator\nMDM (Motion Diffusion Model)"]
    MG -- "raw motion\n(results.npy)" --> CC["Coordinate Converter\nextract_smpl_params.py"]
    CC -- "SMPL params\n(mdm_smpl.npz)" --> GG["3DGS Generator\nGauHuman (3D Gaussian Splatting)\nanim.py"]
    GG -- "rendered frames\n(PNG/JPEG per frame)" --> GR["3DGS Renderer\nFFmpeg / libx264\n(anim.py)"]
    GR -- "MP4\n(result.mp4)" --> GS["GStreamer\ngst-rtsp-server\nstream_rtsp.py"]
    GS -- "RTSP stream" --> OUT["📺 2D video\n(client: ffplay/VLC)"]
```

| Node | Input | Model / Framework | Output |
|------|-------|--------------------|--------|
| STT | audio (wav/mp3/mic/browser) | **Whisper** | text (transcription) |
| LLM Input Generator | text | **Ollama** (`llama3.2`) | text (normalized prompt) |
| Motion Generator | text | **MDM** (Motion Diffusion Model), PyTorch | raw motion — `results.npy` |
| Coordinate Converter | raw motion (`results.npy`) | `extract_smpl_params.py` (SMPL body model) | SMPL params — `mdm_smpl.npz` (`global_orient`, `body_pose`, `transl`, `betas`) |
| 3DGS Generator | SMPL params | **GauHuman** — 3D Gaussian Splatting, PyTorch (`anim.py`) | rendered frames (images) |
| 3DGS Renderer | rendered frames | **FFmpeg** / libx264 (invoked inside `anim.py`) | MP4 (`result.mp4`) |
| GStreamer | MP4 | **GStreamer** (`gst-rtsp-server`, `stream_rtsp.py`) | live RTSP → 2D video for any client |

Two corrections vs. a literal "SMPL all the way through" reading:
- Motion Generator → Coordinate Converter carries **raw MDM output**
  (`results.npy`), not SMPL params yet — SMPL extraction is what the
  Coordinate Converter step *does*.
- 3DGS Generator → 3DGS Renderer carries **rendered image frames**, not
  "3DGS" itself — 3D Gaussian Splatting is the internal representation used
  to produce those frames; both stages actually run inside the same `anim.py`
  process (the renderer stage is just its internal ffmpeg encode call).

## Flow diagram (detailed)

```mermaid
flowchart TD
    A["User input\ntext prompt / mic / browser / audio file"] --> B

    subgraph S1["Stage 1 — Speech-to-Text (optional)"]
        B["Whisper\nspeech_io.py: transcribe()\nrecord_and_transcribe() / browser_record_and_transcribe()"]
    end

    B --> C

    subgraph S2["Stage 2 — LLM Input Generator"]
        C["Ollama (llama3.2)\nspeech_io.py: normalize_prompt() / refine_prompt()"]
    end

    C --> D

    subgraph S3["Stage 3 — Motion Generator (mdm env)"]
        D["MDM: sample.generate\nmotion-diffusion-model repo\n-> results.npy"]
    end

    D --> E

    subgraph S4["Stage 4 — Coordinate Converter (mdm env)"]
        E["sample/extract_smpl_params.py\nresults.npy -> mdm_smpl.npz\n(global_orient, body_pose, transl, betas)"]
    end

    E --> F

    subgraph S5["Stage 5 — 3DGS Generator (gauhuman env)"]
        F["anim.py\nGaussianModel + trained avatar checkpoint\n(ZJU-MoCap-refine subject: my_377 ...)\nMDM Y-up -> ZJU (-Z)-up via rx/ry/rz\nrenders per-frame images"]
    end

    F --> G

    subgraph S6["Stage 6 — 3DGS Renderer / Encode"]
        G["ffmpeg / libx264 (inside anim.py)\nframes -> anim.mp4\ncopied to final/<subject>/result.mp4"]
    end

    G --> H{"--stream flag?"}
    H -- no --> Z["Done: result.mp4 on disk"]
    H -- yes --> I

    subgraph S7["Stage 7 — Live delivery (gstreamer env)"]
        I["scripts/stream_rtsp.py\nGstRtspServer.RTSPServer\ngst-launch: filesrc ! qtdemux ! h264parse !\nrtph264pay name=pay0 pt=96 config-interval=1"]
        I --> J["RTSP URL\nrtsp://127.0.0.1:<port>/<subject>"]
    end

    J --> K["RTSP client\nffplay / VLC / GStreamer rtspsrc"]

    R["run_text2gauhuman.py\nStageBenchmark + run_record.json"] -.tracks timing/status.-> B & C & D & E & F & G & I
```

## Stage-by-stage detail

| # | Stage | Script / component | Env | Input | Output |
|---|-------|---------------------|-----|-------|--------|
| 1 | Speech-to-Text | `speech_io.py` (Whisper, local) | pipeline env (whisper installed) | mic / browser / `--audio-file` | text transcription |
| 2 | LLM Input Generator | `speech_io.py` → Ollama `llama3.2` | pipeline env (ollama) | raw transcription or `--prompt` | normalized/refined text prompt |
| 3 | Motion Generator | `motion-diffusion-model` `sample.generate` | `mdm` | text prompt | `results.npy` (SMPL motion samples) |
| 4 | Coordinate Converter | `sample/extract_smpl_params.py` | `mdm` | `results.npy` | `mdm_smpl.npz` (`global_orient`, `body_pose`, `transl`, `betas`) |
| 5 | 3DGS Generator | `anim.py` | `gauhuman` | `mdm_smpl.npz` + trained avatar checkpoint (e.g. `my_377_..._prune`, iteration 1200) | per-frame renders + `anim.mp4` |
| 6 | 3DGS Renderer (encode) | ffmpeg/libx264, invoked inside `anim.py` | `gauhuman` | rendered frames | `final/<subject>/result.mp4` |
| 7 | Live delivery (optional, `--stream`) | `scripts/stream_rtsp.py` | `gstreamer` | `result.mp4` | RTSP stream at `rtsp://127.0.0.1:<port>/<subject>` |

Stages 1–2 are skipped (marked `skipped` in the benchmark) when `--prompt` is
passed directly and `--no-normalize` / no speech flags are set. Stage 5/6 run
once per `--subject` (multiple avatars can be rendered from the same motion
in one invocation). Stage 7 only runs when `--stream` is passed; it spawns a
detached background process per subject (`start_new_session=True`) so the
RTSP server keeps serving after the orchestrator exits.

## GStreamer piece in detail (`scripts/stream_rtsp.py`)

- Purpose: turn a finished, already H.264-encoded `result.mp4` into a live
  RTSP stream **without re-encoding** — it's pure demux/repackage, no GPU work.
- Runs in a dedicated `gstreamer` conda env with modern GStreamer +
  `gst-rtsp-server` Python bindings (`gi.repository.Gst`, `GstRtspServer`).
- Pipeline string used by `RTSPMediaFactory.set_launch()`:
  ```
  filesrc location="<result.mp4>" ! qtdemux ! h264parse ! rtph264pay name=pay0 pt=96 config-interval=1
  ```
  - `filesrc` — reads the mp4 file from disk
  - `qtdemux` — demuxes the MP4 container to get the raw H.264 elementary stream
  - `h264parse` — parses/normalizes H.264 NAL units for payloading
  - `rtph264pay` — packetizes H.264 into RTP (pt=96, dynamic payload type), `name=pay0` is the RTSP convention for the stream's single media pad
- `factory.set_shared(True)` — one running pipeline serves all connected clients (not one pipeline per client).
- `--loop` — on EOS, seeks the pipeline back to time 0 instead of tearing it
  down, so a *new* connection always replays from the start. Note this does
  **not** give a currently-connected client a seamless loop, since RTSP
  clients stop at the announced SDP duration regardless.
- Port allocation: `run_text2gauhuman.py` calls `find_free_port()` starting
  at `--stream_port` (default 8554) and increments per subject if the port is
  taken, then polls `wait_for_port()` to confirm the server actually came up
  before reporting the stream URL.
- Each subject gets its own RTSP mount point (`/<subject>`) and its own
  server process/port, so multiple avatars can stream concurrently.

## Environments

| Env | Purpose | Key deps |
|-----|---------|----------|
| `mdm` | MDM sampling + SMPL extraction | motion-diffusion-model, PyTorch |
| `gauhuman` | Gaussian-splat rendering + video encode | this repo, PyTorch, ffmpeg |
| `gstreamer` | Live RTSP serving | PyGObject (`gi`), GStreamer 1.0, gst-rtsp-server |

Default interpreter paths (overridable via CLI flags):
- `~/anaconda3/envs/mdm/bin/python`
- `~/anaconda3/envs/gauhuman/bin/python`
- `~/anaconda3/envs/gstreamer/bin/python`

## Outputs and bookkeeping

Each run creates `<out_root>/<timestamp>_<slugified-prompt>/` containing:
- `mdm_out/` — MDM stdout/stderr log + `extract_smpl.log`
- `smpl_npz/mdm_smpl.npz` — converted motion
- `anim/<subject>/` — raw `anim.py` render output
- `final/<subject>/result.mp4` — final per-subject video
- `logs/anim_<subject>.log`, `logs/rtsp_<subject>.log`
- `benchmark_timing.json` / `.csv` — per-stage durations (`StageBenchmark`)
- `run_record.json` — full run metadata: prompt, subjects, seed, rotation/
  translation/camera settings, executed commands, stream URLs, benchmark

## Related

- See also: `text_to_gauhuman.sh` for the CLI wrapper and usage examples.
- See memory note `mdm-gauhuman-pipeline.md` for MDM/GauHuman coordinate
  conventions (ZJU-MoCap-refine is (-Z)-up vs. MDM's Y-up world).
