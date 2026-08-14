#!/usr/bin/env python3
"""
End-to-end pipeline: TEXT/SPEECH PROMPT → MDM → SMPL npz → GauHuman render → Video

Workflow (mirrors ml-hugs-NTHUavatar/scripts/run_text2hugs.py):
  1. Speech-to-Text: Whisper transcription of mic/browser/file audio (optional)
  2. LLM Input Generator: Ollama (llama3.2) prompt normalization
  3. Run MDM sampling from the prompt                          (mdm env)
  4. Extract SMPL params from MDM results.npy → motion npz     (mdm env)
  5. Render each requested GauHuman avatar with the motion     (gauhuman env, anim.py)
  6. Collect final videos + run record + per-stage benchmark

Usage:
  python scripts/run_text2gauhuman.py \
    --prompt "a person jumps" \
    --subject my_377 \
    --out_root ./output_text2gauhuman

  # From a recorded audio file (Whisper STT + Ollama normalization)
  python scripts/run_text2gauhuman.py \
    --audio-file speech.wav \
    --out_root ./output_text2gauhuman

  # Render several avatars, orbiting camera
  python scripts/run_text2gauhuman.py \
    --prompt "a person walks in a circle" \
    --subject my_377 my_386 my_392 \
    --out_root ./output_text2gauhuman \
    --orbit

  # Dry run (prints commands without executing)
  python scripts/run_text2gauhuman.py --prompt "test" --out_root ./test --dry_run
"""

import argparse
import json
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

# Speech I/O (optional — requires openai-whisper, ollama; sounddevice/scipy for mic input)
sys.path.insert(0, str(Path(__file__).parent))
try:
    from speech_io import (browser_record_and_transcribe, record_and_transcribe,
                           transcribe, refine_prompt, normalize_prompt)
    _SPEECH_AVAILABLE = True
except ImportError:
    _SPEECH_AVAILABLE = False

# Default paths — override with CLI flags if your layout differs
DEFAULT_MDM_REPO = Path.home() / "motion-diffusion-model"
DEFAULT_GAUHUMAN_REPO = Path(__file__).resolve().parent.parent   # this repo root
DEFAULT_MDM_PY = Path.home() / "anaconda3/envs/mdm/bin/python"
DEFAULT_GAUHUMAN_PY = Path.home() / "anaconda3/envs/gauhuman/bin/python"
DEFAULT_GSTREAMER_PY = Path.home() / "anaconda3/envs/gstreamer/bin/python"

# Trained GauHuman avatars (ZJU-MoCap-refine subjects)
SUBJECT_CONFIGS = {
    s: {
        "model_path": f"output/zju_mocap_refine/{s}_100_pose_correction_lbs_offset_split_clone_merge_prune",
        "data_path": f"data/zju_mocap_refine/{s}",
        "iteration": 1200,
    }
    for s in ["my_377", "my_386", "my_387", "my_392", "my_393", "my_394"]
}


class StageBenchmark:
    """Lightweight per-stage timer. Call start() before each stage, end() after."""

    def __init__(self) -> None:
        self.stages: List[dict] = []
        self._t0: Optional[float] = None
        self._num: Optional[int] = None
        self._name: Optional[str] = None

    def start(self, num: int, name: str) -> None:
        self._num = num
        self._name = name
        self._t0 = time.perf_counter()

    def end(self, status: str = 'success', error: Optional[str] = None,
            output_path: Optional[str] = None, log_file: Optional[str] = None) -> dict:
        elapsed = round(time.perf_counter() - self._t0, 3) if self._t0 is not None else None
        record = {
            'stage': self._num,
            'name': self._name,
            'duration_seconds': elapsed,
            'status': status,
            'error': error,
            'output_path': output_path,
            'log_file': log_file,
            'end_iso': datetime.now().isoformat(),
        }
        self.stages.append(record)
        self._t0 = None
        return record

    def add(self, num: int, name: str, duration_seconds: float, status: str = 'success',
            error: Optional[str] = None, output_path: Optional[str] = None,
            log_file: Optional[str] = None) -> dict:
        """Append a stage record with an externally measured duration."""
        record = {
            'stage': num,
            'name': name,
            'duration_seconds': round(duration_seconds, 3),
            'status': status,
            'error': error,
            'output_path': output_path,
            'log_file': log_file,
            'end_iso': datetime.now().isoformat(),
        }
        self.stages.append(record)
        return record

    def total_seconds(self) -> float:
        return round(sum(s['duration_seconds'] or 0.0 for s in self.stages), 3)

    def save(self, run_dir: Path) -> tuple:
        import csv as _csv
        summary = {'total_duration_seconds': self.total_seconds(), 'stages': self.stages}
        json_path = run_dir / 'benchmark_timing.json'
        with open(json_path, 'w') as f:
            json.dump(summary, f, indent=2)
        csv_path = run_dir / 'benchmark_timing.csv'
        fields = ['stage', 'name', 'duration_seconds', 'status', 'error',
                  'output_path', 'log_file', 'end_iso']
        with open(csv_path, 'w', newline='') as f:
            w = _csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(self.stages)
        return json_path, csv_path


def parse_stage_timing(log_file: Path, key: str) -> Optional[float]:
    """Read a `STAGE_TIMING <key>=<seconds>` line printed by anim.py from its log."""
    try:
        m = re.findall(rf'STAGE_TIMING {key}=([\d.]+)', log_file.read_text())
        return float(m[-1]) if m else None
    except (OSError, ValueError):
        return None


def find_free_port(start: int, tries: int = 20) -> int:
    """First port >= start that nothing is currently listening on."""
    for port in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('127.0.0.1', port)) != 0:
                return port
    raise RuntimeError(f"No free port found in range {start}-{start + tries - 1}")


def wait_for_port(port: int, timeout: float = 5.0) -> bool:
    """Poll until something is listening on 127.0.0.1:port, or timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('127.0.0.1', port)) == 0:
                return True
        time.sleep(0.2)
    return False


def slugify(text: str, max_len: int = 30) -> str:
    slug = re.sub(r'[^\w\s-]', '', text.lower())
    slug = re.sub(r'[-\s]+', '_', slug)
    return slug[:max_len].strip('_')


def run_command(cmd: List[str], description: str, log_file: Optional[Path] = None,
                cwd: Optional[Path] = None, dry_run: bool = False) -> bool:
    print(f"\n{'=' * 80}")
    print(f"Step: {description}")
    print(f"Command: {' '.join(str(c) for c in cmd)}")
    if cwd:
        print(f"Working dir: {cwd}")
    if log_file:
        print(f"Log: {log_file}")
    print(f"{'=' * 80}")

    if dry_run:
        print("[DRY RUN] Command not executed")
        return True

    try:
        if log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            with open(log_file, 'w') as f:
                subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, check=True)
        else:
            subprocess.run(cmd, cwd=cwd, check=True)
        print("✓ Command succeeded")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Command failed with exit code {e.returncode}")
        if log_file and log_file.exists():
            print(f"See log file: {log_file}")
        return False


def find_file(root: Path, filename: str) -> Optional[Path]:
    matches = list(root.rglob(filename))
    return matches[0] if matches else None


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end pipeline: Text → MDM → GauHuman render",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--prompt", default=None,
                        help="Text prompt for MDM motion generation. Omit when using --audio-file / --speech-input.")
    parser.add_argument("--out_root", required=True, type=Path,
                        help="Root output directory for all pipeline artifacts")
    parser.add_argument("--subject", nargs="+", default=["my_377"], metavar="SUBJECT",
                        help=f"Avatar(s) to render — one or more of: {', '.join(SUBJECT_CONFIGS.keys())} "
                             f"(default: my_377)")

    # Repository and Python paths
    parser.add_argument("--mdm_repo", type=Path, default=DEFAULT_MDM_REPO)
    parser.add_argument("--gauhuman_repo", type=Path, default=DEFAULT_GAUHUMAN_REPO)
    parser.add_argument("--mdm_py", type=Path, default=DEFAULT_MDM_PY)
    parser.add_argument("--gauhuman_py", type=Path, default=DEFAULT_GAUHUMAN_PY)

    # MDM parameters
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--guidance_param", type=float, default=2.5)

    # Coordinate conversion / placement (forwarded to anim.py)
    parser.add_argument("--rx", type=float, default=-90.0)
    parser.add_argument("--ry", type=float, default=0.0)
    parser.add_argument("--rz", type=float, default=90.0)
    parser.add_argument("--tx", type=float, default=0.0)
    parser.add_argument("--ty", type=float, default=0.0)
    parser.add_argument("--tz", type=float, default=0.0)
    parser.add_argument("--no_center", action="store_true",
                        help="Do not center the trajectory on the origin (default: centered)")
    parser.add_argument("--ground", type=float, default=None,
                        help="Snap lowest vertex to this world z (up is -z)")

    # Coordinate Converter (SMPLify-3D fit, forwarded to extract_smpl_params.py)
    parser.add_argument("--num_iters", type=int, default=150,
                        help="SMPLify-3D iterations for the Coordinate Converter stage "
                             "(default: 150; lower e.g. 50 = faster but rougher SMPL fit)")

    # Rendering (forwarded to anim.py)
    parser.add_argument("--camera", choices=["novel", "train"], default="novel")
    parser.add_argument("--view_index", type=int, default=0)
    parser.add_argument("--orbit", action="store_true", help="Orbit the camera over the sequence")
    parser.add_argument("--white_background", action="store_true")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--use_motion_betas", action="store_true")

    # Speech input (Whisper STT) and LLM prompt normalization (Ollama)
    parser.add_argument("--audio-file", type=Path, default=None, metavar="PATH",
                        help="Pre-recorded audio file (wav/mp3/ogg/webm/…) to transcribe with Whisper "
                             "and use as the prompt")
    parser.add_argument("--speech-input", action="store_true",
                        help="Record from the local ALSA mic and use Whisper transcription as the prompt")
    parser.add_argument("--browser-input", action="store_true",
                        help="Serve a recording page over HTTP so you can speak from a remote browser")
    parser.add_argument("--browser-port", type=int, default=9876)
    parser.add_argument("--record-duration", type=float, default=8.0, metavar="SECS",
                        help="Mic recording duration for --speech-input (default: 8.0)")
    parser.add_argument("--whisper-model", default="base",
                        choices=["tiny", "base", "small", "medium", "large"])
    parser.add_argument("--alsa-device", default="plughw:0,0",
                        help="ALSA capture device for the arecord fallback (run 'arecord -l' to list)")
    parser.add_argument("--refine-prompt", action="store_true",
                        help="Additionally rewrite the transcription into a clean MDM prompt with Ollama")
    parser.add_argument("--no-normalize", action="store_true",
                        help="Skip the Ollama prompt-normalization stage")
    parser.add_argument("--ollama-model", default="llama3.2")

    # Live RTSP streaming of the finished clip (scripts/stream_rtsp.py, gst-rtsp-server)
    parser.add_argument("--stream", action="store_true",
                        help="Serve each rendered clip live over RTSP after it finishes "
                             "(scripts/stream_rtsp.py, requires the 'gstreamer' conda env)")
    parser.add_argument("--stream_gstreamer_py", type=Path, default=DEFAULT_GSTREAMER_PY)
    parser.add_argument("--stream_port", type=int, default=8554,
                        help="Base RTSP port; auto-increments per subject if already in use")
    parser.add_argument("--stream_no_loop", action="store_true",
                        help="Play the clip once and stop instead of looping it")
    parser.add_argument("--stream_no_player", action="store_true",
                        help="Don't auto-launch an ffplay window once the RTSP stream is live")

    parser.add_argument("--dry_run", action="store_true", help="Print commands without executing them")
    args = parser.parse_args()

    bench = StageBenchmark()

    # ── Stage 1: Speech-to-Text ───────────────────────────────────────────────
    _stt_mode = bool(args.audio_file or args.browser_input or args.speech_input)
    if _stt_mode:
        if not _SPEECH_AVAILABLE:
            print("❌ Speech input requires openai-whisper (pip install openai-whisper).")
            sys.exit(1)
        bench.start(1, "Speech-to-Text")
        if args.audio_file:
            audio_path = args.audio_file.resolve()
            if not audio_path.exists():
                bench.end(status='failed', error=f'audio file not found: {audio_path}')
                print(f"❌ Audio file not found: {audio_path}")
                sys.exit(1)
            args.prompt = transcribe(audio_path, model_size=args.whisper_model)
        elif args.browser_input:
            args.prompt = browser_record_and_transcribe(port=args.browser_port,
                                                        model_size=args.whisper_model)
        else:
            args.prompt = record_and_transcribe(duration=args.record_duration,
                                                model_size=args.whisper_model,
                                                alsa_device=args.alsa_device)
        if not args.prompt:
            bench.end(status='failed', error='empty transcription')
            print("❌ Whisper returned empty transcription. Please try again.")
            sys.exit(1)
        bench.end(status='success')
    else:
        if args.prompt is None:
            print("❌ Either --prompt TEXT or --audio-file/--speech-input is required.")
            parser.print_usage()
            sys.exit(1)
        bench.start(1, "Speech-to-Text")
        bench.end(status='skipped')

    # ── Stage 2: LLM Input Generator (Ollama prompt normalization) ───────────
    bench.start(2, "LLM Input Generator")
    if _SPEECH_AVAILABLE and not args.no_normalize:
        args.prompt = normalize_prompt(args.prompt, model=args.ollama_model)
        if args.refine_prompt:
            args.prompt = refine_prompt(args.prompt, model=args.ollama_model)
        bench.end(status='success')
    else:
        bench.end(status='skipped')

    # Validate subjects
    invalid = [s for s in args.subject if s not in SUBJECT_CONFIGS]
    if invalid:
        print(f"❌ Unknown subject(s): {', '.join(invalid)}. Valid: {', '.join(SUBJECT_CONFIGS.keys())}")
        sys.exit(1)

    # Validate paths
    if not args.dry_run:
        for label, p in [("MDM repository", args.mdm_repo), ("GauHuman repository", args.gauhuman_repo),
                         ("MDM Python", args.mdm_py), ("GauHuman Python", args.gauhuman_py)]:
            if not p.exists():
                print(f"❌ {label} not found: {p}")
                sys.exit(1)

    # Create run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.out_root / f"{timestamp}_{slugify(args.prompt)}"
    mdm_out_dir = run_dir / "mdm_out"
    smpl_npz_dir = run_dir / "smpl_npz"
    logs_dir = run_dir / "logs"
    final_dir = run_dir / "final"
    for d in [mdm_out_dir, smpl_npz_dir, logs_dir, final_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 80}")
    print("TEXT → MDM → GauHuman Pipeline")
    print(f"{'=' * 80}")
    print(f"Prompt:     {args.prompt}")
    print(f"Subjects:   {', '.join(args.subject)}")
    print(f"Run dir:    {run_dir}")
    print(f"Seed:       {args.seed}")
    print(f"Camera:     {args.camera} (view {args.view_index}{', orbit' if args.orbit else ''})")
    print(f"Dry run:    {args.dry_run}")
    print(f"{'=' * 80}\n")

    start_time = datetime.now()
    executed_commands = []

    # ====================
    # Stage 3: Motion Generator (MDM)
    # ====================
    bench.start(3, "Motion Generator (MDM)")
    print("\n[3/6] Running MDM motion generation...")
    mdm_cmd = [
        str(args.mdm_py),
        "-m", "sample.generate",
        "--model_path", str(args.mdm_repo / "save/humanml_enc_512_50steps/model000750000.pt"),
        "--text_prompt", args.prompt,
        "--num_samples", "1",
        "--num_repetitions", "1",
        "--guidance_param", str(args.guidance_param),
        "--seed", str(args.seed),
    ]
    mdm_log = mdm_out_dir / "mdm.log"
    if not run_command(mdm_cmd, "Generate motion with MDM", log_file=mdm_log,
                       cwd=args.mdm_repo, dry_run=args.dry_run):
        bench.end(status='failed', log_file=str(mdm_log))
        print("❌ MDM generation failed")
        sys.exit(1)
    executed_commands.append({"stage": "mdm", "cmd": " ".join(str(c) for c in mdm_cmd), "cwd": str(args.mdm_repo)})
    bench.end(status='skipped' if args.dry_run else 'success',
              output_path=str(mdm_out_dir), log_file=str(mdm_log))

    # ====================
    # Stage 4: Coordinate Converter (SMPL extraction: MDM results.npy → motion npz)
    # ====================
    bench.start(4, "Coordinate Converter")
    print("\n[4/6] Extracting SMPL parameters from MDM output...")
    target_npz = smpl_npz_dir / "mdm_smpl.npz"
    extract_log = mdm_out_dir / "extract_smpl.log"

    if not args.dry_run:
        mdm_save_dir = args.mdm_repo / "save" / "humanml_enc_512_50steps"
        results_npy = None
        if mdm_save_dir.exists():
            samples_dirs = sorted(mdm_save_dir.glob("samples_*"),
                                  key=lambda p: p.stat().st_mtime, reverse=True)
            if samples_dirs and (samples_dirs[0] / "results.npy").exists():
                results_npy = samples_dirs[0] / "results.npy"
                print(f"Found latest MDM output dir: {samples_dirs[0].name}")
        if results_npy is None:
            results_npy = find_file(args.mdm_repo / "save", "results.npy")
        if results_npy is None or not results_npy.exists():
            bench.end(status='failed', error='results.npy not found', log_file=str(mdm_log))
            print("❌ results.npy not found in MDM save directory")
            sys.exit(1)
        print(f"✓ Found MDM results: {results_npy}")

        extract_cmd = [
            str(args.mdm_py),
            str(args.mdm_repo / "sample" / "extract_smpl_params.py"),
            "--motion_data", str(results_npy),
            "--output", str(target_npz.resolve()),
            "--num_iters", str(args.num_iters),
        ]
        if not run_command(extract_cmd, "Extract SMPL params (results.npy → mdm_smpl.npz)",
                           log_file=extract_log, cwd=args.mdm_repo, dry_run=args.dry_run):
            bench.end(status='failed', log_file=str(extract_log))
            print("❌ SMPL extraction failed")
            sys.exit(1)
        executed_commands.append({"stage": "extract_smpl",
                                  "cmd": " ".join(str(c) for c in extract_cmd),
                                  "cwd": str(args.mdm_repo)})
        if not target_npz.exists():
            bench.end(status='failed', error='mdm_smpl.npz not produced', log_file=str(extract_log))
            print(f"❌ {target_npz} not produced — see {extract_log}")
            sys.exit(1)
        print(f"✓ SMPL npz ready: {target_npz}")
        bench.end(status='success', output_path=str(target_npz), log_file=str(extract_log))
    else:
        print(f"[DRY RUN] Would extract SMPL params to {target_npz}")
        bench.end(status='skipped')

    # ====================
    # Stage 5: 3DGS Generator — GauHuman rendering + video encode (per subject)
    # ====================
    n_subjects = len(args.subject)
    subject_results = {}

    for subj_idx, subject in enumerate(args.subject, 1):
        cfg = SUBJECT_CONFIGS[subject]
        subj_final_dir = final_dir / subject
        subj_final_dir.mkdir(parents=True, exist_ok=True)
        anim_out_dir = run_dir / "anim" / subject

        bench.start(5, f"3DGS Generator ({subject})")
        print(f"\n[5/6] Rendering GauHuman avatar... (subject {subj_idx}/{n_subjects}: {subject})")

        anim_cmd = [
            str(args.gauhuman_py),
            "anim.py",
            "-m", cfg["model_path"],
            "--motion_path", str(target_npz.resolve()),
            "--iteration", str(cfg["iteration"]),
            "--data_path", cfg["data_path"],
            "--out_dir", str(anim_out_dir),
            "--rx", str(args.rx), "--ry", str(args.ry), "--rz", str(args.rz),
            "--tx", str(args.tx), "--ty", str(args.ty), "--tz", str(args.tz),
            "--camera", args.camera,
            "--view_index", str(args.view_index),
            "--fps", str(args.fps),
        ]
        if not args.no_center:
            anim_cmd.append("--center")
        if args.ground is not None:
            anim_cmd.extend(["--ground", str(args.ground)])
        if args.orbit:
            anim_cmd.append("--orbit")
        if args.white_background:
            anim_cmd.append("--white_background")
        if args.use_motion_betas:
            anim_cmd.append("--use_motion_betas")

        anim_log = logs_dir / f"anim_{subject}.log"
        if not run_command(anim_cmd, f"Render GauHuman animation (subject={subject})",
                           log_file=anim_log, cwd=args.gauhuman_repo, dry_run=args.dry_run):
            bench.end(status='failed', log_file=str(anim_log))
            print(f"❌ GauHuman rendering failed for subject: {subject}")
            subject_results[subject] = {"status": "failed", "final_mp4": None}
            continue
        executed_commands.append({"stage": f"anim_{subject}",
                                  "cmd": " ".join(str(c) for c in anim_cmd),
                                  "cwd": str(args.gauhuman_repo)})

        rec5 = bench.end(status='skipped' if args.dry_run else 'success',
                         output_path=str(subj_final_dir), log_file=str(anim_log))

        # Stage 6: 3DGS Renderer — ffmpeg video encode (reported by anim.py via
        # STAGE_TIMING, subtracted from stage 5) + copy of the final video
        print(f"\n[6/6] Extracting final video... (subject {subj_idx}/{n_subjects}: {subject})")
        t_copy = time.perf_counter()
        if not args.dry_run:
            src_mp4 = anim_out_dir / "anim.mp4"
            final_mp4 = None
            if src_mp4.exists():
                final_mp4 = subj_final_dir / "result.mp4"
                shutil.copy2(src_mp4, final_mp4)
                print(f"✓ Video saved to: {final_mp4}")
            else:
                print(f"⚠ No anim.mp4 found for subject: {subject}")
        else:
            final_mp4 = subj_final_dir / "result.mp4"
        copy_seconds = time.perf_counter() - t_copy

        video_seconds = None if args.dry_run else parse_stage_timing(anim_log, 'video_seconds')
        if video_seconds is not None and rec5['duration_seconds']:
            rec5['duration_seconds'] = round(rec5['duration_seconds'] - video_seconds, 3)
            bench.add(6, f"3DGS Renderer ({subject})", video_seconds + copy_seconds,
                      output_path=str(subj_final_dir), log_file=str(anim_log))
        subject_results[subject] = {"status": "success",
                                    "final_mp4": str(final_mp4) if final_mp4 else None}

        # Optional: serve the finished clip live over RTSP (scripts/stream_rtsp.py)
        if args.stream and not args.dry_run and final_mp4 and final_mp4.exists():
            port = find_free_port(args.stream_port)
            mount = f"/{subject}"
            rtsp_log = logs_dir / f"rtsp_{subject}.log"
            stream_cmd = [
                str(args.stream_gstreamer_py),
                str(Path(__file__).resolve().parent / "stream_rtsp.py"),
                str(final_mp4.resolve()),
                "--mount", mount,
                "--port", str(port),
            ]
            if not args.stream_no_loop:
                stream_cmd.append("--loop")

            print(f"\n[stream] Starting RTSP server for subject {subject} on port {port}...")
            rtsp_log.parent.mkdir(parents=True, exist_ok=True)
            with open(rtsp_log, 'w') as logf:
                proc = subprocess.Popen(stream_cmd, stdout=logf, stderr=subprocess.STDOUT,
                                        start_new_session=True)

            if wait_for_port(port):
                stream_url = f"rtsp://127.0.0.1:{port}{mount}"
                print(f"✓ Live at: {stream_url}  (pid={proc.pid}, log={rtsp_log})")
                subject_results[subject]["stream"] = {
                    "url": stream_url, "pid": proc.pid, "port": port,
                    "mount": mount, "log_file": str(rtsp_log),
                }

                # Pop up a viewer window on the finished stream
                if not args.stream_no_player:
                    ffplay = shutil.which("ffplay")
                    if not ffplay:
                        print("⚠ ffplay not found on PATH — skipping auto-launch of a viewer window "
                              f"(watch manually: ffplay {stream_url})")
                    else:
                        player_log = logs_dir / f"ffplay_{subject}.log"
                        player_cmd = [ffplay, "-loglevel", "warning",
                                      "-window_title", f"GauHuman live: {subject}",
                                      "-rtsp_transport", "tcp", stream_url]
                        with open(player_log, 'w') as pf:
                            player_proc = subprocess.Popen(player_cmd, stdout=pf, stderr=subprocess.STDOUT,
                                                            start_new_session=True)
                        print(f"✓ Opened viewer window (pid={player_proc.pid}, log={player_log})")
                        subject_results[subject]["stream"]["player_pid"] = player_proc.pid
            else:
                print(f"⚠ RTSP server for {subject} did not come up — see {rtsp_log}")
                subject_results[subject]["stream"] = {"status": "failed", "log_file": str(rtsp_log)}

    end_time = datetime.now()

    # ====================
    # Save run record
    # ====================
    record_data = {
        "pipeline_version": "1.0",
        "pipeline": "text2gauhuman",
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "duration_seconds": (end_time - start_time).total_seconds(),
        "prompt": args.prompt,
        "input": {
            "mode": "speech" if _stt_mode else "text",
            "audio_file": str(args.audio_file) if args.audio_file else None,
            "whisper_model": args.whisper_model if _stt_mode else None,
            "ollama_model": args.ollama_model if not args.no_normalize else None,
        },
        "subjects": args.subject,
        "seed": args.seed,
        "paths": {
            "run_dir": str(run_dir),
            "mdm_out": str(mdm_out_dir),
            "motion_npz": str(target_npz),
        },
        "subject_results": subject_results,
        "rotation": {"rx_degrees": args.rx, "ry_degrees": args.ry, "rz_degrees": args.rz},
        "translation": {"center": not args.no_center, "tx": args.tx, "ty": args.ty,
                        "tz": args.tz, "ground": args.ground},
        "camera": {"mode": args.camera, "view_index": args.view_index, "orbit": args.orbit},
        "repositories": {"mdm": str(args.mdm_repo), "gauhuman": str(args.gauhuman_repo)},
        "python_executables": {"mdm": str(args.mdm_py), "gauhuman": str(args.gauhuman_py)},
        "executed_commands": executed_commands,
        "benchmark": {"total_duration_seconds": bench.total_seconds(), "stages": bench.stages},
    }

    bench_json, bench_csv = bench.save(run_dir)
    record_path = run_dir / "run_record.json"
    with open(record_path, 'w') as f:
        json.dump(record_data, f, indent=2)
    print(f"\n✓ Saved run record to:  {record_path}")

    # ====================
    # Summary
    # ====================
    print(f"\n{'=' * 80}")
    print("✓ Pipeline completed!")
    print(f"{'=' * 80}")
    print(f"Duration:       {record_data['duration_seconds']:.1f} seconds")
    print(f"Run directory:  {run_dir}")
    print(f"Motion npz:     {target_npz}")
    for subject, res in subject_results.items():
        status_icon = "✓" if res["status"] == "success" else "❌"
        print(f"{status_icon} [{subject}] video: {res['final_mp4'] or 'N/A'}")
        stream = res.get("stream")
        if stream and stream.get("url"):
            print(f"    live: {stream['url']}  (stop with: kill {stream['pid']})")
            if stream.get("player_pid"):
                print(f"    viewer window pid={stream['player_pid']} (stop with: kill {stream['player_pid']})")

    if not args.stream:
        print("\n(tip: pass --stream to also serve the finished clip live over RTSP)")

    print(f"\n{'─' * 80}")
    print("  Benchmark Timing")
    print(f"{'─' * 80}")
    print(f"  {'#':<4} {'Stage':<42} {'Duration':>10}  {'Status'}")
    for s in bench.stages:
        dur = f"{s['duration_seconds']:.1f}s" if s['duration_seconds'] is not None else '—'
        status_icon = {'success': '✓', 'failed': '✗', 'skipped': '–'}.get(s['status'], s['status'])
        print(f"  {s['stage']:<4} {s['name']:<42} {dur:>10}  {status_icon} {s['status']}")
    print(f"  {'':4} {'TOTAL':<42} {bench.total_seconds():.1f}s")
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()
