#!/usr/bin/env python3
"""
Evaluate the GStreamer RTSP streaming stage introduced in scripts/stream_rtsp.py
("feat: gstreamer" PR) -- i.e. serving an already-finished, already-rendered
clip live over RTSP. It does not touch the render/motion stages upstream.

stream_rtsp.py's own pipeline is `filesrc ! qtdemux ! h264parse ! rtph264pay`:
a pure demux/repackage, no re-encode, no GPU work. So this harness measures
what streaming *can* actually affect:

  - startup latency     : server process spawn -> RTSP port accepting TCP
  - first-frame latency  : client connect -> first decoded frame on screen
  - delivered throughput : frames captured by a client / wall time, vs the
                            source frame count (dropped frames)
  - GPU memory delta     : nvidia-smi sampled through the whole test (expect
                            ~0 extra MiB -- confirms the "no GPU work" claim)
  - server process cost  : peak RSS / CPU% of the gst-rtsp-server process
  - quality preservation : PSNR/SSIM/LPIPS of recaptured frames vs the
                            original render frames, via compare_stream_quality.py
                            (verifies the remux is lossless, not the render)

Metrics such as peak GPU memory *during render*, model footprint (Gaussian
count / checkpoint size), SMPLify fit error, and motion smoothness/jerk are
properties of the upstream render and motion-generation stages -- they are
baked into the mp4 bytes before this script ever runs and are unaffected by
streaming them out. Use --upstream-run-dir/--upstream-subject to pull the
handful of those numbers that are already available for context; anything
flagged "not logged" needs instrumentation added to anim.py / MDM's
extract_smpl_params.py, not to the streaming path.

Example:
  python scripts/eval_stream_pipeline.py \\
      --clip output_benchmark_manual/manual/20260715_231123_a_person_jumping/final/my_377/result.mp4 \\
      --source-frames-dir output_benchmark_manual/manual/20260715_231123_a_person_jumping/anim/my_377/frames \\
      --upstream-run-dir output_benchmark_manual/manual/20260715_231123_a_person_jumping \\
      --upstream-subject my_377 \\
      --out-dir eval_runs/gstream_eval
"""

import argparse
import json
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GSTREAMER_PY = Path.home() / "anaconda3/envs/gstreamer/bin/python"
DEFAULT_QUALITY_PY = Path.home() / "anaconda3/envs/gauhuman/bin/python"


# ── small helpers (mirrors run_text2gauhuman.py's port helpers) ─────────────

def find_free_port(start: int, tries: int = 40) -> int:
    for port in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError(f"No free port found in range {start}-{start + tries - 1}")


def wait_for_port(port: int, timeout: float = 10.0) -> Optional[float]:
    """Returns seconds waited if the port comes up, else None."""
    t0 = time.monotonic()
    deadline = t0 + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return time.monotonic() - t0
        time.sleep(0.05)
    return None


def kill_proc_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=3)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


def ffprobe_json(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration,codec_name",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)["streams"][0]


def parse_fps(r_frame_rate: str) -> float:
    num, den = r_frame_rate.split("/")
    return float(num) / float(den)


# ── background samplers ─────────────────────────────────────────────────────

class GpuMemSampler:
    """Polls `nvidia-smi --query-gpu=memory.used` in a background thread."""

    def __init__(self, interval: float = 0.15):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self.available = shutil.which("nvidia-smi") is not None

    def _read_once(self) -> Optional[int]:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2,
            )
            return int(out.stdout.strip().splitlines()[0])
        except Exception:
            return None

    def baseline(self) -> Optional[int]:
        return self._read_once() if self.available else None

    def _run(self):
        while not self._stop.is_set():
            v = self._read_once()
            if v is not None:
                self.samples.append(v)
            time.sleep(self.interval)

    def start(self):
        if not self.available:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)


class ProcSampler:
    """Polls RSS + CPU% of a given PID in a background thread (needs psutil)."""

    def __init__(self, pid: int, interval: float = 0.15):
        self.interval = interval
        self.rss_samples = []
        self.cpu_samples = []
        self._stop = threading.Event()
        self._thread = None
        try:
            import psutil
            self._proc = psutil.Process(pid)
            self.available = True
        except Exception:
            self._proc = None
            self.available = False

    def _run(self):
        self._proc.cpu_percent(interval=None)  # prime the counter
        while not self._stop.is_set():
            try:
                self.rss_samples.append(self._proc.memory_info().rss)
                self.cpu_samples.append(self._proc.cpu_percent(interval=None))
            except Exception:
                pass
            time.sleep(self.interval)

    def start(self):
        if not self.available:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)


# ── the two client passes against a freshly spawned server ─────────────────

def spawn_server(gstreamer_py: Path, clip: Path, mount: str, port: int, log_path: Path) -> subprocess.Popen:
    cmd = [str(gstreamer_py), str(REPO_ROOT / "scripts" / "stream_rtsp.py"),
           str(clip.resolve()), "--mount", mount, "--port", str(port)]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "w")
    return subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)


def measure_first_frame_latency(url: str, out_dir: Path) -> dict:
    frame_path = out_dir / "first_frame.jpg"
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["ffmpeg", "-rtsp_transport", "tcp", "-i", url, "-frames:v", "1", "-y",
         "-loglevel", "error", str(frame_path)],
        capture_output=True, text=True, timeout=30,
    )
    elapsed = time.perf_counter() - t0
    return {
        "first_frame_latency_seconds": round(elapsed, 3),
        "success": proc.returncode == 0 and frame_path.exists(),
        "stderr_tail": proc.stderr[-500:] if proc.returncode != 0 else None,
    }


def measure_delivered_stream(url: str, frames_dir: Path) -> dict:
    frames_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["ffmpeg", "-rtsp_transport", "tcp", "-i", url, "-vsync", "0",
         "-loglevel", "error", str(frames_dir / "%05d.png")],
        capture_output=True, text=True, timeout=120,
    )
    elapsed = time.perf_counter() - t0
    n_captured = len(list(frames_dir.glob("*.png")))
    return {
        "capture_wall_seconds": round(elapsed, 3),
        "delivered_frame_count": n_captured,
        "success": proc.returncode == 0,
        "stderr_tail": proc.stderr[-500:] if proc.returncode != 0 else None,
    }


# ── upstream (non-streaming) context, pulled from existing artifacts ───────

def gather_upstream_context(run_dir: Optional[Path], subject: Optional[str]) -> dict:
    ctx = {"note": "Properties of the render/motion stages, baked into the mp4 before "
                    "streaming ever runs -- included for a complete report, not measured "
                    "by this script."}
    if not run_dir or not subject:
        ctx["status"] = "skipped (pass --upstream-run-dir and --upstream-subject)"
        return ctx

    anim_log = run_dir / "logs" / f"anim_{subject}.log"
    if anim_log.exists():
        text = anim_log.read_text()
        m = re.search(r"STAGE_TIMING render_seconds=([\d.]+) n_frames=(\d+)", text)
        if m:
            secs, n = float(m.group(1)), int(m.group(2))
            ctx["render_throughput"] = {
                "n_frames": n, "render_seconds": secs,
                "render_fps": round(n / secs, 3) if secs else None,
                "source": str(anim_log),
            }
    ctx.setdefault("render_throughput",
                    f"STAGE_TIMING line not found in {anim_log} (either the log is missing, or -- as observed "
                    "on at least one existing run -- it was lost because anim.py's print() goes to a "
                    "block-buffered stdout when redirected to a file, and the ffmpeg subprocess spawned right "
                    "after writes to the same fd directly, ahead of anim.py's own buffered flush; add "
                    "flush=True to anim.py's STAGE_TIMING prints to fix)")

    ctx["peak_gpu_memory_during_render"] = ("not logged by anim.py -- needs an nvidia-smi/"
                                             "torch.cuda.max_memory_allocated() sampler added "
                                             "around its render loop; not a streaming concern")
    ctx["motion_realism_smplify_fit_error"] = ("not logged by MDM's sample/extract_smpl_params.py "
                                                "-- SMPLify3D's final residual would need to be "
                                                "printed there; unrelated to the streaming leg")
    ctx["smoothness_mean_jerk"] = ("computable from the motion npz (global_orient/body_pose/transl) "
                                    "via third-derivative finite differences, but not currently "
                                    "computed anywhere in the pipeline")

    subj_cfg_dir = REPO_ROOT / "output" / "zju_mocap_refine"
    model_dirs = list(subj_cfg_dir.glob(f"{subject}_*"))
    if model_dirs:
        model_dir = model_dirs[0]
        ply_matches = sorted(model_dir.glob("point_cloud/iteration_*/point_cloud.ply"))
        if ply_matches:
            ply = ply_matches[-1]
            header = ply.open("rb").read(2000)
            m = re.search(rb"element vertex (\d+)", header)
            ctx["model_footprint"] = {
                "gaussian_count": int(m.group(1)) if m else None,
                "point_cloud_ply_bytes": ply.stat().st_size,
            }
            mlp_matches = sorted(model_dir.glob("mlp_ckpt/iteration_*/ckpt.pth"))
            if mlp_matches:
                ctx["model_footprint"]["mlp_ckpt_bytes"] = mlp_matches[-1].stat().st_size
            chkpnt = sorted(model_dir.glob("chkpnt*.pth"))
            if chkpnt:
                ctx["model_footprint"]["chkpnt_bytes"] = chkpnt[-1].stat().st_size
            ctx["model_footprint"]["source"] = str(model_dir)
    return ctx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True, type=Path, help="Rendered clip to stream (e.g. final/<subject>/result.mp4)")
    ap.add_argument("--source-frames-dir", type=Path, default=None,
                     help="Original render frames (e.g. anim/<subject>/frames) for quality comparison; "
                          "if omitted, frames are re-extracted from --clip")
    ap.add_argument("--gstreamer-py", type=Path, default=DEFAULT_GSTREAMER_PY)
    ap.add_argument("--quality-py", type=Path, default=DEFAULT_QUALITY_PY)
    ap.add_argument("--base-port", type=int, default=8554)
    ap.add_argument("--out-dir", type=Path, default=Path("eval_runs") / f"gstream_eval_{datetime.now():%Y%m%d_%H%M%S}")
    ap.add_argument("--skip-quality", action="store_true", help="Skip the PSNR/SSIM/LPIPS pass (no GPU/torch needed)")
    ap.add_argument("--upstream-run-dir", type=Path, default=None)
    ap.add_argument("--upstream-subject", type=str, default=None)
    args = ap.parse_args()

    if not args.clip.exists():
        sys.exit(f"Clip not found: {args.clip}")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"clip": str(args.clip.resolve()), "started_at": datetime.now().isoformat()}

    # Source clip facts
    src = ffprobe_json(args.clip)
    src_fps = parse_fps(src["r_frame_rate"])
    src_frames = int(src.get("nb_frames") or 0)
    report["source"] = {"width": src["width"], "height": src["height"], "codec": src["codec_name"],
                         "fps": src_fps, "frame_count": src_frames, "duration_seconds": float(src["duration"])}
    print(f"Source: {src['width']}x{src['height']} {src['codec_name']} @ {src_fps}fps, "
          f"{src_frames} frames, {src['duration']}s")

    gpu = GpuMemSampler()
    gpu_baseline = gpu.baseline()
    report["gpu_baseline_mib"] = gpu_baseline

    # ── Pass A: startup + first-frame latency ───────────────────────────────
    port_a = find_free_port(args.base_port)
    mount = "/eval"
    t_spawn = time.perf_counter()
    server_a = spawn_server(args.gstreamer_py, args.clip, mount, port_a, out_dir / "server_a.log")
    startup_latency = wait_for_port(port_a, timeout=10.0)
    report["startup_latency_seconds"] = round(startup_latency, 3) if startup_latency is not None else None
    print(f"Server A up on port {port_a}: startup_latency={report['startup_latency_seconds']}s")

    if startup_latency is None:
        report["error"] = f"RTSP server never came up on port {port_a}; see server_a.log"
        kill_proc_group(server_a)
        (out_dir / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        sys.exit(1)

    proc_sampler_a = ProcSampler(server_a.pid)
    proc_sampler_a.start()
    gpu.start()
    url_a = f"rtsp://127.0.0.1:{port_a}{mount}"
    first_frame = measure_first_frame_latency(url_a, out_dir)
    proc_sampler_a.stop()
    kill_proc_group(server_a)
    report["first_frame"] = first_frame
    print(f"First-frame latency: {first_frame['first_frame_latency_seconds']}s "
          f"(success={first_frame['success']})")

    # ── Pass B: fresh server, full-clip capture -> throughput + quality ─────
    port_b = find_free_port(port_a + 1)
    server_b = spawn_server(args.gstreamer_py, args.clip, mount, port_b, out_dir / "server_b.log")
    startup_b = wait_for_port(port_b, timeout=10.0)
    if startup_b is None:
        report["error"] = f"RTSP server (pass B) never came up on port {port_b}; see server_b.log"
        kill_proc_group(server_b)
        gpu.stop()
        (out_dir / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        sys.exit(1)

    proc_sampler_b = ProcSampler(server_b.pid)
    proc_sampler_b.start()
    url_b = f"rtsp://127.0.0.1:{port_b}{mount}"
    streamed_frames_dir = out_dir / "streamed_frames"
    delivered = measure_delivered_stream(url_b, streamed_frames_dir)
    proc_sampler_b.stop()
    kill_proc_group(server_b)
    gpu.stop()

    dropped = max(0, src_frames - delivered["delivered_frame_count"])
    delivered_fps = (delivered["delivered_frame_count"] / delivered["capture_wall_seconds"]
                      if delivered["capture_wall_seconds"] else None)
    report["throughput"] = {
        **delivered,
        "source_frame_count": src_frames,
        "dropped_frames": dropped,
        "delivered_fps": round(delivered_fps, 3) if delivered_fps else None,
        "realtime_factor": round(delivered["capture_wall_seconds"] / report["source"]["duration_seconds"], 3)
                            if report["source"]["duration_seconds"] else None,
    }
    print(f"Delivered {delivered['delivered_frame_count']}/{src_frames} frames "
          f"in {delivered['capture_wall_seconds']}s ({report['throughput']['delivered_fps']} fps), "
          f"dropped={dropped}")

    all_gpu_samples = gpu.samples
    gpu_peak = max(all_gpu_samples) if all_gpu_samples else None
    report["gpu_memory"] = {
        "baseline_mib": gpu_baseline,
        "peak_mib": gpu_peak,
        "delta_mib": (gpu_peak - gpu_baseline) if (gpu_peak is not None and gpu_baseline is not None) else None,
        "n_samples": len(all_gpu_samples),
        "available": gpu.available,
    }

    for label, sampler in (("pass_a_first_frame", proc_sampler_a), ("pass_b_full_capture", proc_sampler_b)):
        if sampler.available and sampler.rss_samples:
            report.setdefault("server_process", {})[label] = {
                "peak_rss_mib": round(max(sampler.rss_samples) / (1024 * 1024), 1),
                "avg_cpu_percent": round(statistics.mean(sampler.cpu_samples), 1) if sampler.cpu_samples else None,
                "max_cpu_percent": round(max(sampler.cpu_samples), 1) if sampler.cpu_samples else None,
            }

    # ── Quality: recaptured stream vs original render frames ───────────────
    if args.skip_quality:
        report["quality"] = {"status": "skipped (--skip-quality)"}
    else:
        source_frames_dir = args.source_frames_dir
        if source_frames_dir is None:
            source_frames_dir = out_dir / "source_frames"
            source_frames_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["ffmpeg", "-i", str(args.clip), "-vsync", "0", "-loglevel", "error",
                            str(source_frames_dir / "%05d.png")], check=False)

        quality_json = out_dir / "quality.json"
        proc = subprocess.run(
            [str(args.quality_py), str(REPO_ROOT / "scripts" / "compare_stream_quality.py"),
             "--a", str(source_frames_dir), "--b", str(streamed_frames_dir), "--out", str(quality_json)],
            cwd=REPO_ROOT, capture_output=True, text=True,
        )
        if quality_json.exists():
            report["quality"] = json.loads(quality_json.read_text())
        else:
            report["quality"] = {"status": "failed", "stderr_tail": proc.stderr[-800:]}
        print("Quality:", json.dumps(report["quality"], indent=2))

    # ── Upstream (non-streaming) context ────────────────────────────────────
    report["upstream_context"] = gather_upstream_context(args.upstream_run_dir, args.upstream_subject)

    report["finished_at"] = datetime.now().isoformat()
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\nFull report: {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
