#
# Stitches rendered test-view frames (and optionally ground truth) into an mp4.
#
import os
import shutil
import subprocess
from argparse import ArgumentParser

FFMPEG = "/usr/bin/ffmpeg" if os.path.exists("/usr/bin/ffmpeg") else shutil.which("ffmpeg")


def make_video(model_path, iteration, fps, mode):
    test_dir = os.path.join(model_path, "test", f"ours_{iteration}")
    renders_dir = os.path.join(test_dir, "renders")
    gt_dir = os.path.join(test_dir, "gt")

    if not os.path.isdir(renders_dir):
        raise FileNotFoundError(f"renders dir not found: {renders_dir}")

    out_path = os.path.join(test_dir, f"video_{mode}.mp4")

    cmd = [FFMPEG, "-y", "-framerate", str(fps), "-i", os.path.join(renders_dir, "%05d.png")]

    if mode == "renders":
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", out_path]
    elif mode == "gt":
        cmd = [FFMPEG, "-y", "-framerate", str(fps), "-i", os.path.join(gt_dir, "%05d.png"),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", out_path]
    elif mode == "sidebyside":
        if not os.path.isdir(gt_dir):
            raise FileNotFoundError(f"gt dir not found: {gt_dir}")
        cmd += ["-framerate", str(fps), "-i", os.path.join(gt_dir, "%05d.png"),
                "-filter_complex", "hstack",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", out_path]
    else:
        raise ValueError(f"unknown mode: {mode}")

    subprocess.run(cmd, check=True)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Stitch rendered test frames into an mp4")
    parser.add_argument("--model_path", "-m", required=True, type=str)
    parser.add_argument("--iteration", type=int, default=1200)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--mode", choices=["renders", "gt", "sidebyside"], default="sidebyside")
    args = parser.parse_args()

    make_video(args.model_path, args.iteration, args.fps, args.mode)
