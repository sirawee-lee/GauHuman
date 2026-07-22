#!/usr/bin/env python3
"""
Serve a rendered GauHuman clip (e.g. final/<subject>/result.mp4) as a live
RTSP stream, instead of just leaving it as a file on disk.

The source mp4 is already H.264-encoded (anim.py -> ffmpeg/libx264), so this
just demuxes + repackages it for RTSP -- no re-encoding, no GPU work.

Run (dedicated env with modern GStreamer + gst-rtsp-server):
  /home/sigma/anaconda3/envs/gstreamer/bin/python scripts/stream_rtsp.py \
      output_benchmark_manual/manual/20260715_231123_a_person_jumping/final/my_377/result.mp4 \
      --mount /my_377

Then connect any RTSP client to the printed URL, e.g.:
  ffplay rtsp://127.0.0.1:8554/my_377
"""

import argparse
import sys
from pathlib import Path

import gi
gi.require_version('Gst', '1.0')
gi.require_version('GstRtspServer', '1.0')
from gi.repository import GLib, Gst, GstRtspServer


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path, help="Path to an H.264 mp4 (e.g. final/<subject>/result.mp4)")
    parser.add_argument("--mount", default="/stream", help="RTSP mount point path (default: /stream)")
    parser.add_argument("--port", default="8554", help="RTSP server port (default: 8554)")
    parser.add_argument("--loop", action="store_true",
                        help="Seek the underlying media back to 0 on EOS instead of tearing it down. "
                             "Note: most RTSP clients (ffmpeg, GStreamer's rtspsrc) read the announced "
                             "clip duration from the SDP and end their own playback there regardless, "
                             "so a single continuously-connected viewer will NOT see a seamless loop. "
                             "What --loop does guarantee: the server stays up and a fresh connection "
                             "at any time (e.g. hitting Play again) always replays the clip from the start.")
    args = parser.parse_args()

    if not args.file.exists():
        print(f"File not found: {args.file}", file=sys.stderr)
        sys.exit(1)

    Gst.init(None)

    server = GstRtspServer.RTSPServer()
    server.set_service(args.port)

    launch = (
        f'filesrc location="{args.file.resolve()}" ! qtdemux ! h264parse ! '
        'rtph264pay name=pay0 pt=96 config-interval=1'
    )
    factory = GstRtspServer.RTSPMediaFactory()
    factory.set_launch(launch)
    factory.set_shared(True)          # multiple clients can watch the same stream
    if args.loop:
        factory.set_eos_shutdown(False)
        factory.connect('media-configure', _on_media_configure)

    mounts = server.get_mount_points()
    mounts.add_factory(args.mount, factory)

    if server.attach(None) == 0:
        print(f"Failed to bind RTSP server on port {args.port}", file=sys.stderr)
        sys.exit(1)

    print(f"Serving: {args.file}")
    print(f"Connect with: ffplay rtsp://127.0.0.1:{args.port}{args.mount}")
    print("Press Ctrl-C to stop")

    GLib.MainLoop().run()


def _on_media_configure(factory, media):
    pipeline = media.get_element()
    pipeline.set_property('message-forward', True)
    bus = pipeline.get_bus()
    bus.add_signal_watch()

    def on_eos(bus, message):
        pipeline.seek_simple(Gst.Format.TIME, Gst.SeekFlags.FLUSH, 0)

    bus.connect('message::eos', on_eos)


if __name__ == '__main__':
    main()
