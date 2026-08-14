#!/usr/bin/env bash
# ============================================================================
#  text_to_gauhuman.sh
#
#  Full pipeline: Text prompt (or speech) → Whisper STT → Ollama prompt
#                 normalization → MDM motion → GauHuman avatar render → Video
#
#  Usage:
#    ./text_to_gauhuman.sh "<prompt-or-audio-file>" [subject] [out_dir] [extra args...]
#
#  Arguments:
#    prompt      Text prompt for motion generation, OR a path to an audio file
#                (.wav/.mp3/.m4a/.ogg/.webm) to transcribe with Whisper
#    subject     GauHuman avatar: my_377 | my_386 | my_387 | my_392 | my_393 | my_394
#                (default: my_377)
#    out_dir     Output directory (default: ./output_text2gauhuman)
#
#  Extra args are forwarded to run_text2gauhuman.py, e.g.:
#    --orbit --white_background --ground 0.0 --seed 42
#    --refine-prompt --whisper-model small --no-normalize
#    --speech-input            (record from local mic instead of prompt)
#    --browser-input           (record from a remote browser)
#    --stream                  (go live over RTSP as soon as the mp4 is ready --
#                                full pipeline in one command, no separate
#                                stream_rtsp.py step needed; an ffplay window
#                                pops up automatically once it's live. also
#                                accepts --stream_port, --stream_no_loop,
#                                --stream_no_player to skip the auto viewer)
#
#  Examples:
#    ./text_to_gauhuman.sh "a person jumps"
#    ./text_to_gauhuman.sh "show me someone dancing"        # Ollama normalizes it
#    ./text_to_gauhuman.sh speech.wav my_386 ./out          # Whisper transcribes it
#    ./text_to_gauhuman.sh "a person walks in a circle" my_386 ./out --orbit
#    ./text_to_gauhuman.sh "a person jumps" my_377 ./out --stream   # render + go live
# ============================================================================
set -euo pipefail

GAUHUMAN_PYTHON="/home/sigma/anaconda3/envs/gauhuman/bin/python"
GAUHUMAN_REPO="/home/sigma/GauHuman"

PROMPT="${1:-}"
SUBJECT="${2:-my_377}"
OUT_DIR="${3:-./output_text2gauhuman}"
shift 3 2>/dev/null || shift $# 2>/dev/null || true

if [[ -z "$PROMPT" ]]; then
    echo "Usage: $0 \"<prompt-or-audio-file>\" [subject] [out_dir] [extra args...]"
    echo "  subject : my_377 | my_386 | my_387 | my_392 | my_393 | my_394 (default: my_377)"
    echo "  out_dir : output directory (default: ./output_text2gauhuman)"
    exit 1
fi

# If the first argument is an existing audio file, use Whisper STT
INPUT_ARGS=(--prompt "$PROMPT")
if [[ -f "$PROMPT" && "$PROMPT" =~ \.(wav|mp3|m4a|ogg|webm|flac)$ ]]; then
    INPUT_ARGS=(--audio-file "$(realpath "$PROMPT")")
fi

echo ""
echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║          MDM + GauHuman  →  3D Human Animation Pipeline              ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"
echo "  Input    : $PROMPT"
echo "  Subject  : $SUBJECT"
echo "  Out dir  : $OUT_DIR"
echo "  Extra    : $*"
echo ""

"$GAUHUMAN_PYTHON" "$GAUHUMAN_REPO/scripts/run_text2gauhuman.py" \
    "${INPUT_ARGS[@]}"     \
    --subject  "$SUBJECT"  \
    --out_root "$OUT_DIR"  \
    "$@"
