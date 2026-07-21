#!/usr/bin/env python3
"""
Resolve a pipeline request into a final MDM prompt (Whisper STT + Ollama
normalization). Run under the gauhuman env, which has openai-whisper + ollama.

Prints the resolved prompt as the LAST line of stdout.

Usage:
  python scripts/resolve_prompt_cli.py --json '{"prompt": "show me someone dancing"}'
  python scripts/resolve_prompt_cli.py --json '{"audio": "/path/speech.wav"}'
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from speech_io import transcribe, normalize_prompt, refine_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True, help="Request JSON")
    args = parser.parse_args()

    request = json.loads(args.json)

    if request.get("audio"):
        audio_path = Path(request["audio"])
        if not audio_path.exists():
            print(f"audio file not found: {audio_path}", file=sys.stderr)
            sys.exit(1)
        prompt = transcribe(audio_path, model_size=request.get("whisper_model", "base"))
    else:
        prompt = request.get("prompt", "")
    if not prompt:
        print("request needs 'prompt' or 'audio'", file=sys.stderr)
        sys.exit(1)

    if not request.get("no_normalize", False):
        prompt = normalize_prompt(prompt, model=request.get("ollama_model", "llama3.2"))
        if request.get("refine_prompt", False):
            prompt = refine_prompt(prompt, model=request.get("ollama_model", "llama3.2"))

    print(prompt)


if __name__ == "__main__":
    main()
