#!/usr/bin/env python3
"""Validate fllm-audio Realtime server events against the official OpenAI
client library models (`openai` 3.76.1, `openai/types/realtime`).

Usage (from the repository root, with the unpacked client library on
PYTHONPATH, e.g. PYTHONPATH=/path/to/oa):

    PYTHONPATH=<oa-parent> python3 scripts/verify_realtime_events.py [samples.jsonl]

Samples default to `rust/audio/tests/fixtures/realtime_event_samples.jsonl`
(produced by `cargo run -p fllm-audio --example realtime_event_samples`).
Every line must parse as the discriminated `RealtimeServerEvent` union.
Exit code is non-zero on the first invalid event.
"""
import json
import sys
from pathlib import Path

from openai.types.realtime.realtime_server_event import RealtimeServerEvent
from pydantic import TypeAdapter

ROOT = Path(__file__).resolve().parent.parent
samples_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    ROOT / "rust/audio/tests/fixtures/realtime_event_samples.jsonl"
)

adapter = TypeAdapter(RealtimeServerEvent)
seen = set()
count = 0
for lineno, line in enumerate(samples_path.read_text().splitlines(), 1):
    line = line.strip()
    if not line:
        continue
    obj = json.loads(line)
    try:
        adapter.validate_python(obj)
    except Exception as e:
        print(f"INVALID line {lineno} ({obj.get('type')}): {e}")
        sys.exit(1)
    seen.add(obj.get("type"))
    count += 1

print(f"validated {count} events, kinds: {', '.join(sorted(seen))}")
required = {
    "error",
    "input_audio_buffer.cleared",
    "input_audio_buffer.committed",
    "input_audio_buffer.speech_started",
    "input_audio_buffer.speech_stopped",
    "session.created",
    "session.updated",
    "conversation.item.added",
    "conversation.item.deleted",
    "conversation.item.input_audio_transcription.completed",
    "conversation.item.truncated",
    "response.created",
    "response.done",
    "response.content_part.added",
    "response.content_part.done",
    "response.function_call_arguments.delta",
    "response.function_call_arguments.done",
    "response.output_audio.delta",
    "response.output_audio.done",
    "response.output_audio_transcript.delta",
    "response.output_item.added",
    "response.output_item.done",
    "response.output_text.delta",
}
missing = required - seen
if missing:
    print(f"MISSING kinds: {', '.join(sorted(missing))}")
    sys.exit(1)
print("all required kinds present and valid")
