#!/usr/bin/env python3
"""Proof script: the official OpenAI Python client against a real fLLM server.

Start the server first (see docs/audio.md), then:

    FLLM_RT_URL=http://127.0.0.1:8000 FLLM_RT_MODEL=<model> \
    FLLM_RT_API_KEY=<key-if-any> python3 scripts/test_realtime_official_client.py

Covers, with the stock `openai` package (no fakes on the client side):
- text session (two turns, history kept by the server),
- a tool definition round-trip (the tiny test model may not call it; the
  session must still accept tools and answer),
- cancel (response.cancel ends the turn as `cancelled`),
- two sessions at once (independent conversations),
- every server event validates against the client's pydantic union.

Audio out is only exercised when the server has a voice registered; the
script reports that separately and never fails for its absence.
"""
import asyncio
import os
import sys

from openai import AsyncOpenAI
from openai.types.realtime.realtime_server_event import RealtimeServerEvent
from pydantic import TypeAdapter

ADAPTER = TypeAdapter(RealtimeServerEvent)
BASE = os.environ.get("FLLM_RT_URL", "http://127.0.0.1:8000/v1").rstrip("/")
if not BASE.endswith("/v1"):
    BASE += "/v1"
MODEL = os.environ.get("FLLM_RT_MODEL", "")
API_KEY = os.environ.get("FLLM_RT_API_KEY", "fllm-test")
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


async def collect(conn, wanted: str, timeout: float = 60.0) -> list:
    seen = []
    async def _run():
        async for event in conn:
            ADAPTER.validate_python(event.model_dump())
            seen.append(event)
            if event.type == wanted:
                return seen
        raise AssertionError(f"connection ended before {wanted}")
    try:
        return await asyncio.wait_for(_run(), timeout)
    except asyncio.TimeoutError:
        kinds = [e.type for e in seen]
        raise AssertionError(f"timed out waiting for {wanted}; saw {kinds}") from None


async def text_turn(conn, item_id: str, text: str) -> tuple[str, str]:
    await conn.conversation.item.create(
        item={"id": item_id, "type": "message", "role": "user",
              "content": [{"type": "input_text", "text": text}]}
    )
    await conn.response.create()
    events = await collect(conn, "response.done")
    answer = "".join(
        e.delta for e in events if e.type == "response.output_text.delta"
    )
    status = events[-1].response.status or ""
    return answer, status


async def main() -> int:
    client = AsyncOpenAI(base_url=BASE, api_key=API_KEY)
    models = [m.id for m in (await client.models.list()).data]
    model = MODEL or (models[0] if models else "")
    check("server lists a model", bool(model), f"models={models}")
    if not model:
        return 1

    # --- session 1: text turns + tools accepted + cancel -------------------
    async with client.realtime.connect(model=model) as conn:
        await conn.session.update(session={
            "type": "realtime",
            "model": model,
            "output_modalities": ["text"],
            "max_output_tokens": 64,
            "instructions": "Answer in at most five words.",
            "tools": [{
                "type": "function",
                "name": "weather",
                "description": "Current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }],
        })
        updated_events = await collect(conn, "session.updated")
        check("session.updated validates", updated_events[-1].type == "session.updated", updated_events[-1].type)

        answer1, status1 = await text_turn(conn, "u1", "Say hello.")
        check("first text turn answers", bool(answer1) and status1 == "completed",
              f"status={status1} answer={answer1[:40]!r}")

        await conn.conversation.item.create(
            item={"id": "u2", "type": "message", "role": "user",
                  "content": [{"type": "input_text", "text": "Say goodbye."}]}
        )
        await conn.response.create()
        created = await collect(conn, "response.created")
        check("response.created validates", bool(created))
        await conn.response.cancel()
        events = await collect(conn, "response.done")
        status = events[-1].response.status or ""
        check("cancel ends as cancelled (or completed if it raced)",
              status in ("cancelled", "completed"), f"status={status}")

    # --- two sessions at once ----------------------------------------------
    async def one_turn(tag: str) -> str:
        async with client.realtime.connect(model=model) as conn:
            await conn.session.update(session={
                "type": "realtime", "model": model,
                "output_modalities": ["text"], "max_output_tokens": 32,
                "instructions": f"You are session {tag}. Answer with your tag only.",
            })
            answer, status = await text_turn(conn, f"u-{tag}", f"What is your tag, {tag}?")
            assert status == "completed", status
            return answer
    ans = await asyncio.gather(one_turn("alpha"), one_turn("beta"))
    check("two sessions at once both answer", all(ans), f"{ans!r}")

    # --- audio requested without a voice: clean error, no crash ------------
    async with client.realtime.connect(model=model) as conn:
        await conn.session.update(session={
            "type": "realtime", "model": model,
            "output_modalities": ["audio"], "max_output_tokens": 32,
        })
        await conn.conversation.item.create(
            item={"id": "a1", "type": "message", "role": "user",
                  "content": [{"type": "input_text", "text": "Say hello."}]}
        )
        await conn.response.create()
        try:
            events = await collect(conn, "response.done", timeout=60.0)
            kinds = [e.type for e in events]
            if "response.output_audio.delta" in kinds:
                check("audio session speaks (voice registered)", True, "audio deltas received")
            elif "error" in kinds:
                msg = next(e.error.message for e in events if e.type == "error")
                check("audio without voice -> clear error event", "voice" in msg.lower() or "tts" in msg.lower(), msg[:80])
            else:
                check("audio session follows protocol", False, f"kinds={kinds}")
        except AssertionError as exc:
            check("audio session follows protocol", False, str(exc)[:120])

    print()
    if FAILURES:
        print(f"FAILED: {FAILURES}")
        return 1
    print("all official-client checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
