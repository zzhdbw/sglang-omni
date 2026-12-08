#!/usr/bin/env python3
"""Stream mono 16 kHz PCM16 to sglang-omni diarization and save final segments."""

import argparse
import asyncio
import json
import wave

import websockets


async def run(args: argparse.Namespace) -> None:
    with wave.open(args.wav, "rb") as source:
        if (source.getnchannels(), source.getframerate(), source.getsampwidth()) != (1, 16000, 2):
            raise SystemExit("WAV must be mono 16 kHz PCM16")
        pcm = source.readframes(source.getnframes())

    final_segments = []
    async with websockets.connect(args.url, max_size=4 * 1024 * 1024) as websocket:
        await websocket.recv()  # session.ready
        for start in range(0, len(pcm), 32000):
            await websocket.send(pcm[start:start + 32000])
            while True:
                event = json.loads(await websocket.recv())
                if event["type"] == "diarization.update":
                    final_segments = event.get("segments", final_segments)
                elif event["type"] == "audio.ack":
                    break
                elif event["type"] == "error":
                    raise RuntimeError(event)
        await websocket.send(json.dumps({"type": "audio.end"}))
        while True:
            event = json.loads(await websocket.recv())
            if event["type"] == "diarization.update":
                final_segments = event.get("segments", final_segments)
            elif event["type"] == "diarization.done":
                break
            elif event["type"] == "error":
                raise RuntimeError(event)

    with open(args.out, "w", encoding="utf-8") as target:
        json.dump(final_segments, target, ensure_ascii=False, indent=2)
    print(f"{args.wav}: {len(final_segments)} segments, {len({s['speaker'] for s in final_segments})} speakers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wav")
    parser.add_argument("out")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/v1/audio/diarizations/stream")
    asyncio.run(run(parser.parse_args()))
