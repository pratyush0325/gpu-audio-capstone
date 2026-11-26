#!/usr/bin/env python3
"""Reproducible synthetic mono-PCM16 test audio; no external data required."""
import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/audio"))
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if not 1 <= args.count <= 10000:
        parser.error("count must be 1..10000")
    config = dict(count=args.count, seed=args.seed, sample_rate=16000,
                  samples_per_clip=16000)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["config"] != config or len(list(args.output.glob("*.wav"))) != args.count:
            parser.error("existing dataset differs; use a new directory")
        for item in manifest["clips"]:
            if hashlib.sha256((args.output / item["filename"]).read_bytes()).hexdigest() != item["sha256"]:
                parser.error("existing input was altered: " + item["filename"])
        print(f"Reused {args.count} verified synthetic WAVs")
        return
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output directory must be empty")
    args.output.mkdir(parents=True, exist_ok=True)
    clips = []
    for index in range(args.count):
        rng = random.Random(args.seed + index * 1009)
        kind = ("tone", "dual", "chirp", "noise")[index % 4]
        f0 = rng.randint(16, 760) * 16000 / 2048
        f1 = rng.randint(16, 760) * 16000 / 2048
        while abs(f1 - f0) < 150:
            f1 = rng.randint(16, 760) * 16000 / 2048
        if kind == "chirp":
            f0, f1 = rng.uniform(200, 700), rng.uniform(2200, 6200)
        phase = rng.uniform(0, 2 * math.pi)
        samples = array.array("h")
        for sample in range(16000):
            time = sample / 16000
            if kind == "tone":
                value = 0.55 * math.sin(2 * math.pi * f0 * time + phase)
            elif kind == "dual":
                value = (0.52 * math.sin(2 * math.pi * f0 * time + phase) +
                         0.22 * math.sin(2 * math.pi * f1 * time))
            elif kind == "chirp":
                value = 0.55 * math.sin(2 * math.pi * (f0 * time +
                                                     0.5 * (f1 - f0) * time * time))
            else:
                value = rng.gauss(0, 0.18)
            if kind != "noise":
                value += rng.gauss(0, 0.015)
            samples.append(max(-32768, min(32767, round(value * 32767))))
        if sys.byteorder != "little":
            samples.byteswap()
        filename = f"clip_{index:04d}_{kind}.wav"
        path = args.output / filename
        with wave.open(str(path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(samples.tobytes())
        clips.append(dict(filename=filename, kind=kind, f0_hz=f0, f1_hz=f1,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    manifest = dict(dataset="Synthetic tones, dual tones, chirps and noise",
                    license="MIT", config=config, clips=clips)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Generated {args.count} one-second 16-kHz WAVs in {args.output}")


if __name__ == "__main__":
    main()
