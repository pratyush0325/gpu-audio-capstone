#!/usr/bin/env python3
"""Create spectral images, provenance manifests and a measured HTML report."""
import argparse
import base64
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import shutil
import struct
import zlib


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def spectrogram(path, frames, bins, width=560, height=320):
    data = path.read_bytes()
    if len(data) != frames * bins * 4:
        raise ValueError("Spectrum dimensions mismatch")
    power = struct.unpack("<" + "f" * (frames * bins), data)
    palette = ((20, 18, 58), (42, 76, 132), (34, 140, 142),
               (125, 198, 83), (250, 230, 55))
    pixels = bytearray()
    for y in range(height):
        low = int((height - 1 - y) * bins / height)
        high = max(low + 1, int((height - y) * bins / height))
        for x in range(width):
            frame = min(frames - 1, x * frames // width)
            value = max(power[frame * bins + bin_index]
                        for bin_index in range(low, min(bins, high)))
            level = max(0, min(1, (10 * math.log10(max(value, 1e-12)) + 80) / 68))
            scaled = level * 4
            stop = min(3, int(scaled))
            fraction = scaled - stop
            pixels.extend(round(a * (1 - fraction) + b * fraction)
                          for a, b in zip(palette[stop], palette[stop + 1]))
    def chunk(kind, content):
        return (struct.pack(">I", len(content)) + kind + content +
                struct.pack(">I", zlib.crc32(kind + content) & 0xffffffff))
    raster = b"".join(b"\0" + pixels[y * width * 3:(y + 1) * width * 3]
                      for y in range(height))
    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raster)) + chunk(b"IEND", b""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    summary = json.loads((run / "summary.json").read_text())
    clips, frames, batches = (rows(run / name) for name in
                              ("clips.csv", "frames.csv", "batches.csv"))
    if (summary["status"] != "passed" or summary["backend"] != "CUDA+cuFFT" or
            len(clips) != summary["clips"] or len(frames) != summary["frames"] or
            len({row["filename"] for row in clips}) != len(clips) or
            len(batches) != summary["batches"] or
            sum(int(row["frames"]) for row in batches) != len(frames)):
        raise SystemExit("Invalid or incomplete CUDA evidence")
    manifest = json.loads((args.input / "manifest.json").read_text())
    truth = {item["filename"]: item for item in manifest["clips"]}
    with (run / "input_manifest.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("filename", "bytes", "sha256", "kind", "f0_hz", "f1_hz"))
        for clip in clips:
            filename = clip["filename"]
            if Path(filename).name != filename:
                raise SystemExit("Invalid basename")
            data = (args.input / filename).read_bytes()
            item = truth[filename]
            digest = hashlib.sha256(data).hexdigest()
            if digest != item["sha256"]:
                raise SystemExit("Dataset changed: " + filename)
            writer.writerow((filename, len(data), digest, item["kind"],
                             item["f0_hz"], item["f1_hz"]))
    tone_frames = [row for row in frames if truth[row["filename"]]["kind"] in ("tone", "dual")]
    bin_hz = summary["sample_rate"] / summary["fft_size"]
    detected = sum(abs(float(row["peak_hz"]) - truth[row["filename"]]["f0_hz"]) <= bin_hz
                   for row in tone_frames)
    ground_truth = dict(tone_frames=len(tone_frames), within_one_bin=detected,
                        bin_width_hz=bin_hz)
    (run / "ground_truth.json").write_text(json.dumps(ground_truth, indent=2) + "\n")
    panels = []
    per_clip = 1 + (summary["samples_per_clip"] - summary["fft_size"]) // summary["hop"]
    for clip in clips:
        index = int(clip["sample_index"])
        if index < 0:
            continue
        png = spectrogram(run / "samples" / f"{index}_power.f32",
                          per_clip, summary["fft_size"] // 2 + 1)
        (run / "samples" / f"{index}_spectrogram.png").write_bytes(png)
        shutil.copy2(args.input / clip["filename"], run / "samples" / f"{index}_input.wav")
        encoded = base64.b64encode(png).decode("ascii")
        panels.append(f'<section><h2>{html.escape(clip["filename"])}</h2>'
                      f'<p>Time →; frequency: 0–{summary["sample_rate"] / 2:g} Hz (bottom to top). '
                      'Color: −80 to −12 dB, relative to unit normalized FFT power.</p>'
                      f'<img alt="Measured CUDA spectrogram" src="data:image/png;base64,{encoded}">'
                      f'<p>Mean peak: {float(clip["mean_peak_hz"]):.2f} Hz; '
                      f'centroid: {float(clip["mean_centroid_hz"]):.2f} Hz.</p></section>')
    compute_ms = sum(summary[name] for name in ("window_ms", "fft_ms", "power_ms", "reduce_ms"))
    transfer_ms = summary["upload_ms"] + summary["download_ms"]
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>GPU audio capstone evidence</title>
<style>body{{background:#0c1524;color:#eaf0fa;font:17px system-ui;max-width:1100px;margin:40px auto;padding:0 24px}}
section,.summary{{background:#16243a;padding:24px;border-radius:16px;margin:24px 0}}img{{width:100%;max-width:840px}}
h1{{color:#55d9cd}}a{{color:#79c8ff}}</style><h1>GPU audio-spectrum analysis</h1><div class="summary">
<p><strong>{summary['clips']} unique clips, {summary['frames']} unique FFT frames, {summary['repeats']} timed trials per batch.</strong></p>
<p>GPU: {html.escape(summary['device'])}; cuFFT library version integer: {summary['cufft_version']}.</p>
<p>FFT size {summary['fft_size']}; hop {summary['hop']}; resolution {bin_hz:.4f} Hz.</p>
<p>Max normalized power error: {summary['max_relative_power_error']:.3g}; centroid error: {summary['max_centroid_error_hz']:.4g} Hz;
peak error: {summary['max_peak_error_bins']} bins. Every timed trial passed the documented CPU tolerances.</p>
<p>Ground-truth tones: {detected}/{len(tone_frames)} frames detected within one frequency bin.</p>
<p>Mean-trial compute total: {compute_ms:.3f} ms; transfers: {transfer_ms:.3f} ms; CPU double-precision reference: {summary['cpu_reference_ms']:.3f} ms.</p>
<p>Loop wall time: {summary['loop_wall_ms']:.3f} ms; includes all trials, CPU checks and file I/O, excludes plan/setup. Timing scopes and precisions differ.</p>
<p>Data are synthetic test signals, not recorded speech or a validated clinical/music classification dataset.</p></div>
{''.join(panels)}</html>'''
    (run / "gallery.html").write_text(page)
    project = Path(__file__).resolve().parents[1]
    records = []
    for path in sorted(project.rglob("*")):
        rel = path.relative_to(project)
        if path.is_file() and "__pycache__" not in rel.parts and (
                rel.parts[0] in ("src", "tools", "tests") or
                rel.as_posix() in ("Makefile", "run.sh", "README.md")):
            records.append(dict(path=rel.as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (run / "source_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Report: {run / 'gallery.html'}; ground-truth tones {detected}/{len(tone_frames)} within one bin")


if __name__ == "__main__":
    main()
