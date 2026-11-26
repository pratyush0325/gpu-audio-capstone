#!/usr/bin/env python3
"""Compare batch sizes with fixed input audio and FFT parameters."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/audio"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for batch in (1, 4, 16, 64):
        run = args.output / f"batch_{batch}"
        run.mkdir()
        command = ["./build/audio_analyzer", "--input", str(args.input), "--output", str(run),
                   "--fft-size", "2048", "--hop", "1024", "--batch", str(batch),
                   "--repeats", "3", "--samples", "8" if batch == 16 else "2"]
        begin = time.perf_counter()
        with (run / "console.log").open("w") as stream:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                stream.write(line)
                print(line, end="", flush=True)
            if process.wait() != 0:
                raise SystemExit("CUDA run failed; inspect " + str(run / "console.log"))
        process_ms = (time.perf_counter() - begin) * 1000
        subprocess.run([sys.executable, "tools/report.py", "--run", str(run),
                        "--input", str(args.input)], check=True)
        summary = json.loads((run / "summary.json").read_text())
        compute = sum(summary[key] for key in ("window_ms", "fft_ms", "power_ms", "reduce_ms"))
        records.append(dict(batch=batch, clips=summary["clips"], frames=summary["frames"],
                            compute_ms=compute, transfer_ms=summary["upload_ms"] + summary["download_ms"],
                            cpu_reference_ms=summary["cpu_reference_ms"],
                            loop_wall_ms=summary["loop_wall_ms"], process_wall_ms=process_ms,
                            max_relative_power_error=summary["max_relative_power_error"]))
    with (args.output / "benchmark.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print("Batch sweep complete:", args.output / "benchmark.csv")


if __name__ == "__main__":
    main()
