# Verification and provenance

## Actual CUDA execution

The recorded batch sweep is `artifacts/run_20261125T185344Z_63661/`.
Each configuration processed 256 distinct one-second PCM16 clips, yielding
3,584 unique frames. Batch capacities were 1, 4, 16 and 64, with three validated
GPU timing trials per batch. Repeats are not counted as additional unique data.
The device was an NVIDIA GeForce RTX 3070 Laptop GPU; the isolated toolchain
was CUDA 13.5.37 with cuFFT 12.5.0. Driver and compiler details are in
`environment.txt`. System drivers were not modified for this project.

All four configurations passed the independent double-precision CPU FFT
comparison for spectral-bin powers, peak bins, centroids and high-frequency
fractions. At batch 16, maximum normalized power error was 5.85715090502e-07,
maximum centroid error was 0.00146484375 Hz and peak-bin differences were zero.
All 1,792 tone/dual-tone frames per configuration were within one known bin.
`frames.csv` retains total-power descriptors; these are not a separately
calibrated power-density or sound-level measurement.

Additional GPU checks covered silence, known tones, FFT size 1024 and a partial
final batch. A truncated WAV was rejected. The CPU test executable checks
small FFTs against an independent direct DFT, plus framing, a known 1-kHz tone
and silence. These are correctness checks, not performance measurements.

## Final source and original benchmark source

The final source passes clang-format 23.1.5 with `.clang-format` set to Google.
It was rebuilt with NVCC and passed the CPU tests. A separate real-GPU run in
`artifacts/final_source_check/` processed five clips as batches of three and
two, with FFT size 1024, hop 512 and two validated trials per batch. All 150
unique frames passed; 90/90 known-tone frames were within one bin. Its command,
console output, outputs and source hashes are retained.

The benchmark measurements were recorded before the final formatting pass.
The exact original 11-file snapshot is retained under the sweep directory's
`executed_source/`. Every snapshot file matches its original SHA-256 in each
`batch_*/source_manifest.json`. Applying the same Google formatter to each
original C++/CUDA file reproduces the final source exactly. Original source
hashes were preserved; they were not relabeled as hashes of the formatted code.
The snapshot README is the report-time version. Its subsequent corrections and
publication guidance do not change the measured experiment.

`PACKAGE_SHA256.json` lists final packaged files except itself. It is a file
integrity inventory, not proof that every documentation file existed at the
original run time. Generated inputs are reproducible from the fixed seed;
input hashes and representative WAVs are included. The full dataset and local
CUDA SDK are excluded from the package.

## Presentation checks

The recorded presentation is within the required 5–10 minute range. The final
video is 2560×1440 at 30 fps, with AAC audio, a default English subtitle track
and eight chapters. All preview contact sheets and final frames with subtitles
were inspected. All eight exported slide pages were inspected. Charts and
spectrograms use the retained real GPU measurements.

Narration is synthetic offline speech. Audio presence, duration, encoding and
levels were checked programmatically; pronunciation was not reviewed by ear.
The presentation demonstrates recorded results and labels its terminal excerpt
as recorded output. Public hosting and the student's personal review/work are
submission steps, not claims made by this verification.
