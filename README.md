# GPU audio-spectrum analysis — specialization capstone

A separate GPU signal-processing project using custom CUDA kernels and NVIDIA
cuFFT to analyze batches of mono audio. It computes overlapping Hann-windowed
spectra, dominant frequency, spectral centroid, positive-frequency power and
high-frequency power fraction. It does not perform speech or music recognition.

The included **real RTX 3070 Laptop GPU run** processed 256 synthetic one-second
16-kHz WAV clips: 3,584 unique FFT frames per configuration. Four configurations
vary batch capacity while holding audio and FFT settings fixed. Every timed
GPU trial passed an independent CPU reference comparison. All 1,792 steady/dual-tone frames were detected within one frequency bin.

## Build and run

Requirements: Linux, a compatible NVIDIA GPU/driver, CUDA with cuFFT development
headers/libraries, a compatible C++17 compiler, GNU Make and Python 3.6+. Project
Python tools use the standard library. No online dataset, NumPy or audio device
is required. The prepared presentation is already recorded; animation tooling
is not needed to compile or run the project.

```bash
make test
bash run.sh
```

`run.sh` finds NVCC, configures the CUDA library path, builds, generates/verifies
256 audio files, then runs the batch-size experiment and creates galleries.
It preserves previous results by using a fresh timestamped directory. Runtime
failures stop the job; there is no CPU fallback masquerading as GPU execution.
For a nonstandard toolkit, select its real executable with the `NVCC`
environment variable and toolkit directory with `CUDA_ROOT`.

Direct executable example:

```bash
./build/audio_analyzer --input data/audio --output artifacts/custom \
  --fft-size 2048 --hop 1024 --batch 16 --repeats 3 --samples 8
```

| Option | Meaning | Default |
| --- | --- | --- |
| `--input` | Directory of equal-length mono PCM16 WAVs | `data/audio` |
| `--output` | New output directory | `artifacts/manual` |
| `--fft-size` | Power of two, 64–8192 | 2048 |
| `--hop` | Positive frame step, at most FFT size | 1024 |
| `--batch` | Clips per batch, 1–128 | 16 |
| `--repeats` | Validated GPU trials per batch, 1–20 | 3 |
| `--samples` | First 1–32 raw spectra to retain | 8 |
| `--limit` | Optional maximum clips | All |

The dataset generator creates a balanced set of tones, dual tones, rising
chirps and broadband noise, with deterministic seeds and SHA-256 hashes. The
signals are deliberately synthetic and contain no speech or personal recordings.
The input reader supports RIFF/WAVE mono PCM16, 8–96 kHz, with equal rate and
length across the selected clips. No resampling or channel mixing is implicit.

## Algorithms and GPU use

1. A CUDA gather/window kernel maps each frame/sample to its source clip and
   multiplies it by a Hann weight.
2. A cached batched cuFFT R2C plan transforms the framed signals. A real signal
   needs N/2+1 nonnegative-frequency bins.
3. A CUDA kernel computes normalized power `(real² + imag²)/N²`.
4. One CUDA block per frame reduces bins into features. Ties favor the lower
   bin; silence produces a zero peak. DC is excluded from the feature sums.

The centroid is the power-weighted mean frequency over bins above DC. The
high-frequency fraction is the proportion of that positive-frequency power at
or above 4 kHz. This is a defined descriptor, not a validated classifier.

At 16 kHz, N=2048 spans 128 ms, the 1024-sample hop is 64 ms, and bin spacing is
7.8125 Hz. A 16,000-sample clip yields 14 complete frames. Incomplete final
frames are discarded, so the last 640 input samples are not part of a complete
analysis window. `frames.csv` timestamps identify frame starts.

Pinned host staging and reusable device buffers bound memory use and support
asynchronous copies. All stages execute in one ordered stream; transfers are
not overlapped with compute in this version. Plans are cached by actual batch
frame count, including partial final batches.

## Correctness and tests

The C++ reference uses a separately implemented double-precision radix-2 FFT.
Its small transforms are checked against an independent direct DFT. Known-tone
and silence fixtures test features. Real GPU edge-case checks also passed for
five clips in batches of three, FFT size 1024, silence, tones and a partial final
batch. A truncated WAV was rejected before processing.

Every timed trial compares all spectrum bins, dominant peak bins, centroids
and high-frequency fractions with the reference:

- Maximum bin-power difference / maximum reference bin power per frame ≤5e-4.
- Spectral centroid difference ≤0.5 Hz.
- Dominant peak difference ≤1 bin.
- High-frequency fraction difference ≤1e-4.

The recorded 2048-point run had maximum normalized power error
**5.86e-07**, maximum centroid error
**0.001465 Hz**, and **zero** peak-bin differences.
The reference uses higher precision; exact bitwise FFT agreement is not assumed.
Floating-point contraction is disabled to simplify reproducibility.

## Measured batching experiment

Recorded on NVIDIA GeForce RTX 3070 Laptop GPU, CUDA 13.5 and cuFFT 12.5.0.
Each row uses the same 256 clips and 3,584 unique frames. GPU times sum
per-batch means of three validated trials after the first-batch warmup.

| Clips/batch | GPU compute total (ms) | Transfers total (ms) | Whole process (ms) |
| --- | ---: | ---: | ---: |
| 1 | 8.498 | 8.949 | 877.270 |
| 4 | 1.794 | 5.673 | 675.994 |
| 16 | 0.719 | 5.056 | 617.294 |
| 64 | 0.532 | 4.715 | 737.471 |

Compute includes windowing, cuFFT, power and reductions. Transfers include
upload and download of complete powers/features. Whole-process wall time is
measured by the Python launcher and includes startup, planning/JIT, file I/O,
CPU validation, all timing trials and output writes. It is not the sum of the
mean-trial device columns. The C++ loop timer excludes initial GPU allocation
and plan creation. Three internal trials do not constitute three independent
whole-process runs; this sweep has one process run per configuration.

Batch 64 has the lowest observed compute time; batch 16 has the lowest
observed process time. Thus the experiment does not justify choosing a batch
size from kernel timing alone. The CPU reference is single-threaded and double
precision, not an optimized same-precision FFT library. No universal GPU/CPU
speedup is claimed.

## Evidence and presentation

The actual run is in
[`artifacts/run_20261125T185344Z_63661/`](artifacts/run_20261125T185344Z_63661/).

- `environment.txt`: real GPU, driver, toolkit/compiler and invocation.
- `benchmark.csv`: measured batch-size sweep with distinct timing scopes.
- `batch_16/console.log`, `summary.json`, `frames.csv`, `clips.csv`, `batches.csv`:
  execution progress, every frame's outputs and timings.
- `input_manifest.csv`, `source_manifest.json`: input/source SHA-256 provenance.
- `ground_truth.json`: known-tone application check.
- `samples/`: actual spectra, input WAV examples and spectrogram PNGs.
- `gallery.html`: standalone measured visual report.
- `presentation/`: recorded demonstration, editable slides, PDF and transcript.

The capstone video uses an explicitly synthetic offline narrator. Its charts,
output images and numbers come from the real GPU run. It includes a recorded
output excerpt, not a claim of a live interactive recording. Review the
material and use your own narration if the course requires your voice.

The assignment also asks for at least eight hours of work. No personal time
claim is made by these assets. Complete genuine study, reproduction, extension
and presentation practice, and document only time you actually spent. See
`STUDY_AND_REPRODUCTION.md` for meaningful activities.

## Publication and course submission

Publish the extracted source tree and included evidence in a public repository.
Build files and reproducible raw input data are ignored by Git; `artifacts/`
and `presentation/` are intentionally retained. Test the repository and video
URLs while signed out. Submit the public code URL, execution proof, the text
in `PROJECT_DESCRIPTION.md`, and a publicly accessible recorded-presentation
URL. The course rubric requests a 5–10 minute presentation.
Follow `SUBMISSION_CHECKLIST.md`; no repository name is prescribed by the
provided instructions.

## Limitations and next steps

The current system is offline, single-GPU and restricted to equal-length mono
clips. Synthetic inputs are not evidence of real-world audio recognition.
Future work: real licensed recordings, variable-length scheduling, multichannel
input, optimized single-precision CPU baselines, multiple-stream overlap and
statistical replication. A streaming version needs explicit latency/buffering
measurements; this offline benchmark is not a real-time guarantee.

Custom C++ code uses include guards, explicit resource ownership and
return-status error handling. All submitted C++/CUDA files pass clang-format
23.1.5 with the included Google configuration. The original benchmark source
is preserved under `artifacts/run_20261125T185344Z_63661/executed_source/`;
its original hashes remain in the benchmark manifests. The final formatted
source is rebuilt and checked separately. See `VALIDATION.md` for provenance
and verification details. Style and project quality are evaluated by peers.

References: [NVIDIA cuFFT](https://docs.nvidia.com/cuda/cufft/index.html),
[Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html).
