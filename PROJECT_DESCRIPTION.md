# GPU audio-spectrum analysis

This capstone analyzes batches of short audio signals using custom CUDA kernels
and NVIDIA cuFFT. A gather kernel forms overlapping Hann-windowed frames; a
batched real-to-complex FFT produces spectra; custom power and reduction kernels
extract dominant frequency, spectral centroid and high-frequency power fraction.
The goal is reproducible frequency analysis and a measured batching study, not
speech recognition.

The local RTX 3070 Laptop GPU experiment processed 256 one-second synthetic
16-kHz clips, representing 3,584 unique 2048-point frames per configuration.
Tones, dual tones, chirps and noise expose distinct spectral behavior. Every
GPU timing trial was checked against an independent double-precision CPU FFT;
small CPU transforms were additionally tested against a direct DFT. Maximum
normalized power error was 5.86e-07, centroid error
was 0.001465 Hz, and peak-bin differences were zero.
All 1,792 steady/dual-tone frames matched their known dominant frequency within
one bin.

Batch sizes 1, 4, 16 and 64 were tested on the same inputs. Mean-trial GPU
compute totals fell from 8.498 ms to 0.532 ms. Whole-process time was lowest
in the batch-16 observation, about 617 ms, illustrating why compute timing alone
does not determine application performance. The sweep has one complete process
run per configuration; no statistical guarantee or universal CPU/GPU speedup is
claimed. The CPU oracle also uses higher precision.

The main challenges were correct frame/clip indexing, bounded batch memory,
partial-batch FFT plans, stable reductions and meaningful numerical tolerances.
The implementation reuses device/pinned buffers and cached plans. Logs, CSVs,
hashes, raw spectra, input examples, spectrograms and a recorded demonstration
document actual execution. Next steps include real audio, asynchronous overlap,
optimized CPU baselines, repeated whole-process trials and streaming latency
measurements.
