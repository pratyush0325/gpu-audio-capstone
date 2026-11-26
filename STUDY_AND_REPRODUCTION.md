# Study and reproduction activities

The assignment asks you to spend a minimum of eight hours on the capstone.
These files do not claim that you have already spent that time. Use only a
truthful record of your own work; do not present an estimated plan as a log.

A possible eight-hour study/reproduction plan is:

| Activity | Suggested time |
| --- | ---: |
| Derive frame counts, Hann weights, bin frequencies and normalization; work through a small DFT | 1.5 h |
| Trace the custom CUDA indexing/reduction and inspect cuFFT plan layout, including the partial-batch case | 1.5 h |
| Reproduce tests; add signals or WAV edge cases and check numerical tolerances | 1.5 h |
| Repeat the benchmark and investigate transfers, planning overhead and process variability | 1.5 h |
| Review artifacts and documentation; explain limitations and choose an extension | 1 h |
| Rehearse and review the presentation, correcting explanations you cannot defend | 1 h |

You should be able to explain why R2C retains N/2+1 bins, how overlapping frames
map to clips, why a window broadens peaks, why DC is excluded, how a block
reduction handles ties/silence, and why the fastest GPU stage is not necessarily
the fastest complete job. The included narration is a technical presentation
asset with synthetic speech, not a record of personal study time.
