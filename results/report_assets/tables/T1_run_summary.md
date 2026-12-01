| run | engine | kind | hop (ms) | delay (ms) | diverged (streams) | whole-stream NR mean ± SD (dB), completed streams | mean per-segment NR (dB), segments | mean μ changes per stream |
|---|---|---|---|---|---|---|---|---|
| tuned_fixed | nfxlms | fixed μ | – | – | 0/19 | 39.87 ± 8.47 (n=19) | 48.66 (n=73) | 0.00 |
| one_shot | nfxlms | one-shot | – | 15 | 0/19 | 40.00 ± 8.40 (n=19) | 48.75 (n=73) | 1.00 |
| periodic | nfxlms | periodic, smoothed k=3 | 100 | 15 | 0/19 | 39.97 ± 8.40 (n=19) | 48.80 (n=73) | 5.95 |
| true_class | nfxlms | true class (diagnostic) | – | – | 0/19 | 40.01 ± 8.41 (n=19) | 48.92 (n=73) | 3.84 |
| periodic_unsmoothed | nfxlms | periodic, unsmoothed k=1 | 100 | 15 | 0/19 | 40.00 ± 8.40 (n=19) | 48.84 (n=73) | 11.21 |
| periodic_delay0 | nfxlms | periodic, smoothed k=3 | 100 | 0 | 0/19 | 39.97 ± 8.40 (n=19) | 48.80 (n=73) | 5.95 |
| periodic_delay100 | nfxlms | periodic, smoothed k=3 | 100 | 100 | 0/19 | 39.96 ± 8.40 (n=19) | 48.79 (n=73) | 5.95 |
| periodic_hop50 | nfxlms | periodic, smoothed k=3 | 50 | 15 | 0/19 | 39.99 ± 8.40 (n=19) | 48.83 (n=73) | 7.21 |
| periodic_hop200 | nfxlms | periodic, smoothed k=3 | 200 | 15 | 0/19 | 39.95 ± 8.41 (n=19) | 48.77 (n=73) | 4.74 |
| fixed_0.0059 | plain | fixed μ | – | – | 3/19 | 16.00 ± 5.70 (n=16) | 18.72 (n=62) | 0.00 |
| plain_tuned_fixed | plain | fixed μ | – | – | 6/19 | 19.38 ± 5.48 (n=13) | 22.98 (n=51) | 0.00 |
| plain_periodic | plain | periodic, smoothed k=3 | 100 | 15 | 12/19 | 17.54 ± 6.30 (n=7) | 21.64 (n=21) | 5.95 |
