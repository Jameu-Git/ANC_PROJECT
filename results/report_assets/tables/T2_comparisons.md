| comparison (a − b) | streams | segment pairs | mean diff (dB) | median diff (dB) | 95% CI of mean (dB), cluster bootstrap | better / within / worse (±0.5 dB) | classes won at 15 dB (of 5) | early-NR wins a / b / tie (boundaries) | note |
|---|---|---|---|---|---|---|---|---|---|
| periodic − tuned_fixed | 19 | 73 | +0.142 | +0.162 | [+0.006, +0.246] | 11/59/3 | 0 | 10/3/41 | MAIN: the method vs the main baseline (normalized engine) |
| true_class − tuned_fixed | 19 | 73 | +0.257 | +0.257 | [+0.136, +0.361] | 19/54/0 | 0 | 20/2/32 | oracle ceiling (diagnostic, not guaranteed best possible) |
| periodic − one_shot | 19 | 73 | +0.046 | +0.004 | [-0.079, +0.179] | 5/66/2 | 0 | 5/2/47 | original design vs the method |
| periodic_unsmoothed − tuned_fixed | 19 | 73 | +0.182 | +0.175 | [+0.059, +0.282] | 13/57/3 | 0 | 12/2/40 | supporting: no smoothing (k=1) |
| periodic_delay0 − tuned_fixed | 19 | 73 | +0.144 | +0.163 | [+0.011, +0.249] | 12/58/3 | 0 | 10/3/41 | supporting: decision delay 0 ms |
| periodic_delay100 − tuned_fixed | 19 | 73 | +0.131 | +0.148 | [-0.004, +0.236] | 10/60/3 | 0 | 9/2/43 | supporting: decision delay 100 ms |
| periodic_hop50 − tuned_fixed | 19 | 73 | +0.168 | +0.172 | [+0.047, +0.270] | 13/57/3 | 0 | 12/2/40 | supporting: hop 50 ms |
| periodic_hop200 − tuned_fixed | 19 | 73 | +0.106 | +0.138 | [-0.039, +0.219] | 9/61/3 | 0 | 7/2/45 | supporting: hop 200 ms |
| periodic − fixed_0.0059 | 16 | 62 | +30.388 | +28.423 | [+25.258, +35.296] | 62/0/0 | 5 | 46/0/0 | engine effect (normalization), not ML |
| plain_periodic − plain_tuned_fixed | 7 | 21 | +4.328 | +1.147 | [+0.563, +8.394] | 14/3/4 | 2 | 8/2/4 | 7 streams only; plain_periodic diverged 12/19 vs 6/19; not claimed better |
