# Sampling-budget protocol

Fixed MR19 EMA at update 1,659,000; frozen CR15 codec at update 640,000. Each budget uses exactly the same ten Mandarin prompts and two seeds per prompt. Batch 1, 100 frames at 20 Hz, CFG 1, no spatial constraints or post-processing.

| DDIM evaluations | Skating toe pairs / near-ground pairs | Rate | Near-ground coverage | Warm P50 / P95 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 753 / 3819 | 19.72% | 96.44% | 195.1 / 211.9 |
| 16 | 269 / 3840 | 7.01% | 96.97% | 336.5 / 392.8 |
| 64 | 257 / 3769 | 6.82% | 95.18% | 1333.0 / 1471.1 |

Both toe heights must be below 5 cm in adjacent frames. Count the pair as skating if the 3D speed exceeds 20 cm/s. Pool eligible pairs, not clip percentages. Each budget has 3960 possible pairs. Coverage is a height test, not a ground-truth support annotation. The separate teacher conversion audit uses **contact labels and horizontal speed in cm/s**; those values are not the percentages in this table.

Timings are on a Tesla V100-SXM2-16GB, FP32, including sampling, codec decode and FK with cached text. Three warmups per budget; three interleaved passes over the 20 samples; synchronized CUDA. Text encoding, rendering and foot locking are excluded. The 60 timing calls do not constitute 60 independent quality samples.

Equal-weighting clips instead of toe pairs gives 20.80%, 7.39%, and 7.69% at 8, 16, and 64 evaluations. All 20 clips had eligible pairs. Dropping one prompt and both its seeds at a time, the 16-minus-8 difference ranges from -14.19 to -8.40 percentage points. The 64-minus-16 difference ranges from -0.36 to +0.01 points. These are sensitivity checks, not population confidence intervals.

These measurements do not establish bilingual parity, state-of-the-art performance, or monotonic improvement with more steps. A lower skating rate can also reflect less movement or fewer near-ground pairs.

## TreadDuet and Kimodo on the same RTX 3060

All three originally English prompts from the preview panel were included: walk forward and stop, reach forward once with the left hand while standing in place, and turn right in place. Two seeds per prompt; five seconds; batch 1; raw SOMA30 world joints, without IK, constraints, or foot locking. Rates pool toe pairs on a common 20 Hz grid (linear interpolation for native 30 Hz Kimodo). Generations are paired by prompt and seed identifier, not by identical noise tensors.

| Deployment | Skate | Near-ground coverage | Native-grid skate | Warm P50 / P95 (ms) | Peak allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| TreadDuet 16, single pass | 5.3% | 92.8% | 5.3% | 403 / 406 | 616 |
| Kimodo 16, single pass | 7.5% | 89.0% | 8.3% | 484 / 487 | 1140 |
| Kimodo 16, separated guidance (1,1) | 7.5% | 89.0% | 8.3% | 1028 / 1029 | 1161 |
| Kimodo 16, separated guidance (2,2) | 10.0% | 80.6% | 10.3% | 1028 / 1035 | 1161 |
| Kimodo 100, separated guidance (2,2) | 8.3% | 86.3% | 9.1% | 6567 / 6574 | 1161 |

The two single-pass rows are the closest speed comparison. Both are FP32; the tested deployments use PyTorch 2.6/CUDA 12.4 (TreadDuet) and 2.11/CUDA 13.0 (Kimodo-SOMA-RP-v1). Three warmups and 18 synchronized timings per setting, from cached native text embedding through world joints. The text encoder is not included in latency or memory. Six generations do not constitute an independent leaderboard.

In the single-pass comparison, TreadDuet walked 3.25 m and averaged 0.02 m/s over the final half-second; Kimodo walked 4.48 m and averaged 0.13 m/s. Both turned right by about 91 degrees. Kimodo's forward wrist excursion on the reach instruction was 47.7 cm vs. 45.4 cm for TreadDuet, with 2.4 vs. 2.9 cm net pelvis drift. Neither the turn angle nor the reach amplitude was prescribed. A short walk can be easier to ground than a long walk; these observations are not a general preference score.
