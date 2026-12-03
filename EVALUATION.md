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
