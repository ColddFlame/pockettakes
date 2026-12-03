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

## PocketTakes and Kimodo on the same RTX 3060

All three originally English prompts from the preview panel were included: walk forward and stop, reach forward once with the left hand while standing in place, and turn right in place. Two seeds per prompt; five seconds; batch 1; raw SOMA30 world joints, without IK, constraints, or foot locking. Rates pool toe pairs on a common 20 Hz grid (linear interpolation for native 30 Hz Kimodo). Generations are paired by prompt and seed identifier, not by identical noise tensors.

| Deployment | Skate | Near-ground coverage | Native-grid skate | Warm P50 / P95 (ms) | Peak allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| PocketTakes 16, single pass | 5.3% | 92.8% | 5.3% | 403 / 406 | 616 |
| Kimodo 16, single pass | 7.5% | 89.0% | 8.3% | 484 / 487 | 1140 |
| Kimodo 16, separated guidance (1,1) | 7.5% | 89.0% | 8.3% | 1028 / 1029 | 1161 |
| Kimodo 16, separated guidance (2,2) | 10.0% | 80.6% | 10.3% | 1028 / 1035 | 1161 |
| Kimodo 100, separated guidance (2,2) | 8.3% | 86.3% | 9.1% | 6567 / 6574 | 1161 |

The two single-pass rows are the closest speed comparison. Both are FP32; the tested deployments use PyTorch 2.6/CUDA 12.4 (PocketTakes) and 2.11/CUDA 13.0 (Kimodo-SOMA-RP-v1). Three warmups and 18 synchronized timings per setting, from cached native text embedding through world joints. The text encoder is not included in latency or memory. Six generations do not constitute an independent leaderboard.

In the single-pass comparison, PocketTakes walked 3.25 m and averaged 0.02 m/s over the final half-second; Kimodo walked 4.48 m and averaged 0.13 m/s. Both turned right by about 91 degrees. Kimodo's forward wrist excursion on the reach instruction was 47.7 cm vs. 45.4 cm for PocketTakes, with 2.4 vs. 2.9 cm net pelvis drift. Neither the turn angle nor the reach amplitude was prescribed. A short walk can be easier to ground than a long walk; these observations are not a general preference score.

## Variation versus action coverage: ARDY, Kimodo and PocketTakes

We generated 384 raw five-second motions on one RTX 3060: 12 original English sentences, eight seed identifiers per sentence (31041–31048), four configurations. The first three sentences are preview prompts; the nine additional instructions come from a teacher-caption inventory and can overlap training. This is a development comparison, not a blind benchmark. We used the released [ARDY Core40 model](https://huggingface.co/nvidia/ARDY-Core-RP-20FPS-Horizon40) with separated guidance (2,2), three autoregressive horizons cropped to 100 frames and no ground-truth history. PocketTakes and Kimodo use single-conditional 16-step whole-clip inference. All models use actual cached embeddings from the same English sentences. No constraints, IK or correction were used.

| Deployment | Within-prompt spread | Between-prompt spread | Limb excursion | Main cue passes | Raw skate (coverage) | Full P50 / P95 | Peak motion-path memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PocketTakes 16 | 10.6° | 16.7° | 17.0° | 48/96 | 12.6% (93.0%) | 335 / 341 ms | 616 MiB |
| ARDY 10 | 13.3° | 23.0° | 25.0° | 64/96 | 10.9% (90.5%) | 523 / 537 ms | 889 MiB |
| ARDY 4 | 9.4° | 22.6° | 18.5° | 64/96 | 11.1% (94.2%) | 213 / 219 ms | 889 MiB |
| Kimodo 16 | 9.3° | 19.9° | 17.6° | 68/96 | 8.8% (89.1%) | 486 / 488 ms | 1139 MiB |

ARDY can deliver a standalone first 40-frame horizon in **183 ms** (10 steps) or **79 ms** (4 steps) from empty history. PocketTakes must finish the whole clip. Timings end at world joints and exclude text encoding, rendering and host copies; three warmups per configuration, 96 complete full-clip calls. Native motion runtimes: PyTorch 2.6.0 for PocketTakes, 2.7.1 for ARDY, 2.5.1 for Kimodo in this panel. ARDY uses Core27 at 20 Hz; PocketTakes uses SOMA30 at 20 Hz, Kimodo SOMA30 at 30 Hz resampled to a shared 20 Hz grid. Near-ground toe statistics depend on anatomy.

| Main kinematic cue (not a full text evaluator) | PocketTakes 16 | ARDY 10 | ARDY 4 | Kimodo 16 |
| --- | ---: | ---: | ---: | ---: |
| Walk-stop | 8/8 | 5/8 | 6/8 | 8/8 |
| Reach left | 8/8 | 8/8 | 8/8 | 8/8 |
| Turn right | 7/8 | 8/8 | 8/8 | 8/8 |
| Walk back | 8/8 | 8/8 | 8/8 | 8/8 |
| Foot return | 3/8 | 1/8 | 3/8 | 0/8 |
| Turn left | 1/8 | 8/8 | 8/8 | 8/8 |
| Knee lift | 4/8 | 8/8 | 8/8 | 6/8 |
| Knee bend | 1/8 | 3/8 | 2/8 | 7/8 |
| Step right | 8/8 | 5/8 | 6/8 | 4/8 |
| Run diagonal | 0/8 | 3/8 | 4/8 | 8/8 |
| Clap seated | 0/8 | 3/8 | 2/8 | 3/8 |
| Jump diagonal | 0/8 | 4/8 | 1/8 | 0/8 |

Angles use eight length-normalized limb directions in pelvis-yaw coordinates, averaged in five-frame bins. Within-prompt spread averages the 28 seed pairs per instruction. Between-prompt spread instead compares different instructions at the same seed. Excursion is the within-clip 90th percentile of pairwise temporal angles per limb. These are not HumanML3D feature-space Diversity or MultiModality; timing differences still count. A nearest-centroid assignment withholding each query seed from all 12 classes correctly identified 62/96, 68/96, 86/96 and 82/96 clips respectively. This measures repeatable class separation, not human preference.

**Variation among acceptable motions.** Retain a seed pair only if *both* seeds of *both* methods pass the same action cue, have at least 20 near-ground toe pairs and skate on at most 20% of them. Average the same pairs per method, then weight prompts equally. Four instructions contributed to each comparison (walk-stop, reach, right turn, knee lift); the subset of seed pairs can differ by opponent. PocketTakes vs. ARDY 4: **10.88° vs. 6.19°** (70 pairs); vs. ARDY 10: **10.04° vs. 10.38°** (65); vs. Kimodo 16: **10.78° vs. 9.16°** (62). Signs versus ARDY 4 and Kimodo persist at both 10% and 30% caps; versus ARDY 10 the result changes sign. These are dependent seed pairs, not independent trials.

**A concrete distinction.** On the left-hand reach all 32 clips satisfy the cue and the default grounding conditions. PocketTakes varies limb directions more (12.3° vs. 8.4°, 5.1° and 9.1°). Its median forward wrist excursion is actually smaller (31.4 vs. 40.7, 41.9 and 41.3 cm). Greater spread need not mean greater reach or aesthetic variety. On the seated clap, PocketTakes has 13.1° of spread but zero cue passes. The per-action results include both findings.
