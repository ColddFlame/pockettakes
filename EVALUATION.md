# PocketTAKE evaluation

*PocketTAKE: Directing Whole-Body Motion in the Palm of Your Hand*

[Model definitions](pockettake/) are available now. **Coming soon:** pretrained weights, training code and the inference pipeline.

- [English motion quality](#english-motion-quality) compares 12 instructions across eight seeds.
- [Desktop latency and memory](#desktop-latency-and-memory) separates cached embeddings from new text.
- [Sampling budget](#sampling-budget) compares 8, 16 and 64 steps at fixed weights.
- [Guidance comparison](#guidance-comparison) isolates a smaller three-prompt experiment.
- [Bilingual text probe](#bilingual-text-probe) tests the embeddings, not generated motion.
- [On-device body and hands](#on-device-body-and-hands) measures complete clips, not time to the first frame.

## English motion quality

One cue per instruction tests a specific movement, not every word of the caption. Each setting produces 96 raw five-second clips (12 English instructions, seed IDs 31041-31048). Three captions come from the preview set; the other nine come from a teacher-caption inventory and may overlap training. This is a development comparison. No pose constraints, IK, foot locking or motion correction are applied.

**Checkpoint scope.** The paper reports **73/96** for PocketTAKE. Rescoring the archived joint sequences reproduces all twelve cue counts at update **316,867**. The **1,659,000**-update model used for desktop timing scores **48/96** under the same checks. These are distinct checkpoints, not a single quality/latency result. Both use the frozen 640,000-update body codec.

| Model and steps | Cue / 96 | Skate | Coverage | Seed spread | Prompt spread | Excursion | ID / 96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PocketTAKE 16** (316,867) | **73** | **9.8%** | **88.4%** | **9.0°**¹ | **20.1°** | **18.3°** | **88** |
| PocketTAKE 16 (1,659,000) | 48 | 12.6% | 93.0% | 10.6° | 16.7° | 17.0° | 62 |
| ARDY 10 | 64 | 10.9% | 90.5% | 13.3° | 23.0° | 25.0° | 68 |
| ARDY 4 | 64 | 11.1% | 94.2% | 9.4° | 22.6° | 18.5° | 86 |
| Kimodo 16 | 68 | 8.8% | 89.1% | 9.3° | 19.9° | 17.6° | 82 |

¹ The paper reports 9.0°; rescoring the 316,867-update clips gives 8.61°. See [matched variation](#matched-variation) for the other angle discrepancies. Bold identifies PocketTAKE results from the paper, not column winners.

### Per-instruction cue passes

Each cell counts successful seeds out of eight. A matching seed ID does not imply identical noise tensors across generators.

| Cue | PocketTAKE 16 (316,867) | PocketTAKE 16 (1,659,000) | ARDY 10 | ARDY 4 | Kimodo 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Walk-stop | **8/8** | 8/8 | 5/8 | 6/8 | 8/8 |
| Reach left | **8/8** | 8/8 | 8/8 | 8/8 | 8/8 |
| Turn right | **8/8** | 7/8 | 8/8 | 8/8 | 8/8 |
| Walk back | **6/8** | 8/8 | 8/8 | 8/8 | 8/8 |
| Foot return | **5/8** | 3/8 | 1/8 | 3/8 | 0/8 |
| Turn left | **6/8** | 1/8 | 8/8 | 8/8 | 8/8 |
| Knee lift | **8/8** | 4/8 | 8/8 | 8/8 | 6/8 |
| Knee bend | **2/8** | 1/8 | 3/8 | 2/8 | 7/8 |
| Step right | **7/8** | 8/8 | 5/8 | 6/8 | 4/8 |
| Run diagonal | **7/8** | 0/8 | 3/8 | 4/8 | 8/8 |
| Clap seated | **2/8** | 0/8 | 3/8 | 2/8 | 3/8 |
| Jump diagonal | **6/8** | 0/8 | 4/8 | 1/8 | 0/8 |
| **Total** | **73/96** | 48/96 | 64/96 | 64/96 | 68/96 |

PocketTAKE at 316,867 passes more seeds than Kimodo on four cues, ties on three and passes fewer on five. For example, it passes six diagonal jumps to Kimodo's zero, but only two knee bends to Kimodo's seven.

### Measurement protocol

- **Inputs.** All methods receive the same English sentences, without model-specific rephrasing. PocketTAKE uses Qwen + LoRA; both baselines use LLM2Vec. The embeddings for this quality test are computed separately from the quantized fresh-text timing test.
- **Frames.** PocketTAKE and Kimodo use 16 single-conditional whole-clip steps. [ARDY-Core40](https://huggingface.co/nvidia/ARDY-Core-RP-20FPS-Horizon40) takes 10 or 4 evaluations per 40-frame horizon, with separated guidance (2,2). It generates three consecutive horizons from empty history and crops to 100 frames. PocketTAKE uses SOMA30 at 20 Hz, ARDY Core27 at 20 Hz and Kimodo SOMA30 at 30 Hz interpolated to 20 Hz. We compare corresponding landmarks without retargeting.
- **Skate and coverage.** A toe pair is eligible when the same toe is below 5 cm in two consecutive frames. Skate is the fraction of eligible pairs whose 3D speed exceeds 20 cm/s. Coverage divides the eligible count by all possible pairs. This is a height test, not a support label. Different foot anatomy and travel distances can affect both rates.
- **Angular variation.** Express the upper arms, forearms, thighs and shins as unit vectors relative to pelvis yaw. Average and renormalize within five-frame bins. Seed spread averages the 28 pairs per instruction, then weights instructions equally. Prompt spread compares different instructions at matched seed IDs. Excursion is the 90th percentile of angles between time bins per limb, averaged over limbs and clips. These are descriptive angles, not HumanML3D feature-space metrics.
- **ID.** Assign each clip to the nearest prompt centroid after withholding its seed from every class. This tests geometric separation within a generator, not human preference or retrieval against real motions.

### Matched variation

For each comparison, keep a seed pair only when both seeds for both models pass the cue, have at least 20 eligible toe pairs, and skate on at most 20% of them. Average within each retained instruction, then across instructions. The subset depends on the opponent. The two PocketTAKE columns distinguish the manuscript values from a replay using the archived 316,867-update poses; the baseline angles and retained counts agree.

| Compared with | Prompts | Matched pairs | PocketTAKE (paper) | PocketTAKE (replay) | Baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARDY 10 | 6 | 101 | 7.25° | 7.18° | 11.11° |
| ARDY 4 | 6 | 101 | 8.60° | 8.35° | 6.41° |
| Kimodo 16 | 5 | 96 | 8.06° | 7.77° | 7.56° |

At this threshold both calculations give the same ordering. Pairs sharing a seed are not independent. For the left-hand reach, all eight seeds per model pass the cue and grounding checks. PocketTAKE (316,867), ARDY 10, ARDY 4 and Kimodo 16 have spreads of 10.1°, 8.4°, 5.1° and 9.1°, but median forward wrist excursions of 36.3, 40.7, 41.9 and 41.3 cm. More variation does not mean a farther reach.

## Desktop latency and memory

One RTX 3060, batch one, five seconds of world-space body joints. Each configuration has three warmups and 96 synchronized full-clip timings. The clock stops after forward kinematics (FK), before rendering, finger completion or foot locking. Peak memory is PyTorch's peak allocation, not total device use. **Both PocketTAKE timing tables use the 1,659,000-update EMA.**

### Cached embeddings

| Motion model | Full P50 / P95 (ms) | First 40 frames P50 (ms) | Peak MiB |
| --- | ---: | ---: | ---: |
| **PocketTAKE 16** | **335 / 341** | Whole clip only | **616** |
| ARDY 10 | 523 / 537 | 183 | 889 |
| ARDY 4 | 213 / 219 | 79 | 889 |
| Kimodo 16 | 486 / 488 | Whole clip only | 1,139 |

The text encoder is excluded. Only ARDY can return a playable two-second horizon before the full clip; that column is a separate 12-call test from empty history after three warmups. Motion runtimes used PyTorch 2.6.0 (PocketTAKE), 2.7.1 (ARDY) and 2.5.1 (Kimodo).

### Fresh text

| Text encoder | Motion model | Full P50 / P95 (ms) | Peak MiB |
| --- | --- | ---: | ---: |
| **Qwen + LoRA** | **PocketTAKE 16** | **471 / 480** | **3,195** |
| LLM2Vec | ARDY 10 | 666 / 681 | 5,749 |
| LLM2Vec | ARDY 4 | 380 / 388 | 5,749 |
| LLM2Vec | Kimodo 16 | 661 / 672 | 6,002 |

Each request starts at tokenization, with both networks resident and no embedding cache. All runs use the same shuffled prompt/seed set and the same four CPU cores. Qwen3-Embedding-4B with LoRA and Llama-3-8B-Instruct with both LLM2Vec adapters use NF4 linear weights and FP16 compute. Motion networks remain FP32. Model loading is excluded.

PocketTAKE uses 44% less peak memory than ARDY and 47% less than Kimodo in this test. ARDY 4 is faster by 91 ms at the median and uses 2,554 MiB more. This compares deployed pipelines, not isolated effects of text encoders.

## Sampling budget

The same PocketTAKE EMA (1,659,000 updates) and frozen codec (640,000 updates) generate 100 frames at 20 Hz for ten Mandarin instructions and two seeds each. Batch one, unit guidance, no pins or post-processing. The three DDIM grids share a 64-level schedule. The final network call is at noise level 8 for DDIM8 and level 4 for DDIM16.

| DDIM steps | Skating / eligible toe pairs | Skate 3D | Skate XZ | Coverage | Warm P50 / P95 (ms) | Peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 753 / 3,819 | 19.72% | 17.78% | 96.44% | 195.1 / 211.9 | 616 |
| 16 | 269 / 3,840 | 7.01% | 6.02% | 96.97% | 336.5 / 392.8 | 616 |
| 64 | 257 / 3,769 | 6.82% | 5.70% | 95.18% | 1,333.0 / 1,471.1 | 616 |

Counts refer to 3D speed. XZ uses only horizontal speed. Each budget has 3,960 possible toe pairs. Equal weighting of clips instead of eligible pairs gives 20.80%, 7.39% and 7.69%, reversing the last two settings. Removing each prompt and both its seeds in turn, the 16-minus-8 difference ranges from -14.19 to -8.40 percentage points; 64-minus-16 ranges from -0.36 to +0.01. These are sensitivity checks, not population confidence intervals.

Timings here use a **Tesla V100-SXM2-16GB**, FP32, cached embeddings, synchronized CUDA, three warmups and three interleaved passes over 20 samples. They include sampling, codec decoding and FK. The 60 timing calls are not 60 independent quality samples. In a separate DDIM16 display test, applying motion correction to all clips raises skating from 7.01% to 8.28%. Accepting only the one correction that passes the geometric checks gives 6.41%. Neither post-processed rate replaces the raw result.

## Guidance comparison

This separate RTX 3060 test uses only walk-stop, stationary left-hand reach and right turn, two seeds each. Both systems use SOMA30, raw FP32 output, batch one and cached text. There are three warmups and 18 synchronized deliveries per setting. The 20 Hz columns interpolate Kimodo from its native 30 Hz grid. Differences in prompts, software and timing runs mean these medians should not be substituted into the 96-call tables above.

| Model and guidance | Skate (20 Hz) | Coverage | Native skate | P50 / P95 (ms) | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| **PocketTAKE 16, single pass** | **5.3%** | **92.8%** | **5.3%** | **403 / 406** | **616** |
| Kimodo 16, single pass | 7.5% | 89.0% | 8.3% | 484 / 487 | 1,140 |
| Kimodo 16, separated (1,1) | 7.5% | 89.0% | 8.3% | 1,028 / 1,029 | 1,161 |
| Kimodo 16, separated (2,2) | 10.0% | 80.6% | 10.3% | 1,028 / 1,035 | 1,161 |
| Kimodo 100, separated (2,2) | 8.3% | 86.3% | 9.1% | 6,567 / 6,574 | 1,161 |

| Model and guidance | Forward (m) | Final speed (m/s) | Reach (cm) | Pelvis drift (cm) | Right turn |
| --- | ---: | ---: | ---: | ---: | ---: |
| **PocketTAKE 16, single pass** | **3.25** | **0.02** | **45.4** | **2.9** | **91°** |
| Kimodo 16, single pass | 4.48 | 0.13 | 47.7 | 2.4 | 91° |
| Kimodo 16, separated (1,1) | 4.48 | 0.13 | 47.7 | 2.4 | 91° |
| Kimodo 16, separated (2,2) | 9.67 | 0.16 | 46.8 | 2.5 | 103° |
| Kimodo 100, separated (2,2) | 5.83 | 0.20 | 48.0 | 3.6 | 93° |

Values are two-seed means. Forward travel and speed over the final 0.5 s describe walking; wrist excursion and net pelvis drift describe reaching. Neither travel distance nor turn angle was prescribed. A shorter walk can be easier to ground. The runtimes here are PyTorch 2.6/CUDA 12.4 for PocketTAKE and 2.11/CUDA 13.0 for Kimodo-SOMA-RP-v1.

## Bilingual text probe

We compare the 2,560-dimensional Qwen3-Embedding-4B + LoRA route (adapter update 20,000) to 4,096-dimensional LLM2Vec. Each query must be closer in cosine similarity to its intended caption than to the alternative by more than 0.000001. The development set has 500 groups: 100 each for concurrency, contact binding, laterality, repetition and temporal order. Each direction reuses 3,000 decisions. The stricter columns require all three paraphrases of a meaning to succeed.

| Query to candidate | LLM2Vec | Qwen + LoRA | Paired gain in pp [95% CI] | All three: LLM2Vec | All three: Qwen + LoRA |
| --- | ---: | ---: | ---: | ---: | ---: |
| English to English | 73.93% | **85.30%** | +11.37 [10.03, 12.67] | 39.3% | **61.2%** |
| English to Mandarin | 55.97% | **84.43%** | +28.47 [27.00, 29.90] | 40.5% | **61.5%** |
| Mandarin to English | 55.67% | **97.07%** | +41.40 [40.20, 42.53] | 45.1% | **92.0%** |
| Mandarin to Mandarin | 74.63% | **98.07%** | +23.43 [22.23, 24.67] | 42.2% | **94.5%** |

Intervals use 10,000 paired, relation-stratified group bootstraps. This probe was used for adapter selection and compares deployed recipes (NF4 Qwen vs. Q8 LLM2Vec), not LoRA alone. English concurrency is a counterexample: 72.2% for Qwen vs. 77.5% for LLM2Vec. These are text decisions, not motion pass rates.

## On-device body and hands

OnePlus 10 Pro (Snapdragon 8 Gen 1), separate mobile body export at update 106,500. Each result covers 100 frames including finger completion. Only the hand denoiser runs on Hexagon V69 in the hybrid case. Text encoding, body sampling, codec, FK, hand sampler updates and smoothing remain on the CPU.

| Input | Body | CPU P50 (s) | CPU + Hexagon P50 / P95 (s) | Speedup |
| --- | --- | ---: | ---: | ---: |
| No text | INT8, 8 steps | 1.582 | 0.592 / 0.834 | 2.67x |
| Cached Mandarin | INT8, 8 steps | 1.406 | **0.498 / 0.641** | 2.82x |
| New Mandarin | INT8, 8 steps | 3.637 | **2.421 / 2.751** | 1.50x |
| No text | FP32, 16 steps | 3.301 | 1.575 / 1.779 | 2.10x |
| Cached Mandarin | FP32, 16 steps | 2.629 | 1.561 / 1.875 | 1.68x |
| New Mandarin | FP32, 16 steps | 5.347 | 4.036 / 4.520 | 1.32x |

ONNX Runtime 1.27.0, QNN provider 2.6.0, 18 warm calls per backend per row. Timings include transfers and synchronization, not initialization or rendering. A new Mandarin cue reruns the text encoder. Initialization plus the first new eight-step request took 9.36-9.87 s across two hybrid process launches.

## Model construction

The [PyTorch modules](pockettake/) define the 20 Hz motion core. Each patch has four explicit pelvis frames (20 channels) and one 196-channel body/contact code. Within one denoiser evaluation the 16-layer root stack predicts the pelvis; turn rate, horizontal velocity and height condition the 16-layer body stack. The codec has eight causal encoder blocks, eight decoder blocks and four refinement blocks.

Tested with Python 3.10, PyTorch 2.6.0 and `vector-quantize-pytorch==1.25.2`. With those dependencies installed, run from the repository root:

```python
from pockettake import build_models

denoiser, codec = build_models()
assert sum(p.numel() for p in denoiser.parameters()) == 109_614_691
assert sum(p.numel() for p in codec.parameters()) == 45_398_928
```

These modules start with **random weights**. The 155,013,619 parameters exclude the text encoder and hand model. The [denoiser](pockettake/denoiser.py) accepts precomputed embeddings and returns a single clean-motion prediction, not a sampled clip. The [codec](pockettake/codec.py) accepts physical motion and returns reconstructed motion, latent codes and a padding mask. Training, inference, text and hand integration, and checkpoints are **coming soon**.
