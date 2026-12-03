# PocketTakes

**Five seconds of full-body motion in 0.55 seconds on a 2022 phone CPU.**

That is the median for three warm, five-second takes on a OnePlus 10 Pro, using an eight-step INT8 denoiser. The clock covers motion generation, decoding and forward kinematics, starting with a cached condition. The higher-fidelity FP32 sixteen-step path takes 1.17 seconds. [Device, timings and accuracy](MOBILE.md).

**Code and model checkpoints are coming soon.** The [evaluation results](EVALUATION.md) and [public release checklist](TODO.md) are available now.

## One cue, several takes

Give the model a Mandarin or English direction. Sample another take of the same action, constrain a pose, or start the next take at the position **and heading** where the previous one finished. The research sampler generates whole clips; a desktop continuation test measures how those clips join. Phone throughput and desktop continuation are separate experiments.

PocketTakes stands for **Pocket** deployment and **T**ext **A**nd **K**eyframes for **E**fficient **S**ampling. At 20 Hz, four frames of pelvis motion remain explicit while four frames of body articulation and foot contacts share a 196-dimensional token. At each denoising step, a 16-layer Root transformer passes local dynamics to a 16-layer Body transformer. We do not claim to have invented root/body factorization or keyframe constraints.

## What the comparisons show

- **Variation that still follows a cue.** On 12 English prompts with eight seeds each, matched takes that pass both an instruction cue and a grounding check vary more in limb motion than four-step ARDY-Core40 or single-pass Kimodo, not more than ten-step ARDY. All three baselines pass more cues overall.
- **Take-to-take transitions.** Six desktop walking chains turn left or right before continuing. Matching the next starting pose is exact by construction; the median pelvis velocity jump over 12 joins falls from 0.356 to 0.073 m/s after guarded correction. This is not a phone streaming benchmark.
- **Quality behind the headline.** The fastest phone setting is not the fidelity default. On one lateral example it increases toe skating. We report raw results rather than counting display correction as an improvement learned by the model.

Companion to *PocketTakes: Bilingual Human Motion Generation with Keyframe Control and Mobile CPU Inference*. Related systems: [Kimodo](https://research.nvidia.com/labs/sil/projects/kimodo/) and [ARDY](https://research.nvidia.com/labs/sil/projects/ardy/). This is an independent research project.

中文：2022 年的手机 CPU，0.55 秒生成 5 秒全身动作。桌面另测了「直走 → 左转或右转 → 继续走」的动作衔接。评测现已公开，代码与模型权重即将发布。
