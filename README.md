# TreadDuet

Companion to **TreadDuet: Where Foot Sliding Enters Text-to-Motion Diffusion**. TreadDuet couples an explicit pelvis trajectory to a latent body generator: at each update the legs receive the movement they must accommodate. **Documentation release only.** There is no runnable model, training source, checkpoint, text embedding, or motion dataset in this repository.

## What was tested

The model accepts Mandarin or English text. At 20 Hz it keeps four frames of pelvis position and heading explicit and compresses four frames of articulation and foot contacts into one 196-dimensional latent token. At each DDIM evaluation, a 16-layer Root transformer predicts the root; a 16-layer Body transformer receives its local dynamics. The tested sampler generates a complete clip, not a streaming first frame.

Four questions are kept separate:

1. **Can conversion create sliding before generation?** On 46 paired teacher clips, restoring physical pelvis coordinates in forward kinematics while leaving rotations and contact labels unchanged reduced the median supporting-foot speed from 7.18 to 1.09 cm/s. This is not a reduction measured on freely generated motion.
2. **What does more sampling buy for the same checkpoint?** On ten Mandarin instructions with two seeds each, going from 8 to 16 evaluations reduced the pooled near-ground toe skating rate. The smaller difference between 16 and 64 is sensitive to which instructions are included. Some lateral steps still slide.

3. **How does a matched deployment compare?** On the RTX 3060 English pilot (three prompts, two seeds), 16-step single-pass TreadDuet and Kimodo took 403 and 484 ms, respectively, with 5.3% and 7.5% raw skating. Kimodo also drifted slightly less during the stationary reach. These findings are specific to this panel, not a ranking of all text-to-motion systems.

4. **Can a model perform one instruction in several ways?** On a larger English development panel (12 prompts, eight seeds), all models completed the left-hand reach in place on all eight trials. TreadDuet had greater variation between those performances than either ARDY-Core40 setting or Kimodo. Across all prompts, however, ten-step ARDY had greater average variation and passed more instruction cues. Four-step ARDY delivered five seconds faster; TreadDuet used less motion-path memory.

See [evaluation protocol and results](EVALUATION.md) and the [release roadmap](TODO.md). The underlying representation builds on [ARDY](https://research.nvidia.com/labs/sil/projects/ardy/) and [Kimodo](https://research.nvidia.com/labs/sil/projects/kimodo/). This is an independent research project, not an official release of either system.

中文说明：本仓库公开研究说明、评测口径和发布计划，不含训练源码、权重或数据。骨盆修复的数字来自动作数据配对审计，不代表模型自由生成时已经解决滑步。
