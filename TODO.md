# Release and validation roadmap

| Status | Item | Completion criterion |
| --- | --- | --- |
| Published here | Project overview and evaluation note | Raw results, metric denominator and timing exclusions are readable without code. |
| Planned | Independent prompt set | Separate source recordings from training; include paired Chinese/English prompts and record failures by action. |
| Pilot measured | Same-device Kimodo comparison | Three English prompts, two seeds, native and common-rate scoring; single-pass and guided deployment results in EVALUATION.md. |
| Planned | Independent external benchmark | Add ARDY, independently selected motion families and matched movement targets; report raw quality, text adherence and blind human preference separately. |
| Planned | Codec ablation | At fixed width, data and quantization, compare detail modules on fast joints; train a compatible denoiser for each latent space. |
| Under review | Potential software release | Check dependencies, rights, reproducibility and an appropriate license before publishing any implementation. |
| Not distributed | Checkpoints and motion data | Third-party assets and derivatives are not included. No download or release date is promised. |

The project documentation is not a substitute for source code or a model license.
