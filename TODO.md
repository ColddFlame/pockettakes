# Release and validation roadmap

| Status | Item | Completion criterion |
| --- | --- | --- |
| Published here | Project overview and evaluation note | Raw results, metric denominator and timing exclusions are readable without code. |
| Planned | Independent prompt set | Separate source recordings from training; include paired Chinese/English prompts and record failures by action. |
| Pilot measured | Same-device Kimodo comparison | Three English prompts, two seeds, native and common-rate scoring; single-pass and guided deployment results in EVALUATION.md. |
| Pilot measured | ARDY and Kimodo variation and cue comparison | 12 English instructions, 8 seeds, 384 raw clips; ARDY tested at 4 and 10 evaluations per horizon. Matched quality checks, streaming vs whole-clip timings and all action families reported. |
| Planned | Independent external benchmark | Use held-out sources, match movement targets, and distinguish style diversity, semantic fidelity and blind human preference. |
| Planned | Codec ablation | At fixed width, data and quantization, compare detail modules on fast joints; train a compatible denoiser for each latent space. |
| Under review | Potential software release | Check dependencies, rights, reproducibility and an appropriate license before publishing any implementation. |
| Not distributed | Checkpoints and motion data | Third-party assets and derivatives are not included. No download or release date is promised. |

The project documentation is not a substitute for source code or a model license.
