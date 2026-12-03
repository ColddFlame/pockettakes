# Five seconds of motion on a 2022 phone CPU

On a OnePlus 10 Pro **NE2210** (Android 13, Snapdragon 8 Gen 1, 12 GB LPDDR5), three five-second takes completed in **529, 556 and 549 ms**. Median: **0.549 s**, about **9.1 times playback speed**. The CPU has one Cortex-X2 (up to 2.995 GHz), three A710 (2.496 GHz) and four A510 (1.786 GHz). These are clock caps, not sustained frequencies. Neither Adreno GPU nor Hexagon acceleration was used. [Device launch](https://www.oneplus.com/us/press/press-release/the-oneplus-10-pro-5g-launches-in-india-europe-and-north-america).

| Denoiser | Steps / CPU threads | Warm median | Peak process RSS |
| --- | ---: | ---: | ---: |
| FP32 | 16 / 4 | 1.166 s | 1,095 MiB |
| Body feed-forward layers INT8 | 16 / 4 | 1.139 s | 899 MiB |
| Dynamic INT8 | 16 / 2 | 0.684 s | 465 MiB |
| FP32 | 8 / 4 | 0.699 s | 1,096 MiB |
| Dynamic INT8 | 8 / 4 | 0.549 s | 467 MiB |

**What was timed:** a warmed MR22 EMA export at update 106,500 with ONNX Runtime Android 1.20.0, cached conditioning and fixed noise. A complete call samples the motion, decodes 100 frames at 20 Hz, and computes 30 world joints per frame. The clock excludes text encoding, loading, rendering and display correction. Desktop quality comparisons use **MR19**, not this export. A ratio faster than playback does not measure time to first frame or guarantee a streaming deadline.

**What speed costs:** the largest clip-mean joint difference from same-step PyTorch was 2.17 cm for dynamic INT8 at eight steps and 0.32 cm for selective Body quantization at sixteen. On the lateral take, horizontal toe skating rose from 55.2% to 65.3% with the fastest setting versus same-step FP32. Use FP32 DDIM16 when fidelity takes priority. [ONNX Runtime mobile](https://onnxruntime.ai/docs/tutorials/mobile/) and [quantization guide](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

## What has been tested for transitions?

On desktop, MR18 update 1,575,000 (DDIM16) generated forward travel, a left or right turn, and then more forward travel without text. Each new take starts in the local coordinate frame set by the previous take's last pelvis position **and yaw**. Across six chains and twelve joins, the pose matched exactly because it was constrained. Median pelvis velocity discontinuity was 0.356 m/s raw and 0.073 m/s after guarded display correction. A zero pose error does not guarantee natural footwork.

The phone benchmark did not run this constrained chain. Measuring deadline misses, foot contact and velocity continuity together on a physical handset is future work.
