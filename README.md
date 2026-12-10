# Enhancing Temporal Consistency and Novel View Synthesis in Mono-to-Multiview Video Conversion Using 3D Gaussian Splatting

## Reproduction code from other experiments

1. [Shape of Motion](https://arxiv.org/abs/2407.13764) in `repro/shape-of-motion/` (see local `README.md` for instructions)
2. [SHARP](https://arxiv.org/abs/2512.10685) (single-image 3DGS prediction, applied frame by frame) in `repro/ml-sharp/`
3. [MoSca](https://arxiv.org/abs/2405.17421) in `repro/mosca/` (see [local README](repro/mosca/README.md) for Colab instructions, results and reconstruction previews)

## Baseline results

### SHARP on NVIDIA Balloon1

The evaluation follows the Dynamic Gaussian Marbles protocol: the input is the video from a single static camera (`cam0`, 192 frames), and novel views are evaluated against the other rig cameras (`cam1`–`cam3`) at the same timesteps.

| Camera | PSNR ↑ | SSIM ↑ | LPIPS ↓ | mPSNR ↑ | mSSIM ↑ | mLPIPS ↓ |
|---|---:|---:|---:|---:|---:|---:|
| cam0 (input view) | 34.12 dB | 0.966 | 0.041 | 34.12 dB | 0.966 | 0.041 |
| cam1 | 18.78 dB | 0.478 | 0.191 | 18.83 dB | 0.479 | 0.189 |
| cam2 | 19.54 dB | 0.504 | 0.161 | 19.56 dB | 0.505 | 0.160 |
| cam3 | 17.22 dB | 0.375 | 0.231 | 17.31 dB | 0.379 | 0.226 |
| **overall novel (cam1–3)** | **18.51 dB** | **0.452** | **0.194** | **18.56 dB** | **0.454** | **0.191** |

`cam0` is the input view (re-rendering of the input frame, no mask), so it is an upper bound on SHARP's rendering quality
