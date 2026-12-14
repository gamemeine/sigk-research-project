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

### Comparison with State-of-the-Art Methods

| **Method** | **Balloon1** | | | **Balloon2** | | | **Jumping** | | | **Truck** | | |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| | PSNR ↑ | SSIM ↑ | LPIPS ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| DGM | 23.83 | **0.81** | 0.066 | 23.62 | 0.81 | 0.088 | 20.02 | **0.73** | 0.134 | 27.31 | 0.86 | 0.055 |
| Shape of Motion | **23.90** | 0.79 | **0.058** | **23.91** | **0.83** | **0.074** | 20.08 | 0.69 | 0.151 | **27.65** | **0.88** | **0.048** |
| ML-Sharp | 18.56 | 0.454 | 0.192 | 20.82 | 0.483 | 0.172 | **22.62** | 0.726 | **0.110** | 24.76 | 0.745 | 0.085 |

| **Method** | **Playground** | | | **Umbrella** | | | **Skating** | | | **Mean** | | |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| | PSNR ↑ | SSIM ↑ | LPIPS ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| DGM | 16.68 | **0.60** | 0.177 | **24.99** | **0.70** | **0.083** | 27.79 | 0.90 | 0.052 | **23.46** | **0.77** | **0.093** |
| Shape of Motion | **16.87** | 0.55 | **0.168** | 23.27 | 0.57 | 0.167 | **27.91** | **0.92** | **0.047** | 23.37 | 0.75 | 0.102 |
| ML-Sharp | 16.67 | 0.363 | 0.216 | 21.42 | 0.383 | 0.169 | 23.48 | 0.675 | 0.130 | 21.19 | 0.547 | 0.153 |
