# CUDA Image Scaler

GPU-accelerated image upscaler using **bilinear interpolation**.  
Feed it a 50×50 PNG → get a crisp 500×500 output, computed entirely on the GPU.

## Prerequisites

| Requirement | Version |
|---|---|
| NVIDIA GPU | Compute Capability ≥ 5.0 (Maxwell+) |
| CUDA Toolkit | 11.0+ recommended |
| C++ Standard | C++17 |

## Setup

**1. Build:**

```bash
make            # release build
make debug      # with device debug symbols (for cuda-gdb / Nsight)
```

Or compile directly:

```bash
nvcc -O2 -std=c++17 -o image_scaler image_scaler.cu
```

## Usage

```
./image_scaler <input.png> [output.png] [scale_factor]
```

| Argument | Default | Description |
|---|---|---|
| `input.png` | *(required)* | Source image (PNG, JPG, BMP, TGA) |
| `output.png` | `output.png` | Output file path |
| `scale_factor` | `10` | Integer upscale multiplier |

### Example — 50×50 → 500×500

```bash
./image_scaler icon.png upscaled.png 10
```

```
[INFO] Loaded 'icon.png': 50×50, 4 channel(s)
[INFO] Output size: 500×500  (scale ×10)
[INFO] Launching kernel: grid(32, 32), block(16, 16)
[INFO] Kernel execution time: 0.042 ms
[INFO] Saved 'upscaled.png': 500×500
[INFO] Done.
```

## How It Works

```
 Source (50×50)                    Output (500×500)
 ┌──────────┐     GPU kernel      ┌──────────────────┐
 │  pixels   │ ──────────────────► │  interpolated    │
 └──────────┘   bilinear blend    │  pixels          │
                                   └──────────────────┘

Each output pixel:
  1. Maps back to floating-point source coordinates
  2. Samples the 2×2 neighbourhood of source pixels
  3. Blends them bilinearly (weighted average)
```

The kernel uses **pixel-centre alignment** (`(out + 0.5) / dst * src - 0.5`) to avoid the half-pixel shift artefact common in naïve implementations.

## Tuning

- **Block size**: Default 16×16 (256 threads). Adjust `BLOCK_DIM_X/Y` in the source for preference.
- **Compute capability**: Edit `ARCH_FLAGS` in the Makefile to target specific GPU architecture.

## License

This project is provided for educational and portfolio purposes. The `stb_image` / `stb_image_write` headers are public domain (see their respective files).
