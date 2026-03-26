/**
 * @file    image_scaler.cu
 * @brief   GPU-accelerated image upscaler using CUDA bilinear interpolation.
 *
 * This program reads a source PNG image, upscales it by a configurable
 * integer factor (default 10×) using bilinear interpolation executed
 * entirely on the GPU, and writes the result to a new PNG file.
 *
 * Architecture overview:
 *   1. Host loads the source image via stb_image (single-header PNG decoder).
 *   2. Pixel data is transferred to device global memory.
 *   3. A 2-D CUDA kernel maps each output pixel to its corresponding
 *      floating-point source coordinate, samples the four nearest source
 *      pixels, and blends them bilinearly.
 *   4. The resulting buffer is copied back to host memory.
 *   5. Host writes the output PNG via stb_image_write.
 *
 * Build:
 *   nvcc -O2 -o image_scaler image_scaler.cu
 *
 * Usage:
 *   ./image_scaler <input.png> [output.png] [scale_factor]
 *
 * @author  H
 * @date    2026-03
 */

/* ──────────────────────────────────────────────────────────────────────────
 *  stb single-header libraries — implementation compiled once in this TU.
 *  Download from: https://github.com/nothings/stb
 * ────────────────────────────────────────────────────────────────────── */
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

/* ══════════════════════════════════════════════════════════════════════════
 *  Compile-time configuration
 * ══════════════════════════════════════════════════════════════════════ */

/** @brief Default upscale factor when none is supplied via CLI. */
constexpr int DEFAULT_SCALE_FACTOR = 10;

/** @brief Thread block dimensions for the 2-D kernel launch grid.
 *
 *  16×16 = 256 threads per block — a common sweet-spot that balances
 *  occupancy, shared-memory pressure, and register usage on most
 *  NVIDIA architectures (Kepler through Hopper).                        */
constexpr int BLOCK_DIM_X = 16;
constexpr int BLOCK_DIM_Y = 16;

/* ══════════════════════════════════════════════════════════════════════════
 *  Error-handling helpers
 * ══════════════════════════════════════════════════════════════════════ */

/**
 * @brief Macro that wraps every CUDA API call with error checking.
 *
 * On failure the macro prints the file, line, and error string then terminates the process.
 */
#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t err = (call);                                           \
        if (err != cudaSuccess) {                                           \
            fprintf(stderr, "[CUDA ERROR] %s:%d — %s\n",                   \
                    __FILE__, __LINE__, cudaGetErrorString(err));            \
            exit(EXIT_FAILURE);                                             \
        }                                                                   \
    } while (0)

/* ══════════════════════════════════════════════════════════════════════════
 *  Device code — bilinear interpolation kernel
 * ══════════════════════════════════════════════════════════════════════ */

/**
 * @brief Clamp an integer to the range [0, max_val].
 *
 * Used to handle boundary pixels so we never read outside the source
 * image buffer.  Declared __device__ __forceinline__ so the compiler
 * inlines it directly into the kernel, avoiding call overhead.
 */
__device__ __forceinline__ int clamp(int value, int max_val)
{
    return min(max(value, 0), max_val);
}

/**
 * @brief Fetch a single channel value from the source image.
 *
 * @param src        Pointer to the source pixel buffer (row-major, interleaved channels).
 * @param src_w      Source image width  (pixels).
 * @param src_h      Source image height (pixels).
 * @param channels   Number of colour channels (e.g. 3 for RGB, 4 for RGBA).
 * @param x          Column index (clamped internally).
 * @param y          Row    index (clamped internally).
 * @param c          Channel index (0 = R, 1 = G, 2 = B, 3 = A).
 * @return           The unsigned-byte value of the requested sample.
 */
__device__ __forceinline__ unsigned char
sample_pixel(const unsigned char* src,
             int src_w, int src_h, int channels,
             int x, int y, int c)
{
    /* Clamp coordinates so edge pixels are simply replicated ("clamp-to-edge"). */
    x = clamp(x, src_w - 1);
    y = clamp(y, src_h - 1);

    return src[(y * src_w + x) * channels + c];
}

/**
 * @brief CUDA kernel — bilinear-interpolation upscale.
 *
 * Each thread computes exactly ONE output pixel.  The 2-D grid is
 * dimensioned to cover the entire output image; threads that fall
 * outside the valid range return immediately (guard clause).
 *
 * Bilinear interpolation works as follows:
 *
 *     A ──── t ────── B        A = src(x0, y0)   B = src(x1, y0)
 *     │               │        C = src(x0, y1)   D = src(x1, y1)
 *     s    (sx, sy)   │
 *     │               │        t = fractional x   (horizontal weight)
 *     C ───────────── D        s = fractional y   (vertical   weight)
 *
 *   result = lerp( lerp(A, B, t),      ← top    row blend
 *                  lerp(C, D, t), s )   ← bottom row blend, then vertical
 *
 * @param src        Device pointer to the source image.
 * @param dst        Device pointer to the destination (output) image.
 * @param src_w      Source width  (px).
 * @param src_h      Source height (px).
 * @param dst_w      Destination width  (px).
 * @param dst_h      Destination height (px).
 * @param channels   Number of colour channels per pixel.
 */
__global__ void bilinear_upscale_kernel(
    const unsigned char* __restrict__ src,
    unsigned char*       __restrict__ dst,
    int src_w, int src_h,
    int dst_w, int dst_h,
    int channels)
{
    /* ── 1. Compute the output pixel coordinates for this thread ────── */
    const int out_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int out_y = blockIdx.y * blockDim.y + threadIdx.y;

    /* Guard: threads outside the output image do nothing. */
    if (out_x >= dst_w || out_y >= dst_h)
        return;

    /* ── 2. Map output coordinates back to continuous source space ──── */
    /*    Use (out + 0.5) / dst * src - 0.5 so that pixel centres
     *    align correctly (avoids the half-pixel shift artefact).        */
    const float src_x = ((float)out_x + 0.5f) * ((float)src_w / (float)dst_w) - 0.5f;
    const float src_y = ((float)out_y + 0.5f) * ((float)src_h / (float)dst_h) - 0.5f;

    /* ── 3. Determine the four nearest source-pixel indices ─────────── */
    const int x0 = (int)floorf(src_x);   /* left   column */
    const int y0 = (int)floorf(src_y);   /* top    row    */
    const int x1 = x0 + 1;               /* right  column */
    const int y1 = y0 + 1;               /* bottom row    */

    /* ── 4. Fractional offsets (interpolation weights) ──────────────── */
    const float t = src_x - (float)x0;   /* horizontal blend factor */
    const float s = src_y - (float)y0;   /* vertical   blend factor */

    /* ── 5. Interpolate each channel independently ──────────────────── */
    const int out_idx = (out_y * dst_w + out_x) * channels;

    for (int c = 0; c < channels; ++c)
    {
        /* Fetch the 2×2 neighbourhood. */
        const float A = (float)sample_pixel(src, src_w, src_h, channels, x0, y0, c);
        const float B = (float)sample_pixel(src, src_w, src_h, channels, x1, y0, c);
        const float C = (float)sample_pixel(src, src_w, src_h, channels, x0, y1, c);
        const float D = (float)sample_pixel(src, src_w, src_h, channels, x1, y1, c);

        /* Bilinear blend: top row → bottom row → vertical mix. */
        const float top    = A + t * (B - A);
        const float bottom = C + t * (D - C);
        const float value  = top + s * (bottom - top);

        /* Clamp to [0, 255] and write. */
        dst[out_idx + c] = (unsigned char)fminf(fmaxf(value + 0.5f, 0.0f), 255.0f);
    }
}

/* ══════════════════════════════════════════════════════════════════════════
 *  Host-side logic
 * ══════════════════════════════════════════════════════════════════════ */

/**
 * @brief Print brief usage information to stderr.
 */
static void print_usage(const char* prog_name)
{
    fprintf(stderr,
            "Usage: %s <input.png> [output.png] [scale_factor]\n"
            "\n"
            "  input.png      Path to the source image (any format stb supports).\n"
            "  output.png     Output file path            (default: output.png).\n"
            "  scale_factor   Integer upscale multiplier   (default: %d).\n",
            prog_name, DEFAULT_SCALE_FACTOR);
}

/**
 * @brief Application entry point.
 *
 * Orchestrates the full pipeline:
 *   parse CLI → load image → allocate GPU buffers → launch kernel →
 *   copy back → save PNG → clean up.
 */
int main(int argc, char* argv[])
{
    /* ── CLI argument parsing ──────────────────────────────────────── */
    if (argc < 2) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    const char* input_path  = argv[1];
    const char* output_path = (argc >= 3) ? argv[2] : "output.png";
    const int   scale       = (argc >= 4) ? atoi(argv[3]) : DEFAULT_SCALE_FACTOR;

    if (scale < 1) {
        fprintf(stderr, "[ERROR] Scale factor must be >= 1 (got %d).\n", scale);
        return EXIT_FAILURE;
    }

    /* ── 1. Load the source image ──────────────────────────────────── */
    int src_w = 0, src_h = 0, channels = 0;

    /*  stbi_load returns an interleaved unsigned-char buffer.
     *  Passing 0 for the last arg means "keep the file's native channel count." */
    unsigned char* h_src = stbi_load(input_path, &src_w, &src_h, &channels, 0);
    if (!h_src) {
        fprintf(stderr, "[ERROR] Failed to load '%s': %s\n",
                input_path, stbi_failure_reason());
        return EXIT_FAILURE;
    }

    printf("[INFO] Loaded '%s': %d×%d, %d channel(s)\n",
           input_path, src_w, src_h, channels);

    /* ── 2. Compute output dimensions ──────────────────────────────── */
    const int dst_w = src_w * scale;
    const int dst_h = src_h * scale;

    printf("[INFO] Output size: %d×%d  (scale ×%d)\n", dst_w, dst_h, scale);

    const size_t src_bytes = (size_t)src_w * src_h * channels;
    const size_t dst_bytes = (size_t)dst_w * dst_h * channels;

    /* ── 3. Allocate host buffer for the output ────────────────────── */
    unsigned char* h_dst = (unsigned char*)malloc(dst_bytes);
    if (!h_dst) {
        fprintf(stderr, "[ERROR] Host malloc failed (%zu bytes).\n", dst_bytes);
        stbi_image_free(h_src);
        return EXIT_FAILURE;
    }

    /* ── 4. Allocate device (GPU) memory ───────────────────────────── */
    unsigned char* d_src = nullptr;
    unsigned char* d_dst = nullptr;

    CUDA_CHECK(cudaMalloc(&d_src, src_bytes));
    CUDA_CHECK(cudaMalloc(&d_dst, dst_bytes));

    /* ── 5. Transfer source image Host → Device ────────────────────── */
    CUDA_CHECK(cudaMemcpy(d_src, h_src, src_bytes, cudaMemcpyHostToDevice));

    /* ── 6. Configure and launch the kernel ────────────────────────── */
    /*    Grid dimensions are rounded up so every output pixel is covered. */
    const dim3 block(BLOCK_DIM_X, BLOCK_DIM_Y);
    const dim3 grid(
        (dst_w + BLOCK_DIM_X - 1) / BLOCK_DIM_X,
        (dst_h + BLOCK_DIM_Y - 1) / BLOCK_DIM_Y
    );

    printf("[INFO] Launching kernel: grid(%d, %d), block(%d, %d)\n",
           grid.x, grid.y, block.x, block.y);

    /* ── CUDA event-based timing ──────────────────────────────────── */
    cudaEvent_t t_start, t_stop;
    CUDA_CHECK(cudaEventCreate(&t_start));
    CUDA_CHECK(cudaEventCreate(&t_stop));

    CUDA_CHECK(cudaEventRecord(t_start));

    bilinear_upscale_kernel<<<grid, block>>>(
        d_src, d_dst,
        src_w, src_h,
        dst_w, dst_h,
        channels
    );

    CUDA_CHECK(cudaEventRecord(t_stop));

    /* Synchronise and check for kernel launch errors. */
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, t_start, t_stop));
    printf("[INFO] Kernel execution time: %.3f ms\n", kernel_ms);

    /* ── 7. Copy result Device → Host ──────────────────────────────── */
    CUDA_CHECK(cudaMemcpy(h_dst, d_dst, dst_bytes, cudaMemcpyDeviceToHost));

    /* ── 8. Write the upscaled image to disk ───────────────────────── */
    const int stride = dst_w * channels;   /* row stride in bytes */

    if (!stbi_write_png(output_path, dst_w, dst_h, channels, h_dst, stride)) {
        fprintf(stderr, "[ERROR] Failed to write '%s'.\n", output_path);
    } else {
        printf("[INFO] Saved '%s': %d×%d\n", output_path, dst_w, dst_h);
    }

    /* ── 9. Cleanup — free every resource in reverse allocation order ─ */
    CUDA_CHECK(cudaEventDestroy(t_stop));
    CUDA_CHECK(cudaEventDestroy(t_start));
    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFree(d_src));
    free(h_dst);
    stbi_image_free(h_src);   /* stb uses its own allocator */

    printf("[INFO] Done.\n");
    return EXIT_SUCCESS;
}
