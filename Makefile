# ══════════════════════════════════════════════════════════════════════════
#  Makefile — CUDA Image Scaler
#
#  Targets:
#    make          Build the release binary (default).
#    make debug    Build with debug symbols + device debug info.
#    make clean    Remove build artefacts.
#    make test     Run a quick smoke-test (requires input.png).
# ══════════════════════════════════════════════════════════════════════════

# ── Toolchain ─────────────────────────────────────────────────────────────
NVCC        := nvcc
NVCC_FLAGS  := -O2 -std=c++17

# Target CUDA compute capabilities (adjust for your enviroment):
#   https://developer.nvidia.com/cuda/gpus
ARCH_FLAGS := \
			-gencode arch=compute_86,code=sm_86 \
			-gencode arch=compute_86,code=compute_86

# ── Paths ─────────────────────────────────────────────────────────────────
SRC         := image_scaler.cu
TARGET      := image_scaler

# ── Default target ────────────────────────────────────────────────────────
.PHONY: all debug clean test

all: $(TARGET)

$(TARGET): $(SRC) stb_image.h stb_image_write.h
	$(NVCC) $(NVCC_FLAGS) $(ARCH_FLAGS) -o $@ $<

# Debug build: device-side debug info + host-side symbols.
debug: NVCC_FLAGS := -G -g -std=c++17
debug: $(SRC) stb_image.h stb_image_write.h
	$(NVCC) $(NVCC_FLAGS) $(ARCH_FLAGS) -o $(TARGET) $<

# Quick smoke-test with a sample image.
test: $(TARGET)
	./$(TARGET) input.png output.png 10
	@echo "Check output.png"

clean:
	rm -f $(TARGET)
