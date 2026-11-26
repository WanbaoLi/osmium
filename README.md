# Osmium

High-density C++/CUDA/AVX-512 LLM inference engine engineered for consumer low-VRAM GPUs (8 GB class, Blackwell `sm_120a`) paired with modern high-bandwidth AVX-512 CPUs (Zen 5).

## Highlights

- **8 GB VRAM High-Density Inference**: Runs 35B MoE (128K context) and 27B Dense (64K context) NVFP4 models within `<= 7650 MiB` VRAM without WDDM spillover.
- **Hybrid CPU + GPU Execution**:
  - Blackwell `sm_120a` native CUDA kernels & FlashAttention (`q4_0` KV cache).
  - Zen 5 AVX-512 VNNI 1xN NVFP4 GEMM & AVX2 1xN Q6_K GEMM.
  - MoE expert LRU cache with zero-extra-VRAM borrowed Prefill weight staging (`weight_stage[2]`) and batched async H2D uploads.
- **DSpine Speculative Decoding**: Integrated 5-layer GPU draft speculative decoding with legacy GGUF fallback.
- **Direct I/O (`-lm dio`)**: Minimal page-cache pollution and zero swap/pagefile churn.
- **Cross-Platform**: Native builds for both **Linux / WSL2** and **Windows 11 (MSVC + CUDA 13.5)**.

## Build

### Linux / WSL2 (CUDA `sm_120a` + Zen 5 AVX-512)

```bash
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120a-real \
  -DGGML_NATIVE=ON \
  -DOSMIUM_BUILD_TESTS=OFF \
  -DOSMIUM_BUILD_EXAMPLES=OFF
cmake --build build -j
```

### Windows 11 (VS 2022/2026 MSVC + CUDA 12.8/13.x + Ninja)

Run in a Developer Command Prompt (x64):

```cmd
cmake -B build-win -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_CUDA=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=120a-real ^
  -DGGML_NATIVE=OFF ^
  -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON ^
  -DGGML_AVX512=ON -DGGML_AVX512_VBMI=ON -DGGML_AVX512_VNNI=ON -DGGML_AVX512_BF16=ON ^
  -DOSMIUM_BUILD_TESTS=OFF ^
  -DOSMIUM_BUILD_EXAMPLES=OFF
cmake --build build-win -j 16
```

## Binaries

- `osmium-server` — OpenAI-compatible HTTP inference server
- `osmium-cli` — Interactive CLI
- `osmium-bench` — Throughput & latency benchmark tool
- `osmium-quantize` — GGUF quantization utility
- `osmium-mtmd-cli` — Multimodal CLI

## License & Acknowledgments

MIT License (see [LICENSE](LICENSE)).

Osmium is derived from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) and powered by [ggml](https://github.com/ggml-org/ggml).
