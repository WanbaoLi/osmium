<div align="center">

# Osmium

**High-Density C++ / CUDA / AVX-512 Inference Engine for 8 GB GPUs**

*Run 35B MoE @ 128K context (**47.27 tok/s**) and 27B Dense @ 64K context (**~10 tok/s**) on an 8 GB Laptop GPU — with zero WDDM VRAM spillover and zero swap churn.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20WSL2%20%7C%20Windows%2011-0078D4.svg)](#build)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%2B%20%7C%20Blackwell%20sm__120a-76B900.svg)](#build)
[![CPU](https://img.shields.io/badge/CPU-Zen%205%20AVX--512%20VNNI-ED1C24.svg)](#key-engineering-breakthroughs)

</div>

---

> **Why "Osmium"?** Osmium is the densest naturally occurring element on Earth. This engine is built around one obsession: **squeezing maximum model intelligence, context length, and token throughput into an 8 GB consumer GPU.**

Most inference frameworks treat 8 GB GPUs as toys for 7B–8B models — the moment you push a 27B–35B model or a 64K–128K context window, Windows WDDM silently spills into shared system RAM and throughput collapses by 10x.

**Osmium** is engineered from the metal up for **8 GB Blackwell (`sm_120a`) + AVX-512 hybrid systems**, keeping VRAM strictly below the **7,650 MiB WDDM safety line** while maximizing both GPU Tensor Cores and CPU AVX-512 VNNI pipelines.

---

## Verified Benchmarks (8 GB Laptop GPU)

Measured on **RTX 5060 Laptop 8 GB (`sm_120a`, WDDM budget ≤ 7,650 MiB)** + **Ryzen 9 9955HX (16C/32T Zen 5, AVX-512 VNNI, 32 GB RAM, 54.4 GB/s)**:

| Model | Quantization | Context | KV Cache | Peak VRAM | Prefill | Decode | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.6-35B-A3B** (MoE + Vision) | NVFP4 + Q4_K_M | **128K** | `q4_0` FA | **≤ 7,650 MiB** | High-batch async | **47.27 tok/s** | Zero WDDM spill |
| **Qwen3.8-27B** (Dense + DSpine, 8K CN Summary) | NVFP4 + Q4_K_M | **64K** | `q4_0` FA | **7,612 MiB** | **~547 tok/s** | **7.97 tok/s** | **+88%** vs 4.23 base |
| **Qwen3.8-27B** (Dense + DSpine, C++17 Codegen) | NVFP4 + Q4_K_M | **64K** | `q4_0` FA | **7,612 MiB** | **~547 tok/s** | **9.96 tok/s** | **+136%** vs 4.23 base |

- **Zero Swap / Zero Pagefile Churn**: `PagesOut = 0.0 MiB` across server startup and shutdown via Direct I/O (`-lm dio`) and tmpfs CUDA JIT caching.

---

## Key Engineering Breakthroughs

### 1. Zero-Extra-VRAM Borrowed Prefill Staging (`weight_stage[2]`)
During large-batch Prefill, MoE layers need large contiguous weight buffers (`2 × 144+ MiB`). Instead of allocating extra VRAM and triggering WDDM spillover, Osmium **dynamically borrows the tail slots of the MoE expert LRU cache** as a double-buffered async Prefill staging pool — **0 MiB extra VRAM**, with overlapped async H2D prefetching and batched expert uploads (`osmium_moe_cache` + `ggml_backend_tensors_set_batch_async`).

### 2. Custom Zen 5 AVX-512 VNNI NVFP4 & AVX2 Q6_K Microkernels
When FFN or cold expert weights live in system RAM, generic scalar/AVX2 paths bottleneck the entire system. Osmium includes custom **1×N tiled GEMM kernels** (`N = 1..8`):
- **AVX-512 VNNI NVFP4 (`_mm512_dpbusd_epi32`)**: 64-byte aligned thread-local activation packing + LUT-based FP4 dequantization directly in ZMM registers.
- **AVX2 Q6_K × Q8_K 1×N GEMM**: Amortizes weight loads across speculative verification batches (`n_tile` up to 8).

### 3. 8 GB-Friendly DSpine Speculative Decoding
Integrates 5-layer GPU **DSpine** draft speculative decoding with legacy GGUF fallback:
- All 64 Attention + 48 GDN + 64K KV Cache + 5-layer DSpine draft stay resident in 8 GB VRAM.
- `--spec-draft-n-ubatch 16` avoids op-offload staging of the 995 MiB `output.weight` on CUDA0 (**-1,008 MiB VRAM saved**), pushing 27B Dense decode from `4.23 tok/s` up to **`9.96 tok/s`**.

### 4. Strict WDDM Discipline & Direct I/O (`-lm dio`)
- Bypasses OS page-cache bloat during model loading to prevent gigabytes of `pagefile.sys` / swap write wear on 32 GB machines.
- Native **Linux / WSL2** and **Windows 11 (MSVC + CUDA 13.5)** builds with all non-essential legacy backends stripped for fast compile times.

---

## Architecture Overview

```text
+-----------------------------------------------------------------------+
|                       RTX 5060 8 GB (sm_120a)                         |
|                       Strict Budget <= 7,650 MiB                      |
|  +-------------------------------+  +------------------------------+  |
|  | Attention / GDN + FlashAttn   |  | MoE Expert LRU Cache (4.3GB) |  |
|  | 64K-128K KV Cache (q4_0)      |  |  +-> Tail Borrowed as 0-VRAM |  |
|  | DSpine 5-Layer GPU Draft      |  |      Prefill weight_stage[2] |  |
|  +-------------------------------+  +------------------------------+  |
+----------------------------------^------------------------------------+
                                   | Async Batched H2D (CUDA Streams)
+----------------------------------v------------------------------------+
|              Ryzen 9 9955HX (Zen 5, AVX-512 VNNI, 54.4 GB/s)          |
|  +-------------------------------+  +------------------------------+  |
|  | AVX-512 VNNI 1xN NVFP4 GEMM   |  | Direct I/O (-lm dio) Loader  |  |
|  | AVX2 1xN Q6_K GEMM            |  | Zero Pagefile / Swap Churn   |  |
|  +-------------------------------+  +------------------------------+  |
+-----------------------------------------------------------------------+
```

---

## Build

### Linux / WSL2 (GCC + CUDA 12.8/13.x + Ninja)

```bash
git clone https://github.com/WanbaoLi/osmium.git
cd osmium

cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120a-real \
  -DGGML_NATIVE=ON \
  -DOSMIUM_BUILD_TESTS=OFF \
  -DOSMIUM_BUILD_EXAMPLES=OFF

cmake --build build -j
```

### Windows 11 Native (VS 2022/2026 MSVC + CUDA 12.8/13.x + Ninja)

Open a **Visual Studio x64 Developer Command Prompt**:

```cmd
git clone https://github.com/WanbaoLi/osmium.git
cd osmium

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

> **Note**: Change `120a-real` to your GPU's compute capability if not using Blackwell (e.g., `89-real` for Ada RTX 40xx, `86-real` for Ampere RTX 30xx).

---

## Quick Start

### 1. 35B MoE @ 128K Context on 8 GB VRAM (`47.27 tok/s`)

```bash
export CUDA_CACHE_PATH=/tmp/nv_cache
./build/bin/osmium-server \
  -m ~/models/Qwen3.6-35B-NVFP4-Q4_K_M.gguf \
  --mmproj ~/models/mmproj-Qwen3.6-35B-F16.gguf --no-mmproj-offload \
  -ngl 99 --fit off --cpu-moe --moe-cache-mib 4350 --moe-cache-cpu-share 0.0 \
  -c 131072 -np 1 -ctk q4_0 -ctv q4_0 -fa on \
  -t 16 -b 4096 -ub 4096 -lm dio \
  --host 127.0.0.1 --port 8080 --no-cache-prompt
```

### 2. 27B Dense + DSpine @ 64K Context on 8 GB VRAM (`7.97–9.96 tok/s`)

```bash
export CUDA_CACHE_PATH=/tmp/nv_cache
./build/bin/osmium-server \
  -m ~/models/Qwen3.8-27B-NVFP4-Q4_K_M.gguf \
  --mmproj ~/models/mmproj-Qwen3.8-27B-F16.gguf --no-mmproj-offload \
  -md ~/models/Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf \
  --spec-type draft-dspine --spec-draft-n-max 5 --spec-draft-n-ubatch 16 \
  -ngld 99 -ngl 99 --fit off \
  -ot '\.ffn_(up|down|gate)\.weight=CPU,(token_embd|output)\.weight=CPU' \
  -c 65536 -np 1 -ctk q4_0 -ctv q4_0 -fa on \
  -t 16 -b 1024 -ub 1024 -lm dio \
  --host 127.0.0.1 --port 8080 --no-cache-prompt
```

### 3. OpenAI-Compatible API

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "osmium",
    "messages": [{"role": "user", "content": "Explain NVFP4 quantization in 3 bullet points."}]
  }'
```

---

## Binaries Included

| Binary | Description |
| :--- | :--- |
| `osmium-server` | High-performance OpenAI-compatible HTTP inference server |
| `osmium-cli` | Interactive command-line inference & device inspection (`--list-devices`) |
| `osmium-bench` | Prompt/generation throughput benchmark suite |
| `osmium-quantize` | GGUF model quantization utility |
| `osmium-mtmd-cli` | Multimodal (vision/audio) CLI |

---

## License & Acknowledgments

Released under the **MIT License** (see [LICENSE](LICENSE)).

Osmium is derived from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) and built on top of [ggml](https://github.com/ggml-org/ggml).

---

<div align="center">
If Osmium helps you squeeze bigger models and longer contexts into your 8 GB GPU, consider giving it a ⭐ on GitHub!
</div>
