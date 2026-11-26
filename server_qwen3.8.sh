#!/usr/bin/env bash
export CUDA_CACHE_PATH=/tmp/nv_cache
# Qwen3.8-27B NVFP4-Q4_K_M + Tencent DSpine (GPU) + Zen 5 AVX-512 VNNI 1xN NVFP4/Q6_K optimal config
# Verified on RTX 5060 8GB + Ryzen 9 9955HX (64K ctx, VRAM 7430->7612 MiB, zero WDDM spillover):
#   - 8K Chinese summary: Prefill ~547 tok/s, Decode ~7.97 tok/s (+88% vs 4.23 tok/s base)
#   - C++17 code gen:     Decode ~9.96 tok/s (+136% vs 4.23 tok/s base)
# All 64 Attn + 48 GDN + 64K KV Cache + DSpine (5-layer) on GPU; NVFP4 FFN + token_embd + output on CPU.
# Note: --spec-draft-n-ubatch 16 avoids op-offload staging of 995 MiB output.weight on CUDA0 (-1008 MiB VRAM).
./build/bin/osmium-server \
  -m ~/models/Qwen3.8-27B-NVFP4-Q4_K_M.gguf \
  --mmproj ~/models/mmproj-Qwen3.8-27B-F16.gguf --no-mmproj-offload \
  -md ~/models/Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf \
  --spec-type draft-dspine --spec-draft-n-max 5 --spec-draft-n-ubatch 16 \
  -ngld 99 \
  -ngl 99 --fit off \
  -ot '\.ffn_(up|down|gate)\.weight=CPU,(token_embd|output)\.weight=CPU' \
  -c 65536 -np 1 -ctk q4_0 -ctv q4_0 -fa on \
  -t 16 -b 1024 -ub 1024 \
  -lm dio \
  --temp 0 --top-k 1 \
  --reasoning off --no-reasoning-preserve \
  --host 127.0.0.1 \
  --port 8080 \
  --no-cache-prompt
