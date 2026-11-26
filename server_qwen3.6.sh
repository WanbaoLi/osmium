#!/usr/bin/env bash
export CUDA_CACHE_PATH=/tmp/nv_cache
./build/bin/osmium-server \
  -m ~/models/Qwen3.6-35B-NVFP4-Q4_K_M.gguf \
  --mmproj ~/models/mmproj-Qwen3.6-35B-F16.gguf --no-mmproj-offload \
  -ngl 99 --fit off --cpu-moe --moe-cache-mib 4350 --moe-cache-cpu-share 0.0 \
  -c 131072 -np 1 -ctk q4_0 -ctv q4_0 -fa on \
  -t 16 -b 4096 -ub 4096 \
  -lm dio \
  --temp 0 --top-k 1 \
  --reasoning off --no-reasoning-preserve \
  --host 127.0.0.1 \
  --port 8080 \
  --no-cache-prompt
