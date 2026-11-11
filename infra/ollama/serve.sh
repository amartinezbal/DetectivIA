#!/usr/bin/env bash
# Run Ollama on the host GPU for local development.
#
# Ollama runs natively (not in Docker): GPU passthrough to containers would need the
# NVIDIA Container Toolkit. Install without sudo:
#   curl -L https://ollama.com/download/ollama-linux-amd64.tar.zst | unzstd | tar -x -C ~/.local/ollama
set -euo pipefail

# Context window. Ollama's default is small and it *silently truncates* longer prompts;
# NPC persona + history needs more. 16k fits qwen3:8b (Q4) + KV cache in 12 GB VRAM.
export OLLAMA_CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-16384}"
# Flash attention + quantized KV cache: less VRAM per token of context.
export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"
export OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}"
# Keep the model loaded between turns so replies don't pay a reload cost.
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-30m}"
# Classifier, NPC voice and leak check can run concurrently.
export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-2}"
export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"

exec "${OLLAMA_BIN:-ollama}" serve
