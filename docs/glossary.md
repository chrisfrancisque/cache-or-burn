# Glossary

Terms in the order we met them. Each entry gives the term, a short definition, and where it shows up in this repo.

## Phase 0

**uv / lockfile:** `uv` manages the Python version, the virtual env (`.venv/`) and the packages. `uv.lock` pins the exact version of every package, so anyone can rebuild an identical environment with `uv sync`.
*Where:* `pyproject.toml`, `uv.lock`.

**MPS (Metal Performance Shaders):** Apple's GPU compute library. PyTorch uses it when you put tensors on `device="mps"`, the Mac equivalent of `"cuda"`.
*Where:* Phase 1 `engine/` (PyTorch on MPS).

**Metal:** Apple's low-level GPU API, the Mac counterpart of CUDA (NVIDIA) and ROCm (AMD). llama.cpp's Mac backend (`ggml-metal`) runs its kernels through Metal; you saw it compile those kernel libraries the first time `llama-bench` ran.
*Where:* every llama.cpp run in Phases 0–3 (`backend = MTL` in `llama-bench` output).

**Unified memory:** On Apple Silicon the CPU and GPU share one pool of RAM (8 GB here), so model weights don't need to be copied to separate "GPU memory". That makes **memory bandwidth** (100 GB/s on the M2) the speed limit for reading weights.
*Where:* `has unified memory = true` in llama.cpp's startup log; Phase 2 roofline math.

**recommendedMaxWorkingSetSize:** The most memory macOS recommends the GPU uses at once. On this Mac it is **5,726.63 MB (~5.6 GB) of 8 GB (~70%)**. The rest is reserved for macOS and other apps. Model weights + KV cache + scratch buffers must fit under it.
*Where:* llama.cpp startup log; it limits model and context sizes in Phases 2–3.

**GGUF:** A single-file model format from the llama.cpp project. One file holds the weights (often quantized), the tokenizer and metadata (architecture, layer count, context length…), so llama.cpp can memory-map it and run it with nothing else.
*Where:* `models/*.gguf`, recorded in `models/README.md`.

**Quantization (Q4_K_M, Q8_0, F16):** Storing weights with fewer bits than the 16 used in training. Q8_0 ≈ 8 bits per weight; Q4_K_M ≈ 4.5–5 bits on average ("K" = block-wise k-quant scheme, "M" = medium mix, where some sensitive tensors keep more bits). Fewer bytes per weight means less memory and fewer bytes to read per generated token.
*Where:* GGUF filenames; Phase 2 quantization sweep.

**pp / prefill:** Processing the prompt. All prompt tokens are known up front, so they go through the model in one big parallel pass, and each weight loaded from memory is reused for every token. `llama-bench` reports it as `ppN` (N prompt tokens). Our first run: **pp512 = 2,301 tok/s**.
*Where:* `results/raw/phase0_llamabench_qwen3-0.6b-q4km.md`; it becomes time to first token (TTFT) in Phases 3–4.

**tg / decode:** Generating output one token at a time. Each new token depends on the previous one, so every token needs its own pass that reads all the weights again. `llama-bench` reports it as `tgN`. Our first run: **tg128 = 136 tok/s**.
*Where:* same file; it becomes decode tok/s and inter-token latency in Phases 3–4.

**Compute-bound vs. memory-bound:** A task is compute-bound when the math units are the bottleneck (prefill: ~75% of the M2's math capacity in use), and memory-bound when waiting for data from memory is (decode: ~5% of the math capacity in use; it waits on 373 MiB of weights per token over 100 GB/s, a ceiling of about 256 tok/s).
*Where:* Phase 2 roofline analysis.
