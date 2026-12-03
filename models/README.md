# Models

Weights are gitignored. This file records exactly what we use so anyone can re-download the same files.

| Phase | Model | Repo | File | Size | Quant | License | Context limit | Verified |
|---|---|---|---|---|---|---|---|---|
| 0, 2–3 | Qwen3-0.6B | `unsloth/Qwen3-0.6B-GGUF` | `Qwen3-0.6B-Q4_K_M.gguf` | ~397 MB | Q4_K_M | Apache-2.0 | 32,768 tokens | 2026-12-02 |
| 1 | Qwen3-0.6B | `Qwen/Qwen3-0.6B` | `model.safetensors` + config/tokenizer files | ~1.5 GB | BF16 (unquantized) | Apache-2.0 | 32,768 tokens (card); `max_position_embeddings` = 40,960 | 2026-12-02 |

## Notes

- The official repo `Qwen/Qwen3-0.6B-GGUF` (Apache-2.0) only provides `Qwen3-0.6B-Q8_0.gguf` (~639 MB). It has no Q4_K_M, so we use unsloth's Q4_K_M conversion of the same official weights.
- Quantized files from different publishers (unsloth, bartowski, …) are **not byte-identical**, even at the same nominal quant. Always record the repo, not just "Q4_K_M".

- Qwen3-0.6B `config.json` (Phase 1 engine reads it): hidden 1024, 28 layers, 16 query heads, 8 KV heads, head_dim 128, FFN 3072 (SiLU), vocab 151,936, rope_theta 1,000,000, RMSNorm eps 1e-6, tied input/output embeddings, no attention bias. Needs `transformers >= 4.51`.
- Thinking mode is turned off with `enable_thinking=False` in `apply_chat_template`.

## Download

```bash
uv run hf download unsloth/Qwen3-0.6B-GGUF Qwen3-0.6B-Q4_K_M.gguf --local-dir models
uv run hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
```
