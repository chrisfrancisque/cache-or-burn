# Models

Weights are gitignored. This file records exactly what we use so anyone can re-download the same files.

| Phase | Model | Repo | File | Size | Quant | License | Context limit | Verified |
|---|---|---|---|---|---|---|---|---|
| 0, 2–3 | Qwen3-0.6B | `unsloth/Qwen3-0.6B-GGUF` | `Qwen3-0.6B-Q4_K_M.gguf` | ~397 MB | Q4_K_M | Apache-2.0 | 32,768 tokens | 2026-12-02 |

## Notes

- The official repo `Qwen/Qwen3-0.6B-GGUF` (Apache-2.0) only provides `Qwen3-0.6B-Q8_0.gguf` (~639 MB). It has no Q4_K_M, so we use unsloth's Q4_K_M conversion of the same official weights.
- Quantized files from different publishers (unsloth, bartowski, …) are **not byte-identical**, even at the same nominal quant. Always record the repo, not just "Q4_K_M".

## Download

```bash
uv run hf download unsloth/Qwen3-0.6B-GGUF Qwen3-0.6B-Q4_K_M.gguf --local-dir models
```
