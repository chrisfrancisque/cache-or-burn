"""A minimal Qwen3 forward pass in plain PyTorch.

Built piece by piece in Phase 1. Weights live in a plain dict (name -> tensor)
rather than nn.Module classes, so every matrix multiply is visible in the code.

Inspect the weights:  uv run python engine/qwen3.py
"""
import json
from dataclasses import dataclass

import torch
from safetensors import safe_open

MODEL_DIR = "models/Qwen3-0.6B"


@dataclass
class Config:
    vocab_size: int           # number of distinct tokens (151,936)
    hidden_size: int          # width of the vector that represents each token (1024)
    intermediate_size: int    # width inside each MLP block (3072)
    num_hidden_layers: int    # number of transformer blocks stacked in sequence (28)
    num_attention_heads: int  # query heads per layer (16)
    num_key_value_heads: int  # key/value heads per layer (8): fewer than query heads = GQA
    head_dim: int             # width of each head (128)
    rope_theta: float         # base frequency for rotary position encoding (RoPE)
    rms_norm_eps: float       # small constant that keeps RMSNorm from dividing by zero
    tie_word_embeddings: bool  # True: the output layer reuses the input embedding matrix

    @classmethod
    def from_model_dir(cls, model_dir=MODEL_DIR):
        with open(f"{model_dir}/config.json") as f:
            raw = json.load(f)
        return cls(**{name: raw[name] for name in cls.__dataclass_fields__})


def load_weights(model_dir=MODEL_DIR, device="mps", dtype=torch.float32):
    """Read model.safetensors one tensor at a time, moving each to `device` as `dtype`.

    Streaming keeps peak memory near the final size, instead of holding the BF16
    copy on the CPU and the float32 copy on the GPU at the same time.
    """
    cfg = Config.from_model_dir(model_dir)
    weights = {}
    with safe_open(f"{model_dir}/model.safetensors", framework="pt", device="cpu") as f:
        for name in f.keys():
            # Tied embeddings: this checkpoint stores lm_head.weight as a byte-identical copy of
            # embed_tokens. Skip it and reuse embed_tokens for the output layer (saves ~600 MB in fp32).
            if cfg.tie_word_embeddings and name == "lm_head.weight":
                continue
            weights[name] = f.get_tensor(name).to(device=device, dtype=dtype)
    return weights


def describe_weights(model_dir=MODEL_DIR):
    """Print every weight's name, shape and dtype, reading only the file header (no data)."""
    cfg = Config.from_model_dir(model_dir)
    print(cfg, "\n")

    total = 0
    with safe_open(f"{model_dir}/model.safetensors", framework="pt", device="cpu") as f:
        names = sorted(f.keys())
        for name in names:
            tensor_slice = f.get_slice(name)
            shape = tensor_slice.get_shape()
            count = 1
            for dim in shape:
                count *= dim
            total += count
            # The 28 layers are identical in shape: show layer 0 in full, skip the rest.
            if ".layers." in name and ".layers.0." not in name:
                continue
            print(f"{name:55s} {str(shape):18s} {tensor_slice.get_dtype():5s} {count:>12,}")

    print(f"\n(layers 1-{cfg.num_hidden_layers - 1} have the same shapes as layer 0)")
    print(f"{len(names)} tensors, {total:,} parameters, {total * 2 / 1e9:.2f} GB in BF16")


if __name__ == "__main__":
    describe_weights()
