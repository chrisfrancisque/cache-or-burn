"""Reference outputs from Hugging Face transformers.

Runs Qwen3-0.6B through HF's own implementation and saves what our engine must
reproduce: each prompt's token ids, the logits of one forward pass over the
prompt, and the tokens generate() picks with greedy decoding.

Each prompt runs on its own (no batching), so there is exactly one right answer
per prompt: for the naive, the KV-cached and the batched engine alike.

Run:  uv run python engine/reference.py
"""
import argparse
import platform
import subprocess
from datetime import datetime, timezone

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "models/Qwen3-0.6B"
OUT_PATH = "results/raw/phase1_reference.pt"

# Different lengths on purpose: the batch-of-4 step will need padding.
PROMPTS = [
    "What is the capital of France? Answer in one word.",
    "Write a haiku about memory bandwidth.",
    "List three differences between a CPU and a GPU.",
    "Explain what a KV cache is in a language model, in one short paragraph.",
]


def encode(tokenizer, prompt):
    """Prompt text -> token ids, using Qwen3's chat template with thinking off."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,  # end with "<|im_start|>assistant\n" so the model answers
        enable_thinking=False,       # no <think>...</think> block
    )
    return tokenizer(text, return_tensors="pt").input_ids  # shape [1, prompt_len]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.float32, attn_implementation="eager"
    ).to(args.device).eval()

    records = []
    for i, prompt in enumerate(PROMPTS):
        input_ids = encode(tokenizer, prompt).to(args.device)
        with torch.no_grad():
            # One forward pass over the whole prompt: a score for every vocab token at every position.
            prefill_logits = model(input_ids).logits[0]  # [prompt_len, vocab]

            out = model.generate(
                input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=args.max_new_tokens,
                do_sample=False, temperature=None, top_p=None, top_k=None,  # greedy: always take the argmax
                return_dict_in_generate=True,
                output_logits=True,
            )

        new_ids = out.sequences[0, input_ids.shape[1]:]
        step_logits = torch.stack(out.logits)[:, 0].float()  # [new_tokens, vocab]

        # Sanity checks: generation really was greedy, and the two code paths agree.
        assert torch.equal(step_logits.argmax(-1), new_ids), "generate() did not pick the argmax"
        assert prefill_logits[-1].argmax() == new_ids[0], "prefill and generate disagree on token 1"

        # Gap between the best and second-best score at each step. A tiny gap is a near-tie,
        # where a different but still correct engine could legitimately pick the other token.
        top2 = step_logits.topk(2, dim=-1).values
        margins = top2[:, 0] - top2[:, 1]

        records.append({
            "prompt": prompt,
            "input_ids": input_ids[0].cpu(),
            "prefill_logits": prefill_logits.cpu(),
            "new_ids": new_ids.cpu(),
            "margins": margins.cpu(),
            "text": tokenizer.decode(new_ids, skip_special_tokens=True),
        })
        print(f"[{i}] prompt {input_ids.shape[1]} tokens -> generated {len(new_ids)} tokens, "
              f"smallest top-1/top-2 gap {margins.min():.4f}")
        print(f"    {records[-1]['text']!r}\n")

    meta = {
        "model_dir": MODEL_DIR, "dtype": "float32", "attn": "eager", "device": args.device,
        "max_new_tokens": args.max_new_tokens, "torch": str(torch.__version__),  # plain str so torch.load(weights_only=True) accepts it
        "transformers": transformers.__version__, "python": platform.python_version(),
        "machine": platform.platform(), "git_commit": git_commit(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    torch.save({"meta": meta, "records": records}, OUT_PATH)
    print(f"Saved {len(records)} reference records to {OUT_PATH}")


if __name__ == "__main__":
    main()
