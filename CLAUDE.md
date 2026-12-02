# CLAUDE.md: Cache or Burn

## The project

**Cache or Burn:** What does an AI agent really cost to run? Dollars, joules, and the KV cache, from a MacBook to an MI300X.

An AI agent sends its whole conversation to the model again on every turn, and that conversation keeps growing. This project measures what that does to latency, throughput, cost, and energy, from a laptop up to datacenter GPUs. It also tests which hardware and software choices change the result: the KV cache, prefix caching, GPU memory size vs. memory bandwidth, and batching.

Phases, concepts, readings and "done when" criteria are in **`ROADMAP.md`**. Work on the current phase only.

## Who you're working with

- Chris is building this to learn inference engineering deeply. He's comfortable with Python and Java and new to GPU and inference tooling.
- **You write the code. Chris runs the commands. Chris must understand everything we build.**

## Working rules

### Learning first
- Before you create a new file, explain in plain English what it will do and why it's designed that way (one short paragraph). After writing it, point out the 2–3 most important lines.
- When a concept comes up for the first time, explain it and add it to `docs/glossary.md`: the term, a 1–3 sentence definition, and where it shows up in our code.
- **Never write Chris's predictions.** Before each experiment, ask him to write his prediction and reasoning in `notes/predictions.md`. After the run, compare the result with his prediction. If he was wrong, ask a guiding question before you explain.
- At the end of each phase, ask Chris 3–5 teach-back questions. He answers in `notes/learning-log.md` and you correct any gaps. Then summarize the phase and stop.
- Keep the code small and readable: standard library plus a few well-known packages. No web UI, database, or orchestration framework.

### Commands
- **You may run read-only inspection commands yourself:** `ls`, `cat`, `head`, `tail`, `grep`, `wc`, `git status`, `git diff`, `git log`, and reading files under `results/`.
- **Chris runs everything else himself:** installs, downloads, scripts, servers, benchmarks, `git commit`/`push`, `ssh`, `rsync`, and cloud CLIs. For each command, give him:
  1. the exact command in a code block,
  2. one line per flag explaining what it does,
  3. the output to expect and roughly how long it takes.
  Then wait. He'll paste the output, or tell you it finished if the results are written to files you can read.
- Never run `sudo`. Never print secrets or ask Chris to paste them.

### Money and cloud
- Before anything that costs money, state the provider, the GPU, the $/hr, the expected runtime and the expected cost. Then wait for his OK.
- Everything must work locally first (Mac, small model). **No debugging on paid GPU time.**
- After each cloud session, give him a checklist:
  1. copy the results back,
  2. stop AND delete the instance and its volumes (stopped RunPod pods keep billing for storage),
  3. log the actual spend in `notes/spend.md`.

### Public repo hygiene
- This repo will be public. Use only public models, public datasets and our own measurements. No employer names, internal data, internal project names or confidential information.
- Secrets go only in `.env`, which is gitignored. Model weights, downloaded datasets and large raw outputs are gitignored too.
- Don't commit third-party datasets. Commit the download scripts and the statistics we derive from the data. Check each dataset's license and record it.

## Hardware and services

| Where | What | Used for |
|---|---|---|
| Mac | MacBook Pro 13" M2 (2022), 8 GB unified memory, 100 GB/s bandwidth, macOS 15.7 | Phases 0–3, all local testing |
| Kaggle | Free NVIDIA T4 notebooks | Free testing of the CUDA path |
| Modal | Serverless NVIDIA GPUs (e.g., H100), $30/month free credits | Scripted NVIDIA runs |
| RunPod | RTX 4090 (24 GB) | Consumer-GPU data point |
| AMD Developer Cloud | MI300X (192 GB), free credits | AMD data point |
| Fireworks | Managed API serving Qwen3-8B | API cost and latency baseline |

Prices change, so verify them before each run and record the price you used.

**The 8 GB Mac:** macOS lets the GPU use only part of the 8 GB. llama.cpp prints the cap as `recommendedMaxWorkingSetSize` when it starts. Don't suggest raising the cap. Locally, use 0.6B–1.7B models and contexts of about 8K tokens or less, and remind Chris to close the browser during runs.

## Models

- Use the Qwen3 family throughout: dense models, Apache-2.0 license, no access approval needed.
- **Phase 1** (from scratch, PyTorch on Apple's MPS GPU backend): Qwen3-0.6B.
- **Phases 2–3** (Mac, llama.cpp): Qwen3 0.6B, 1.7B and 4B as GGUF files at Q4_K_M, plus Q8_0 and F16 versions of 1.7B.
- **Phases 4–5** (GPUs, vLLM): Qwen3-8B in BF16. Fireworks serves the same model, so the self-hosted vs. API comparison is like for like.
- Before downloading, verify the exact Hugging Face repo names, file sizes, licenses and context limits. Record them in `models/README.md` (committed). The weights themselves stay gitignored.
- For benchmarks, turn off "thinking" mode and fix output lengths so reasoning tokens don't distort the results.

## Workload: agent sessions

An agent session is a list of turns. Each turn sends the full context so far (system prompt, tool definitions, all earlier turns and the new tool output), generates a response, then waits for a simulated tool call before the next turn.

- **`workload/synth.py`** generates synthetic sessions. Make these configurable: system-prompt tokens, number of turns, tokens added per turn, output tokens per turn, and the tool-latency distribution. Results must be repeatable with a seed.
- **`workload/real.py`** builds per-turn token profiles from public agent trajectory datasets. Candidates: `nvidia/Open-SWE-Traces`, `nvidia/Nemotron-SWE-v1`, `nebius/SWE-agent-trajectories` (check the licenses). Tokenize with the Qwen3 tokenizer. Keep only sessions that fit in the model's context window, and document the filter.
- **`bench/replay.py`** is an asyncio + httpx client for OpenAI-compatible endpoints (llama-server, vLLM, Fireworks). It:
  - runs N agent sessions concurrently and streams the responses,
  - fixes the output length with `max_tokens` plus `ignore_eos` or `min_tokens` where supported, and checks that each backend really generated that many tokens,
  - sleeps for the simulated tool latency between turns,
  - writes one JSONL record per turn.
- Use the same replay client for every backend.

## Metrics

- **Per turn:** time to first token (TTFT), decode tok/s, inter-token latency, input tokens, and how many input tokens came from the cache vs. were computed fresh. Check what each backend reports through its response/usage fields or its server metrics.
- **Per session:** wall time, total input and output tokens, cost, energy.
- **Per run:** sessions completed per hour, aggregate tok/s, prefix-cache hit rate, preemptions/evictions (from vLLM's `/metrics`), peak memory, average power.
- **Derived:**
  - Self-hosted $ per session = $/hr × run hours ÷ sessions.
  - API cost = input tokens × input price + cached input tokens × cached price + output tokens × output price.
  - Joules per session = average power × time ÷ sessions.
- **Service target (configurable):** TTFT p95 under 2 s and at least 10 tok/s per session. The headline number for each machine is the most concurrent sessions it can run while meeting that target.

## Fairness rules

- Change one variable at a time. Record everything else with each result: model, quantization, backend and version, flags, context limits, workload seed, git commit, machine, price and timestamp.
- Run warm-up requests first, repeat at least 3 times, and report the median and spread.
- On the Mac: plugged in, browser closed, memory pressure noted.
- Raw results are append-only JSONL files in `results/raw/`. Analysis writes to `results/processed/` and `plots/`.

## Power measurement

- **Mac:** Chris runs `sudo powermetrics --samplers cpu_power,gpu_power -i 500 > results/raw/power_mac_<run>.txt` in a second terminal. You write the parser and line up the timestamps with the runs.
- **NVIDIA:** `nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,memory.used --format=csv -lms 500`. Check that this works inside Modal containers; if not, fall back to NVML through `pynvml`.
- **AMD:** use `amd-smi` or `rocm-smi --showpower`, whichever is installed.
- These are chip-level software readings, not wall power. Say so in the write-up.

## Repo layout

```
CLAUDE.md  ROADMAP.md  README.md  LICENSE (MIT)
docs/glossary.md
notes/predictions.md  notes/learning-log.md  notes/spend.md  notes/surprises.md
engine/        # Phase 1: from-scratch Qwen3 forward pass + KV cache (PyTorch)
workload/      # synth.py, real.py, profiles/ (derived statistics, committed)
bench/         # replay.py, run_llamabench.py, power/ parsers
cloud/         # per-provider setup + teardown scripts, each with a README
results/raw/   # large files gitignored
results/processed/
analysis/  plots/
models/README.md   # weights gitignored
```
