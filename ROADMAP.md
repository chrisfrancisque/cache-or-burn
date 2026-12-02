# Cache or Burn: Roadmap

*What does an AI agent really cost to run? Dollars, joules, and the KV cache, from a MacBook to an MI300X.*

## The question

AI agents don't send one prompt and stop. They loop: think, call a tool, read the result, think again. On every turn, they send the whole conversation back to the model, and it keeps getting longer. This project asks three questions:

1. **How much of an agent's work is re-reading context it has already seen, and how much does prefix caching save?**
2. **When many agent sessions share one machine, when does the cache start thrashing?** And which matters more for agents: how much GPU memory there is (24 GB vs. 80 GB vs. 192 GB) or how fast it is?
3. **What does one agent task cost, in dollars and in joules,** on a laptop, a consumer GPU, two datacenter GPUs and a managed API?

**The method, for every experiment:** predict, then measure, then explain the gap. Start small on a laptop. Rent GPUs only once everything works. Every number should be reproducible from this repo.

---

## Phase 0: Setup
**Do**
- Create the repo. Keep it private until Phase 3 ends, then make it public.
- Set up a Python env with `uv`, install llama.cpp via Homebrew, and install PyTorch.
- Sign up for the services in the list at the bottom of this file.
- Run your first `llama-bench`.

**Understand**
- What a GGUF file is.
- What Metal is.
- How much of the 8 GB of memory the GPU is allowed to use.

**Done when:** a model runs locally and you can read `llama-bench` output.

---

## Phase 1: Build the KV cache yourself (Mac, PyTorch, Qwen3-0.6B)
**Do**
- Write a minimal Qwen3 forward pass in PyTorch on MPS and load the real weights.
- Generate text three ways:
  - (a) the naive way: re-run the whole sequence for every new token,
  - (b) with a KV cache,
  - (c) a batch of 4 prompts.
- Check that your output matches Hugging Face `generate` (greedy decoding). Time each version.

**Understand**
- Tokens, logits, and the token-by-token generation loop.
- Attention: Q/K/V, grouped-query attention (GQA), and what RoPE does.
- Why the naive loop gets slower as the output grows.
- What the KV cache stores, and the difference between prefill and decode.
- **KV bytes per token = 2 × layers × KV heads × head dim × bytes per value.** Work it out yourself for Qwen3-0.6B and Qwen3-8B; you'll need these numbers again in Phase 4.

**Predict:** the KV-cache speedup at 100, 500 and 1,000 generated tokens.

**Read**
- Karpathy, "Let's build GPT: from scratch, in code, spelled out" (video).
- The nano-vLLM source (about 1,200 lines of Python), especially the model and KV-cache code.

**Done when:** your engine's output matches Hugging Face's, and you can explain the naive-vs-cached gap.

---

## Phase 2: Speed limits on the Mac (llama.cpp)
**Do**
- Size sweep: Qwen3 0.6B, 1.7B and 4B at Q4_K_M.
- Quantization sweep: 1.7B at Q4_K_M, Q8_0 and F16.
- Measure prefill and decode speed separately.
- Use `powermetrics` to get joules per token.
- Compare your Phase 1 engine with llama.cpp on the same model.

**Understand**
- Memory-bound vs. compute-bound work, arithmetic intensity, and the roofline model.
- **Decode ceiling ≈ memory bandwidth ÷ bytes read per token.**
- Why prefill handles more tokens per second than decode.
- What quantization buys you.
- Why your PyTorch engine is slower than llama.cpp (kernel fusion, launch overhead).

**Predict:** decode tok/s for each model, using 100 GB/s.

**Read**
- Horace He, "Making Deep Learning Go Brrrr From First Principles."
- "How to Scale Your Model" (Google DeepMind): the roofline and inference chapters.

**Done when:** you have a plot of measured vs. predicted decode speed, and you can explain the gap.

---

## Phase 3: Agent workloads on the Mac
**Do**
- Build the synthetic session generator.
- Build per-turn token profiles from public software-engineering agent traces.
- Build the replay client.
- Run `llama-server` with prompt caching on vs. off: one session first, then 2–4 at once (as far as memory allows).

**Understand**
- The anatomy of an agent loop.
- Why total input tokens grow roughly quadratically with the number of turns when the whole history is resent.
- How prefix caching matches blocks.
- What breaks a cache, such as a timestamp near the top of the system prompt.
- How TTFT depends on the number of uncached tokens.
- How API providers price cached vs. uncached input.

**Predict:** total input tokens for a 30-turn session, and TTFT on turn 30 with and without the cache.

**Read**
- The vLLM docs: "Automatic Prefix Caching" (design page).
- "Don't Break the Cache: An Evaluation of Prompt Caching for Long-Horizon Agentic Tasks" (arXiv 2601.06007).
- "From LLM Inference to Agentic Workloads: Characterization and Implications for Serving Systems" (arXiv 2608.15127).

**Done when:** you have a plot of TTFT per turn with and without caching, explained from first principles. **Make the repo public here.**

---

## Phase 4: Agents under load on GPUs
**Order of machines:**
1. Kaggle T4 (free; debug the CUDA path here)
2. RTX 4090 (RunPod)
3. H100 (Modal)
4. MI300X (AMD Developer Cloud)

**Do**
- Serve Qwen3-8B in BF16 with vLLM.
- Increase the number of concurrent agent sessions until the service target breaks.
- Vary the tool latency.
- Record cache hit rate, preemptions, KV memory use and power.

**Understand**
- PagedAttention and KV blocks.
- Continuous batching.
- Preemption and eviction.
- **KV capacity = (GPU memory − weights − overhead) ÷ KV bytes per token.** This lets you predict the maximum number of concurrent sessions.
- Why long tool calls cause eviction and recomputation ("cache thrashing").
- Memory size vs. memory speed: which one limits agents first?
- The difference between the CUDA and ROCm software stacks.

**Predict:** before running, use the capacity formula to predict each GPU's maximum concurrent sessions. Also predict which GPU wins on sessions per hour and on sessions per dollar.

**Read**
- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023).
- Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs" (RadixAttention).
- "ThunderAgent" (arXiv 2602.13692): the section on KV cache thrashing.
- Skim the InferenceX AgentX dashboard to see the same problem at datacenter scale.

**Done when:** you have sessions-vs-latency curves for each GPU, with the knee explained by your capacity math.

---

## Phase 5: Cost and energy per task
**Do**
- Calculate dollars and joules per session for each machine.
- Replay the same sessions through Fireworks' Qwen3-8B API and price them using its input, cached-input and output rates.
- Find the utilization at which self-hosting breaks even with the API.

**Understand**
- How $/hour turns into $/task, and why utilization drives everything.
- Why batching lowers both cost and energy per token.
- How APIs discount cached tokens.
- The limits of software power readings.

**Read**
- "Where Do the Joules Go? Diagnosing Inference Energy Consumption" (arXiv 2601.22076).
- The ML.ENERGY leaderboard.

**Done when:** one table and one chart show cost and energy per agent task across Mac, 4090, H100, MI300X and the API.

---

## Phase 6: Write-up and publish
**Do**
- Write the README: the question, setup, results, what limited each machine, surprises, limitations and how to reproduce.
- Make the plots and a results page on GitHub Pages.
- Write a post. A video is optional, later.

**Done when:** a stranger can reproduce one experiment from the README alone.

---

## Stretch goals
- **FP8 KV cache on the 4090:** does halving the KV size double the number of concurrent sessions?
- **Speculative decoding** on agent turns.
- Read nano-vLLM's scheduler and compare it with what you measured.
- Contribute a benchmark improvement to an open-source inference project, such as AMD's Lemonade server or llama.cpp.

## Services and budget (prices as of Dec 2026; check before use)

| Service | What it's for | Cost |
|---|---|---|
| Mac | Phases 0–3 | $0 |
| Kaggle | Free T4 notebooks, about 30 GPU hours a week (verified account) | $0 |
| Modal | H100 runs. $30/month free credits with a card on file (they don't roll over) | $0 if within credits |
| RunPod | RTX 4090, about $0.34/hr community tier | About $5 |
| AMD Developer Cloud | MI300X through the AMD AI Developer Program ($100 credits, which expire 30 days after activation) | $0 |
| Fireworks | Qwen3-8B API at $0.20 input / $0.10 cached input / $0.20 output per 1M tokens. AMD program members can claim $50 in credits | $0–2 |
| Hugging Face, GitHub, GitHub Pages | Models, datasets, code, results page | $0 |

**Expected out-of-pocket: under about $15.**

## Rough effort at about 8 hours a day

| Phase | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Days | 0.5 | 2 | 1–2 | 3 | 4–5 | 2 | 3 |

That's about 16–18 days, with slack for setup trouble (especially ROCm).

## Risks
- **8 GB Mac:** use small models and short contexts locally, and close the browser.
- **Forgotten cloud instances:** delete them after every session and log the spend.
- **ROCm/MI300X setup trouble:** use AMD's prebuilt vLLM images, and document any problems; they count as findings too.
- **Real traces longer than the model's context window:** filter or truncate them, and document how.
- **Noisy measurements:** use warm-up runs, repeats and medians.

## Capturing material for a video
- Record the terminal for key runs (asciinema) and the screen for big moments.
- Write each surprise in `notes/surprises.md` the moment it happens.
