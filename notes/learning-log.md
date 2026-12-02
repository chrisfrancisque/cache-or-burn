# Learning log

End-of-phase teach-back answers, in your own words.

## Phase 0: Setup (2026-12-02)

**1. What is a GGUF file, and why can llama.cpp run a model from that one file alone?**
GGUF file is a GPT generated unified format, which is a self contained binary format for loading and running llms efficiently, especially on consumer hardware. llama can run a model from a single file because GGUF embeds all necessary model components like weights, hyperparameters, tokenizer vocabulary, and chat templates all from one self contained binary file

**2. What is Metal? Which part of the `llama-bench` output proves the model ran on it?**
Metal is Apple's low level hardware accelerated grapics and compute API, which llama.cpp uses via custom Metal Sharding Lnagauge Kernels to run model computations directly on the integrated GPU of Apple silicon

**3. How much of your 8 GB can the GPU use, where did you find that number, and what has to fit under it? Would Qwen3-4B at Q4_K_M (~2.5 GB) fit? What about 4B at F16 (~8 GB)?**
We can use approximatley 5.6 GB of the 8 GB of RAM becuase the other 2.4 is used for the operating system and background processes that are keeping the computer running. I think qwen3-4b would fit but not 4b at F16 (which i believe means floating point with 16 bits of precision )
What has to fit under it: weights plus the KV cache, which grows with context length, plus scratch buffers. That's why 4B at Q4_K_M (~2.5 GB) fits but leaves limited room for long contexts. This becomes important in Phase 3.
The F16 model fails on the weights alone: ~8 GB is more than the 5.6 GB cap, and more than all of the Mac's memory.
The remaining ~2.4 GB isn't necessarily in use. It's a limit macOS sets so the GPU can't take memory the system needs.

**4. In your own words: why was pp512 about 17× faster than tg128 on the same model and the same GPU?**
Because the prompt processing is able to process all of the tokens in one big pass up front because each weight is loaded from memory once and then used for all of them. the token generation takes longer becuase for each token it has to go through a forward pass through the model which takes considerably longer. So in other words prompt processing is compute bound vs token generation being memory bound

**5. Why did we quit Docker and other apps and record the conditions before running, and what would you do differently before Phase 2's bigger models?**
We quit the docker and the other apps to free up both memory and CPU load to get the best representation of the experiement possible and also to potentially prevent crases if too much of our RAM was being used by other processes. We also are writing the conditions down for comparability. A result from next week only means something if we know the Mac was in the same state
