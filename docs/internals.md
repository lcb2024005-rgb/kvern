# How Kvern works

This page follows a request through the engine and explains the choices on the way. For hands-on examples of the underlying ideas, see the [inference experiments](experiments.md).

```text
HTTP handler ──inbox──> worker thread
                          │
                          ▼
                       Scheduler ── reserves blocks ──> KVCache
                          │                               ▲
                          ▼                               │ reads and writes K, V
                   ContinuousBatcher ──> ModelExecutor ──> QwenModel
                          │
                          ▼
                 sampler ──> token ──> TextStream ──> text
```

## The model

`models/qwen.py` is a full implementation of the Qwen2 forward pass: token embedding, then layers of attention and a gated MLP, each behind an RMS norm, then the output scores. Attention has more query heads than key and value heads (grouped-query attention), which makes the cache several times smaller. Positions enter by rotating queries and keys (rotary embeddings).

Models that need features Kvern does not have, such as rope scaling, are refused when they are loaded. The tests compare the logits with Hugging Face, for a tiny random model and for the real weights.

## The KV cache

To predict a token, attention needs the keys and values of every token before it. Those never change, so they are kept. Each step then computes only the newest token.

One token of Qwen2.5-0.5B in FP32 takes `2 (K and V) x 24 layers x 2 heads x 64 values x 4 bytes = 24 KiB`.

**Blocks.** All of the cache is allocated once, at start-up, and divided into blocks of 16 tokens. A request holds a list of blocks that need not be neighbours, like pages of virtual memory. Requests can start and end in any order without moving data. At most one partly filled block per request is wasted.

**Reuse.** A full block is named by a hash of its tokens and of everything before them. When a new prompt begins with the same tokens, it shares those blocks and skips computing them. Blocks of finished requests stay available until their memory is needed, and the least recently used go first. The hash is SHA-256, because a collision would mix up the prompts of two users.

**The copy.** PyTorch's attention function wants each request's keys in one piece, so the blocks are joined into a temporary tensor in every layer. vLLM avoids this copy with its own GPU kernels.

**Damaged numbers.** If the model produces NaN or infinity for one request, it must not reach the others. Hiding a position with the attention mask is not enough, because `0 x NaN` is `NaN`. So:

- Joined positions that do not belong to a row are set to zero.
- Everything a row stores is checked. If any number is not finite, the request ends with an error and none of its new blocks can be reused.

## Batching and scheduling

A step runs once for every token:

1. Waiting requests take free slots.
2. Every request that is already writing gets one more token, all in one model call.
3. Prompts are read, but only `max_prefill_tokens` per step.

Requests join and leave between any two steps. This is continuous batching. A static batch would keep finished requests in their slots until the longest one is done.

**Admission.** A request starts only when there is room for its prompt and its longest possible output. It can then never run out of memory half-way. The price is that a request which stops early has reserved more than it needed. vLLM reserves less and interrupts requests when memory runs out, which uses memory better but is more complex.

**Order.** `fcfs` serves requests as they arrive. A request that waits for memory is not overtaken, as otherwise a large one might wait forever. `shortest` serves small requests first, which lowers the mean waiting time. Every second of waiting counts as 50 tokens less, so large requests also get their turn.

**Prompt chunks.** A long prompt takes as long to read as many output tokens take to write. Reading it in pieces keeps the other requests going. Smaller pieces mean steadier output and a later first token for the long prompt.

## Text

Tokens are not characters: an emoji may span several. `TextStream` holds back incomplete characters. It also holds back text that might be the beginning of a stop text, so that no part of a stop text is ever sent. This happens as soon as a token is chosen, whether or not anybody reads, so a stop text always ends the work too.

## Failures

`ContinuousBatcher.step()` does not raise. A failure ends the requests it touched with the reason `error`, frees their memory, and the others carry on. Requests that could never run are refused on arrival.

## Limits

- Only the Qwen2 and Qwen2.5 architecture is supported.
- Kvern has only been run on a CPU. The CUDA path exists but is untested on real hardware.
- One process uses one device. There is no quantization or speculative decoding in the engine itself. The [experiments](experiments.md) cover both.
- Chat messages reject the tokenizer's reserved markers before applying the template. Raw generation remains available. An ordinary prompt can still influence the model's behavior.
