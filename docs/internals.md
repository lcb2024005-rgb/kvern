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

**The copy.** PyTorch's attention function wants each request's keys in one piece, so the blocks are joined into a temporary tensor in every layer. This is the price of a block allocator without a matching attention kernel. PagedAttention in vLLM means both: blocks, and a GPU kernel that reads them where they are. Kvern has only the first half. The two temporary buffers are reused by all layers, so they are allocated once per step. [Measured cost](performance.md#what-one-decode-step-costs).

**Damaged numbers.** If the model produces NaN or infinity for one request, it must not reach the others. Hiding a position with the attention mask is not enough, because `0 x NaN` is `NaN`. So:

- Blocks are set to zero when they are handed out. The positions that a row has not filled yet are therefore always finite.
- Rows are padded with blocks of their own, never with those of another request.
- Everything a row stores is checked once per step. If any number is not finite, the request ends with an error and none of its new blocks can be reused.

## Batching and scheduling

A step runs once for every token:

1. Waiting requests take free slots.
2. Every request that is already writing gets one more token, all in one model call.
3. Prompts are read, but only `max_prefill_tokens` per step.

Requests join and leave between any two steps. This is continuous batching. A static batch would keep finished requests in their slots until the longest one is done.

**Admission.** With `reservation: full`, the default, a request starts only when there is room for its prompt and its longest possible output. It can then never run out of memory half-way. The price is that a request which stops early has reserved more than it needed.

With `reservation: incremental` a request takes blocks as it needs them, so more requests run at once. When none is left, the newest request gives its blocks back and waits. Later it reads its prompt and its own output again and goes on where it was. Clients see a pause, never different text. The oldest request is never interrupted, so there is always progress. A request that could not fit even alone is refused on arrival.

**Order.** `policy` decides who is next:

| Policy | Next is | Against starvation |
|---|---|---|
| `fcfs` | the oldest | not needed |
| `shortest` | the one with the shortest prompt and output limit together | every second of waiting counts as 50 tokens less |
| `priority` | the one with the lowest `priority` number | every 10 seconds of waiting count as one level |

A request that waits for memory is not overtaken by default, as otherwise a large one might wait forever. `max_overtakes` lets that many smaller ones start first, and then the queue holds until the large one fits.

**Time limits.** `max_queue_seconds` ends requests that have waited too long to be useful, and `max_request_seconds` those that take too long altogether. Both are off by default and are checked between steps.

**Prompt chunks.** A long prompt takes as long to read as many output tokens take to write. Reading it in pieces keeps the other requests going. Smaller pieces mean steadier output and a later first token for the long prompt. Prompts that are being read take turns, so a short one does not wait for the end of a long one.

## Choosing tokens

The scores of a step form a table with 151,936 columns, one row per request. On a CPU, each row is sampled on its own (`generation/sampler.py`). On a GPU that would mean copying the whole table to the CPU for every token. `generation/device_sampler.py` therefore chooses for all rows together on the device, and one small transfer brings back the token ids and the marks of damaged rows. `scheduler.sampling` selects the path, and `auto` uses the device unless it is a CPU.

Each request has its own random numbers, so its text does not depend on who shares the batch. The two paths use them differently. The same seed gives the same text within a path, not across them.

`top_p` needs the tokens in order of probability, but sorting the whole vocabulary can cost more than the model itself. The best 1,024 are taken first. If they already hold `top_p` of the probability, the result is exact without a full sort. Otherwise everything is sorted.

## Text

Tokens are not characters: an emoji may span several. `TextStream` holds back incomplete characters. It also holds back text that might be the beginning of a stop text, so that no part of a stop text is ever sent. This happens as soon as a token is chosen, whether or not anybody reads, so a stop text always ends the work too.

## Failures

`ContinuousBatcher.step()` does not raise. A failure ends the requests it touched with the reason `error`, frees their memory, and the others carry on. Requests that could never run are refused on arrival.

## Limits

- Only the Qwen2 and Qwen2.5 architecture is supported.
- Kvern has only been run on a CPU. The CUDA path exists but is untested on real hardware. [GPU setup](gpu_setup.md) says how to test it.
- One process uses one device. There is no quantization or speculative decoding in the engine itself. The [experiments](experiments.md) cover both.
- Chat messages reject the tokenizer's reserved markers before applying the template. Raw generation remains available. An ordinary prompt can still influence the model's behavior.
