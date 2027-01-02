# How correctness is checked

An inference engine can be wrong and still write fluent text. So the tests compare token ids and scores with something independent, and not the look of the output.

## References

| Claim | Compared with | Test |
|---|---|---|
| The forward pass is right | Logits of Hugging Face at every position, for several model shapes | `test_qwen.py` |
| The same holds for the real weights | Logits and greedy output of Hugging Face on Qwen2.5-0.5B-Instruct | `test_real_model.py`, run with `-m real_model` |
| The KV cache changes nothing | Reading the whole text again for every token | `test_generation.py` |
| Batching changes nothing | Each request on its own | `test_continuous_batching.py` |
| Scheduling options change nothing | The same | `test_memory_pressure.py` |
| Sampling on the device is right | Greedy: the CPU path. Random: the exact probabilities, over many draws | `test_device_sampler.py` |

Floating-point sums depend on the shape of a batch, in the last digits. When two tokens are almost equally likely, a batch may therefore pick the other one. The random traffic test accepts a different token only when its score is within 0.00001 of the best.

The last run with the real weights used BF16, because the laptop had too little free memory for FP32. For three prompts, 20 greedy tokens were equal to those of Hugging Face, with the default settings and with device sampling and incremental reservation. The logits differed by up to 0.6 at a scale of 33, as BF16 keeps only about three digits. The stricter FP32 test passed on version 1.0 and is **still to be repeated** on the current code. The forward pass itself has not changed since then.

## Random traffic

`test_memory_pressure.py` runs 24 random mixes of requests. Each has its own policy, reservation, overtaking limit, sampling path, chunk size, amount of memory, shared prefixes, arrivals and cancellations. After every step it checks the cache:

- every block is free, reusable or in use, and never two of these
- the use count of a block equals the number of requests that hold it
- a request holds no block twice, and a shared block is completely written
- when all requests have ended, no block is in use

At the end every output must be right.

## Failures

| What goes wrong | What must hold |
|---|---|
| NaN or infinity in the keys, values or scores of one request | Only that request fails. Nothing of it is reused, and neighbours give the same text as before |
| The model call raises an error | The requests in that call fail, the others and the queue go on |
| Text cannot be decoded | Only that request fails |
| A client leaves while it waits, reads or streams | Slot and memory are free again |
| A client stops reading | Others are not slowed down, and it is disconnected after a while |
| Queue full, waited too long, ran too long | Status 429, 503 or 504, and nothing leaks |
| The engine hangs | `/health` answers 503 |
| The server stops | Running requests end, and new ones are told so |

## Do the tests notice mistakes?

Four mistakes were put into the cache and the scheduler on purpose: not clearing blocks, padding rows with a block of someone else, interrupting the oldest request instead of the newest, and unlimited overtaking. Each made a test fail.

## Not covered

- Any GPU: numbers in FP16, sampling speed, running out of GPU memory.
- Other models than Qwen2 and Qwen2.5.
- Servers that run for days. The longest load tests take minutes.
