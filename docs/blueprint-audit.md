# Blueprint audit

This page compares Kvern with the original MiniInfer blueprint and with decisions made later. The audit began at commit `da83d63` and includes the local fixes made during it. Later work is described in the [engineering audit](engineering_audit.md).

**States.** *Done*: implemented, with a test or a recorded run. *Changed*: solved in another way on purpose. *Partial*: some of it is missing. *Missing*: not there. *Unverified*: written, but it has never run on the hardware it is for.

## Decisions that changed the plan

| Blueprint | Now | Reason |
|---|---|---|
| Name MiniInfer | Kvern, in a private repository | Requested |
| Start with the Hugging Face model, replace it later | Own Qwen2 forward pass only. Hugging Face is the reference in tests | "Core Qwen matching" was requested |
| Proposed folder layout | Routes live in `api/app.py`, the block table in `cache/kv_cache.py` and the deployment files in `deploy/` | The exact layout was a proposal |
| Lesson folders and guide | [Guide](experiments.md), [lesson pages](experiments/), examples and tests in experiments subfolders | Both the guide and the folders were requested |
| `max_batch_tokens` | `max_prefill_tokens` for each step, plus blocks reserved for the longest possible output | Limits prompt work and memory separately |
| Bounded buffers and backpressure | Unread text is limited by `max_new_tokens`. A slow reader never slows the batch, and is dropped after `send_timeout_s` | One client must not hold up the others |
| Metrics on port 9091 | `/metrics` on the server's own port | One port is enough |
| `requirements.txt` | `pyproject.toml` | Same content |
| Python 3.12 | 3.12 or newer. Developed and tested on 3.13 | 3.12 itself has not been run |

## Versions

| Version | Requirement | State | Code | Evidence |
|---|---|---|---|---|
| 0.1 | Load real weights, establish a reference | Done | `models/loader.py`, `models/qwen.py` | `test_qwen.py`, `test_real_model.py` |
| 0.1 | Baseline latency | Done, CPU | `benchmarks/compare_huggingface.py` | `results/huggingface_cpu.json` |
| 0.1 | Baseline GPU memory | Unverified | See [GPU](#gpu-features-that-have-never-run) | None |
| 0.2 | Own loop, greedy, temperature, top-k, top-p, repetition penalty, end tokens, limits | Done | `generation/` | `test_sampler.py`, `test_logits.py`, `test_stopping.py`, `test_generation.py` |
| 0.3 | KV-cached decoding, prefill and decode apart | Done | `cache/kv_cache.py`, `generation/generator.py` | `test_cached_logits_match_full_recomputation_at_every_position`, `results/kv_cache_cpu.json` |
| 0.4 | Batches, padding, masks, separate limits and completion | Done | `models/executor.py`, `generation/generator.py` | `test_static_batch_matches_each_prompt_alone`, `test_right_padding_does_not_change_real_positions` |
| 0.5 | Continuous batching, admission, removal | Done | `scheduler/batching.py`, `scheduler/scheduler.py` | `test_continuous_batching.py`, `results/batching_cpu.json` |
| 0.6 | Blocks, reuse, capacity, memory-aware scheduling, overload | Done | `cache/`, `scheduler/scheduler.py` | `test_block_allocator.py`, `test_kv_cache.py`, `test_scheduler.py` |
| 0.7 | Server, streaming, cancellation, health, concurrent requests | Done | `api/` | `test_api.py`, over a real local port |
| 0.8 | Metrics, histograms, dashboard, structured logs | Done | `api/metrics.py`, `api/logs.py`, `deploy/` | `test_observability.py` |
| 0.8 | GPU memory profiling | Unverified | `runtime/memory.py`, `benchmarks/profile_engine.py` | Tested without a GPU only |
| 1.0 | Correctness tests, benchmarks, architecture and API documentation | Done | `tests/`, `benchmarks/`, `docs/` | This page |
| 1.0 | Docker | Done | `Dockerfile`, `compose.yaml` | Built and run at `da83d63`. **Not rebuilt since** |
| 1.0 | Performance comparisons | Partial | See [experiments](#experiments) | No GPU, no vLLM |
| 1.0 | Demonstration video | Done | [Local CPU replay](demo.mp4) | Two live HTTP streams, repeated prefix and cancellation on `da83d63`, presented in 40 seconds |

## API (section 12)

All ten planned endpoints exist and are tested in `test_api.py` and `test_observability.py`. The reply of `/v1/generate` uses `id` for `request_id` and `timing` for `metrics`. The planned `model` and generation time were missing and have been added.

## Critical correctness requirements (section 14)

| Requirement | Test |
|---|---|
| Cached equals uncached | `test_cached_logits_match_full_recomputation_at_every_position` |
| Greedy output equals the reference | `test_greedy_output_matches_hugging_face`, `test_logits_and_greedy_output_match_hugging_face` |
| Batching keeps requests apart | `test_random_traffic_never_changes_any_output_or_leaks_memory` |
| No access to another request's cache | `test_a_different_beginning_is_never_reused`, `test_nan_in_another_live_request_does_not_spread_through_padding` |
| Cancelling frees blocks | `test_ending_a_running_request_frees_its_memory_at_once` |
| No block has two unrelated owners | `test_random_use_never_gives_one_block_to_two_owners` |
| Finished requests use no capacity | `test_finished_requests_are_not_computed` |
| Token limits hold | `test_stopping.py`, `test_a_configured_length_limit_applies_to_prompt_and_output_together` |
| Streamed equals whole | `test_generate_gives_the_same_text_streamed_or_not` |

## Feature tiers (section 15)

**Tier 1:** all fifteen items are done on a CPU.

| Tier 2 | State | Notes |
|---|---|---|
| Paged cache allocator, block reuse, prefix caching, chunked prefill | Done | Attention does not read blocks directly. They are first copied into one piece, as [internals](internals.md#the-kv-cache) explains |
| Scheduling policies, OpenAI-compatible API, dashboard | Done | `fcfs`, and `shortest` and `priority` with aging |
| Quantization experiments | Done, CPU | [Weight-only generation](experiments/weight-only.md) uses INT8 and INT4 decoder storage with FP32 computation. No integer kernel or serving mode |
| Hugging Face comparison | Done, CPU | [Matched the reference tokens](benchmarks.md#six-generation-modes). Throughput depends on the workload |
| vLLM comparison | Missing | `compare_servers.py` is ready, but has only run against Kvern |
| GPU profiling | Unverified | See below |

**Tier 3** was optional. Speculative decoding and tensor parallelism exist as small simulations in the lessons. The other items are not implemented.

## Experiments

| # | Comparison | State |
|---|---|---|
| 1 | CPU and GPU | Missing, needs a GPU |
| 2 | FP32 and FP16 | [Measured on CPU](benchmarks.md#weight-precision) with unique parameter storage, TTFT, throughput and a greedy token comparison |
| 3, 5, 6, 7, 11 | Cache, batching, continuous batching, batch sizes, Hugging Face | Done, CPU |
| 4 | Short and long context | [Measured on CPU](benchmarks.md#prompt-size-and-cache-reuse) at 32, 128, 512 and 1,024 prompt tokens |
| 8 | Scheduling policies | [Measured on Qwen](benchmarks.md#batch-size-and-scheduling) with two policies and six jobs sharing one slot |
| 9 | Contiguous and block-based cache | [Measured on CPU](../results/kernels_cpu.json) with one layer and synthetic FP32 inputs |
| 10 | Standard and optimized attention | [Timing and numerical agreement on CPU](../results/kernels_cpu.json). CUDA remains unverified |
| 12 | vLLM | Missing, needs Linux and usually a GPU |

For section 13 the [CPU report](benchmarks.md) records 32, 64, 128 and 256 output tokens, one to eight batch slots, two HTTP sweeps with 1, 2, 4, 8 and 16 clients and a six-mode throughput table with plots. Each sweep varies one dimension. Peak VRAM is unavailable on this machine. The table includes raw timings and preserves nulls for GPU readings.

## Lessons (section 7)

| Lessons | State |
|---|---|
| B1 | [Character, byte-level BPE and Hugging Face comparison](experiments/tokenizers.md) with CPU tests |
| B2, B13 | [Tensor layout, operations and GPU execution](experiments/tensors.md) with CPU results. CUDA remains unverified |
| B3 to B6 | Done: rotary embeddings, attention and a whole tiny Qwen rebuilt and compared |
| B7 to B12, B18 to B27 | Done inside the engine and its tests |
| B14, B15 | [Profiling, allocation and bandwidth](experiments/tensors.md) with CPU results. GPU runs remain unverified |
| B16, B17 | [Precision](benchmarks.md#weight-precision) and [attention](../results/kernels_cpu.json) measured on the CPU. GPU runs remain unverified |
| B28 to B31 | [Architecture study](experiments/b28-vllm.md), [speculative decoding](experiments/b29-optimizations.md), [replica routing](experiments/b30-distributed.md), [CPU demo](demo.mp4). External engines and multi-device deployment are unverified |

## GPU features that have never run

This computer has no NVIDIA GPU. [GPU setup](gpu_setup.md) has the commands for the first run. The items below exist in code, but **nothing here has been verified on one**. Tests with fake values show only that numbers are passed on correctly.

| Feature | Where | What to check on the RTX 2050 |
|---|---|---|
| Inference in FP16 | `configs/rtx2050.yaml`, `runtime/device.py` | Output close to FP32, no NaN, fits in 4 GB |
| GPU memory in `/stats`, `/metrics` and the dashboard | `runtime/memory.py` | Compare with `nvidia-smi`. The new dashboard panel has not been looked at either |
| GPU utilization in `/stats` and `/metrics` | `runtime/memory.py` | Install the optional `nvidia-ml-py` bindings and compare device utilization with `nvidia-smi` under load and at idle |
| Profiling GPU operations | `benchmarks/profile_engine.py` | Shares are of GPU time |
| Recovery when GPU memory runs out | `scheduler/batching.py` | Tested with other errors only |
| Choosing tokens on the GPU | `generation/device_sampler.py` | `benchmarks/gpu_check.py` compares it with the CPU path |
| CUDA image | `Dockerfile`, `TORCH_VERSION`, `TORCH_INDEX` | Never built |
| FlashAttention example | [Lesson 2](experiments.md#2-trace-the-attention-calculation) | Never run |

GPU utilization (section 4.9) was tested with synthetic values only. See [observability](observability.md) for the optional dependencies and unavailable readings. Nsight, Triton and CUDA graphs were not used.

## Problems found and fixed in this audit

Each has a regression test that failed first.

| Problem | Test |
|---|---|
| A stop text did not end the work when nobody read the text | `test_completion_finds_a_stop_text_that_nobody_has_read_yet` |
| A decoder error failed every request, including those not started | `test_text_that_cannot_be_decoded_fails_only_its_own_request`, `test_a_bug_in_the_loop_spares_requests_that_have_not_started` |
| A decoder error at the last token gave status 200 and doubled text (a mistake in the first fix) | `test_a_decoder_that_fails_once_at_the_last_token_is_not_asked_again` |
| A token whose text failed was missing from the metrics | `test_a_token_that_cannot_be_decoded_is_an_error_but_still_counts` |
| A request whose decoder could not be made kept running without an owner | `test_a_request_whose_decoder_cannot_be_made_is_not_queued`, `test_a_request_that_cannot_be_set_up_leaves_no_work_behind` |
| Ended requests waited for the garbage collector (also from the first fix) | `test_an_ended_request_is_freed_without_the_garbage_collector` |
| Text was tokenized for clients that had already left | `test_a_client_that_leaves_before_its_text_is_tokenized_costs_nothing` |
| The start of a stream could wait forever for a client | `test_a_client_that_accepts_nothing_is_given_up` |
| Finished jobs kept their stop texts | `test_history_keeps_numbers_but_not_prompts_tokens_or_text` |
| `/ready` and `kvern_ready` said yes while the server was stopping | `test_a_server_that_is_stopping_says_so` |
| Booleans counted as numbers. Invalid `max_tokens` was ignored next to `max_completion_tokens`. Chat errors used an internal name. Half a surrogate pair gave status 500 | `test_bad_requests_say_what_is_wrong` |
| `"stream": null`, which OpenAI allows, was refused | `test_numbers_that_clients_commonly_send_are_accepted` |
| After a refused admission, the start of a cached prefix was recycled first | `test_a_failed_open_keeps_the_beginning_of_the_prefix_longest` |
| Damaged checkpoint files gave unclear errors | `test_damaged_files_are_named` |

Added because the blueprint promised them: GPU memory numbers, a profiler script, a policy benchmark, `max_sequence_length`, the missing reply fields and `.env.example`.

Chat messages now reject reserved tokenizer markers before the chat template is applied. Raw text input remains available for preformatted prompts. A regression test covers requests containing reserved markers.

## Still open

- GPU validation, live third-party server comparison and the optional research extensions remain separate from the verified CPU implementation.
- Tokenizing that has already begun cannot be interrupted when its client leaves.
- There is no `LICENSE` file. Which one to use is the owner's choice.
