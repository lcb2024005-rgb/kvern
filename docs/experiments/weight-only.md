# Generate with packed decoder weights

How much of a whole model can you save by packing the matrices in its decoder? The [single-matrix lesson](../experiments.md#3-measure-precision-and-bytes) measures the rounding error of one projection. This [CPU experiment](../../benchmarks/benchmark_quantization.py) runs the same greedy generation with three versions of a local Qwen checkpoint.

```powershell
.venv\Scripts\python benchmarks/benchmark_quantization.py --checkpoint C:\models\Qwen2.5-0.5B-Instruct --prompt-tokens 16 --new-tokens 4 --repeats 2 --output results/experiments/weight_only_cpu.json
```

Replace the example directory with a local checkpoint containing its configuration, tokenizer and safetensors. Allow enough RAM for a full FP32 load and temporary matrices. Each format starts from the original checkpoint. The previous model is released before loading the next one.

## Follow a projection

Each decoder layer has four attention projections and three feed-forward projections. The [experiment](../../src/kvern/experiments/packed_linear.py) replaces only those seven linear layers. The embedding, output head, normalization weights and biases stay in FP32. The model still uses FP32 activations and KV cache.

For a weight matrix with `r` rows and `c` columns, [the row quantizer](../../src/kvern/experiments/quantization.py) stores one FP32 scale for each output row. Each INT8 code occupies a byte. Two INT4 codes share one byte.

| Matrix storage | Bytes, including scales |
|---|---:|
| FP32 | 4rc |
| INT8 | rc + 4r |
| INT4 | rc/2 + 4r |

**All matrix multiplication runs in FP32.** Each call restores one projection into a temporary FP32 matrix, multiplies and lets the temporary go. Unpacking takes time and workspace on every generated token. The results describe this teaching implementation. An optimized integer kernel would need its own measurements.

## Read the report

- Compare `model_bytes` and `model_bytes_over_fp32`. The total counts each backing storage once, including a tied embedding and output head. It adds parameters, codes, scales and other buffers such as the rotary tables. The report lists KV cache bytes separately. These counts exclude temporary tensors, allocator overhead and checkpoint loading, so they cannot predict peak RAM.
- Check `first_logit_max_abs_error` and `first_logit_relative_l2_error` on the common prompt. The second divides the norm of the error by the FP32 logit norm and is empty if that norm is zero. Inspect `token_ids` and `matching_prefix` to find the first changed decision. Once a token differs, later predictions may have different inputs. One short prompt cannot establish language quality.
- The [precision benchmark](../../benchmarks/benchmark_precision.py) warms up each model, uses a fresh cache for every timed run and verifies repeated greedy outputs. It generates the requested count even after an end token. Timing includes unpacking, prefill and decoding. It excludes loading, conversion, tokenization and the separate first-logit comparison. Compare time to first token with `decode_ms_per_token` for later tokens.

The [tests](../../tests/benchmarks/test_quantization_runs.py) use tiny random weights and a separate decoder whose matrices were restored in advance. They check every logit and account for shared storage. The experiment is opt-in and leaves the server and ordinary inference paths unchanged.

## Real Qwen run on CPU

This [recording](../../results/experiments/weight_only_cpu.json) used Qwen2.5-0.5B-Instruct at revision `7ae557604adf67be50417f59c2c2f167def9a775` on one CPU thread. We measured two fresh caches per precision after one warmup, with a 16-token prompt and four generated tokens. All 168 decoder projections were packed in each integer run.

| Weight format | Persistent model bytes | Saved vs FP32 | First matching tokens | Output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 1,984,519,680 | 0.0% | 4/4 | 4.64 |
| INT8 | 912,256,512 | 54.0% | 4/4 | 1.59 |
| INT4 | 733,343,232 | 63.0% | 1/4 | 1.00 |

INT8 saved over half of persistent tensor storage and matched the four-token reference on this prompt. INT4 changed the second token. Both formats took longer because this experiment restores each projection before multiplication. One four-token prompt cannot establish general model quality. The normal CPU service keeps its original FP32 behavior.
