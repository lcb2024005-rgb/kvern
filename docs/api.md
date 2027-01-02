# HTTP API

```powershell
.venv\Scripts\kvern-server --config configs/cpu.yaml
```

The server listens on `http://127.0.0.1:8000`. Open that address for a small chat page, or `/docs` for a description generated from the code. The model loads in the background, and `/ready` answers 200 when it is done.

Chat messages containing reserved tokenizer tokens return HTTP 400 before generation. For intentionally preformatted model input, use `/v1/generate` with `chat_template` set to `false`. The raw path lets the tokenizer interpret its special tokens.

| Method and path | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat, compatible with OpenAI clients |
| `POST /v1/generate` | Generate text for one prompt, with all of Kvern's settings |
| `POST /v1/tokenize` | Show the tokens of a text |
| `GET /v1/models` | The model being served |
| `GET /v1/requests/{id}` | Status and token counts of a request |
| `DELETE /v1/requests/{id}` | Cancel a request |
| `GET /health` | 503 if the process can no longer work and should be restarted, also when one step of the model has hung for `server.stall_timeout_s` |
| `GET /ready` | 503 while the model loads and while the server stops |
| `GET /stats` | What is running now, as JSON |
| `GET /metrics` | Numbers for [Prometheus](observability.md) |

## Chat

Any OpenAI client works when it is pointed at the server:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
stream = client.chat.completions.create(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    messages=[{"role": "user", "content": "What is a KV cache?"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Supported fields: `model`, `messages` (text only), `max_tokens`, `max_completion_tokens`, `temperature`, `top_p`, `seed`, `stop`, `stream` and `stream_options.include_usage`. Kvern adds `top_k`, `repetition_penalty` and `priority`.

Fields that would change the answer in ways Kvern cannot provide are refused: `n` above 1, `tools`, `functions`, `logprobs`, `logit_bias`, presence and frequency penalties, and response formats other than text. Other unknown fields are ignored.

## Generate

```powershell
curl.exe -N http://127.0.0.1:8000/v1/generate -H "content-type: application/json" -d '{\"prompt\": \"Name three rivers.\", \"stream\": true}'
```

| Field | Meaning |
|---|---|
| `prompt` | Required |
| `chat_template` | `true` presents the prompt as a chat message, `false` continues the raw text. Default `true` |
| `stream` | Send text as it is produced. Default `false` |
| `max_new_tokens` | The most tokens to produce |
| `temperature`, `top_k`, `top_p` | Randomness. Temperature 0 always takes the most likely token |
| `repetition_penalty` | Above 1 discourages repetition |
| `seed` | Makes random output repeatable |
| `stop` | Up to 8 texts that end the output. They are not included in it |
| `priority` | From -100 to 100, default 0. Lower numbers go first. Refused unless the server runs with `scheduler.policy: priority` |

Fields that are left out use the `generation` section of the config file. If the default `max_new_tokens` does not fit after a long prompt, it shrinks. A limit that the client sets itself is refused if it does not fit. `scheduler.max_sequence_length` can limit prompt and output together to less than the model allows.

Clients choose their own priority, so use that policy only among clients that trust each other.

The reply contains the model, the text, the reason it ended, token counts and timing. Reasons are `stop`, `length` and `cancelled`.

## Streaming

Streams are server-sent events: lines that start with `data: `, each followed by a blank line, and `data: [DONE]` at the end. While a request waits, a comment line every 15 seconds keeps the connection open. If generation fails after the stream has begun, an event with an `error` field comes before `[DONE]`.

The model never waits for a slow reader. Text collects on the server and arrives in larger pieces. A client that accepts nothing for 30 seconds is disconnected.

## Cancelling

Closing the connection cancels a request, whether it is running, waiting, streaming or not. Its slot and memory are free again before the next token. A request can also be cancelled by its id, which is in the `x-request-id` header. The last 1000 finished requests can still be looked up. Only their status and token counts are kept, not their text.

## Errors

Errors look like OpenAI's: `{"error": {"message": ..., "type": ..., "code": ...}}`.

| Status | Meaning |
|---|---|
| 400 | The request is wrong. The message names the field |
| 401 | The API key is missing or wrong |
| 404 | Unknown path, model or request |
| 413 | The body is larger than `server.max_body_bytes` |
| 429 | Too many requests are waiting. Try again after the time in `retry-after` |
| 500 | Generation failed. Details are in the server's log |
| 503 | The model is still loading, the server is stopping, or the request waited longer than `scheduler.max_queue_seconds` |
| 504 | The request took longer than `scheduler.max_request_seconds` |

## Access

By default only this computer can connect. To accept connections from elsewhere, use `--host 0.0.0.0` and set the environment variable `KVERN_API_KEY`. Clients then send `Authorization: Bearer <key>`. Only the chat page, `/health`, `/ready` and `/metrics` stay open. Kvern does not encrypt connections, so put a proxy with TLS in front of it. There are no user accounts, and no limits for each client.
