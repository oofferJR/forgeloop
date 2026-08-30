# The local API — a model on your machine, behind a real API key

`forgeloop fleet serve <model> --api-key` puts a model running on your own hardware behind an
authenticated HTTP endpoint that speaks **both** the OpenAI dialect (`POST /v1/chat/completions`)
and the Anthropic dialect (`POST /v1/messages`). Software written against either paid API — an
editor plugin, OpenCode, an agent framework, a RAG indexer — works against it with the two things
it already knows how to take: a base URL and an API key.

That is the whole claim, and the section you should read before you believe it is
[**What is NOT compatible**](#what-is-not-compatible). The wire format being correct does not make
a 4B model behave like a frontier model, and a silent no-op is worse than an error.

---

## The three commands

```bash
forgeloop fleet key new --name "opencode on the laptop"   # 1. mint a key. Shown once.
forgeloop fleet serve Qwen/Qwen3-4B-GGUF --api-key        # 2. run the model behind it.
forgeloop fleet connect                                   # 3. the setup, from any other terminal.
```

### 1. `fleet key new` — mint one

```
$ forgeloop fleet key new --name "opencode on the laptop"
New API key for the local endpoint — opencode on the laptop (does not expire).

  THIS IS THE ONLY TIME THIS KEY WILL BE SHOWN. ForgeLoop stores a one-way hash of
  it, so it cannot print it again, and there is no recovery — if you lose it, revoke
  it and make another. Copy it somewhere safe now.

      fl-EXAMPLE_ONLY_000000000000000000000000000000

  Its public id is 12d98305e95a. That id is safe to paste anywhere; it is what
  `forgeloop fleet key revoke` takes, and it authenticates nothing.

  Use it:
      forgeloop fleet serve <model> --api-key      # every key you have issued
      forgeloop fleet serve <model> --api-key 12d98305e95a   # only this one
      forgeloop fleet connect                     # the setup for other software
```

"Shown once" is not a UI convention this command chose to honour — it is the only thing that is
possible. `keys.generate` returns the plaintext as a **separate return value** beside the record,
and the record (`ApiKey`) is declared `@dataclass(frozen=True, slots=True)`: with no `__dict__`
there is nowhere on it to put a plaintext, so `record.plaintext = secret` raises `AttributeError`
rather than working and then travelling into `to_dict`, into `keys.json`, into a `--json` dump and
into a traceback. What is persisted is a SHA-256 digest. When the command returns, the string is
gone from ForgeLoop.

`--expires DAYS` stops the key being accepted after that long (default: never; ceiling
`MAX_KEY_LIFETIME_DAYS = 36,525`, a century). `--json` puts the plaintext **in the document** —
that is the one machine-readable output in ForgeLoop that carries a credential, because a caller
who asked for JSON asked for the thing they just created and has nowhere else to get it.

### 2. `fleet serve --api-key` — run the model behind it

`--api-key` on its own means *every key you have issued*. Repeat it with ids
(`--api-key 12d98305e95a --api-key ccdb01000d6e`) to accept only those. **Never pass the key
itself** — the CLI refuses it, loudly, because a command line is readable by every other process
on the machine and your shell has already written it to its history:

```
$ forgeloop fleet serve Qwen/Qwen3-4B-GGUF --api-key fl-EXAMPLE_ONLY_00…
error: --api-key takes a key ID, not the key itself
  You have just put a working credential on a command line, where every other
  process on this machine can read it and where your shell has already written it
  to its history file. ForgeLoop will not accept it there.

  Revoke that key (`forgeloop fleet key revoke <id>`), mint another, and pass the
  short id that `forgeloop fleet key list` shows.
```

If you have issued no keys at all, `--api-key` mints one for you and prints it — at the **last
possible moment**, after every refusal that can be reached without side effects, so that a serve
which fails on a missing model or a declined download does not leave behind a real credential
nobody ever saw the plaintext of.

Two flags sit beside it. `--no-auth` starts the same front door with **no key** (loopback only —
it adds the Anthropic shape to an endpoint that was already open to every process on the machine).
`--lan` publishes it on your network, requires `--api-key`, and asks first; see
[Security posture](#security-posture).

With none of the three passed, nothing changes: `fleet serve` is exactly what it was in Batch 12 —
one unauthenticated llama-server on `127.0.0.1`, no listener, no key, no keystore read.

### 3. `fleet connect` — the setup, in a second terminal

`serve` prints the connection block once, and the moment you need it is usually four screens later
in a different window. `fleet connect` reads the note `serve` left at `<cache>/endpoint.json`,
probes the port, and prints the same recipes with the same real host, port and model id.
`--tool NAME` prints just one (`env`, `env-powershell`, `openai`, `anthropic`, `curl`, plus the
obvious aliases — `bash`, `pwsh`, `claude`, `openai-python`, …).

It **cannot** fill in your key, and it says so rather than printing a fake one:

> ForgeLoop cannot fill the key in for you: the keystore holds only a hash of it, on purpose, so
> that a stolen keystore yields nothing. Paste the key you saved when you created it — or mint a
> fresh one with `forgeloop fleet key new` and revoke the old one.

A recorded endpoint that has stopped answering is still a success — it exits 0, says so in a
paragraph, and reports `"reachable": false`. The recipes are correct either way. Only a *missing*
record is a failure, and that means there is nothing to print at all.

---

## What is actually listening

```
   your editor / agent                ForgeLoop gateway                   llama-server
   ───────────────────                ─────────────────                   ────────────
   OPENAI_BASE_URL  ──────►  http://127.0.0.1:53411/v1     ──────►  http://127.0.0.1:8080/v1
   ANTHROPIC_BASE_URL ────►  http://127.0.0.1:53411               (loopback, one fixed upstream,
                             verifies every request                locked with --api-key-file)
                             against keys.json
```

Two processes, not one. `llama-server` already offers an OpenAI surface and an `--api-key` flag, so
the gateway has to justify itself. It does so on exactly three grounds, and if these ever stop
being true it should be deleted rather than kept for symmetry:

1. **Live revocation.** `llama-server` reads `--api-key` / `--api-key-file` **once, at startup**.
   Revoking a key there means restarting the server — unloading and reloading the weights, thirty
   seconds to several minutes of a machine doing nothing, and every other client dropped, because
   one key leaked into a pasted log. The gateway asks the keystore on **every request**, with no
   cache, so a revoked key stops working on the next request and nobody else notices.
2. **The Anthropic-shaped endpoint.** `POST /v1/messages`, `x-api-key`, a top-level `system`
   string, and a stream of named SSE events (`message_start`, `content_block_delta`,
   `message_stop`). `llama-server` speaks none of that and never will — it is an OpenAI-shaped
   server by design.
3. **Per-key usage.** `llama-server` knows how many tokens it produced; it does not know *who*
   asked, because to it every request is the same anonymous caller. The gateway is the only
   component that sees identity and traffic at the same time.

The routes it serves, in full — anything else is a 404 that names this list:

| Route | Method | Auth | What it is |
|---|---|---|---|
| `/v1/chat/completions` | POST | yes | OpenAI chat, streaming or not. Bytes in, bytes out. |
| `/v1/completions` | POST | yes | OpenAI legacy completions. Passthrough. |
| `/v1/embeddings` | POST | yes | Passthrough. Only useful if the server was launched with an embedding model. |
| `/v1/models` | GET | yes | What is **actually** loaded, asked of the upstream, never invented. |
| `/v1/messages` | POST | yes | The Anthropic shape, translated. 501 if no translator was configured. |
| `/health` | GET, HEAD | **no** | 200 with an empty body. See below. |

`/health` is deliberately unauthenticated and deliberately does **not** ask the upstream. It is
safe to leave open because it answers a question the caller already knows the answer to — anyone
who can reach it can already reach the port, so a 200 tells them only that the TCP connection they
just completed worked. It carries no body, so no model name, no key count, no upstream address and
no version. The cost is stated plainly: a green `/health` with a dead model is a reachable state.
`GET /v1/models` is the authenticated probe for "is a model actually loaded".

---

## Connecting

Everything below is what `fleet serve` and `fleet connect` actually print, with the real host, the
real port and the real model id substituted in. The rule the whole section obeys: **a recipe you
must edit is a recipe that fails.** A value is either real or it is conspicuously not
(`PASTE_YOUR_KEY_HERE`), and when it is not, the text says why in the same breath.

The model id is the GGUF file's stem — `Qwen3-4B-Q4_K_M` — produced by `normalize_model_id`, which
is *the same function the gateway's own `GET /v1/models` uses*. So the name a recipe tells your
client to send is the name that endpoint will list. (llama-server reports whatever it was given as
`-m`, an absolute path; handing that to a model picker is unreadable and leaks your home directory,
and therefore your account name, to every client that asks.)

`fl-EXAMPLE_ONLY_000…` below stands in for your own key. A real one is `fl-` followed by 43
URL-safe characters, which is the shape shown; the one you were handed by `key new` goes there
verbatim. A key is safe to write unquoted into a shell line because `generate` enforces
`[A-Za-z0-9_-]` at mint time — nothing in that set means anything to a shell, and nothing in it can
forge an extra line in llama.cpp's `--api-key-file`.

### Environment variables — what OpenCode and most editor plugins read

```bash
# OpenAI-shaped tools (OpenCode, editor plugins, most agent frameworks)
export OPENAI_BASE_URL=http://127.0.0.1:53411/v1
export OPENAI_API_BASE=http://127.0.0.1:53411/v1
export OPENAI_API_KEY=fl-EXAMPLE_ONLY_000000000000000000000000000000

# Anthropic-shaped tools (anything built on the Claude SDK)
export ANTHROPIC_BASE_URL=http://127.0.0.1:53411
export ANTHROPIC_API_KEY=fl-EXAMPLE_ONLY_000000000000000000000000000000

# ask for this model by name: Qwen3-4B-Q4_K_M
```

```powershell
$env:OPENAI_BASE_URL = "http://127.0.0.1:53411/v1"
$env:OPENAI_API_BASE = "http://127.0.0.1:53411/v1"
$env:OPENAI_API_KEY  = "fl-EXAMPLE_ONLY_000000000000000000000000000000"

$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:53411"
$env:ANTHROPIC_API_KEY  = "fl-EXAMPLE_ONLY_000000000000000000000000000000"
```

Three things about that block are not padding:

* **Both OpenAI spellings are set.** `OPENAI_BASE_URL` is read by openai-python 1.x and most things
  built on it; `OPENAI_API_BASE` is the older spelling that openai-python 0.x, LiteLLM and a lot of
  editor plugins still read. Setting both is why this recipe works in more places than either alone.
* **The OpenAI base ends in `/v1` and the Anthropic base does not.** The OpenAI SDK appends
  `/chat/completions`; the Anthropic SDK appends `/v1/messages` itself. That asymmetry is the SDKs',
  not ForgeLoop's, and getting it wrong produces a 404 that reads exactly like a dead server.
* **The PowerShell form lasts for that terminal only.** Use
  `[Environment]::SetEnvironmentVariable` to make it stick, or your plugin will break the next time
  you open a window and you will blame the endpoint.

**For a tool ForgeLoop has never heard of**, this is the answer, and `fleet connect --tool <name>`
says so in as many words rather than inventing a config file:

> ForgeLoop does not know *that tool*'s configuration format and will not guess at one — a config
> file that nearly works is worse than none. The environment variables below are what almost
> everything honours, because almost everything is built on one of the two SDKs and both read them.
> If it has its own "base URL" or "custom endpoint" box, paste the same values into it.

### Python — the OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:53411/v1",
    api_key="fl-EXAMPLE_ONLY_000000000000000000000000000000",
)

reply = client.chat.completions.create(
    model="Qwen3-4B-Q4_K_M",
    messages=[{"role": "user", "content": "Say hello in five words."}],
)
print(reply.choices[0].message.content)
```

The SDK requires a **non-empty** `api_key` even when the server does not check one — which is why
an unauthenticated (`--no-auth`) endpoint's recipes put the literal string `not-needed` there
rather than omitting the argument and failing before the request is ever sent.

### Python — the Anthropic SDK

This is the recipe that justifies the gateway existing: a tool written against the Claude SDK talks
to a local Qwen with no change beyond two arguments.

```python
from anthropic import Anthropic

client = Anthropic(
    base_url="http://127.0.0.1:53411",  # the ROOT: the SDK appends /v1/messages itself
    api_key="fl-EXAMPLE_ONLY_000000000000000000000000000000",
)

message = client.messages.create(
    model="Qwen3-4B-Q4_K_M",
    max_tokens=2048,
    messages=[{"role": "user", "content": "Say hello in five words."}],
)

# Select by type rather than indexing: a reasoning model puts a `thinking` block first,
# and it can spend the whole budget there, in which case there is no text block at all.
answer = "".join(b.text for b in message.content if b.type == "text")
print(answer or f"(no answer; stop_reason={message.stop_reason})")
```

`max_tokens` is **required** by the Messages API. Leaving it out produces a 400 that reads like the
endpoint is broken.

**Two things this snippet does that the usual tutorial one does not, both because the usual one
fails against the model this fleet launches by default.** Qwen3 reasons, llama-server reports the
reasoning as `reasoning_content`, and the translator maps that to a `thinking` block placed
*before* the text — so `message.content[0].text` raises `AttributeError: 'ThinkingBlock' object has
no attribute 'text'`. And 256 tokens is not enough room for a reasoning model to finish thinking
*and* answer: measured against a live `fleet serve` of Qwen3-4B-Q4_K_M asking exactly this
question, `max_tokens=256` returned `content=['thinking']` with `stop_reason='max_tokens'` and no
answer at all, and even at 1024 two runs in four still ended that way (the runs that finished used
549 and 579 output tokens). Select the block by type, give it room — and handle the case where
there is no text block, because no budget is enough every time and a snippet that prints an empty
line is how a user concludes their endpoint is broken when it is working. The SDK authenticates with `x-api-key`; the gateway accepts that *and*
`Authorization: Bearer`, on both dialects, because refusing `x-api-key` would make "works with the
Anthropic SDK" false in the one place it matters.

Streaming works and is a real stream, not a buffer that flushes at the end:

```python
with client.messages.stream(
    model="Qwen3-4B-Q4_K_M", max_tokens=2048,
    messages=[{"role": "user", "content": "Count to five."}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

The wire trace from a real run through the gateway, timestamps relative to the request — note that
the deltas arrive spread out at the upstream's own pace rather than all at once at the end:

```
content-type: text/event-stream
  + 0.36s  event: message_start
  + 0.36s  event: ping
  + 0.36s  event: content_block_start
  + 0.36s  event: content_block_delta   {"text": "Hello"}
  + 0.41s  event: content_block_delta   {"text": " there"}
  + 0.47s  event: content_block_delta   {"text": " friend"}
  + 0.53s  event: content_block_stop
  + 0.53s  event: message_delta         {"usage": {"output_tokens": 3}}
  + 0.53s  event: message_stop
```

The Anthropic SDK is a *parser* of that document, not a text accumulator — it tracks which block is
open at which index. Emit the events in the wrong order or drop a `content_block_stop` and the
client does not print garbled text, it raises or it hangs. That is why the translator closes the
document **exactly once** by whichever comes first: `[DONE]`, an upstream error object, or the
connection dying. In the last case it closes the open block, sends `message_delta` with
`stop_reason: null` — null, not `end_turn`, because the turn did not end, it was cut off — and
sends `message_stop`. "The agent errored" is a much better bug than "the agent hung".

### curl

```bash
curl http://127.0.0.1:53411/v1/chat/completions \
  -H "Authorization: Bearer fl-EXAMPLE_ONLY_000000000000000000000000000000" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3-4B-Q4_K_M","messages":[{"role":"user","content":"Say hello in five words."}]}'

curl http://127.0.0.1:53411/v1/messages \
  -H "x-api-key: fl-EXAMPLE_ONLY_000000000000000000000000000000" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3-4B-Q4_K_M","max_tokens":2048,"messages":[{"role":"user","content":"Say hello in five words."}]}'
```

On Windows PowerShell call `curl.exe` explicitly — plain `curl` is an alias for `Invoke-WebRequest`,
which does not understand `-H` or `-d` and fails with an error about a parameter name.

`Content-Type: application/json` is **required** on every POST (415 otherwise). Every real client
already sends it, so the compatibility cost is zero, and the security value is specific:
`application/json` is not a CORS *simple* content type, so a browser must preflight a cross-origin
request that uses it — and this gateway answers no preflight unless an exact origin was allowlisted.

---

## What is NOT compatible

Read this section. Getting the wire format right is the easy half, and the expensive failures are
the ones where nothing errors.

### The Anthropic translation

The machine-readable version is `gateway.anthropic.UNSUPPORTED_FEATURES`, a tuple of
`Unsupported(feature, effect, detail)` — data rather than prose so a test can assert it stays
complete and a caller can render it. `format_limits()` groups it for printing. **Nothing in
ForgeLoop calls either one today** — the module's own docstring says "the CLI prints it" and no CLI
path does; this table is the rendering that exists. Every entry has one of three **effects**,
because the only question worth answering is *what happens to my request*.

**REFUSED — the request fails with a 400 that names the feature. Nothing is silent.**

| Feature | Why |
|---|---|
| **Server-side tools** — `web_search`, `code_execution`, `computer_use`, `bash`, `text_editor` | These run on Anthropic's infrastructure, not in the model. There is nothing here to run them on. They are rejected rather than stripped, because a model that has been *told* it can search the web and cannot is worse than an error. |
| **The Files API** — `document` blocks, `file` image sources | They reference objects uploaded to Anthropic. There is no local object to dereference. |
| **Images — always, on the shipped path** | An `image` block translates cleanly on paper — base64 to a `data:` URI in an OpenAI `image_url` part — and then fails at the model. `llama-server` accepts image parts only when a matching multimodal projector was loaded at launch; without one it drops the image and the model answers confidently about text it never saw, which is worse than an error. The translator has an `allow_images=True` opt-in, but **`fleet serve` does not expose it**: `session.py` always constructs `GatewayTranslator(model=…)` with the default, so through the CLI an image block is a 400 with no way to turn it off. Only a caller building a `Gateway` in Python can enable it — and that opt-in carries a second cost, because an image block with a `url` source becomes a URL the **upstream** would fetch: a request the gateway did not make, to a host it did not choose. Loopback llama.cpp does not fetch URLs, but that is a property of today's upstream, not a guarantee. |

The refusal is a real 400 with a real Anthropic error envelope, not a hang:

```
$ curl … -d '{"…","tools":[{"type":"web_search_20250305","name":"web_search"}]}'
{"type": "error", "error": {"type": "invalid_request_error", "message":
  "the request could not be translated to the local model's format: tool 'web_search' is a
   server-side tool (type='web_search_20250305'): it is executed by Anthropic's infrastructure,
   not by the model, and a local endpoint has nowhere to run it. Remove it, or replace …"}}
```

**DROPPED — the field is removed and the request proceeds without it.**

| Feature | What that means for you |
|---|---|
| **Prompt caching** — `cache_control` breakpoints | Removed. `cache_creation_input_tokens` / `cache_read_input_tokens` are never reported. llama.cpp has its own prompt-prefix reuse; it is automatic, unrelated to these fields, and not controllable from the request. A `system` given as a *list* of blocks is joined with a blank line, because the list form exists mainly to place a cache breakpoint and there is nothing here to mark. |
| **Extended thinking as a request parameter** — `thinking: {"type": "enabled", "budget_tokens": N}` | Dropped. Whether a local model reasons is decided by the model and by the server's launch flags (`--jinja`, `--reasoning-format`), not per request. Reasoning that *is* produced comes back as a `thinking` block. |
| **`metadata.user_id`** | Dropped. It exists for Anthropic's abuse monitoring; forwarding a user identifier to a local process buys nothing and spreads an identifier. |
| **`tool_result.is_error`** | An OpenAI `tool` message has no error flag, so the flag is lost and the content is **prefixed with a marker** instead. The model still learns the call failed; the text is not byte-identical to what you sent. |
| **`service_tier`, `container`, `mcp_servers`, `betas`** | Platform fields with no local meaning. |

**ABSENT — never refused, never produced. A client looking for it finds nothing.**

| Feature | What that means for you |
|---|---|
| **Citations** | Citation blocks and citation deltas are never emitted. A client that renders citations renders none. |
| **The Batch API** — `/v1/messages/batches` | Not implemented at all. There is no such route. This layer translates one request at a time. |
| **Thinking signatures** | Emitted `thinking` blocks carry `signature: ""`. The signature is Anthropic's cryptographic attestation of its own output; a local model has none. Such a block round-trips through this gateway and **would be rejected if you replayed it to the real Anthropic API**. |
| **In-band `<think>` markers while streaming** | A non-streamed response has its markers parsed out (via `bench.split_generated`, against three real payload shapes observed on this repo's own machine). A stream does not, because a marker can split across two chunks and detecting that means buffering the text streaming exists to deliver immediately. On a build that leaves markers in `content`, they appear inside the `text` block. The fix is at launch: `--jinja` makes the server emit `reasoning_content`, which *does* map to a `thinking` block. |
| **`stop_sequence` reporting** | OpenAI has no field for *which* stop string matched, and the matched text is already trimmed out of the content, so it cannot be inferred either. Reported only when the upstream volunteers llama.cpp's `stopping_word`; otherwise `stop_reason` is `end_turn` and `stop_sequence` is `null`. |
| **Token counting** — `/v1/messages/count_tokens` | Not a route here. |

Two more honest asymmetries, both of which show up in your usage numbers rather than in an error:

* **`message_start` carries `input_tokens` before anything has counted them.** OpenAI reports usage
  on the last chunk, or not at all. So `message_start` reports whatever the gateway was told — `0`
  when it knows nothing — and the true counts ride on `message_delta`, where Anthropic also carries
  usage. A client that reads usage from `message_start` gets a floor, not a fabrication.
* **When the upstream never reports usage at all, `output_tokens` falls back to the number of text
  fragments forwarded**, and `usage_basis` becomes `"chunk_count"` so a caller can tell. One SSE
  chunk is usually one token and is not guaranteed to be. It is the same approximation, with the
  same caveat, that `fleet bench` records as *"token count approximated by streamed chunk count"*.
  This is the common case rather than an edge one, because the translator does **not** send
  `stream_options: {"include_usage": true}` upstream — it is an OpenAI streaming extension this
  repo has not verified the installed llama.cpp build accepts, and a server that validates unknown
  fields would answer a request carrying it with a 400, breaking streaming entirely in exchange for
  a token count that already degrades honestly without it. `include_usage=True` exists on the
  translator for an upstream known to support it, and like `allow_images` the CLI does not set it.

### What *does* translate, so you know where the line is

Worth stating, because "these things do not work" reads as "nothing works". Both directions of the
request, tool calls in both spellings, and the reasoning split all survive the trip:

* **The system prompt** — Anthropic's top-level `system` becomes an OpenAI `system` message. A list
  of system blocks is joined with a blank line.
* **Tool definitions and tool calls.** Anthropic puts `tool_result` blocks inside a *user* message;
  OpenAI requires each result to be its own `role: "tool"` message carrying the `tool_call_id`,
  placed immediately after the assistant turn that asked for it. One Anthropic message therefore
  becomes several OpenAI messages, results first. Getting that order wrong produces a server-side
  template error rather than a wrong answer — loud, but still wrong.
* **Reasoning, in llama.cpp's own spelling.** An assistant `thinking` block is written back as
  `reasoning_content` — the exact field llama-server emits when it parses a reasoning span out — so
  a reasoning model gets back the history it produced. Coming the other way, the reasoning split is
  **imported, not reimplemented**: `bench.split_generated` already solved it against three real
  payload shapes observed on this repo's own machine, and a second parser here would be a second
  place to be wrong. (`redacted_thinking` cannot follow — its payload is ciphertext only Anthropic
  can read.)
* **`stop_reason`**, with one deliberate override:

  | OpenAI `finish_reason` | Anthropic `stop_reason` | |
  |---|---|---|
  | `stop` | `end_turn` | **unless the body contains tool calls → `tool_use`** |
  | `length` | `max_tokens` | |
  | `tool_calls` / `function_call` | `tool_use` | the second is the deprecated single-call spelling |
  | `content_filter` | `refusal` | |
  | missing, null, or anything else | `end_turn` | see below |

  The override on the first row is not cosmetic: llama.cpp has been observed to report
  `finish_reason: "stop"` on a response that *contains* tool calls, and a client trusting
  `stop_reason` to decide whether to run a tool would then silently never run it — a failure agents
  cannot tolerate. The last row is a deliberate lie of the smallest possible size: `stop_reason` is
  a closed enumeration in the Anthropic client's schema, so forwarding an unrecognised value does
  not degrade the client, it makes the response *unparseable* and the tool reports a bug in itself.
  `end_turn` is the value that costs least when it is wrong.

### The OpenAI side

The three OpenAI routes are a byte passthrough, so their compatibility is `llama-server`'s, not
ForgeLoop's — which also means anything llama.cpp does not implement is not implemented here.
There is no `/v1/responses`, no assistants, no threads, no files, no audio, no images, no
fine-tuning, no moderations and no batch. `/v1/embeddings` is only useful if the server was
launched with a model that produces embeddings.

### And the part no wire format can fix

**A local 4B model will not behave like a frontier model, and none of the above changes that.**

If you point a Claude-based agent at `Qwen3-4B-Q4_K_M`, the HTTP is correct, the SSE grammar is
correct, the tool-call schema round-trips — and the agent will still be much worse, in ways that
are specific and worth naming before you spend an afternoon on them:

* **Long multi-step tool use degrades first.** Agent frameworks assume a model that can hold a plan
  across twenty turns of tool output. A 4B model loses the thread, re-calls tools it already called,
  and stops mid-plan. This is not a translation bug and there is no flag for it.
* **Instruction-following in long system prompts is weak.** An agent harness with a 4,000-token
  system prompt full of rules is a harness whose rules a small model will follow selectively.
* **The context window is what the planner could fit, not what the model advertises.** A 32K model
  on a 6 GB card is commonly running at 4K or 8K here — `fleet plan` prints the number. A framework
  that assumes 200K will silently overflow.
* **Structured output is whatever your llama.cpp build gives you.** The OpenAI routes are a byte
  passthrough: `response_format` and grammar fields reach the server untouched, and ForgeLoop
  neither adds them nor validates the result. Where the build does not constrain generation, a small
  model emits *nearly* valid JSON, which is the worst kind.
* **Quantization is a quality decision you already made.** `Q4_K_M`'s `quality_prior` of 0.96 in
  the catalog is a **hand-set belief, not an evaluation** — see the
  [estimated-vs-measured ledger](./LOCAL_FLEET.md#estimated-vs-measured--the-full-ledger).

Applying this repo's own rule to this section: **the five bullets above are informed observations
about small models, not measurements taken here.** No harness in ForgeLoop scores agent completion
rate by model size, and there is no `basis=` field behind any of them. The context-window bullet is
the one with hard numbers behind it, because `fleet plan` computes and prints that figure for your
machine. Treat the rest the way you would treat any prior in the ledger: a starting point that
should lose an argument with a measurement instantly.

The honest use of this endpoint is the one ForgeLoop itself makes: **high-volume,
execution-checked work where a verifier is the judge** — `coder` and `debugger` roles grinding
through generate → solve → harvest, where a wrong answer is caught by running the tests. Keep
planning and review on a frontier model. That is the recommendation in
[the fleet guide](./LOCAL_FLEET.md#and-the-honest-note-about-roles) and it is unchanged by the fact
that the wire format now matches.

---

## Security posture

### Keys

* **Hashed at rest.** `keys.json` holds a hex SHA-256 digest and metadata, never a key. A stolen
  keystore yields nothing usable. This is also why `key list` and `key show` cannot print a key —
  in `--json` either. That asymmetry with `key new` is arithmetic, not policy: there is no path
  from a digest back to a key.
* **256 bits of `secrets` randomness**, `fl-` + 43 URL-safe base64 characters
  (`KEY_ENTROPY_BYTES = 32`). No salt and no bcrypt/scrypt/argon2, on purpose: slow KDFs exist
  because passwords come from a small guessable distribution, and there is no dictionary for a
  256-bit CSPRNG output. Multiplying an infeasible search by 100,000 leaves it infeasible, while a
  100 ms KDF on the **every-request** verification path of an endpoint that answers in 40 ms is a
  self-inflicted denial of service. *All of this stops being true the day a user-chosen string can
  be a key.* `generate` is the only way to mint one and it never accepts a caller-supplied secret.
* **The `fl-` prefix is not decoration.** Secret scanners — git pre-commit hooks, GitHub push
  protection, CI log scrubbers — work by matching published, stable prefixes (`hf_`, `sk-`, `ghp_`,
  `AKIA`, `xox`). An unprefixed 43-character blob is indistinguishable from a hash or a nonce, so
  nothing can flag it and a leak stays invisible. The prefix trades a trivial amount of obscurity
  for the ability to detect the leak that already happened.
* **Failures are closed.** A corrupt `keys.json` is quarantined and reported as *empty*, which
  means every key stops working until one is re-issued. An unparseable `expires_at` counts as
  expired, not as "no expiry". An unknown, revoked, expired and malformed key all produce the same
  `None`, and the gateway turns all four into the same byte-identical 401 — a message that
  distinguishes "no such key" from "that key was revoked" is an oracle telling somebody working
  through a list of leaked strings which one used to be real.
* **File permissions are best-effort, and much weaker on Windows.** POSIX gets `0600` on the file
  inside a `0700` directory (the directory matters: it closes the window in which the atomic-write
  temp file exists at the process umask). Windows has no POSIX mode bits — `os.chmod` there only
  toggles the read-only attribute — so access is governed by the ACL the file **inherits from its
  parent**. On the default path that is adequate: `%LOCALAPPDATA%` on a normal profile grants the
  owning user, SYSTEM and Administrators and not other interactive users. Point `FORGELOOP_HOME` at
  a shared drive, `C:\Temp` or a synced folder and the keystore inherits *that*, and nothing will
  tell you. **On Windows, the security of the keystore is the security of the directory you put it
  in.** The compensating control is the one that does not depend on the filesystem: the file holds
  only digests.

### Where it listens

**Loopback by default.** `127.0.0.1`, a port the OS picks (read back off the socket after binding,
so the URL you are handed always names a port that exists). There is no TLS, and on loopback TLS
protects against nothing plaintext does not — a process that can read your loopback traffic can
read your process memory.

**`--lan` is the only way to change that, and it says exactly what it is doing before the socket
exists**:

```
ForgeLoop is about to publish this model on your network.
  It will listen on            192.168.1.24 on a port chosen by the system
  Who can reach it             every machine that can route to that address — other
                               computers, phones, and anything else on the same network,
                               including a guest network if this machine is on one
  What they can do with it     use your graphics card, and read whatever anyone asks it
  What they need               one of these API keys: 12d98305e95a
  How it travels               plain HTTP. There is no encryption here, so the key and
                               every prompt and answer cross the network in the clear and
                               anyone able to watch that network can read and reuse them

  Only do this on a network you control, and revoke the key when you are done:
      forgeloop fleet key revoke <id>
```

Four gates stand in front of that, and each is a refusal rather than a warning:

1. **`--lan` without `--api-key` is refused outright**, and there is no flag that overrides it. An
   unauthenticated model server on a network is a machine that will answer strangers' questions with
   your GPU.
2. **`--lan` binds one *named* address**, discovered by asking the OS which local interface it
   would route through (a UDP socket toward RFC 5737 TEST-NET-1 — `connect` on a datagram socket
   only records a routing decision, so **no packet is ever sent**). If that cannot be determined,
   ForgeLoop refuses rather than falling back to `0.0.0.0`: binding every interface, including ones
   you did not think about, is not something to do on a guess.
3. **The keystore is re-checked at `start()`, not at construction**, because its contents can change
   in between. A gateway configured to publish on a LAN and then started after its last key was
   revoked refuses to open the port. If the keystore will not say how many usable keys it holds, that
   `None` is treated as a refusal — the alternative is opening a port to the network on an assumption.
4. **`--yes` skips the question, not the paragraph.** The notice still goes to the chatter stream,
   so a scripted run leaves the same evidence an interactive one does.

### What this is NOT

**This is a local-network convenience. It is not a public-internet-facing server, and you should
not put it behind a port forward.** Concretely, and in the same terms this repo uses everywhere
else:

* **No TLS.** Plaintext HTTP. On a LAN that means the key and every prompt and completion cross the
  network in the clear.
* **No rate limiting.** There is no 429 anywhere in this code. The only bound is
  `DEFAULT_MAX_WORKERS = 32` concurrent connections, and past it the answer is an immediate 503
  with `Retry-After: 1` rather than a queue — because a request queued behind a sixty-second
  generation is indistinguishable from a hang. That is a stability bound, not an abuse control.
* **No tenancy.** A key is a bearer credential and nothing more. `ApiKey` carries a `scopes` field
  and the module names a suggested vocabulary (`chat`, `models`, `admin`), but **nothing enforces
  it**: the gateway never inspects scopes and the CLI cannot set them. Every valid key can reach
  every route. Per-key *accounting* is real; per-key *authorization* is not built.
* **No account model, no audit trail of requests, no quota.** Usage is three integers per key.

This is the same line the repo draws in the README about `LocalSandbox`, and it is drawn in the
same place for the same reason:

> **LocalSandbox is NOT a security boundary.** It runs commands on the host (no fs/network
> isolation) … LocalSandbox is not an isolation boundary — DockerSandbox is.

`sandbox_env()` is hygiene, not containment. The `fl-` prefix, the `scrub()` backstop, the equalized
401 timing and the `--api-key-file` on llama-server are the same class of thing: **defence in depth
around a boundary, not the boundary itself.** The boundary here is that the port is on `127.0.0.1`.
Move it off loopback and what protects the model is one bearer token travelling in plaintext over
a network you are asserting you control. If you need a model endpoint on the open internet, you
need the things this does not have — TLS termination, rate limiting, and a tenancy model — in front
of it, the way an untrusted repo needs `DockerSandbox` rather than a stripped environment.

### The boundaries that *are* real

Stated because they are checkable properties rather than careful code:

* **The upstream is fixed at construction and validated to be loopback.** Nothing from a request —
  not a body key, not a header, not a query parameter, not the request target — is used to build the
  outbound call. The outbound *path* is a literal the router picks from `UPSTREAM_PATHS`, a
  `frozenset` of four strings, and `HttpUpstream` re-checks membership before it opens a socket. So
  "can this become an open forward proxy?" is a set-membership question, not a code-review question.
  An absolute-form request line (`POST http://example.com/v1/chat/completions HTTP/1.1` — a literal
  forward-proxy request, which `http.server` hands to the handler verbatim) is a 404 before routing,
  and `CONNECT` is refused by name.
* **Keys are never accepted in a query string.** They are written to server logs, browser history
  and proxy logs. The 401 says so explicitly, because otherwise the user stares at a rejection while
  looking straight at a key they believe they sent. The value is never read, never compared and
  never logged — only its *presence* is noted.
* **No CORS at all, on the shipped path.** `fleet serve` never sets `allow_origins`, so no
  `Access-Control-Allow-Origin` header is ever sent, `OPTIONS` is a 404, and a request carrying an
  unrecognised `Origin` is a 403 — a real SDK never sends `Origin`, a web page always does, and a
  browser that cannot get a preflight answered will not send the real cross-origin request at all.
  A Python caller can allowlist exact origins; `allow_origins="*"` is refused at construction rather
  than offered as an opt-in, because a wildcard on a localhost model server makes every page in the
  user's browser a client.
* **The client's credential stops at the gateway.** When `llama-server` is locked with a
  `--api-key-file`, the gateway presents **its own** internal key upstream — minted for that
  session, written `0600`, never on a command line, issued to nobody, removed on `stop()`. A
  compromised upstream learns nothing about who is calling. That lock is a *second* one: llama-server
  reads the file once at startup, so revocation is immediate at the gateway and only takes effect
  there on a restart.

---

## Operating it

### Revoking a key

```
$ forgeloop fleet key revoke 12d98305e95a
Revoked 12d98305e95a (opencode on the laptop).

  It stops working on the very next request — nothing needs restarting, because the
  endpoint checks the keystore each time. The record is kept so you can still see
  that the key existed and when it was withdrawn.
```

Immediate, with no restart, no dropped connections for anyone else, and no model reload. That is
reason #1 the gateway exists. The record is retained (`DEFAULT_REVOKED_RETENTION_S`, 30 days,
until `prune`) so an incident leaves a trail — somebody running `key list` after one wants to see
that the key was revoked, and a listing that quietly omitted it would look like nothing had ever
happened.

### Per-key usage

```
$ forgeloop fleet key show 12d98305e95a
key 12d98305e95a
id        | 12d98305e95a
name      | opencode on the laptop
created   | 2026-08-30T07:46:12Z
last used | never
expires   | never
status    | active
requests  | 0
```

Two layers, and they answer different questions.

**In the keystore, durable, three integers:** `requests`, `prompt_tokens`, `completion_tokens`,
plus `last_used_at`. The gateway mirrors each request into it (best-effort, outside its own lock,
never able to turn a successful completion into a 500). This is what survives a restart and what
`key show` prints.

**In the gateway process, richer and volatile:** `UsageRecord` per key adds errors, streams, stream
chunks, request/response bytes and a per-route breakdown. It dies with the process, on purpose —
the keystore owns durable state, and a proxy that quietly writes files is a proxy that surprises
people.

Both are **advisory**. They are updated after the fact by whoever handled the request; a crash
between serving and recording loses a count. They are for "which key is my editor using", not for
billing. And token counts are recorded only when the upstream volunteers a `usage` block —
**streaming responses usually do not**, so `completion_tokens` under-counts for a streaming-heavy
client and says so rather than estimating. `prompt_tokens`/`completion_tokens` stay `None` in the
in-process record rather than becoming `0`, because "the server did not tell us" and "zero tokens"
are different facts.

### What is logged

One access line per request, and this is the whole of it:

```
127.0.0.1 GET /v1/models -> 200 15ms key=992e10c9ad4f 1 model(s)
127.0.0.1 POST /v1/messages -> 400 47ms key=992e10c9ad4f translate
127.0.0.1 GET /v1/models -> 401 0ms key=- denied
```

Peer address, method, **path with no query string**, status, duration, the key's public id, and a
short note. **No prompt text, no completion text, no system prompt, no headers, no request body, no
response body — ever.** That is not a policy someone has to remember, it is enforced three ways at
once:

* the access line is built from those fields and no others;
* `KeyUsage` is a dataclass of three `int`s, and `record_usage` **raises** on a non-integer instead
  of coercing, so there is no field a prompt could be stored in even by accident;
* everything that does reach the log passes through `scrub()`, which strips query strings (replacing
  them with `?<redacted>` so a reader can tell "no query string" from "a query string was removed")
  and masks anything key-shaped.

`scrub` is a **backstop, not the mechanism**. The mechanism is that nothing in the gateway ever puts
a credential into a string: the presented key is read into a local, handed to the keystore, and
dropped. `key_label` will not even return an identifier that *contains* the presented credential —
defence against a sibling module's mistake, cheap enough to keep because it runs once per request
over two short strings.

This follows the same discipline as `cache.redact`, which drops `BenchmarkResult.error` wholesale
and replaces it with a boolean on the stated grounds that runtime error text echoes the prompt and
no regex reliably tells the two apart. **The way to guarantee text does not leak is to have no place
to put it.**

The endpoint note at `<cache>/endpoint.json` follows the same rule: host, port, model id, public key
ids, `auth_required`, the exposure sentence — and **no key**. A plaintext there would be a credential
sitting in a cache directory long after the server that needed it was gone, undoing the
hashes-only decision from a different file.

### Failure modes, and what causes them

| What you see | What it means | What to do |
|---|---|---|
| **401** `invalid api key — send it as 'Authorization: Bearer <key>' or 'x-api-key: <key>'` | Missing, malformed, unknown, revoked or expired key. **All five produce the identical body**, deliberately — see [Security posture](#security-posture). | `fleet key list` to see what is active. If it was working a moment ago, check it was not revoked or has not expired. |
| **401** with `Note: a key was supplied in the query string and was ignored` | Your client is putting the key in the URL. This gateway never accepts one there. | Send it as a header. |
| **403** `cross-origin requests are not accepted by this gateway` | A browser page sent an `Origin` this gateway does not allowlist. A real SDK never sends `Origin`; a web page always does. | Intended. Don't call a local model from a random page. |
| **404** `unknown endpoint — this gateway serves …` | A route that does not exist here — `/v1/responses`, `/v1/messages/batches`, an absolute-form proxy request, or a `--no-auth`/no-translator setup asked for something it does not have. | Check the route table above. |
| **405** on a route that exists | Right path, wrong verb. Split from 404 on purpose: "wrong verb" and "no such endpoint" send you to look in two very different places. | |
| **411** `a Content-Length is required` | A chunked request body. Not accepted. | Send a fixed-length body. |
| **413** `the request body is larger than this gateway accepts (limit …)` | Over `DEFAULT_MAX_BODY_BYTES` (64 MiB). | Split the batch. Bodies are buffered in memory before forwarding; that is a deliberate trade, so a client that stalls halfway through a body cannot hold an upstream connection open indefinitely. |
| **415** `unsupported content type; send Content-Type: application/json` | A `curl -d` without `-H`, usually. | Add the header. |
| **400** `the request could not be translated to the local model's format: …` | An Anthropic feature that does not survive the trip. The message names the block or field. | See [What is NOT compatible](#what-is-not-compatible). |
| **501** `that capability is not available on this gateway` | `POST /v1/messages` with no translator configured. The OpenAI routes are unaffected — the translator is imported lazily precisely so a broken one cannot take the whole surface down. | |
| **502** `the local model server is not reachable` | llama-server crashed, never started, or died mid-session. **Every** connect failure is 502, a connect *timeout* included — which is not a simplification but what the two statuses mean, and is load-bearing on Windows, where connecting to a closed loopback port drops the SYN and times out after a couple of seconds instead of giving `ECONNREFUSED`. Calling that 504 would tell a user whose server is not running that their model is slow. | Check the `serve` terminal. `GET /health` will still be green; it does not probe the upstream. |
| **503** `the gateway is at its connection limit; retry shortly` + `Retry-After: 1` | More than `DEFAULT_MAX_WORKERS` (32) concurrent connections, after `DEFAULT_OVERFLOW_WAIT_S` (0.25 s) of grace. **Not** rate limiting. | Retry. If it is persistent, something is opening connections and not closing them. |
| **504** `the local model server did not respond in time` | The upstream **accepted** the connection and then went quiet for `DEFAULT_READ_TIMEOUT_S` (600 s). Per read, not per request: an inactivity budget, so a generation that streams for ten minutes never trips it and a wedged server does. | Usually a model wedged during prefill, or swapping. |
| A stream that ends with `stop_reason: null` | The upstream died or the connection dropped mid-answer. The document is still closed properly (`content_block_stop`, `message_delta`, `message_stop`) so the client errors instead of hanging. | Check the server log for an OOM. |
| **Everything works, then one request 401s for no reason** (Windows) | See below. | Retry; it is transient. |

**The Windows keystore race, named because it is real and reproducible.** Verification re-reads
`keys.json` on every request — that is what makes revocation immediate. The gateway also mirrors
usage counters *into* that same file after each request, and a mirror write uses `os.replace`.
On Windows those two collide: opening a file mid-replace raises `EACCES`, the keystore fails
**closed** (correctly — an auth store that fails open on a read error hands the endpoint to whoever
can disturb a file), and the request gets a spurious 401 with
`keys: cannot read …keys.json ([Errno 13] Permission denied); treating as empty` in the log.
Measured on Windows 10 at **2 spurious 401s in 60** sequential authenticated requests with usage
mirroring on, and **0 in 60** with it off — same key, same gateway, same loop, so the mirror write
is the cause and not a coincidence. The mechanism is Windows file-sharing semantics; POSIX `rename`
opens no window in which a concurrent `open()` of the target fails this way, and this has not been
observed there — but it has also not been measured there, so read that as a claim about the OS
contract rather than as a second data point. Until it is fixed, the workaround is to construct the
`Gateway` with `persist_usage=False`, which costs you durable per-key counters and nothing else.

---

## Limitations, and what is not built yet

**Limitations of what ships today**

* **No TLS, no rate limiting, no tenancy, no scope enforcement.** Stated in full under
  [What this is NOT](#what-this-is-not). `scopes` exists on the record and is enforced nowhere.
* **`/health` does not probe the upstream**, so a green health check with a dead model is reachable.
  `GET /v1/models` is the authenticated probe that answers the other question.
* **In-process usage counters die with the process.** Only the three keystore integers survive.
* **Token counts under-count for streaming clients**, because the upstream usually volunteers no
  `usage` block on a stream. They stay `None` rather than becoming `0`.
* **Verification reads the file on every request.** A few hundred bytes and one `open()` per
  request, in exchange for revocation that takes effect immediately. A cache would need an
  invalidation story and would reintroduce exactly the staleness that made a gateway necessary in
  front of llama-server in the first place. The Windows race above is the cost of that choice
  meeting the usage mirror.
* **Two processes writing the keystore in the same millisecond can still have one win.** Same
  read-modify-write-plus-atomic-replace story as `cache.ConfigStore`, and the same honest caveat:
  this is a file for one user's machine, not a database.
* **Timing uniformity is a belt, not braces.** CPython is not a constant-time language — dict
  iteration, string interning, allocation, GC and the JSON parse in front of the comparison all vary
  with the data. What is guaranteed and structurally asserted is narrower and checkable: the digest
  is computed before anything is compared, exactly one `hmac.compare_digest` runs per stored record,
  there is no `break`/`return` inside the comparison loop, and every gateway denial burns one
  equalizing SHA-256 and comparison against a fixed decoy. The real defence against guessing is 256
  bits of entropy.
* **`BARE_KEY_RE` is not yet wired into the transcript scrubber.** `keys.py` offers the pattern; the
  setup assistant's `transcript.BARE_TOKEN_PATTERNS` does not consume it, so a ForgeLoop key pasted
  into a transcript is caught today only by the `name = value` rules, not by shape alone. Named
  because it is a current gap.
* **A session that is never stopped leaves its `--api-key-file` behind** in `<cache>/run/`. It is
  `0600`, it names no path but its own, and the key in it died with the server — but it is litter,
  and the fleet should sweep that directory on a later start.

**Not built yet — the roadmap**

1. **Fix the keystore/usage-mirror race on Windows.** The shape of the fix is a retry with backoff
   around the keystore read, or moving usage counters out of `keys.json` into a separate file that
   verification never touches. The second is better: it removes the collision instead of tolerating
   it, and it separates a credential store from a metrics store, which were only ever in one file
   for convenience.
2. **Scope enforcement.** The vocabulary exists and is deliberately unenforced, because the gateway
   decides what a scope *means* and a keystore that rejected unknown scopes would need editing every
   time the gateway grew a capability. A read-only key that can call `/v1/models` but not
   `/v1/chat/completions` is the first useful case, and it needs a CLI flag on `key new` as well as a
   check in `_route`.
3. **A `fleet status`-style live view of the running gateway** — `GatewayStats` and `usage()` already
   hold everything it would print (requests, in-flight, unauthorized, streams, per-route counts); the
   figures currently only reach a terminal through `serve`'s own output.
4. **Prompt-cache passthrough.** llama.cpp has real prefix reuse; Anthropic's `cache_control` has
   real semantics. They are not the same mechanism and mapping one onto the other would be a
   fabrication today — but reporting llama.cpp's own cache hits as *something*, labelled, is more
   useful than reporting nothing.
5. **Multimodal by detection rather than by flag.** `allow_images` is a boolean a Python caller
   sets and the CLI never sets at all, so images are unconditionally refused through
   `fleet serve` today. Adding a flag would be the small fix and the wrong one: the runtime already
   knows whether an `mmproj` was loaded, so the gateway should *ask* rather than be told, and
   "images work" and "images are enabled" then cannot disagree.
6. **A `count_tokens` route.** llama.cpp exposes a tokenizer endpoint; Anthropic clients call
   `/v1/messages/count_tokens` before deciding what to send. This is a small translation and a real
   convenience, and it is absent only because nothing needed it yet.

Everything on that list is absent rather than half-present, and the endpoint says so where it
matters: a feature that cannot be carried is refused with its name in the message, not stripped and
served anyway.

---

**See also:** [docs/LOCAL_FLEET.md](./LOCAL_FLEET.md) — the provisioner underneath this: the memory
model, the planner, the recovery ladder, the security posture of running a stranger's model files,
and the estimated-vs-measured ledger that every number in this repo answers to.
