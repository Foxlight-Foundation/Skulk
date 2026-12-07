---
id: text-inference
title: Text inference
---

<!-- Copyright 2025 Foxlight Foundation -->

This page follows a text request from the moment a client sends it to the
moment its last token arrives, seen from the API's side. Skulk speaks several
client formats (OpenAI Chat Completions and Responses, Claude Messages,
Ollama), turns each into one internal request, asks the master to assign it to
a running copy of the model, and streams the answer back from whichever node
runs that copy. Along the way it decides how a model reasons, how tool calls
are read out of its text, and how every failure becomes a clean error rather
than a hung connection.

## How it works

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API (any node)
    participant M as Master
    participant W as Worker (each rank)
    participant R as Runner (rank 0)
    C->>A: POST /v1/chat/completions
    A->>A: adapter: wire format to TextGenerationTaskParams
    A->>M: COMMANDS: TextGeneration (owner_node = A)
    M->>W: GLOBAL_EVENTS: TaskCreated (instance chosen)
    W->>R: task, once every rank is Ready
    R-->>A: DATA: started, chunk..., completed
    A-->>C: SSE / JSON / NDJSON in the client's format
    A->>M: COMMANDS: TaskFinished
    M->>W: GLOBAL_EVENTS: TaskDeleted
```

A model must be placed before it can be asked anything. A text request never
places a model: if nothing serves it, the API answers 404 (see
[Placement and memory](./placement-and-memory.md) for how models are placed).

### 1. The formats Skulk speaks

Every format has a small adapter in `api/adapters/` that does two jobs: turn
the incoming request into the internal `TextGenerationTaskParams`
(`shared/types/text_generation.py`), and turn the internal output chunks back
into that format's wire shape. Because every adapter meets at the same
internal request, one placed model answers all formats at once.

| Format | Endpoints | Response framing |
|---|---|---|
| OpenAI Chat Completions | `POST /v1/chat/completions`, `POST /v1/instances/{instance_id}/chat/completions` | SSE when `stream`, else one JSON body |
| OpenAI Responses | `POST /v1/responses` | SSE events (`response.created`, reasoning and message items) or JSON |
| Claude Messages | `POST /v1/messages` | Claude SSE events or JSON |
| Ollama | `POST /ollama/api/chat`, `POST /ollama/api/generate` (plus `/api/api/` and `/api/v1/` aliases, and `tags`, `show`, `ps`, `version`) | NDJSON lines or JSON |
| Benchmark | `POST /bench/chat/completions` | One JSON body with generation stats and power usage |

Other task kinds (embeddings, images, speech) are not adapters: their
handlers in `api/main.py` build their own task types directly.

The Chat Completions route looks at the model name before anything else,
because three names lead somewhere other than an ordinary placed model:

- `skulk/steward` selects the built-in operator assistant, which runs its own
  investigation loop. See [Steward](./steward.md).
- `native/...` selects an installed capability through the native chat
  gateway, and `capability/...` selects delegated capability chat, which only
  the node's direct owner may use. See
  [Native calls and delegated inference](./native-calls.md). Only those
  destinations accept the `Skulk-Continuation-Proof` header; on any other
  model it is a 400.

### 2. Normalizing the request

`chat_request_to_text_generation` (in `api/adapters/chat_completions.py`) is
the fullest adapter; the others follow the same steps.

1. **Refuse what cannot be served.** Document attachments are refused with a
   400 before any other work.
2. **Settle `tool_choice` first** (`resolve_tool_choice`), before any image is
   fetched, so an invalid choice costs no outbound I/O. See
   [Tool calls](#tool-calls).
3. **Collect images.** An `http(s)` image URL is fetched by the API
   (`fetch_image_url`): every hop is checked to be a public address, the
   connection is pinned to the checked IP, redirects are capped at 5 and the
   body at 20 MiB. A `data:` URL is decoded in place.
4. **Split the history.** System messages are joined into `instructions`.
   The whole conversation is also kept as `chat_template_messages`, which
   preserves fields a plain message list would lose: earlier `tool_calls`,
   tool results and `reasoning_content`. The engine renders from this list.
5. **Resolve reasoning controls** against the model's capability profile
   (see [Reasoning](#reasoning)).
6. **Resolve log probabilities once:** an explicit `logprobs` wins; when it is
   unset, asking for `top_logprobs` counts as asking for log probabilities.
   When they end up off, `top_logprobs` is dropped too, so no engine can infer
   them again.

The model card used here comes from the running instance itself
(`_get_running_model_card` reads the card stamped on the instance's shards).
A request for a running model therefore never waits on a catalog read or a
Hugging Face fetch. A request that names an instance uses that instance's
card.

On Chat Completions only, installed chat middleware can then rewrite the
request (`transform_chat_request`; see [Extensions](./extensions.md)).

### 3. The dispatch chokepoint

Every format then calls `_send_text_generation_with_images` in
`api/main.py`. It is the one place that checks a request before it leaves the
node, so no format can send work a runner would choke on:

- **Renderable input.** A request with no message the runner would actually
  render, or a non-positive `max_tokens`, is a 400
  (`validate_renderable_text_generation`).
- **Engine package dialect.** When every instance that could take the request
  runs on an [add-on engine](./add-on-engines.md), a request with tools, images
  or log probabilities is a 400 (`engine_package_refusal`). It has to be
  refused here: a runner's refusal would arrive after the 200 is sent.
- **Context pre-flight.** The API has no tokenizer, so it checks only what is
  certain without one: an explicit `max_tokens` at or above the model's usable
  context limit is a 400 `context_length_exceeded`. The limit is the largest
  `context_token_limit` among the model's instances, so a request the largest
  instance could serve is never refused here. The exact check, prompt
  included, happens in the runner (see [Context limits](#context-limits)).
- **Images.** Image bytes do not ride the command. They are split into chunks
  and staged; once the master's `TaskCreated` names the instance, the API sends
  them on `VISION_MEDIA` to the ranks that need them (see [Media](./media.md)).
  An optional cache (`SKULK_TEXT_IMAGE_HASH_CACHE`, off by default) sends only
  hashes for images already sent.

The command is a `TextGeneration` on the `COMMANDS` topic. It carries the
request, `owner_node` (this API's node, so output can be addressed back to it)
and an optional `target_instance_id`.

### 4. The master picks an instance

The master turns the command into a `TaskCreated` event
(see [State and events](./state-and-events.md)). Which instance runs it comes
from `text_generation_instances` in `master/main.py`:

- An instance is skipped if any rank has no reported status yet, or has
  failed, is shutting down or has shut down.
- The rest are ranked: every rank ready first, then ordinary instances before
  the steward's resident instance, then the fewest text tasks pending or
  running, then instance ID for a stable order. A still-loading instance can
  take work only behind ready ones.
- A request that names an instance (`target_instance_id`) gets that instance
  or nothing; it never falls back to another copy.

If nothing is eligible, the master still emits a `TaskCreated` (already
`Failed`) and a `TaskFailed` with `instance_unavailable`, so the caller's
stream gets a terminal error tied to its own command.

The scoped route `POST /v1/instances/{instance_id}/chat/completions` adds a
check before dispatch: the body carries a non-empty `allowed_node_install_ids`,
and every rank of the instance must run on a machine whose stable
installation ID is in that list. A missing instance is a 404; a model or
installation mismatch is a 409. The response carries `X-Skulk-Instance-Id`.
The route grants no placement or fleet authority.

### 5. Into the runner

Each worker hands the task to its local rank's runner once every rank of the
instance is `Ready` or `Running` and every image chunk has arrived and been
verified; a llama.cpp RPC donor never receives inference work. The runner
acknowledges at once. All of that, and how output leaves a runner, is in
[Workers and runners](./workers-and-runners.md). Inside the runner the
request is rendered into a prompt, generated, and its output parsed into
answer text, reasoning text and tool calls. The parts of that which shape
what the client sees are below; engine internals are in
[Built-in engines](./engines.md).

### 6. Streaming back on the data plane

Output never goes through the master. The runner's supervisor on rank 0 (the
only rank that publishes) sends `DataChunk` frames on the `DATA` topic to the
API named in `owner_node`. Each command's stream is `started`, any number of
`chunk` frames, then exactly one terminal frame (`completed`, `failed` or
`cancelled`), each with a sequence number. On Zenoh, a remote command gets its
own bounded egress worker with a 30-minute idle lease renewed by each frame;
same-node output skips the network. See [Networking](./networking.md).

On the API, `_apply_data` receives every frame:

- **Ordering.** Gossipsub can reorder frames, so on gossipsub the API holds
  each command's frames in a small reorder buffer and releases them strictly
  by sequence. Zenoh delivers each publisher's frames in order, so on Zenoh the
  buffer is off and frames are dispatched as they arrive, with duplicates (a
  same-node loopback copy) dropped by sequence. `SKULK_DATA_REORDER_BUFFER`
  forces the buffer on or off.
- **Gaps.** A sequence that never arrives is treated as lost, not late. With
  the buffer on, a gap older than 5 seconds (checked every second) or a buffer
  past 512 frames fails the stream; with it off, any jump in sequence does. A
  failed stream gets an error chunk ("Data-plane transport failure") and the
  API sends `TaskCancelled` unless the task already finished, so the runner
  stops too. A caller never receives a silently incomplete answer.
- **Late frames.** A frame for a command whose stream already ended is
  dropped without keeping any state.

Each frame's payload goes to that command's queue. `_token_chunk_stream`
reads the queue and is the one stream every text format consumes. It passes
through observation taps (field telemetry, the
[performance envelope](#the-performance-envelope), and the extensions'
chat-summary tap) that watch but never change delivery, then reaches the
adapter's serializer.

For Chat Completions with `stream: true`, the SSE body is:

1. `: command_id <id>` right after an opening keep-alive, so a client can
   cancel during a long prefill before any token exists.
2. `: keep-alive` comments after every 10 seconds of silence
   (`with_sse_keepalive`; the Claude and Responses streams get them too).
3. `: prefill_progress {...}` comments while a long prompt is processed. They
   are comments so third-party clients ignore them.
4. `data:` chunks. Reasoning text arrives as `delta.reasoning_content`, answer
   text as `delta.content`, a tool call as one `delta.tool_calls` chunk with
   `finish_reason: "tool_calls"`.
5. The final chunk carries `usage`, followed by a `: generation_stats` comment
   with the runner's stats, stripped of which node and backend served it.
6. `data: [DONE]`.

Without `stream`, the API still answers with a streaming response containing
one JSON body. That keeps a client disconnect able to cancel the generation.

### 7. Ending, failing and cancelling

Every way a request can end produces a terminal chunk on its queue, so no
caller waits on its own timeout.

- **Normal end.** A chunk with a `finish_reason` ends the stream. Cleanup
  (`_finalize_command_stream`) sends `TaskFinished`, and the master answers
  with `TaskDeleted`.
- **The instance dies.** Each master planning pass emits `TaskFailed` for any
  pending or running request task whose instance is gone or being torn down,
  before the event that would remove the task (see
  [State and events](./state-and-events.md)). The API turns `TaskFailed` into
  an error chunk on that command's queue (`_terminate_command_stream`).
- **An operator deletes the instance.** Its tasks are marked `Cancelled`, and
  the API ends those streams with an error saying so.
- **The master changes.** A new session cannot carry the old one's tasks. On
  reset the API sends an error to every open stream and closes it
  (`_fail_open_command_streams_for_session_reset`) before replacing its queues.
- **Failure before the stream exists.** A text stream registers its queue
  only when the response body starts, so a fast `TaskFailed` (a named instance
  that vanished, say) can arrive first. The owning API buffers that error
  (`_pending_stream_failures`, newest 256 kept) and the stream delivers it the
  moment it registers.
- **A runner stops producing mid-stream.** After the first real token, a gap
  of 120 seconds with no output ends the stream with a "Stream stalled" error.
  Prefill progress does not count as output, so a long prefill never trips it.
  Time to first token is deliberately unbounded: a request may queue behind
  other generations.
- **The return path is broken.** See the next section.

How an error looks to the client depends on timing. A refusal before dispatch
is a real HTTP status. Once the body has started, the status is already 200,
so the error travels in the body: a streaming client gets an error object and
`[DONE]`; a non-streaming client gets an OpenAI-style error envelope as the
JSON body (`error_chunk_response`). A stream that ends with neither a finish
reason nor an error (a cancelled or timed-out task) is reported as an error
too, never as a truncated success.

**Cancellation.** A client disconnect cancels the async generator; the
stream's `finally` sends `TaskCancelled`. `POST /v1/cancel/{command_id}` does
the same for any locally open stream (text, image, video, embedding, speech,
transcription) and also closes its queue, so the caller's stream ends at once
rather than when the runner notices. It also cancels music, edit, separation
and video jobs, and a steward turn's advertised ID cancels the whole turn; an
unknown or finished command is a 404. Either way the master marks the task
`Cancelled`, the worker tells the runner, and the runner's supervisor deletes
the task (see [Workers and runners](./workers-and-runners.md)). A cancelled
stream deliberately does not send `TaskFinished`: if it did, the master could
delete the task before the worker saw it was cancelled, and the runner would
keep generating.

### 8. Checking the return path while waiting

On Zenoh, a node with no authenticated Zenoh peers cannot deliver remote
output, and a request routed through it would otherwise wait in silence.
While a text request waits for output, `_token_chunk_stream` wakes once a
second and asks `_required_text_data_path_error`:

- It looks only at this request's own path: the task's rank-0 producer and
  this API. Another shard, or an unrelated isolated node, cannot fail it.
- Same-node delivery needs no network, so it is never checked.
- Only fresh, positive evidence counts: a resource reading received within
  the node liveness timeout that says the node has zero Zenoh peers. Missing,
  stale or start-up readings never establish failure.
- Output already buffered is delivered before a new failure is concluded.

When the path is broken, the stream ends with `data_plane_unavailable` and a
remedy (check `GET /state` for `zenoh_isolated`, set `SKULK_ZENOH_CONNECT` and
`SKULK_ZENOH_LISTEN`). A running task is cancelled; one that already finished
gets `TaskFinished` instead, so the master's task bookkeeping is still cleaned
up. Polling neither adds a first-token deadline nor resets the 120-second idle
budget.

### Reasoning

Many models can think before they answer. Skulk resolves the client's controls
into two internal fields, `enable_thinking` and `reasoning_effort`
(`resolve_reasoning_params` in `shared/types/text_generation.py`), using the
model's capability profile:

- A model that cannot think ignores both controls.
- A model that always thinks (no toggle) keeps an explicit effort other than
  `none` and ignores on/off.
- `reasoning_effort: "none"` or `enable_thinking: false` turns thinking off.
- `enable_thinking: true` turns it on, at the requested effort or the model's
  default.
- An effort alone decides on or off by comparing it with the model's "off"
  effort.
- **A toggleable model asked nothing defaults to off.** Otherwise a template's
  own default could send the whole answer into hidden reasoning.

**Effort levels.** Some chat templates accept only part of the public scale
(`none`, `minimal`, `low`, `medium`, `high`, `xhigh`) and error on the rest;
Qwen 4 accepts `low`, `high` and `xhigh`. `accepted_reasoning_effort` maps a
request to the lowest accepted level at or above the one asked for, or the
highest accepted level when the request asks for more than the model has, so a
request never gets less reasoning than it asked for. The levels come from the
card (`reasoning.effort_levels`) or the family default. The served runners
repeat the mapping at their boundary and drop the effort when thinking is off,
because those templates also refuse an effort beside "off"
(`worker/runner/llm_inference/reasoning_controls.py`).

**How the engine hears it.** The MLX engine passes `enable_thinking` (and
`thinking`, for DeepSeek) and `reasoning_effort` as chat template variables.
Some families need a translation: Muse Glimmer steers its always-on reasoning
with a `reasoning_strength` template value; Nemotron needs a literal `/think`
or `/no_think` in the system turn; DeepSeek V3.2's own renderer switches to
chat mode only when thinking is explicitly off. The served engines receive the
same values as `chat_template_kwargs` and request fields.

**Earlier reasoning.** A client keeps earlier reasoning by sending it back in
the history (`reasoning_content` in Chat Completions, `thinking` blocks in
Claude, `thinking` in Ollama); `chat_template_messages` carries it to the
template, which decides whether to render it. A card can ask that earlier
turns keep their reasoning (`reasoning.preserve_in_history`; Qwen 4 does by
default). On llama-server that becomes `--reasoning-preserve` instead of the
default `--no-reasoning-preserve`.

**Reasoning in the output.** The runner's parsers mark reasoning text as
`is_thinking` on each `TokenChunk`, and each adapter puts it where its format
expects: `reasoning_content` in Chat Completions, a reasoning item in
Responses, `thinking` blocks in Claude, `thinking` in Ollama. Reasoning token
counts (`usage.completion_tokens_details.reasoning_tokens`) come from the
engine: MLX counts tokens between the thinking markers by token ID, starting
inside a thinking block when the prompt opened one; llama.cpp and llama-server
collect the thinking text and count it once with the model's tokenizer; vLLM
and engine packages pass on the engine's own report. Channel formats (gpt-oss
"harmony", Gemma 4, Muse Glimmer) are split into reasoning and answer by
family parsers so their control markers never reach the client.

### Tool calls

**`tool_choice` means the same on every engine.** The in-process engines
(MLX, llama.cpp) never see `tool_choice`; they render whatever tools they are
given. So the adapter applies it before dispatch (`resolve_tool_choice`):

| `tool_choice` | What Skulk does |
|---|---|
| `"none"` | Removes the tools, the only way to guarantee no call. |
| A named function | Narrows the tools to that one; a name not among them (or no tools at all) is a 400. |
| `"auto"`, `"required"`, other | Passed through. `"required"` is a best-effort instruction on the in-process engines, since forcing a call would need constrained decoding. |

The resolved value also reaches the served engines, which forward it to their
servers.

**Reading calls out of text.** Model families write calls differently, so the
in-process engines read them with a shared set of dialects
(`worker/runner/llm_inference/tool_text_parser.py`): a `<tool_call>` block
carrying Hermes JSON, Qwen3 XML or GLM `<arg_key>`/`<arg_value>` pairs, a
harmony `to=functions.NAME` channel, an ATEM `<atem:function_calls>` block, a
Gemma 4 `<|tool_call>` block, a Mistral `[TOOL_CALLS]` array, a Llama
`<|python_tag|>` call, or a bare call object opening the message.

- The llama.cpp runner uses that set for every call its own chat handlers did
  not already parse.
- The MLX engine wires a parser onto the tokenizer at load. Four of them
  delegate to the shared set: the generic `<tool_call>` dialect, the unmarked
  dialect, Gemma 4, and Mistral. The Mistral parser replaces the one the
  tokenizer supplies and falls back to it for the upstream call form. Any
  other parser a tokenizer supplies is used directly. gpt-oss and DeepSeek
  V3.2 parse calls from the token stream with their own parsers. Muse Glimmer
  has one streaming channel parser that owns reasoning, answer and tool
  channels together and hands tool channels to the shared ATEM reader.
- The served engines (llama-server and vLLM) let their servers parse and
  return structured `tool_calls`. llama-server runs with `--jinja`, so the
  GGUF's own template decides. vLLM needs the card to pin a parser
  (`runtime.vllm_tool_call_parser`); there is no family fallback, and a tool
  request to a card without one is refused with an error.
- llama.cpp and llama-server run a tool request unstreamed, so the caller gets
  one assembled call rather than fragile deltas; prose answers still stream.

**Rules every parser follows:**

- **A call must name an offered tool.** Models reach for built-ins the caller
  cannot run (Llama answers some questions with `print`; gpt-oss has `python`
  and `browser`). Such a block is delivered as content, not as a call. The
  gpt-oss, DeepSeek and Muse Glimmer parsers get the same filter applied after
  them (`reject_unoffered_tool_calls`).
- **An unmarked block that does not parse is content.** A message opening
  with `{` may simply be a JSON answer.
- **Arguments are re-typed to the tool's schema** (`coerce_tool_calls_to_schema`),
  so a number written as a string arrives as a number.
- **All calls in one message become one `ToolCallChunk`**, the terminal chunk,
  which is how parallel calls survive.
- **Reasoning chunks never enter the scan**, so a call the model only
  contemplated is not executed.
- **No tools offered means no calls and no leaked markup.** MLX still scans
  and delivers a recognized block as content with its markers stripped. The
  llama.cpp, llama-server, vLLM and engine-package runners stream such
  requests through a scaffolding scrub (`scaffolding_scrub.py`) that removes
  the cross-dialect markers, holding partial markers across chunk boundaries.

**Stop tokens.** Llama ends a tool turn with `<|eom_id|>` but declares only
its end-of-turn token. Skulk adds `<|eom_id|>` to the stop tokens of any model
whose vocabulary has it; without that the model writes past its own call into
the next turn.

The full dialect selection rules, the streaming marker scan and the
`ToolParser` properties are in the
[reference](../architecture-reference.md#in-process-tool-call-dialects).

### Log probabilities

| Engine | Per-token log probabilities |
|---|---|
| MLX | Yes, with top alternatives (a default count when only `logprobs` is set). |
| In-process llama.cpp | Only on a node started with `SKULK_LLAMA_CPP_LOGITS_ALL=1`. Otherwise the request fails with an error naming the switch. |
| llama-server, vLLM | No; the request fails with an error rather than returning empty log probabilities. |
| Engine packages | No; refused with a 400 before dispatch. |

The llama.cpp switch is off by default because llama.cpp then pre-allocates a
logits buffer of context length times vocabulary times 4 bytes, which at a
large context exhausts a node on load. When it is on, the serving context is
capped (`SKULK_LLAMA_CPP_LOGITS_ALL_N_CTX`, default 8,192 tokens) to bound that
buffer. A llama.cpp request with log probabilities skips the scaffolding
scrub, because rewriting a token's text would detach it from its probability.

### Context limits

Each instance has a usable context limit, `context_token_limit`, stamped at
placement: the smaller of the card's context length and what fits in memory
beside the weights (see [Placement and memory](./placement-and-memory.md)).

- The API refuses only an explicit `max_tokens` that cannot fit before any
  prompt token is counted (real HTTP 400, see the
  [chokepoint](#3-the-dispatch-chokepoint)).
- The MLX runner checks after tokenizing (`admit_max_tokens` in
  `worker/engines/mlx/generator/context_admission.py`), before prefill: a
  prompt that fills the limit, or a prompt plus explicit `max_tokens` over it,
  is refused; an omitted `max_tokens` is clamped to the room left, so the
  answer ends with `finish_reason: "length"`. Every rank tokenizes the same
  prompt and reaches the same verdict without consulting live memory, so the
  ranks of a multi-node model never disagree and deadlock.
- llama-server, vLLM and engine packages pass their server's own context
  refusal on, prefixed with the same marker.

A refusal from a runner carries the `context_length_exceeded:` prefix
(`CONTEXT_LENGTH_EXCEEDED_PREFIX`); the adapters map it to an
`invalid_request_error` with code 400 instead of a 500. Because it arrives
after the response started, the HTTP status is 200 and the 400 is in the body.

### Inside the MLX text runner

The MLX runner (`worker/runner/llm_inference/`) drives its own loop rather than
the shared dispatch loop, because it batches inside the engine. At load it
picks one of three generators (`runner.py`):

- **`BatchGenerator`** (the default) runs up to `SKULK_MAX_CONCURRENT_REQUESTS`
  generations together (8 by default). Each step, all ranks of a multi-node
  instance agree on which tasks to add and which to cancel through an
  all-gather (`mx_all_gather_tasks`), so every rank runs the same collectives
  in the same order.
- **`SequentialGenerator`** runs one generation at a time. It is forced for
  Gemma 4, for quantized KV cache backends, when the card declares
  speculative decoding, and by `SKULK_NO_BATCH`.
- **`DualModeGenerator`** serves cards with a `vision` section. Consecutive
  text-only requests batch together; an image-bearing request runs alone
  through the sequential path, because the batch primitive cannot carry a
  vision model's per-request image state. The two never overlap, and
  first-in-first-out mode boundaries stop either kind starving the other.

Vision models load through their family's native `mlx-vlm` implementation, so
image grids and multimodal positions are the family's own. If the processor
cannot load or an image cannot be preprocessed, the request fails: the runner
never silently answers as text-only and invites a made-up description.

**Speculative decoding.** A card can attach a drafter that proposes tokens the
model then verifies in one pass. The drafter sits behind a `Drafter` protocol
(`worker/engines/mlx/drafters/`): Qwen3.5 sidecar heads, DeepSeek projection
heads, or the Gemma 4 assistant model, which reads the target's KV cache. The
loop owns verification:

- Each round drafts up to the card's `mtp_max_depth` tokens from the pending
  "bonus" token, verifies them in one forward pass, keeps the longest matching
  prefix and takes the next bonus from the first mismatch.
- With temperature above 0, acceptance uses probability-ratio rejection
  sampling (Leviathan and Chen), which keeps the output distribution exact;
  depth is then 1.
- A rejection is undone with the model's own cache rollback where it has one,
  else a snapshot restore (hybrid recurrent caches), else trimming the KV
  cache.

Across machines, which rank drafts matters. On a **pipeline** placement only
the last rank (the decider) drafts and decides, and broadcasts its drafts and
each round's outcome, so every rank commits the same tokens even when
different chips compute slightly different logits. The last rank also holds
the layers an assistant drafter reads. On a **tensor** placement every rank
loads the drafter and drafts the same way, because drafting goes through the
sharded output layer, which every rank must join. Whether to speculate is
decided from the card and world size alone, so all ranks agree; see
[Workers and runners](./workers-and-runners.md#multi-node-execution).

### Family-specific behavior

Families differ in how a prompt is rendered, how reasoning is marked and how
tool calls are written. The card declares a family (or gives hints in its
`reasoning`, `tooling`, `runtime` and `vision` sections);
`resolve_model_capability_profile` (`shared/models/capabilities.py`) applies
family defaults keyed on the family or model ID, then lets explicit card
fields override them. The result, a `ResolvedCapabilityProfile`, names the
prompt renderer, output parser, tool-call format and thinking format, and the
engine dispatches on those fields, plus a few direct checks on the model class
(gpt-oss, DeepSeek V3.2) and on Gemma 4.

| Family | What is special |
|---|---|
| Qwen3, 3.5, 3.6 | Thinking with a `<think>` toggle by default, even on a card added from Hugging Face with no declared capabilities. A card that lists capabilities without `thinking` stays non-thinking. Coder variants are excluded. |
| Qwen 4 | Thinking toggle, accepted efforts `low`/`high`/`xhigh` (default `high`), earlier reasoning kept. Kept off in-process llama.cpp, whose bundled llama.cpp predates it. |
| Gemma 4 | Its own prompt renderer (the tokenizer's template when tools are present), channel-marked thinking, its own tool-call markup and stop token, sequential generation. |
| DeepSeek V3.2 | Its own DSML renderer and token-level parser. |
| gpt-oss | Harmony channels parsed at token level on MLX and from detokenized text on llama.cpp (`HarmonyTextParser`), `analysis` to reasoning, `final` to answer. |
| Muse Glimmer | Always-on channel reasoning steered by `reasoning_strength`, ATEM tool calls, one channel parser on MLX; kept off in-process llama.cpp. |
| Nemotron | `/think` or `/no_think` written into the system turn. |
| Llama | Unmarked tool dialect, closed by the end-of-message token (`eom_id`). |
| Mistral | `[TOOL_CALLS]` arrays; call IDs normalized to the nine alphanumeric characters its template requires. |

Where each family's code lives is in the
[reference](../architecture-reference.md#family-specific-code-locations).
How a family's layers are split across machines is in
[Workers and runners](./workers-and-runners.md#multi-node-execution).

### Embeddings

`POST /v1/embeddings` takes a string or a list of strings and returns one
vector per input, as floats or base64.

- The model's card must declare `TextEmbedding` (else 400) and the model must
  be placed (else 404). An empty input, or the `dimensions` option, is a 400:
  vectors come back at the model's native size.
- The API registers its queue before sending the `TextEmbedding` command, so
  an early failure cannot be missed. The master sends it to the instance with
  the fewest tasks of any kind.
- A GGUF embedding card runs on a dedicated llama-server started with
  `--embeddings`, which truncates inputs to the window; other embedding cards
  run on a transformers runner that applies the model's own pooling and
  normalization. See [Built-in engines](./engines.md).
- The answer is one `EmbeddingChunk`, returned as one JSON response with
  `usage.prompt_tokens`. A runner error is a real HTTP 500, since nothing has
  been sent yet. A disconnect cancels the task.

Extensions can embed without HTTP through `API.embed_texts`, which picks the
running embedding model with the lowest ID when none is named (so repeated
calls share one vector space) and returns `None` rather than raising when
nothing can serve.

### The performance envelope

The API keeps an observe-only record of how each model performs as load rises
(`api/performance_envelope.py`). The tap (`_tap_performance_envelope`) wraps
every text stream and, when a generation completes, records its time to first
token and decode rate in a bucket for the number of requests the instance was
serving when this one was admitted. Envelopes are keyed by hardware class,
model, engine and backend, and quantization. Reading them computes
percentiles, aggregate throughput and a "knee": the concurrency past which
throughput stops rising.

- The runners stamp their terminal stats with the serving node, backend, the
  in-flight count at admission and whether they batch. With that stamp the
  record is per instance and correct even with replicas and several API nodes.
- Without it (a request that errored before its stats, say) the tap falls
  back to this API's own view, which it uses only when exactly one instance
  serves the model and its hardware is fully known; otherwise it skips the
  record rather than guess.
- Cancelled generations are never recorded. Bounds: 512 envelopes, 256
  samples per bucket, concurrency buckets folded above 128.
- Nothing here changes behavior, and none of it enters `State`, the event log
  or telemetry. `GET /v1/diagnostics/performance-envelopes` shows this node's
  view; `/cluster` fans out to every reachable member. See
  [Diagnostics](./diagnostics.md).

## Where the code is

| Module (under `src/skulk/`) | What it does |
|---|---|
| `api/main.py` | Route registration; `chat_completions_route` and the other format handlers; `_resolve_and_validate_text_model`; `_send_text_generation_with_images` (the dispatch chokepoint); `_token_chunk_stream`; `_apply_data` and the reorder buffer; `_terminate_command_stream`, `cancel_command`, `cancel_local_command`; `_required_text_data_path_error`; `embeddings`; `_tap_performance_envelope` |
| `api/adapters/chat_completions.py` | Chat Completions request normalization, `resolve_tool_choice`, safe image fetch, SSE and JSON serializers, `error_chunk_response` |
| `api/adapters/responses.py`, `claude.py`, `ollama.py` | The other three formats, both directions |
| `api/keepalive.py` | SSE keep-alive comments |
| `api/performance_envelope.py` | The envelope registry and its summaries |
| `shared/types/text_generation.py` | `TextGenerationTaskParams`, `resolve_reasoning_params`, `accepted_reasoning_effort` |
| `shared/types/chunks.py` | `TokenChunk`, `ToolCallChunk`, `ErrorChunk`, `PrefillProgressChunk`, `EmbeddingChunk`, `DataChunk` |
| `shared/models/capabilities.py` | `ResolvedCapabilityProfile` and family defaults |
| `master/main.py` | `text_generation_instances`; `TextGeneration`, `TaskCancelled`, `TaskFinished` and `TextEmbedding` command handling; `orphaned_task_failure_events` |
| `engines/dialect.py` | `engine_package_refusal` |
| `worker/runner/llm_inference/runner.py`, `batch_generator.py` | The MLX text runner and its three generators |
| `worker/runner/llm_inference/model_output_parsers.py` | `apply_all_parsers`: reasoning splitting and the tool-call marker scan on MLX |
| `worker/runner/llm_inference/tool_parsers.py`, `tool_text_parser.py` | `ToolParser`, the shared dialect reader, the offered-tools filter, schema coercion |
| `worker/runner/llm_inference/scaffolding_scrub.py` | Marker scrub for requests without tools |
| `worker/runner/llm_inference/reasoning_controls.py` | Card-aware reasoning values for llama-server and vLLM |
| `worker/engines/mlx/utils_mlx.py` | Tokenizer loading, parser wiring, stop tokens, `apply_chat_template` |
| `worker/engines/mlx/generator/` | Generation loops, context admission, reasoning token counts, speculative sampling |
| `worker/engines/mlx/drafters/` | The `Drafter` protocol and the drafters |
| `worker/runner/generation_stats.py` | Usage objects from engine reports and thinking text |

## What it stores

| What | Where | Owner |
|---|---|---|
| The text task: command ID, owning API, chosen instance, status, request | `State.tasks` | Master, by events |
| Usable context per instance | `Instance.context_token_limit` in `State.instances` | Master, at placement |
| Command-to-task map | `Master.command_task_mapping` (memory) | Master |
| Per-command output queues | `API._text_generation_queues`, `_embedding_queues` (memory) | Owning API |
| Errors that arrived before their stream | `API._pending_stream_failures` (memory, newest 256) | Owning API |
| Reorder buffers and dedupe cursors | `API._chunk_reorder`, `_data_dedup_cursor` (memory, per command) | Owning API |
| Commands cancelled here | `API._cancelled_command_ids` (memory) | Owning API |
| Image hashes already sent (only with the hash cache on) | `API._sent_image_hashes` (memory) | API |
| Performance envelopes and in-flight counts | `API._performance_envelopes`, `_envelope_inflight` (memory, bounded) | API |
| Prompt prefix cache | In the runner (see [Built-in engines](./engines.md)) | Runner |

Nothing here is written to disk, and no tokens enter `State` or the event log.
A session reset replaces the per-command queues and the cancelled-command set;
reorder state for a command is dropped when its stream ends.

## How it connects

| Kind | Name | Use |
|---|---|---|
| Endpoint | `POST /v1/chat/completions` | Chat Completions; also routes `skulk/steward`, `native/...` and `capability/...` |
| Endpoint | `POST /v1/instances/{instance_id}/chat/completions` | Chat on one exact instance within allowed installations |
| Endpoint | `POST /v1/responses`, `POST /v1/messages` | Responses and Claude formats |
| Endpoint | `/ollama/api/chat`, `/ollama/api/generate`, `tags`, `show`, `ps`, `version` | Ollama format |
| Endpoint | `POST /bench/chat/completions` | Benchmark with stats and power usage |
| Endpoint | `POST /v1/embeddings` | Embeddings |
| Endpoint | `POST /v1/cancel/{command_id}` | Cancel a generation, job or steward turn |
| Endpoint | `POST /v1/tools/web_search`, `/open_url`, `/extract_page` | Generic tools clients can call inside their own tool loops |
| Endpoint | `GET /v1/diagnostics/performance-envelopes` (and `/cluster`) | Envelope views |
| Command | `TextGeneration`, `TextEmbedding`, `TaskCancelled`, `TaskFinished` | API to master on `COMMANDS` |
| Event | `TaskCreated`, `TaskStatusUpdated`, `TaskFailed`, `TaskDeleted` | Master to everyone on `GLOBAL_EVENTS` |
| Topic | `DATA` | `DataChunk` frames from rank 0 to the owning API |
| Topic | `VISION_MEDIA` | Image input for vision requests |

Related parts:

- [State and events](./state-and-events.md): how commands become ordered
  events, and how stranded tasks are failed before their instance disappears.
- [Placement and memory](./placement-and-memory.md): placing the model and
  sizing its context window.
- [Workers and runners](./workers-and-runners.md): task dispatch and
  acknowledgement, the shared dispatch loop, how output leaves a runner,
  multi-node execution.
- [Built-in engines](./engines.md) and [Add-on engines](./add-on-engines.md):
  what each engine does with a request.
- [Model catalog](./model-catalog.md): the cards and fields the capability
  profile reads.
- [Networking](./networking.md): the Zenoh data plane and its egress workers.
- [Media](./media.md): image input transport, and image, video and speech
  requests.
- [Steward](./steward.md) and [Native calls](./native-calls.md): the special
  model names.
- [Extensions](./extensions.md): chat middleware and the summary tap.
- [Diagnostics](./diagnostics.md): data-plane metrics, field telemetry and the
  envelope views.

The full endpoint list is in the [API guide](../api-guide.md) and the
[reference](../architecture-reference.md#inference).

## Rules it keeps

- **A request never places a model.** Placement uses real memory and may
  download gigabytes; doing it because a client asked for a name would let any
  caller reshape the cluster. An unplaced model is a 404.
- **Every format passes one chokepoint.** `_send_text_generation_with_images`
  is the only way text work leaves the API, so input a runner cannot render is
  refused once, for every format.
- **Refuse while a status code can still say so.** Anything knowable before
  dispatch (bad input, a dialect an engine package cannot carry, a `max_tokens`
  that cannot fit) is a real 4xx, because after the first byte the status is
  already 200.
- **Every stream ends with a terminal chunk, from one publisher.** Node death,
  instance deletion, master failover, a lost frame, a stall and a broken return
  path each produce an explicit error, so a caller never waits on its own
  timeout or receives a truncated answer as a success.
- **A named instance gets no fallback.** A caller that pins an instance has a
  reason; silently running elsewhere would break it.
- **Only positive, fresh evidence fails a request.** Missing or stale
  telemetry never ends a stream; an unrelated isolated node never vetoes one.
- **A cancelled stream does not report itself finished.** Otherwise the
  master could delete the task before the runner learned it was cancelled.
- **A tool call must name a tool the caller offered.** A caller cannot run a
  model's own built-ins, and a request with no tools gets no calls and no
  leaked markup.
- **A request never gets less reasoning than it asked for.** An effort a
  template does not accept is raised to the next accepted level, not lowered.
- **The card on the running instance is the truth for that request.** No
  inference waits on a catalog read, and every rank works from the same card.
- **Observers never change delivery.** Envelope, field telemetry and
  extension taps are guarded; a failure in one leaves the response untouched.

## Limits

- **Time to first token is unbounded.** A request may queue behind other
  generations or a slow prefill; only gaps after the first token are timed
  (120 seconds).
- **A failed request is not retried elsewhere.** If its instance dies, the
  caller gets an error and must retry.
- **Open requests do not survive a change of master.** They fail with a
  "cluster session changed" error.
- **`tool_choice` and log probabilities come only through Chat Completions.**
  The Claude, Responses and Ollama formats do not carry them.
- **Chat middleware rewrites only Chat Completions** (and realtime voice and
  steward turns). Claude, Responses and Ollama requests are observed by the
  summary tap but not transformed.
- **`tool_choice: "required"` is best effort** on MLX and llama.cpp.
- **Log probabilities** are MLX-only by default; llama.cpp needs a per-node
  switch, and llama-server, vLLM and engine packages refuse them.
- **The API's context check is loose by design.** It uses the largest instance
  limit for the model, even for a pinned request; the runner's check is exact.
- **Embeddings** do not stream and do not support `dimensions`.
- **The fallback envelope count is this API's only.** When a runner did not
  stamp its stats, concurrency is what this API node sent, not the instance's
  total.
- **Knobs worth knowing:** `SKULK_DATA_REORDER_BUFFER`,
  `SKULK_TEXT_IMAGE_HASH_CACHE`, `SKULK_MAX_CONCURRENT_REQUESTS`,
  `SKULK_NO_BATCH`, `SKULK_LLAMA_CPP_LOGITS_ALL`,
  `SKULK_LLAMA_CPP_LOGITS_ALL_N_CTX`, `SKULK_TRACE_THINKING_STREAM` (logs how
  reasoning text is routed). The full list is in the
  [reference](../architecture-reference.md#environment-variables).
