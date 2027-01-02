<!-- Copyright 2025 Foxlight Foundation -->

# Changelog

This project records release notes here and mirrors public-facing notes in
`website/docs/release-notes/`.

## [Unreleased]

- A model runs its own code only when that code is among its listed files. Before,
  a model added from Hugging Face could make Skulk fetch code from another
  repository while starting. Models that only mention code, such as DeepSeek
  V2 Lite, now load instead of stopping on a missing file.
- Models on a Mac stop at every end marker their publisher lists. Skulk read only
  one and knew the rest by model name, so some replies ended in a stray marker
  such as `<turn|>`, and GLM-4.7 was given the markers of a different model.
- Pictures work on a Mac with more catalog models, including LFM3-VL 2B and
  Qwen3.8 27B. The first picture downloaded the whole model a second time and
  then failed with "Vision preprocessing failed".
- More catalog models can be started from a saved Sovereign copy, such as Qwen3
  4B and 14B. Skulk refused them because their cards were marked as bringing
  their own code, although none of them has any, or because of how the card
  identifies its small files.
- Find in Sovereign answers much faster when the Library is on a slower computer.
  Each search checked the whole model list again.
- Tool calls from Nemotron Nano v2 on a Mac arrive as tool calls. They came back
  as text, so programs never ran them.
- A model is no longer offered on a machine whose memory is already promised to
  running models. On machines where the processor and graphics share memory, the
  launch was offered and then refused. A refused launch now says what did not
  fit.
- Opening the dashboard no longer flashes a red "Connection lost" bar while the
  first page loads. The bar still appears after three failed checks in a row.
- Deleting a conversation from the chat history asks first.
- Plugins come back by themselves after Skulk is updated onto another Python,
  such as moving a Linux machine from a source install to the package. The
  plugin service refused the update every five minutes, copying Skulk again
  each time, and a plugin that did return stopped at once.
- **Try again** on the Plugins page is no longer ignored while Skulk is retrying
  the update in the background.
- An open dashboard no longer downloads the whole model list about once a
  second. Each open tab used roughly 2 MB per second and kept Skulk busy.
- Find Models says it is loading, or that the list could not be loaded, instead
  of "No models match your search".
- On a phone, Chat opens on the conversation instead of the history panel.
- A stop word no longer leaks its first part into the reply on MLX models. With
  the stop word "dragonfruit" a reply could end in "dragon".
- Deleting a model from the Model Store asks first and shows its size.
- When the browser does not allow the microphone, the button in Chat says why.
  It was greyed out without a reason, which is what most people saw: browsers
  only allow it over HTTPS or on `localhost`.

## [2.6.1] - 2026-12-28

- Sovereign can check and save newer OpenFace archives, including large
  models and repositories with nested folders. File verification stays on.
- Find reuses checks for an unchanged catalog between searches.

## [2.6.0] - 2026-12-26

- A request can no longer shut Skulk down. Text cut in the middle of an emoji, or
  a very large whole number such as a `seed`, could not be written to the event
  log, and that ended Skulk on the main machine. Broken characters are now
  repaired; numbers beyond 64 bits and very deep nesting are refused.
- A request a model cannot serve no longer stops that model for everyone. This
  covers a picture request to a chat model and, on a Mac, messages the model's
  chat format does not accept, a negative `temperature` and a `min_p` above 1.
- On a Mac, a `seed` of -1, a very large `top_k` and `developer` messages work.
- Gemma 4 E2B and E4B on a Mac no longer show their thoughts and a stray
  `<channel|>` in the answer.
- Qwen FP8 models run with vLLM on NVIDIA GB10 machines such as the DGX Spark.
  They could not start there before.
- A model that keeps failing to load is given up after three failed loads in a
  row, with a reason. A large model that took minutes to fail was reloaded
  forever and only ever showed as loading.
- A reply no longer stops at 4,096 tokens when a request leaves out
  `max_tokens`. It can use the rest of the model's context window on MLX and
  llama.cpp server. Set `max_tokens` or `SKULK_MAX_OUTPUT_TOKENS` to keep a
  limit.
- llama.cpp server models reserve context as a reply grows. A reply that runs
  out of room ends with `finish_reason: "length"` instead of failing the other
  replies on that model.
- A machine no longer drops out of its cluster without warning when several
  elections happen within a few seconds. It kept looking healthy but ignored
  every model start, stop and download until Skulk was restarted there.
- A long prompt no longer crashes the llama.cpp server on Windows PCs with
  built-in Intel graphics. Windows reset the graphics driver partway through,
  the reply was lost and the model restarted.
- The built-in chat stays responsive during long replies with code, and says
  when a reply reached a limit, with a **Continue** button.
- **Stop** in the built-in chat keeps the answer received so far, and so does a
  reply that fails or stalls partway. Errors show the server's reason beside the
  answer and are no longer sent to the model with your next message.
- **Regenerate** in the built-in chat answers the same question again, with its
  images and documents, instead of asking it twice without them.
- Formulas in chat replies appear once instead of twice.
- Requests with tools stream their text and thinking from llama.cpp server and
  vLLM and can be cancelled mid-reply; each tool call still arrives whole. MLX
  reuses its own replies when a conversation continues.
- One registry card this release cannot read no longer empties the model
  catalog: that card is skipped with a warning and the rest load. A new catalog
  with no readable card keeps the last good one. The 16 MiB limit on recorded
  GGUF header size is gone, and header facts come from the registry's
  `v2/gguf-metadata.json` first.
- Base models without a chat template can chat with vLLM. They loaded and then
  refused every message. Skulk gives them a plain User/Assistant format.
- Models saved to a Sovereign Library from the catalog keep starting. They were
  refused once the signed proof saved with them expired, within days. Skulk
  still requires the exact card the catalog signs today.
- The Plugins page's action menu works in Safari and on iPhone, Refresh no
  longer blinks, and a refused Stop or Uninstall shows its reason.
- Deleting a model from the store also deletes the companion files only that
  model used.
- Models saved in Sovereign can be started from any computer in the cluster,
  Windows included: from the **From Sovereign** rows in the Model Store, or from
  **Use this model** in Sovereign. Skulk picks a compatible macOS, Windows or
  Linux node, which stages a verified, evictable copy from the Library. Nothing
  is downloaded again or added to the model store, and each copy you saved
  yourself needs your approval first.
- A model saved before Skulk knew how to run it, such as GLM-4.7-Flash, can be
  started once Skulk does, without saving it again. The saved copy is not
  changed. Skulk asks you to approve it once. New saves of the 4-bit MLX
  version of GLM-4.7-Flash are recognized from the start.
- Saved models whose publisher ships the weights twice, such as Mistral Small,
  can be started: Skulk loads the numbered parts and leaves the second set in
  the Library. Saved models in ordinary safetensors format can run with vLLM.
- Saving one of those models from Sovereign now keeps one complete set of
  weights, which roughly halves the download. Copies you already saved are not
  changed.
- Image models in GGUF format saved from the registry can be started from the
  Library too, including copies that carry a draft model file. They were saved
  but left out of the **From Sovereign** list.
- Text models in MLX format whose registry card lists every file can be started
  from the Library as well. Their small files are checked against the original
  Git object IDs before the model loads.
- The Sovereign Library can live on any macOS or Linux computer in the cluster,
  on an internal, external or network drive, instead of only on the Model
  Store's computer. Any node can choose it. Keeping an installed model and
  restoring a saved one work when the Model Store is on another computer. An
  existing Library stays where it is. Find can be searched before a Library
  exists.
- Failed Library jobs report their real reason instead of `worker_unavailable`.
- Sovereign's Find keeps the good OpenFace results when a listing on the same
  page cannot be used. One listing with no exact revision used to fail the whole
  search, including searches for flux, image and meta.
- Models saved from Sovereign's Find go to the folder selected in Sovereign
  Storage. If that drive is missing, the save stops instead of using the
  internal disk. A folder chosen with an earlier version may need to be chosen
  once more after its drive is reconnected.
- A leader change during a peer connection check no longer ends the node's
  process.
- Capabilities can serve and call each other over the cluster's encrypted
  Zenoh connections without an open HTTP port, and calls can carry a scoped
  caller context. Nodes can join as capability hosts only.
- The Mac app's bundled `mactop` is built for macOS 15, the oldest version the
  app supports. Earlier copies were built for macOS 26, so GPU, temperature and
  power readings could be missing on macOS 15.
- A Mac whose `mactop` crashes, hangs or cannot start still reports its memory,
  so models can still be placed on it. Only the GPU, temperature and power
  readings are lost.
- An idle node uses about 40 MB less memory, and the networking layer copies
  message data once instead of twice.

## [2.5.1] - 2026-12-19

- Skulk uses less memory and responds faster across the board. Measured by
  the changes' authors against 2.5.0:
  - A Mac (MLX) runner for Llama-3.2-1B uses 24 to 35% less resident memory,
    weights included (single node, two-node pipeline and two-node tensor), and
    a repeated prompt on Qwen3.5-9B starts answering in about 0.6 s instead of
    9 s.
  - Four requests at once deliver 18 to 45% more tokens per second on Macs
    and up to 56% more on an AMD Strix Halo, with the first token arriving up
    to 3.7 times sooner.
  - Models served through llama.cpp server, vLLM, audio.cpp music or ComfyUI
    video no longer run a separate Python wrapper process, saving 130 to
    230 MB per mounted model. Image and native MLX video engines keep their
    own process.
  - The main Skulk process uses up to 140 MB less on Linux GPU nodes, and the
    model catalog's memory no longer grows with the number of cards.
  - Cluster messages decode 5 to 47 times faster, and a two-Mac pipeline
    becomes ready about 3.4 times sooner.
- Mac (MLX) models with a quantized KV cache (`inference.kv_cache_bits`) now
  serve several requests at once instead of one after another, and more kinds
  of request start without stalling responses already streaming.
- New settings compress the context cache of served engines:
  `inference.llama_server_kv_cache_type` (`f16`, `q8_0` or `q4_0`) and
  `inference.vllm_kv_cache_dtype` (`auto` or an `fp8` type). `q8_0` roughly
  halves the cache's memory, so a model fits a longer context or more
  requests. Both default to today's behavior; a node's environment variable
  still overrides the cluster setting.
- If a served engine misbehaves inside the worker, setting
  `SKULK_INPROCESS_SERVED_RUNNERS=0` on that node restores the separate
  wrapper process.
- An operator who shares a public backup can review, approve and withdraw
  OpenFace offers from the same mirror, with a compatible Sovereign capability.
- Installed plugins keep their settings when an upgrade makes an unchanged
  setting optional.
- Stopping a music model no longer returns before its audio.cpp server has
  actually exited, so the GPU memory is free when the next model loads.
- The Mac and Windows apps and the Linux packages can report the Skulk commit
  they were built from. They used to show "unknown", so nodes running the same
  version from different builds could not be told apart. A packaged build now
  records its commit in a `BUILD_COMMIT` file inside the installed package,
  and Skulk reads it when there is no source checkout.
- A Mac's first start no longer waits for the llama.cpp Metal engine to
  download. That engine runs only GGUF embedding models (MLX runs chat), but
  startup fetched it before the dashboard came up, so the Mac app showed
  "Starting" for minutes on a slow connection. It now downloads in the
  background after startup, and embedding models become available once it
  is in place. Linux nodes, where llama.cpp is the main chat engine, still
  install it before startup.
- A machine whose settings were never configured no longer wipes the settings
  of the machines it joins. When a freshly installed Skulk became master, every
  configured machine that joined replaced its own settings with the new
  machine's near-empty ones: the Steward switched off, engine and logging
  settings were lost, and every machine pointed at the new machine's empty
  model store. Settings nobody has saved now stay with first-start machines: a
  configured machine keeps its settings and sends them to the cluster, so the
  new machine adopts them. Brand-new clusters still settle on one model store.
- The dashboard's model list refreshes when a download starts, finishes or
  fails, even when a script, the API or another dashboard started it. The
  download indicator at the top of the page already showed such downloads,
  but the list only refreshed after the page's own actions.
- Hovering over the dashboard's download indicator lists each model being
  downloaded with its percent complete.
- A running model's card in the dashboard shows a small spinner while its
  engine installs, connects, warms up or stops. An engine download, such as
  the AMD libraries an engine fetches on first use, no longer looks frozen.
- On an open or shared network, any Skulk on the same network can join a
  cluster that uses the default cluster name. The cluster communication guide
  now explains how to keep other machines out with a private cluster name.
- Voice input in the dashboard works on Macs without Homebrew's ffmpeg. A
  browser records MP4 (Safari) or WebM (Chrome), and MLX speech-to-text models
  decode those with ffmpeg. Skulk ships its own ffmpeg but prepared it only for
  speech output, so transcription failed with "ffmpeg not found" on most Macs.
  Transcription and reference-voice uploads now use the bundled one too.
- A model downloaded straight from Hugging Face, because the model store could
  not be reached, now loads even when its files are laid out in a way Skulk's
  usual checks do not recognize. FLUX image models were the known case: they
  downloaded completely but never counted as present, so they never loaded.
  Skulk now trusts the list of files it records once such a download finishes.
- A second Skulk install under another account on the model store's machine
  no longer fails to start. Both installs share the machine's name, so the
  second one took itself for the store host, tried to open a store folder its
  account cannot read, and restarted over and over. It now logs why and runs
  as an ordinary client of the store the first install hosts.
- Placement previews and running model cards use the engine Skulk selected.
  TensorFold, Strata and newly installed engines no longer appear as MLX.
  A running instance with no reported engine is labeled accordingly.
- On supported Macs, Skulk can reserve the memory a verified engine package
  needs for loading and serving while reading part of the model from disk.
  Other configurations keep the full weight estimate.
- These memory reservations also work with management-only nodes and engines
  that report their estimates through version 2 of the engine protocol.
- The model store and the data connection advertise an address the other
  machines can reach. A store machine with a second private address that is
  not on the home network (a statically addressed Thunderbolt link or a VPN)
  could advertise that address instead, so the other machines downloaded
  every model directly from Hugging Face and the dashboard's store view stayed
  empty. Skulk now ranks VPN tunnels, Thunderbolt and point-to-point links
  after ordinary network interfaces (any private address still beats a public
  one) and prefers the address its default route uses. A Thunderbolt or
  point-to-point address an earlier release picked and saved is replaced
  automatically. A saved VPN address is kept, since a cross-site cluster may
  use one on purpose; if an earlier release picked one by mistake, set the
  store machine's home-network address under Settings, Model Store, HTTP host.
- A Mac installed without `mactop` reported psutil's available memory, which
  counts memory the GPU cannot wire, while its load check used the
  GPU-wireable figure. The cluster could place a model on it that the node
  then refused to load (seen with gpt-oss-20b on a 24 GB Mac). Such a Mac now
  reports the GPU-wireable figure too, read from `vm_stat`, and keeps the
  psutil figure only when that read fails.

## [2.5.0] - 2026-12-14

- The model registry's trust root moved to root version 2, whose root key is
  held offline; version 1's key was kept on the registry server. Skulk now
  starts every catalog refresh from version 2, so a stolen copy of the retired
  key cannot vouch for a forged successor on a new install. Earlier releases
  follow the chain to version 2 by themselves. Preservation proofs stay
  anchored at version 1, so kits move between this release and earlier ones in
  both directions, and a proof that carries a version 2 other than the real one
  is refused.
- Installed capabilities no longer stop when a date passes. Skulk re-checks a
  running capability every 30 seconds, and until now that check included the
  expiry dates on the store's publisher trust and on the capability's own
  release: once either passed, the capability shut down and could not start
  again, and the dashboard blamed a build mismatch. Dates now apply when a
  release is reviewed, downloaded, installed, updated or rolled back to. An
  installed release keeps running, restarting and re-enabling after them, the
  way installed engines already did; a revoked publisher or release still stops
  it. The dashboard's message for a release that fails verification now names
  the real causes.
- A web page can no longer make a node act on its behalf. The API listens on
  the LAN, and CORS only kept other sites from reading its answers: a page in
  a browser on the same network could still restart a node, stop models or
  delete downloads by submitting a request, or reach every route after
  rebinding its own hostname to the node's address. Requests that change
  something, and realtime WebSockets, now need a browser origin the node
  trusts: a private-network address, its own hostname or MagicDNS name, a
  loopback page on the same machine, or an origin listed in
  `SKULK_CORS_ALLOWED_ORIGINS`. The dashboard, the CLI, SDKs, other nodes and
  the phone app are unaffected. A browser UI served from another domain needs
  its origin in that list, as it already did to read responses.
- Security updates: a connected peer can no longer grow a node's gossipsub
  backoff state without bound by sending PRUNE for topics the node never
  joined (a backport of libp2p-gossipsub 0.50.1's fix; bindings 0.2.15).
  Patched releases of tokio, h2, quinn, rustls, rustls-webpki, snow,
  serde_json, url and rustix;
  Pillow 13 for image parsing; current certificate roots (certifi); filelock,
  setuptools and uv; KaTeX 0.18 in the dashboard; and patched dashboard and
  docs-site tooling. Every node rebuilds its networking library on update.
- Security: python-tuf moves to 7.0.1 (GHSA-qp9x-wp8f-qgjj). python-tuf 6
  matched TUF delegation path patterns without regard to letter case on
  Windows. Skulk's model registry, capability store and engine trust clients
  already pass their embedded root explicitly, so behavior is unchanged. The
  preservation core moves from 0.38.0 to 0.41.0 to allow python-tuf 7.
- Large transfers between nodes no longer arrive up to 2.5 seconds late. The
  end of a large message on the data plane (a speech or image upload, a
  generated image, a finished video or music file) could stay in the sending
  node's TLS buffer until that connection's next keep-alive. It showed on the
  first large transfers over a new connection. Nothing was lost. The cause is in Zenoh's TLS link, which
  returned from a write without flushing; Skulk now carries Zenoh's own fix
  for it, which no Zenoh release contains yet. Every node rebuilds its
  networking library on update, and Windows nodes get a new signed wheel
  (bindings 0.2.14).
- Launching a model again after its download failed now tries the download
  again. Before, a node kept the failure in memory and replayed it at once on
  every later launch of that model, so the launch kept failing with "A node
  could not stage the model" after the cause was gone (a full disk that had
  been freed, a missing Hugging Face token that had been added, a network
  outage that had ended), until the node was restarted. Each new launch now
  makes one fresh attempt.
- A Linux PC with an AMD processor's integrated graphics and an NVIDIA card
  can run GPU models without any setting. Before, the node reported the
  integrated chip (about half a gigabyte) as its GPU, so every GPU model was
  refused for lack of GPU memory unless `SKULK_GPU_TELEMETRY_VENDOR=nvidia`
  was set. The node now reports the NVIDIA card. Machines with only an AMD
  GPU or only an NVIDIA GPU are unchanged.
- Speech models can run on Linux and Windows nodes with an AMD, Intel or NVIDIA
  GPU, or with only a CPU, through a new engine, `audio_cpp_speech`. Before,
  text to speech and transcription ran only on Macs. The node starts a local
  audio.cpp server for the model; the speech, transcription and realtime APIs
  are unchanged. The engine is a separate package from the audio.cpp music
  engine and leaves it untouched. A node downloads the engine with the first
  speech model placed on it: for the CPU on Linux (`x86_64`, `ARM64`) and
  Windows (`x86_64`), for AMD and Intel GPUs through Vulkan on Linux and
  Windows (`x86_64`), and for NVIDIA GPUs through CUDA: GB10 on Linux `ARM64`,
  and on Linux and Windows `x86_64` the RTX 20, 30, 40 and 50 series and their
  workstation and data-center relatives (compute capability 7.5, 8.0, 8.6, 8.9
  or 12.0). An NVIDIA GPU of another generation serves speech on the CPU. An
  operator can also point `SKULK_AUDIO_CPP_SPEECH_BIN` (or the `_VULKAN_BIN` /
  `_CUDA_BIN` form) at a server built from audio.cpp v0.9.7. Translation is not
  available on this engine. A speech request with `temperature` 0 decodes
  greedily, as it does on Macs, instead of being refused.
- Linux and Windows installs now include `imageio-ffmpeg`, which the new speech
  engine uses to convert audio when the node has no `ffmpeg` of its own.
- On an NVIDIA GB10, placement now lets models use the machine's memory less
  16 GB for the system, instead of 75% of it. The 75% rule comes from Apple's
  GPU limit and held back about 30 GiB on a 128 GB GB10, where the system and
  Skulk use about 8 GiB. Comfy video placements now reserve a card's
  `runtime.video_memory_budget_bytes` the way MLX video already did: a Comfy
  LTX render at 20 seconds and 1080p measured about 60 GiB, more than its
  weights alone.

- A model can be launched as soon as the model store has finished updating
  it. Before, a launch in the seconds after the store took a newer signed
  card for a model still named the older card: every node that tried to
  fetch the model was refused by the store, the launch failed with "A node
  could not stage the model", and the automatic retry failed the same way.
  A launch now reads the store before it picks the model's card, and the
  master reads it once more before it refuses a card that differs from its
  own. When a node is refused by the store while fetching a model, its log
  and the recorded failure now carry the store's reason and not only
  "HTTP 409".

- Every part of Skulk now has its own architecture page, linked from the
  system map. The steward's documentation search now reads those pages too,
  so it keeps its knowledge of the system as the long narrative page shrinks.
  Exact music placement no longer tells the caller a "signed support claim"
  is missing: no such claim is checked, and the message now asks for a ready
  audio.cpp build for the requested lane.

- The per-node `--offline` flag and the `SKULK_OFFLINE` environment variable
  no longer do anything. They were set on one node at a time in a system that
  works as a cluster, and the cluster did not honor them everywhere (the model
  store and some engine downloads ignored them), so they promised more than
  they kept. Both are still accepted for now, so an existing launch
  configuration keeps starting, and the node logs a warning at startup when
  either is set; they will be removed in a later release. A node without
  internet access now behaves like any other: downloads and registry refreshes
  fail, and installed and cached models keep working. A setting that keeps the
  whole cluster off the internet is planned. Phone pairing no longer reports
  `offline` as a reason a node cannot register with the relay.

- A Linux GPU node's startup can no longer be held indefinitely by the
  llama.cpp binding's self-heal rebuild. The rebuild is watched for progress:
  an early attempt that is still downloading slowly after two minutes is
  started over (a fresh connection is usually fast), an attempt that makes no
  progress for five minutes is stopped, and all attempts together get 45
  minutes (`SKULK_LLAMA_WHEEL_REBUILD_MAX_SECONDS`). A healthy rebuild is
  unaffected. A stopped one leaves the node without the in-process GGUF
  engine until its next start, when it is tried again.

- Clearing a node's staging (`POST /store/purge-staging`) no longer
  deletes the model store's copies. A node can point its staging folder at the
  store to load models straight from it, on the store host or through a shared
  volume; clearing staging there removed every model folder in the store. The
  purge now keeps any folder that is the store, lies inside it, or holds its
  `registry.json` index, and logs that it kept it. Ordinary staging and the
  node's own models folder are cleared as before. Staging eviction follows the
  same rule: it used to protect the store only on the store host, so a node
  whose staging folder was a shared store mount could evict the store's copies
  when it made room. Such a node now evicts nothing there; a download that
  needs the space fails before writing instead.

- A Mac run as a service no longer tries to rebuild the llama.cpp Python
  binding at every start. The rebuild compiles with CUDA or Vulkan, so it
  failed on a Mac each time, and a stalled download inside it could hold the
  node's startup for many minutes. Linux nodes keep the check.

- The chat header shows the context window the loaded model serves. It used to
  show the model card's maximum, which for Qwen 4 read "1024K ctx" while the
  loaded instance served 32K.

- MLX image generation works with Pillow 13. mflux 0.22.0 imported a
  private Pillow module that Pillow 13 no longer provides on Python 3.13, so
  every MLX image runner failed at start (and the worker reported it as a
  memory crash). Macs now use mflux 0.24.0. The full Mac stack is listed
  under **Changed** below.

- The dashboard chat follows each model's own reasoning controls. A model
  that accepts only part of the effort scale (Qwen 4: low, high and max)
  gets an effort picker beside the Thinking button, and the chosen level is
  sent with each message. For a model trained to see its earlier reasoning
  (Qwen 4), the chat now sends that reasoning back on later turns; before, it
  was dropped. Other models keep the plain on and off toggle and are sent no
  earlier reasoning.

- Qwen 4 needs about a third less memory on the `llama_server` engine. A third
  of its file is one lookup table that llama.cpp can read from disk as it is
  needed, and llama.cpp's default keeps it in memory on GPU backends. A card
  can now name such weights (`runtime.served_lazy_weight_bytes`); Skulk starts
  the server with `--lazy-mode on` and no longer counts them as resident.
  Measured on a 64 GB AMD machine: 21.2 GB taken at load against 31.9 GB, at
  48.1 against 48.6 tokens per second over a seven-minute session. Cards
  without the field are unchanged.

- The managed llama.cpp served engine advances from b11669 to b12977, the
  build behind upstream's stable release v1.1.1. This covers the CUDA and
  Vulkan wheels (0.12977.0), the verified Linux, macOS and Windows archives
  and the prebaked CUDA pod image. The new build reads GGUF files of newer
  model architectures (among them Qwen4-35B-A3B, DeepSeek V4.1 Flash, Mistral
  Large 4, MiniMax-M3.1 and LFM3) and FP8 and FP4 tensors, and carries
  upstream's server security fixes. `ggml-rpc-server` advances with
  `llama-server`, so every machine in a multi-node GGUF pool must upgrade
  together. On Windows ARM64 the CUDA build now uses the CUDA 13.5 runtime.

- Prepare Skulk for Qwen 4 (`Qwen/Qwen4-35B-A3B`) on the `llama_server`
  engine. Three things changed. Requests map onto the efforts the model's chat
  template accepts (`low`, `high`, `xhigh`): `minimal` is served as `low` and
  `medium` as `high`, where the server used to answer those with an error.
  Earlier turns keep their thinking in the prompt for this model, as it was
  trained; every other model still has it left out. Memory admission knows the
  model's cache layout (25.6 KB per token of context and 66 MB per slot) in
  place of the generic estimate.
  Cards can declare the first two for any model with `reasoning.effort_levels`
  and `reasoning.preserve_in_history`. A card may also count MTP layers that
  ship as a separate draft file, as Qwen 4's head does. The model itself needs
  llama.cpp b12977 or later and a card from the registry.

- Count the thinking of a Gemma 4 tool call on `llama_server`. Gemma 4 is
  served without the server's own reasoning split, so its thinking is inside
  `content`, beside a tool call as much as in a prose answer. The tools path
  counted it only for a prose answer, and a tool call reported 0
  `reasoning_tokens`.

- Report thinking tokens on the llama.cpp and vLLM engines.
  `usage.completion_tokens_details.reasoning_tokens` was always 0 on
  `llama_server`, `llama_cpp` and `vllm`, for streamed replies, replies to a
  request with tools, and tool calls. llama.cpp reports no thinking count, so
  Skulk now counts the reply's thinking text with the model's own tokenizer
  when the reply ends. vLLM reports the count itself, with the number of
  prompt tokens it reused, and Skulk now passes both on instead of rebuilding
  usage without them.

- Count thinking tokens on the built-in MLX engine when the prompt opens the
  thinking block. A reasoning template can end the prompt with the opening
  marker, so the model never emits it; the count waited for that marker and
  `usage.completion_tokens_details.reasoning_tokens` was 0 for a reply that
  was all reasoning. The count now starts in the state the prompt left, on
  the single-request, batched and native-vision paths, and recognizes the
  markers by token ID: the streamed text of a closing marker can arrive
  joined to a space the detokenizer held back, which a text comparison
  missed.

- Start an answer at its text on the built-in MLX engine. A model writes blank
  lines between the end of its thinking and its answer, and the MLX engine
  passed them on, so `content` began with `\n\n` after a thinking block. The
  visible text that follows a closed thinking block now starts at its first
  character that is not whitespace, as it does on the llama.cpp engines.
  Whitespace inside the answer, thinking text, and replies without a thinking
  block are unchanged.

- Bring a model back when the one machine it ran on restarts. Restart recovery
  only ran when the whole cluster started cold. When a single machine of a
  running cluster restarted, it came back under a new node ID after the master
  had removed its models, and nothing placed them again; only the steward
  returned. The master now keeps each model it removes because a machine went
  away and places it on that machine again when the machine is back within
  ten minutes. It does this once, does not move the model to another machine,
  and skips a model someone placed again in the meantime. The **Bring models
  back after a restart** setting turns this off too. `/state` gains
  `departedPlacements`, and each instance gains `hostInstallIds`.

- Answer a launch that named its engines with the engine the master placed it
  on. The answer's `engine_pick` came from the answering node's own plan, and
  the master, which decides, can differ: an order for one machine's engine was
  answered "used" while the model started on another machine's engine. Such a
  launch now waits up to five seconds for the master's placement, and
  `engine_pick.basis` says whether the answer is the placement, the node's
  plan, or a refusal.

- Launch a model the cluster's store holds with the store's card on every
  node. After the registry published a card again, a node with no copy of the
  model used the new card while the store host kept the one the model was
  installed with, and the master refused every launch sent through a node that
  disagreed with it ("Quick placement failed current admission checks").
  A node's staged copy of another generation no longer keeps its own card
  active either. The store also no longer goes back to an older card when a
  launch made just after an update still names it.

- Never send a task to a runner a second time after that runner failed it.
  A request that failed at once on a node other than the master could be
  dispatched again before its failure reached the cluster state; the runner
  dropped the repeat unanswered and that node's worker stopped planning until
  it was restarted. A repeated task is now also acknowledged.

- End an already-assigned remote text request with an actionable error when
  fresh telemetry proves its required output path is isolated. Cancel active
  work and release request state without limiting healthy time to first token.

- Close packaged engines and their child processes even when unload is
  interrupted; allow the supported control, unload and process-group cleanup
  deadlines before escalating runner shutdown.

- Admit the issued native7 inference/discovery cohort while retaining older signed closures; installed probes check each version's exact profile inventory, and scoped discovery omits unenrolled runtime generations while preserving other exact-granted destinations.

### SDK 1 candidate composition

- Keep delegated-inference gateway identity private on POSIX and Windows through
  the shared protected-file implementation. Preserve one stable key across
  concurrent first use and refuse unsafe existing keys without rotating them.
- Admit the stable native kernel `0.7.0` with its exact published receipt and
  discovery profile. Preserve every earlier signed cohort and include the new
  receipt in frozen packaging. Requires the matching SDK1 and owner runtime.
- Add protected invocation-scoped directory queries under the original caller's
  narrowed permissions. Keep observation separate from execution authority,
  recheck policy at delivery, and preserve cancellation and independent metadata
  progress when root and stream lanes are full. Requires a matching owner/SDK.
- Adopt the issued native author runtime 0.7.0rc5 with its exact binary and
  source receipts. Retain the 0.7.0rc3 and 0.7.0rc4 signed closures, refuse
  crossed source/binary claims, and include every receipt in frozen packaging.
- Forward delegated server, client and bidirectional streams through the
  protected owner/Core bridge under the original caller's current authority.
  Preserve binary packets, narrow optional target ceilings, and retain call
  ownership through cancellation and remote cleanup. Requires the matching
  owner candidate; issued native contract and signature bytes are unchanged.
- Advance the coordinated networking bindings to 0.2.11 so upgrades include
  both the accepted discovery fixes and interpreter-exit cleanup.
### Two nodes on one machine

- A node started with `SKULK_HOME` now stages models in a `staging` folder inside that home
  when its settings name no staging folder. Before, it staged into `~/.skulk/staging` whatever
  `SKULK_HOME` said, so a second node on a machine shared the first node's staged models: a
  fresh second node's own model store imported every one of them, and either node's cleanup
  could delete the other's copies. Nothing changes for a node started without `SKULK_HOME`
  (its default stays `~/.skulk/staging` on macOS and Linux), and a `node_cache_path` written
  in `skulk.yaml` is used as written.
- A store host no longer writes a staging folder nobody chose into every node's `skulk.yaml`
  when it shares its settings, so each node keeps its own default. A node override that names
  only some staging settings is now shared as written and goes on inheriting the rest from
  the base section; before, one broadcast filled in every default and the override stopped
  inheriting. A staging folder a person wrote is still shared as written.

### Add-on engines

- Cancel silent engine-package streams through the independent control path;
  retire an adapter that cannot confirm cancellation before reusing its slot.
  Settle remaining work after an interrupted HTTP stream, and report incomplete
  responses as failures instead of successful answers.

- A machine can now run a model on an engine that is not part of Skulk. An add-on engine is
  published separately, signed by its publisher, and installed by the machine itself the first
  time a model placed there needs it. The launch preview says when an engine will be installed
  and how much there is to download. Add-on engines serve text generation on one machine.
- An add-on engine runs a model when the model's card names it, or when the Foxlight model
  registry lists it for the model. The model behind Talk to Skulk (the steward) is never
  placed on an add-on engine, because add-on engines do not carry tool calls.
- Skulk chooses among the engines that can run a model by the order a person set for the
  model, then the order on the model's card, then a built-in order that puts add-on engines
  last. An order only ranks; it never makes a model impossible to launch.
- When an add-on engine refuses to load a model, Skulk places the model again on the next
  engine that can run it, on the same machine when it has one. An engine that says it cannot
  run the model at all is not given that model again until the machine restarts or the engine
  is replaced.
- The publisher of an add-on engine build can say that the build drafts. Skulk then loads
  models on it with drafting on, so a model that ships with a draft head uses it.
- An add-on engine build declares what it supports. A Protocol 1 build serves text and
  answers one request at a time. A Protocol 2 build can also declare tool calls, images and
  per-token log probabilities, and can answer several requests at once (up to its declared
  limit, at most 256). Further requests wait their turn, and a request whose caller has gone
  while it waited is no longer generated.
- A request goes to an add-on engine instance only when its build supports what the request
  asks for. When every running instance of the model is on an add-on engine that cannot
  carry the request (tools, an image, or per-token log probabilities), it is refused with a
  400 and a message that says what to leave out. Built-in engines keep their own checks.
- The usage figures of a reply from an add-on engine are the engine's own: how many of the
  reply's tokens were thinking, and how many prompt tokens it reused from the reply before.
- **Settings** has a new **Add-on engines** section: **Use add-on engines** (on by default),
  **Install test builds** (off by default), and **Engines on your machines**, where you can
  switch a machine to another build it already has or remove one. `skulk engines` does the
  same from a terminal, and `skulk doctor` reports an add-on engine a machine cannot use.
- A cluster that uses no add-on engine behaves as before. See
  [Add-on engines](website/docs/add-on-engines.md).

### Windows nodes

- **Skulk for Windows**, a signed per-user installer (`.msi`) for Windows 11
  (`x86_64`). It installs under `%LOCALAPPDATA%\Programs\Skulk` without
  administrator rights, and every executable and native library in it is
  Authenticode-signed by FoxlightAI Inc. Skulk runs as a notification-area app with
  **Start Skulk**, **Open Dashboard**, **Check for Updates**, **Cluster
  Settings** and an optional **Start Skulk When I Sign In**, and needs no Git,
  Python, Node.js or compiler. See [Install Skulk](website/docs/install.md#windows).
- A Windows 11 (`x86_64`) PC can join a cluster as a full inference node, or as a management
  node with `--no-worker` or `SKULK_NODE_PARTICIPATION=management`. A full node serves GGUF
  text, vision and embedding models through the pinned `llama-server` build (CUDA on NVIDIA
  GPUs, Vulkan on AMD and Intel GPUs, or CPU). When a media model is placed on it, it fetches
  and verifies the pinned `win_amd64` engine package: `audio.cpp` 0.9.7 for speech,
  `audio.cpp`, ACE-Step and Demucs for music and stem separation, `stable-diffusion.cpp`
  (Vulkan or CUDA) for images, and ComfyUI for LTX video on NVIDIA GPUs. Every engine server
  is bound to a kill-on-close Windows Job Object, so none outlives its runner. MLX and vLLM
  models stay on macOS and Linux nodes.
- A Windows node serves the dashboard and the API and takes part in master election like any
  other node. It runs its own plugin service, which installs capabilities published for
  `windows-x86_64`. Local preservation byte jobs still need a macOS or
  Linux model-store host. Ctrl-Break requests the same orderly shutdown that SIGTERM does on
  macOS and Linux. There is no machine-wide Windows service.
- No compiler is needed: the Rust networking bindings install as a published, signed wheel
  (CPython 3.13). See [Windows nodes](website/docs/windows-nodes.md).
- Installs on macOS and Linux resolve the same packages as before, with one exception: the
  `foxlight-model-preservation` pin moves from 0.29.0 to 0.38.0 on every platform, because
  0.38.0 is the first release that imports on Windows.
- The Windows bindings wheel workflow no longer rebuilds when it publishes. It promotes the
  wheel of an earlier tested run, after checking that the Rust sources are unchanged and
  that the wheel has the expected SHA-256.

### Management nodes and the master role

- A management node (started with `--no-worker`, or declaring
  `SKULK_NODE_PARTICIPATION=management`) is now a last-resort master candidate. It loses the
  master election to any inference node and becomes master only when the cluster has no
  inference node. A newly elected master's `skulk.yaml` replaces every follower's, including
  the model-store host, so before this a freshly installed management machine could win an
  election on node ID alone and repoint the whole cluster's model store at itself. Among
  management nodes the election works as it does among inference nodes: a master that has
  already won against another node keeps the role when a further one joins, and two nodes
  that each started alone are still decided by commands seen and then node ID.
  `--force-master` still makes any node the master.

### Clean shutdown

- A node no longer prints a Rust panic (`The Python interpreter is not initialized`) when it
  shuts down. The networking layer's background threads could try to log, or to hand a result
  back to Python, after the interpreter had already exited; this happened in roughly half of
  clean shutdowns of a connected node with verbose logging. The exit code was already 0 and
  nothing was lost, so this removes noise from logs and crash reporters, not a failure.

### Engine builds

- Fix the CUDA image build, which had started failing: `llama-server` is now built without
  llama.cpp's built-in chat page. Skulk never served that page, and fetching it at build time
  made the image and the engine wheels depend on whatever upstream published that day.

### Peer discovery

- The coordinated networking build includes the one-minute discovery query,
  subscription reannouncement and bounded telemetry diagnostics together.
  The bindings version advances so normal upgrades rebuild the combined fixes.

- Nodes on the same network find each other more reliably. Each node now repeats its
  discovery query every minute instead of every 25 minutes, so a lost multicast packet
  (common over Wi-Fi) delays discovery by a minute or two instead of leaving two nodes
  unaware of each other for up to 25 minutes. Explicit `--bootstrap-peers` are unchanged.

### Capability store install links

- Open a capability's review from a store install link: `/plugins?install=<bundle>&version=<version>`
  (opened by Skulk Desktop from `skulk://install`) and links pasted into **Browse** resolve the
  bundle against the host's own verified catalog and show the ordinary review, or explain why
  not (already installed, unfinished, not built for this host, not listed). The link carries
  only the two identifiers; nothing installs without the existing consent.

### Preservation supervision

- Retain a completed mirror worker's final observation when an event-loop
  delay overlaps the process-exit poll. Drain inherited pipe writers before
  consuming the final record and EOF, while preserving bounded cancellation.

### Native music editing

- Allow slower CPU edits to remain active for the native runner's finite
  two-hour render budget, including the configured native cooperative timeout.
  Preserve separate placement and result-delivery
  deadlines, terminal cleanup, cancellation and no-replay recovery.

### Native engine preparation

- Explain insufficient worker disk space when native music or separation engine
  preparation fails, with a storage cleanup and retry remedy. Keep private cache
  paths and command details out of the public response.

### Native music model metadata

- Read native ACE-Step base generation and editing capabilities with complete,
  independently pinned base, text-encoder and audio-autoencoder file manifests.
  Report intrinsic native modes and audio geometry in model metadata, while
  rejecting incompatible existing runners. Existing music-card identities and
  audio.cpp behavior are preserved; this reader adds no native editing endpoint.

### Separation result delivery

- Prevent same-node stem transfers from blocking on their own reverse
  acknowledgments. Each role is acknowledged before the next begins; separation
  subscriber predicates preserve zero-buffer bounds and existing video/music
  admission.

- Keep separation acknowledgements and cancellation terminals independent of
  the media consumer across concurrent jobs, with bounded control ownership
  and admission held until senders drain. Propagate separation control
  admission failures so a dropped final acknowledgement cannot report a
  completed job.

- Verify replayed stem completion packets against the result manifest before
  acknowledging them, and retry settlement when manifest recording finishes.
  Reordered duplicate terminals cannot strand a fully delivered result.

### Chat continuity

- Preserve conflicting local edits as separately reviewable versions, with explicit
  fork/adopt controls and independent conversation progress. Migrate document
  staging into the history transaction so cleanup cannot race a committed or
  retained reference; preserve active foreign uploads and expire abandoned staging.
- Return a fixed uncertainty response when receipt lookup loses transport or
  cleanup, and still cancel the provider if closing its output iterator fails.
- Coordinate conversation ownership across browser tabs and commit public history,
  pending attempts and receipts through transactional browser storage. Preserve
  drafts on refused submission, retain recovery/reset controls after a model
  disappears, and keep the last submitted attempt when stopped during a tool.
  Keep ordinary private-network HTTP chat working, retain local edits across
  temporary database failures, and require an explicit selection after another
  tab deletes the active conversation or changes its model. Keep conversation
  model identity stable even while empty and recheck receipt recovery against
  the history refreshed under writer ownership. Preserve live generated images
  when another tab updates metadata without changing their messages.

### Offline model availability

- Recognize complete installed artifact bundles without a safetensors shard
  index, GGUF file or cached Hub listing, including model aliases that select
  artifacts from a differently named repository. Preserve revision and selected
  file checks; incomplete bundle members remain unavailable offline.
- Treat retained inventories for a different revision, file selection, size or
  pinned object as unavailable instead of failing the download status processor.

### Model preservation

- Bring Sovereign sharing to Core's persistent mirror. Upload caps are optional
  (`null` is no cap; uploads are still counted and shown). A standing intake
  policy keeps the owner's share mode and licence list on Core, and a newly kept
  public copy it covers joins a running mirror under the existing grant with no
  new consent; nothing joins while stopped, and private, withheld or uncovered
  copies are left alone. Copies can be withheld and released without clearing
  the grant. An announced public address waits for a recorded disclosure, the
  page reports what is announced and why not, and a best-effort Check address
  reads the owner's own address from this host only. Catalog withdrawals are
  advisory by default; following them is an operator-only policy choice, and
  blocking stays the operator's takedown. Receive plans list each member's
  licence, and restricted or unidentified terms need explicit acceptance, which
  Core records before any download. Not legal advice; a public mirror is not
  anonymous. The standalone dependency moves to a core with licence families,
  opt-in upload caps, standing intake and advisory withdrawal; Core still keeps
  preservation-v1 public copies and refuses PMF invitations on receive.

- Describe installed model inputs, outputs and reasoning from attributed registry
  claims in Library, using the installed file list for companion warnings. Exact
  selected projectors satisfy alternative-precision inventories; unrelated missing
  files remain visible. These display projections retain receiver trust and
  original-card boundaries. The standalone dependency also preserves complete
  signed multimodal selections, refusing incomplete companion maps.

- Include bounded installed-card and authenticated saved-archive descriptions in
  Library, plus source-declared tasks in Find results. These read-only excerpts
  preserve original cards, durable copy receipts and independent trust checks;
  disconnected or unavailable metadata never blocks recovery controls.
  Isolate optional description reads from storage-availability capacity so a
  stalled mount cannot make healthy destinations appear disconnected; retain
  journal ownership until outstanding description reads drain on shutdown.

- Export one portable model handoff with HTTP routes or a finite, explicitly
  opted-in peer share. Core supervises a fresh mirror and its actual process
  group, keeps upload monitoring active during preparation, and retains the
  archive, handoff and native cache on stop. Cache cleanup remains explicit.
  Peer preparation checks simultaneous staging/cache space on their actual
  volumes and rechecks remaining native space immediately before import.
- Review model/source handoffs offline with contact suggestions, preserving
  original signed references, all card data, companion recovery and independent
  model, registry, network and repository-code checks. Standalone recipients
  need no Skulk; no public service is replayed after restart.

### Security

- A logged error no longer includes the values of local variables. Skulk's
  logging library prints, under each line of an error traceback, the values
  of the variables on that line unless told not to, and Skulk had not told
  it. A request that failed (for example a prompt longer than the model's
  context window) therefore wrote the start of the request's text into the
  node's log file and its console output, which a service install captures to
  a file. Every log destination now withholds those values: the console, the
  log file, the JSON output used for log shipping, and the output of model
  runner processes and of command-line tools. Tracebacks still show the
  error, its message and where it happened. Log files written before this
  release are not rewritten, so remove old ones if that matters to you.
- Updated primp, the HTTP client behind web search, from 1.2.2 to 1.3.1.
  1.2.2 was withdrawn by its maintainer: two web searches that were the first
  in a process and started together could freeze the whole node, because the
  stuck thread held Python's interpreter lock. 1.3.1 also stops credentials
  being forwarded on HTTPS-to-HTTP redirects.
- Updated the dashboard's dependencies with published security fixes. Its
  router (react-router 7.18.4) no longer lets a link or navigation target
  written with a backslash or a leading `//` lead to another site. The build
  and test tooling (Vite 8.0.16, Vitest 4.1.11, PostCSS, nanoid, ws and
  others) closes file-read and code-execution issues in the development server
  and the browser test runner.
- Nodes are no longer exposed to remote crashes through their peer-to-peer
  connections. Updated network libraries fix a gossipsub backoff overflow that
  let a peer crash a node, unbounded subscriptions, and panics or unbounded
  memory from malformed yamux, QUIC and TLS input (libp2p-gossipsub 0.49.5,
  yamux 0.13.10, quinn-proto 0.11.15, libp2p-quic 0.13.1, rustls 0.23.45,
  rustls-webpki 0.103.15). The network protocol is unchanged, so nodes on this
  release still form a cluster with each other as before; the bindings rebuild
  on upgrade.
- Updated dependencies with published security fixes. The API's form and
  multipart parsing (python-multipart 0.0.32, starlette 1.7.0) now enforces
  the limits it was meant to and is protected against oversized or slow
  requests from any client that can reach a node. Outbound HTTP and TLS
  libraries (aiohttp 3.14.4, urllib3 2.8.0, httpx2 and httpcore2 2.13.1,
  h2 4.4.1, idna 3.20) and cryptography 50.0.2, whose wheels bundle a patched
  OpenSSL, carry their fixes too, as do lxml, multidict, yarl and the
  benchmark tooling's nltk.
- Updated anyio to 4.14.2, which fixes certificate matching for
  internationalized host names on TLS connections, including those the
  web-fetch tool opens to model-supplied URLs. Skulk's internal channels now
  build on anyio's public memory streams instead of a state class anyio made
  private in 4.12; channel behavior is unchanged.

### Added

- Embeddings run on every node type. A GGUF embedding card now places on any
  node with a llama-server engine (Vulkan, CUDA, or CPU on Linux, and Metal on
  Apple Silicon, where Skulk now fetches the pinned upstream macOS build) and
  is served by a dedicated llama-server in embeddings mode, with the model's
  own pooling and normalized vectors. Inputs longer than the card's declared
  `context_length` are truncated, as on the Mac runner. The Metal lane serves
  only embedding cards; MLX keeps serving chat on Macs.
- Model cards can name the oldest Skulk release that can serve them
  (`min_skulk_version`). A node below that release skips the card instead of
  listing a model it cannot load, and releases older than the field already
  skip it as card vocabulary they do not know. This lets the registry publish
  a card that needs new engine behavior, such as the GGUF embedding cards,
  without breaking nodes on earlier releases.
- Models now come back on their own after a reboot or a whole-cluster restart.
  Each machine keeps a small record of what the cluster was running. After a
  restart, Skulk uses the most recently confirmed record from any machine and
  places each model again, on the same machines when they are back and
  otherwise wherever it fits. A model you stopped stays stopped, and one that
  no longer fits is reported in the placement failure history instead of
  being retried. Exclusions you set are kept, including for machines that
  have not come back yet. Machines that shut down minutes apart still bring
  everything back. While it runs, the dashboard shows how many models are
  coming back. Steward proposal history survives too: a proposal still
  pending at the restart comes back expired and is never re-armed. Turn it
  off with **Bring models back after a restart** in Settings, or on one
  machine at launch with `SKULK_NO_RESTART_RECOVERY=1`.
- Steward proposals now say what happened to them. A proposal whose target
  changes while it waits (the instance moved, was replaced or now serves a
  different model, the download finished or was retried, the model card
  changed) is marked out of date within about ten seconds, with what changed,
  and can no longer be approved. A download cancellation is marked only when
  the cluster can see what happened to that download, so a change of master,
  which briefly hides download progress, does not mark it. A refused approval names what changed instead
  of "no longer matches current state", and the dashboard keeps each decided
  proposal on screen for ten minutes with its result and reason instead of
  showing a success message while the action was refused. Dismissing a
  decided proposal is remembered in that browser, so it stays gone after a
  reload. Those ten minutes are measured on the server's clock, so a browser
  whose clock is off neither hides cards early nor keeps them too long.

### Changed

- The managed llama.cpp served engine advances from b10753 to b11669, the
  build behind upstream's first stable release, v0.7.0. This covers the CUDA
  and Vulkan wheels (0.11669.0), the verified Linux archives and the prebaked
  CUDA pod image. `ggml-rpc-server` advances with `llama-server` because the
  RPC protocol changed again, so every machine in a multi-node GGUF pool must
  upgrade together. This build keeps earlier turns' reasoning in multi-turn
  prompts by default; Skulk asks it to leave that reasoning out, so the
  upgrade does not make multi-turn prompts longer. The Vulkan wheel is now
  built for a portable CPU baseline
  instead of the build machine's CPU, so it no longer risks an
  illegal-instruction crash on processors without AVX-512.

- vLLM now installs itself the first time a model needs it. A Linux node with an NVIDIA GPU
  (CUDA 12.9, `x86_64` and `aarch64`) or an AMD GPU (ROCm 7.2.3, `x86_64`) advertises vLLM
  as installable. Placing a vLLM model there installs a pinned vLLM 0.32.0 runtime, with its
  own Python 3.12, in a separate environment beside the model download, then loads the
  model. Every package in that runtime is hash-pinned. vLLM itself and the runtime recipe
  come from Foxlight's wheel index; other dependencies download from their recorded upstream
  indexes, so first use needs access to those too. `install.sh --with-vllm` prepares the same runtime ahead of time. vLLM 0.32 runs newer
  families such as Qwen3.8-Flash-Next and GLM-5.3-Flash once their model cards are
  published. A node where an earlier `install.sh --with-vllm` wrote `SKULK_VLLM_BIN` to
  `~/.skulk/skulk.env` keeps that vLLM 0.28.0, because an explicit `SKULK_VLLM_BIN` always
  wins; remove that line to move to the managed runtime. See
  [The vLLM engine](website/docs/vllm-engine.md).

- The Apple Silicon (MLX) engine stack moves forward: mlx 0.32.5 (from
  0.32.2), mlx-lm 0.32.2 (Foxlight's build, from 0.32.0, which keeps the fix
  for a decode-time memory leak that upstream still has: about 55 MB per
  20,000 generated tokens in batched decoding), mlx-vlm 0.8.3 (from 0.6.17),
  mlx-audio 0.6.9 (from 0.5.1) and mflux 0.24.0 (from 0.19.1). mflux now comes
  from its regular release instead of a Foxlight copy, and Linux nodes no
  longer install it, which also drops several gigabytes of CUDA libraries it
  pulled in there. Linux nodes move to the matching `mlx[cpu]` 0.32.5.

### Fixed

- Skulk processes start with far less memory. Every message, command and state
  type built its validation code when Skulk started, each class with its own
  copy of every nested type, so loading the event definitions alone took about
  500 MB in each model's runner process and the node took about 750 MB. They
  now build on first use: measured on an Apple Silicon Mac, a runner starts at
  about 120 MB instead of 500 MB and the node at about 200 MB instead of
  750 MB (2.0.2 used about 350 and 475). Startup is also about twice as fast;
  the first use of a type takes a few milliseconds more, once.

- After a cold restart, the steward waits for restart recovery to bring the
  cluster's models back before it is placed. It used to be placed during
  recovery's settling minute, and could take the memory a recorded model
  needed on the same machine, so that model failed to return ("Could not
  bring back ... after the restart"). This affected only clusters with the
  steward turned on.

- A slow download of the llama.cpp engine no longer keeps a node's dashboard
  down. Startup fetches the engine before the API starts, and the download's
  timeout covered only pauses between bytes, so a connection trickling a few
  kilobytes a second held a new Mac's dashboard down for 16 minutes. The whole
  transfer now stops after five minutes: the node starts without that engine
  and the next start, or `skulk doctor --fix`, retries.

- A Windows node records the same file manifest for a model as macOS and
  Linux do. Windows ordered a model's files without regard to case, so the
  same files had another digest there: the model store's import of a node's
  copy failed every five minutes with "peer export manifest digest mismatch",
  and Windows copies never matched the records of macOS and Linux nodes.
  Serving was not affected. Model copies a Windows node recorded before this
  fix keep their old digest; no released Skulk for Windows wrote any.

- `install.sh --with-vllm` now builds the vLLM environment on uv's own Python
  3.12. It used to take an installed system Python first, and on GPU-cloud
  images that ship one without its development headers, vLLM failed at
  startup when its Triton helper could not compile against `Python.h`.
- Embedding vectors match each model's reference. The embeddings runner
  always mean-pooled, normalized, and truncated at 512 tokens, so bge-small
  (which pools its first token) returned wrong vectors and MiniLM (which stops
  at 256 tokens) disagreed on long inputs. The runner now reads the pooling
  mode, normalization, and truncation length from the model's own metadata,
  refuses pipelines it cannot reproduce, and embeds large requests in bounded
  chunks. An embedding card that names an engine without an embedding runner
  is refused at placement instead of crashing at load, and `embed_texts`
  without a model id picks the same model on every call.
- vLLM serves Qwen3.5 and Qwen3.6 models again. vLLM 0.31 refuses to start a
  hybrid model when its sequence cap (default 256) exceeds the Mamba cache it
  can hold, one block per sequence, and at its placement-sized memory share a
  Qwen3.6-27B-FP8 had room for 161. The runner now sets `--max-num-seqs` to
  its own admission bound (`SKULK_VLLM_MAX_CONCURRENT_REQUESTS`, default 32),
  since vLLM never sees more requests than that.
- A fresh Linux install starts again. The node imports Pillow at startup, and
  Linux received it only through mflux; making mflux macOS-only removed it, so
  the node failed with `No module named 'PIL'`. Pillow is now a declared
  dependency on every platform. Nodes upgraded in place kept their old copy
  and were unaffected.
- AMD Strix Halo nodes set up as AMD recommends (a 512 MB carve) can run GPU
  models again. Skulk decided whether the GPU shares system memory by
  comparing memory sizes, and on a 64 GB node whose GPU limit sat just below
  its RAM it counted only the 512 MB carve, refusing even a 2.6 GB model.
  It now reads what the kernel reports, the same limit `amd-ttm` shows, so it
  no longer depends on how the kernel parameters are tuned.

- A vLLM model's reasoning is no longer lost when a request with tools gets a
  plain answer instead of a tool call. Skulk read the reasoning from a field
  vLLM does not send, so the thinking never reached the caller.

- Rolling a cluster back to an earlier build no longer stops its nodes from
  starting over a settings section the newer build added. Nodes used to
  write every section into `skulk.yaml`, including ones nobody had set, as
  `name: null`. An older build, which does not know the new section, then
  refused the file at startup. Unset sections are now left out of the file,
  and a section written as null loads as unset. A section someone actually
  set that the build does not know still fails loudly, since ignoring it
  would silently drop that setting.
- Repeated or edited chats on a single Mac no longer skip prompt tokens when MLX reuses earlier work.

- Gemma 4 models on the MLX engine no longer end every tool-calling reply with
  a stray `<|tool_response>` in the text. That token is how Gemma 4 hands its
  turn to the tool, and Google's own configuration stops on it; Skulk now does
  too, so the reply carries only the tool call.
- A vision request whose tool definitions contain the model's own image
  placeholder text now fails with an error naming the problem. That text would
  have taken the place of the first image, so the model would have answered
  about a picture it was never shown.
- A model on the in-process llama.cpp engine that quotes another model's
  tool-call format before making its own call no longer has the quoted example
  run as a call. The engine now reads which tool-call format the model's own
  chat template writes and recognizes only that one in its output; a template
  that names none of them is read as before.
- A vision model on the MLX engine now sees the tools a request offers along
  with its images. The image path rendered the prompt without them, so a model
  asked about a screenshot with a tool to call could not reliably call it.
  Tools now reach the image prompt exactly as they reach a text prompt,
  including the history fixes some templates need; Gemma 4 requests with tools
  render through the model's own template, keeping each image's label.
- A capability that stopped at "needs settings" because a check failed while
  it was starting, for example while Skulk was updating, can now be started
  again from its setup checks. It stayed stopped even after its checks passed,
  with no action on the page short of turning it off and on. Once its checks
  pass, the checks panel offers **Start it again**, which reruns them and
  starts it, or shows the host's reason if it still cannot start.
- A capability whose plugin service is not answering, as for a few minutes
  after every Skulk update while the service restarts, no longer reads as
  needing setup. Its Browse card offered **Set up** and its setup page said it
  needed its settings and offered **Open settings**, although nothing was wrong
  with them. It now shows **Not answering** and says the page updates once the
  service is back; its screen is not offered until then.
- Turning a capability on or off from the Plugins page no longer flashes "This
  node changed elsewhere" or briefly disables the switch. The page took the
  host's answer at once while its settings read still showed the older
  revision, and counted that as someone else's change.
- MLX now releases completed chat requests so their messages no longer accumulate in memory.

- Skulk on a Mac no longer keeps gigabytes of freed GPU memory to itself. MLX
  keeps freed buffers for reuse and Skulk set no limit on them, so on a 24 GB
  Mac a 12B model held about 9.5 GB of such buffers after a single response,
  on top of the 7.7 GB the model needs, and other apps were pushed into swap.
  Each runner now caps that cache at a tenth of the Mac's recommended GPU
  working set (about 1.8 GB on a 24 GB Mac), with the same generation speed.
  `SKULK_MLX_CACHE_LIMIT_MIB` overrides the cap on a node.
- Sizes in Skulk's logs name their unit once ("17.76 GiB", not "17.76 GiB GiB").
- A node now reports the commit it started from. It used to re-read its
  checkout every time it refreshed its identity, so after a checkout moved, a
  node that had not restarted yet claimed the new commit while still running
  the old code, and the cluster could not warn about the mixed build
  (`version_mismatch`).
- The startup warning and the dashboard's Node tab now describe a blank cluster
  name correctly. The warning said "with the default namespace" even when the
  name was set but blank, which is just as public but derives a different key;
  it now says "without a private namespace". The Node tab shows the cluster
  name as private or public instead of custom or default.
- Cancelling a chat before the only runner starts it now clears the task from the cluster.

- After a model download fails, each replacement now avoids every node whose
  download already failed for that placement, not only the latest one, so
  recovery ends after at most one failure per node. A failure that happens on
  every node (offline, an access error, a missing revision) used to keep
  re-placing the model under new instance ids until someone deleted it; it now
  stops with the placement torn down and the failure recorded. This holds
  through a memory refusal in the middle of the chain, and a placement that
  recovered and is serving starts afresh if it ever fails again.
- Speculative decoding on Gemma 4 models on a Mac is much faster:
  `gemma-4-12B-it-4bit` with its assistant on an M4 Mac mini went from about
  13 to about 20 tokens per second, in line with mlx-vlm running the same
  model and assistant. The Gemma 4 model Skulk loads has no rollback of its
  own, so every round that rejected a draft copied every sliding-window cache
  and then ran the model once more to catch the cache up. Skulk now removes
  rejected positions from those caches directly. Drafting a round and checking
  it now also run as a single GPU submission instead of waiting on the host
  between steps.
- Sampled requests (temperature above 0) to Gemma 4 models with an assistant
  now check drafts against the logits the model really samples from. The
  check skipped Gemma's final logit soft-capping, so it compared drafts with
  a sharper distribution than the model's own.
- Re-running a capability install right after one finished, or changing a
  capability's release source, could fail with a generic "manager request
  incomplete" error. Right after an activation, and briefly at each periodic
  check, the running capability verifies its installed files while holding the
  installation's lock, and the source change refused instead of waiting. It now
  waits up to ten seconds for that check to finish.
- Speculative decoding on Gemma 4 and other sliding-window models no longer
  leaves gigabytes of freed GPU memory behind. Every speculative round rebuilt
  each sliding-window cache one round larger, so a 400-token response from
  `gemma-4-12B-it-4bit` on a 24 GB Mac left about 9.5 GB of buffers MLX could
  not reuse. The runner now uses mlx-vlm's buffered sliding-window cache while
  it speculates, which leaves about 0.5 GB and decodes 2 to 5 percent faster
  (20.4 instead of 20.0 tokens per second at 400 tokens, 19 instead of 18 at
  1,400).

## [2.0.2] - 2026-10-09

### Security

- The data plane between nodes (generated output, uploaded images and audio,
  generated media, and traces) is now encrypted and authenticated with the
  cluster's shared key, the same key that already protects the control plane.
  Every data-plane link is mutual TLS 1.3 rooted in that key, so a device
  without it can neither join nor read the traffic. Clusters with different
  names (`SKULK_LIBP2P_NAMESPACE`) also scout for their data plane on different
  ports, so they normally never see each other, and in the rare case that two
  names share a port the handshake still refuses the other cluster. On the
  default cluster name the shared key is public, as it always has been for the
  control plane: traffic is encrypted against eavesdroppers, but any Skulk node
  on the network can still join, so set a private cluster name on every node
  to restrict membership. A blank cluster name is just as public and gets the
  same startup warning; it derives its own key, so nodes with a blank name and
  nodes with no name do not connect to each other.
- Node diagnostics (`GET /v1/diagnostics/node` and the cluster view) no longer
  return the configured cluster name. They report `namespaceConfigured` and a
  `namespaceFingerprint` that confirms two nodes share a cluster without
  revealing its name.
- This is a network protocol change (network version v0.0.3): upgrade every
  node of a cluster together. `tcp/` endpoints in `SKULK_ZENOH_LISTEN` and
  `SKULK_ZENOH_CONNECT` keep working and are used as `tls/`. Data-plane
  discovery now uses a UDP port derived from the cluster name, logged at
  startup; a host firewall that allowed UDP 7446 must allow that port instead.

## [2.0.1] - 2026-10-09

### Added

- Skulk can now read a built-in capability store with nothing to paste or
  configure. **Plugins**, **Browse** lists it on a host that has no catalog of
  its own. Skulk verifies which publishers the store trusts through the
  store's TUF repository, anchored in a root shipped inside Skulk, and renews
  that trust by itself on each catalog read: a newer trust revision is
  applied, an older one never, and the store's revocations apply exactly as
  its current trust lists them. Each catalog address keeps its own trust
  history and its own revocations: a private catalog's first trust is accepted
  whatever the store's revision, returning to a private catalog still refuses
  a trust older than the one the host accepted there before and keeps the
  revocations that catalog's trust held, and revocations never move between
  the store and a private catalog or between two catalogs. The dashboard asks
  the host to number a new private trust, so re-adding a catalog is never
  refused as a rollback. A host that cannot reach the store, or runs offline, keeps using the
  trust it last verified until that trust expires; a tampered or expired trust
  is refused. A private catalog still works: **Add a private catalog**
  replaces the store as the host's source, and **Use the Foxlight store** (or
  `POST /v1/plugins/managed/catalog/source/builtin`) switches back.
  `GET /v1/plugins/managed/catalog/source` reports `builtin_store` and
  `builtin_store_available`. Skulk now ships the store's root, so Browse lists
  the Foxlight store at skulkapps.foxlight.ai with nothing to configure; a
  build without that root has no built-in store.
- A capability installed from the built-in store follows the store's trust
  while it runs. Skulk renews that trust for it every hour and after each
  catalog read, so the capability keeps running past the expiry its trust had
  when it was installed, and a store revocation of its publisher or release
  stops it. Offline, it keeps running on the trust it holds until that
  expires. A renewal that cannot verify the store's trust, or finds the
  capability busy, is retried within five minutes, and an install from a
  listing read earlier is checked against the newest trust Skulk has
  verified. Which capabilities follow the store, and the store trust each one
  last took, are recorded with its source and changed together with its trust
  in one step, so an interrupted change never leaves a capability half moved,
  and a capability never takes back an older store trust than the one it
  holds. Capabilities installed from a private catalog, or whose source the
  owner configured directly, keep the trust they were given.

### Changed

- Plugins no longer need a terminal or an administrator password to set up. The
  first time **Plugins** opens on a host, Skulk registers its plugin service for
  your user (a launchd agent on macOS, a systemd user unit on Linux) and shows
  its progress; it runs under your account alongside Skulk. `skulk-plugin-service
  setup` does the same from a terminal, and `skulk-plugin-service setup
  --system` still registers a system service, for hosts that run unattended.
  Hosts that already run the system service keep it. New routes:
  `GET /v1/plugins/managed/service` and `POST /v1/plugins/managed/service/setup`.
- Updating Skulk no longer breaks installed capabilities. A capability
  release declares the Skulk versions it runs on, and Skulk accepts it on any
  version in that range; it used to require the exact Skulk build the release
  was built against, so every update, even a patch, refused every installed
  capability until its publisher rebuilt it. The build is still recorded, for
  provenance. Plugin catalogs move to protocol 2, whose listings carry each
  release's Skulk version range, so the catalog shows a release as fitting by
  the host's version; protocol 1 catalogs are still read and keep their
  exact-build rule.
- Image models (FLUX.1 and Qwen-Image) now appear in the model catalog by
  default, so the packaged Mac and Linux apps, which have no launch
  environment to opt in through, can use them. `SKULK_ENABLE_IMAGE_MODELS=false`
  hides them on a node; the switch also accepts `0`, `no` and `off`.
- When no machine in a cluster has the hardware a model needs, placement and
  the dashboard now say so in plain words (for example "it needs an Apple
  Silicon Mac") instead of listing engine tags.
- Video models (MiniMax H3) now appear in the model catalog by default too;
  `SKULK_ENABLE_VIDEO_MODELS=false` hides them on a node. The video engine
  (about 7 GB) is no longer installed when a node starts: a Linux node with an
  NVIDIA GPU or an AMD Strix Halo GPU installs it the first time a video model
  is placed there, while the model downloads. The placement preview and the
  dashboard say beforehand that the engine will be installed with the model
  and that placement will take longer, the instance shows "Installing video
  engine..." meanwhile, and an install that fails (no internet, too little
  disk space, a GPU the engine cannot use) fails the placement with the step
  that failed. `skulk doctor --fix` installs the engine ahead of time, and a
  cluster without a machine that can run video models is told which machine
  it needs. The Linux packages now carry `uv`, which the install uses; the
  node also needs `git`.
- The video engine notice is harder to miss. In the placement dialog it is a
  warning callout with an icon instead of a line of small print; a quick
  launch from the Model Store, which skips the dialog, now says the same thing
  in its toast (`POST /place_instance` returns the notice as `engine_install`);
  and the instance reads "Installing video engine (about 7 GB)..." while the
  install runs.
- Skulk's dependencies now resolve to stable releases only. The lock had
  carried two release candidates (kiwisolver 1.4.10rc0 and packaging 26.0rc1)
  because the project allowed prereleases everywhere; it now uses kiwisolver
  1.5.1 and packaging 26.3, and a prerelease can enter only when a requirement
  names one explicitly or a package has no stable release.

### Fixed

- On a Mac without Apple's command line developer tools, which is any new
  Mac, starting Skulk no longer opens a dialog offering to install them. Skulk
  ran `git` on every start to report which build it is; it now reads the
  commit from the checkout's own files, and a packaged install, which has no
  checkout, reports its build as unknown exactly as before.

- After a Skulk update, **Plugins** said plugins were unavailable, told you to
  check your setup and plugin permissions, and then said the plugin service
  was not answering, while Skulk was simply updating its plugin service to
  match the new version. The page now says Skulk is updating the plugin
  service, on both **Installed** and **Browse**, and shows your plugins again
  by itself once it is done; installed plugins and their settings are kept.
  If that update does not finish, the page says what happened and offers to
  try again. The page now asks you to check your access only when the host
  actually refused it. `GET /v1/plugins/managed/service` reports the update
  as `setting_up` with a new `purpose` field (`setup` or `update`).
- A capability with optional settings could not be turned on from the
  dashboard: its settings panel said the settings were not supported and kept
  **Enable** unavailable, so a capability installed from the store stayed off.
  The settings form now handles optional values (an emptied one is saved as
  empty), and turning a capability on or off no longer depends on the form at
  all: it waits only for unsaved changes or a reload. When the host refuses to
  turn one on, the dashboard shows the host's reason and runs the setup checks.
- A capability that needs no settings now turns on by itself after it is
  installed from **Browse**, once per install: reloading the page does not
  turn it on again, and an update leaves a capability you turned off turned
  off, judged by whether you had turned it on rather than by its status, so
  one that was off while it needed settings stays off. One that needs settings
  or credentials is not turned on; its page opens exactly the setting it
  needs. The page shows a capability as turning on only while its own
  settings say it is on or until the host's next report, so one turned off
  again from its settings reads as off with **Turn on** offered.
- The page after an install was redesigned. It now belongs to the installed
  plugin under **Installed** instead of **Browse**: it reads **{title} is
  installed** until the plugin runs and **{title} is ready** once it does,
  offers one next step at a time (**Open settings**, **Turn on**, or
  **Open**), and says that a plugin's screens open in a new tab and from its
  node in the **Cluster** view. **Done** returns to the installed plugins.
- A plugin's settings panel was redesigned: it is titled by the plugin's name
  with its version and a status label, each setting shows a readable label
  and its description as help, the actions sit in one row with one primary
  action, and setup checks read as a checklist with plain names (such as
  Storage and Status report) instead of raw check codes.
- The top of an installed plugin's drawer was redesigned. Instead of a
  "Runtime overview" of raw ids and fingerprints, it opens with the release
  and who published it, where it came from, and one status (Running, Stopped,
  Starting, Failed, Updating or Uninstalled), then one row of actions:
  **Update to** a newer release built for this host (reviewed under
  **Browse**), **Stop plugin** or **Start plugin** (named apart from the
  capability nodes' **Turn on** and **Turn off**), and **Uninstall**. The
  release number, installation id, release fingerprints, the last local
  operation with **Refresh status**, **Choose another release** (formerly
  **Install a release**) and a plain explanation of what Stop and Uninstall
  keep sit under a closed **Details**. An uninstalled plugin leads with **Reinstall** and
  **Remove everything**.
- An installed capability's **Browse** card could name another platform's
  build of the same release, such as "Linux, ARM64" on a Mac. It now names the
  build for this host. The card also says what the capability needs instead of
  always **Set up**: **Open** with the screen's name (in a new tab) once it
  runs, **Set up** when it is off, needs settings or stopped, and **Manage**
  otherwise. The install page closes with a bordered **Close**, and the
  Plugins page no longer uses borderless buttons.
- A capability install from **Plugins**, **Browse** that stops during its
  download or while its runtime is prepared can now be finished from the
  dashboard. The install page explains which step stopped and offers
  **Retry**. Under **Installed**, the installation is named by its catalog
  title or bundle id instead of its raw `managed.` id and reads **Install needs
  a retry** with the same **Retry** on its card. **Browse** offers **Resume
  install** for it instead of binding a second installation and leaving the
  stopped one behind, and a first install still under way on the host shows
  its progress there rather than being offered again. A retry uses the host's existing install recovery and
  then activates the release, so it ends installed and running rather than
  staged. Activation still needs the permissions accepted for that exact
  release: the retry carries the consent this browser recorded when the
  install began, and from any other browser the release's permissions are
  shown again for acceptance first. A stopped first install that was never
  activated can also be removed from its card.
- Capabilities install on Linux hosts whose Python was installed under
  Ubuntu's default umask. The plugin environment copied group-writable
  activation scripts from that Python, the installed-file seal refused them,
  and every install stopped after its download with "needs recovery". New
  plugin environments now drop group and other write permission before they
  are sealed.
- On the Mac app, the background plugin service is listed as Skulk in System
  Settings, Login Items, instead of as `python3.13`.
- Installed capabilities keep working after the Skulk app is updated or moved.
  Each capability's environment records the Python interpreter it was built
  with, and an app update replaces that interpreter (a move changes its path),
  so every installed capability used to refuse to start until it was removed
  and installed again. Skulk now re-points the environment at the current
  interpreter when the Python minor version is the same and every other
  installed file still matches what was installed. A capability built for a
  different Python minor version still needs reinstalling.
- Updating a model in the model store no longer leaves placements on the old
  card. A node that had staged the previous version kept treating it as the
  installed one, so placements from that node carried the old card and every
  node that had to fetch the model was refused by the store ("store host
  cannot verify the requested registry card"). Nodes now follow the version the
  store holds once it holds the current signed card.
- The bundled Node.js that builds the dashboard on install is now the stable
  24.19.0 LTS release instead of a 25.2.1 release candidate.
- A model whose files turn out to be incomplete when it loads is no longer
  reported as refused by model trust policy. The instance still fails without
  retrying, now as a download failure that says a file the model needs is
  missing and that downloading the model again is the remedy.

## [2.0.0] - 2026-10-06

### Changed

- A fresh node's **Devices & pairing** no longer shows errors about a
  configured operator gateway: its invitation and device lists are simply
  empty until a phone is paired.

- A cluster now allows at most five paired phones and tablets at once. When
  five are paired, **Devices & pairing** says so and stops generating codes,
  `skulk operator pair` refuses with the commands that free a slot, and a
  phone scanning an older code is told the invitation is unavailable. Revoke a
  device to pair another; a device whose 30-day refresh credential expired no
  longer counts. Invitations now allow every free slot by default and never
  more than the free slots, the dashboard offers only as many devices as there
  are free slots and marks expired devices, and new
  `skulk operator devices list` and `skulk operator devices revoke` commands
  manage pairings on a headless host. The limit is checked in the same
  transaction that issues a phone's credentials, so simultaneous scans cannot
  exceed it.

- The dashboard header marks Skulk as a trademark, with a ™ beside the
  wordmark, and leaves a little more space before the version number.

- The Cluster topology draws its routes and arrowheads at half their previous
  opacity in both themes. Routes join every pair of nodes, so a six-node fleet
  draws fifteen of them, and at the old weight they competed with the nodes.

- Adding a model (`POST /models/add`, the dashboard's **Add & Download**) and
  starting a node download (`POST /download/start`) now require direct
  operator access; before, any caller that reached the API could use them.
  They accept the node itself, a direct private or CGNAT IPv4 peer (Tailscale
  included) that sends no proxy-forwarding headers and whose browser `Origin`,
  if any, is such an address or one of the node's own names, and a paired
  device through the gateway with `operations:write`. Public addresses and
  reverse proxies receive 403; a LAN dashboard opened by address or host name
  keeps working.

- The dashboard is redesigned around the Night (dark) and new Noon Ridge
  (light) palettes, chosen under **Settings → Appearance → Color theme** or
  with the header's theme button. The Settings drawer is resizable, with
  collapsible sections, and keeps unsaved edits across **Devices & pairing**;
  native dropdowns become keyboard-navigable menus; Chat's model chooser moves
  into the composer; **Ask Skulk** opens in a drawer that expands to a page;
  and **Find Models** gains source, family, task, fit, store and readiness
  filters, grouped variants, and a placement flow that keeps the search. The
  background mesh holds still when reduced motion is requested.

- The Cluster topology is rebuilt: nodes sit on a stable orbit as gauges of
  memory, compute and health, with memory in use, GPU temperature, power and
  a vendor mark on the outer side. Animated routes join every pair of nodes,
  so a node's observed links move to **Node information**, beside its chip,
  operating system, Skulk version, RDMA state and any health problem with its
  fix. Restart, diagnostics and information appear on hover, focus or
  selection. The Model Store's cluster card draws NVIDIA nodes as a compact
  desktop instead of a datacenter cube.

- Every engine on an NVIDIA GB10 now sees measured GPU memory. The GB10's
  NVML driver reports memory as unsupported, so Skulk reads free and total
  memory through CUDA, counts the host's available memory as free when it is
  the larger figure (CUDA leaves reclaimable page cache out of its own), and
  admits work against the smallest of that free memory, available host
  memory less 16 GB, and 75% of total RAM. Before, a GB10 reported no GPU
  memory at all, and the dashboard showed none for it.

- A management-only (`--no-worker`) node now publishes its capability tags
  without advertising inference backends; before, it recorded tags but never
  gossiped them. Providers can also report readiness (`CapabilityReadiness`):
  a capability that is not ready leaves discovery, and new calls get
  `not_found`. An asynchronous `on_stop` (`SupportsExtensionShutdown`) runs at
  shutdown under a shared 30-second budget.

- The managed llama.cpp served engine advances from b10092 to b10753 across
  the CUDA wheel (0.10753.1), the Vulkan wheel (0.10753.0), the verified Linux
  archives and the prebaked CUDA pod image. The build adds the RPC tensor
  operation DeepSeek V4 needs for multi-node execution, Qwen 3.8 and Kimi-K3
  text, native long-context support, recurrent-state rollback, served
  reasoning-effort plumbing, and fixes to the served MTP path. `ggml-rpc-server`
  advances with `llama-server` because the RPC protocol changed, so a
  multi-node RPC pool upgrades together. AMD nodes continue through the
  fleet-qualified Vulkan lane; upstream's Linux ROCm archive is not used.
  DeepSeek V4 may use served CUDA, while its independently versioned
  in-process CUDA backend remains excluded. New engine wheels publish only to
  Foxlight's package index (`https://wheels.foxlight.ai/simple/`).

- `install.sh --with-vllm` installs vLLM 0.28.0 (`vllm==0.28.0+cu129`), up
  from 0.25.1, which parses Muse Glimmer natively. Its startup deadline grows
  from 10 to 30 minutes, and `skulk doctor` adds `vllm-prerequisites`, which
  fails a node without a C++ compiler or Python headers. Skulk never upgrades
  an installed vLLM by itself.

- The Apple stack moves to MLX 0.32.2 with matching mlx-lm, mlx-vlm 0.6.17,
  upstream mlx-audio 0.5.1, and transformers 5.16.

- A model that fits reads "Fits this cluster" in the model picker instead of
  "Recommended", keeping fit separate from recommendation.

- Admission reserves GPU memory for accepted placements that have not loaded
  yet, and charges hybrid GGUF models for their per-slot recurrent state;
  changing a node's llama-server slot count (`SKULK_LLAMA_SERVER_PARALLEL`) or
  speculation setting requires placing its instances again. A positive
  `contextTokenLimit` on `POST /instance` is now an upper bound; before, a
  smaller request was raised to the host's maximum.

- Placement skips nodes whose Zenoh data plane reports no peers; before, such
  a node could load a model that never returned output.

- Text requests go to ready instances first, and to ordinary instances before
  the Intelligent Fabric resident, and fail with `instance_unavailable` when
  none is viable; before, they could wait indefinitely on a failed instance.

- The next release is Skulk 2.0.0, and dev now reports that version. A
  plugin is admitted only when its `skulk_requires` includes the running
  Skulk version, so plugin releases built for 1.5.x are refused by a 2.0.0
  node. Rebuild plugins against 2.0.0 and install them together with the
  core update.

- Skulk no longer ships model cards. A node's catalog is the signed
  registry's cards, each installed model's own card record (kept with the
  model and valid offline indefinitely), and custom cards. Curated card edits
  go to the model registry's seed.
  - Offline, a node lists its installed and custom models.
  - A node that has never reached the registry and holds neither logs why
    its catalog is empty.
  - `/v1/models` reports each model's `catalog_source`: `registry`,
    `installed` or `custom`.
  - `scripts/fetch_kv_heads.py` takes `--cards-dir`.
  - Tests carry fixture copies of the few registry cards they exercise.
  - A test refuses any model card under `src/skulk/resources`.
  - The frozen PyInstaller build collects the test video engine's card from
    its new home.
  - A generated custom card keeps its signed split limit on every catalog
    reload, including from a repository the registry carries only as quant
    aliases. While the registry cannot be read, the installed cards for the
    repository supply that limit.
  - The empty-catalog warning names a disabled registry
    (`SKULK_MODEL_REGISTRY_ENABLED=false`) as its own cause.
  - `skulk doctor`'s installed-card check says an unrecorded model cannot be
    served offline, since no shipped card stands in for it any more.
  - Association never re-derives a card record over an existing one. A
    model directory whose record no longer matches its files has drifted,
    and it stays unresolved until a download repairs it; before, the
    association scan could write a fresh verified record from the changed
    bytes.

- A model added from the Hugging Face search keeps the pipeline-split limit
  of the signed registry card for its repository, taking the strictest
  among the repository's quant aliases. Before, only a card shipped inside
  Skulk supplied that limit.
- A node whose catalog is legitimately empty (nothing installed and no
  registry) no longer refreshes the catalog, and waits on the network, on
  every catalog read.
- The synthetic test video engine's card ships beside the engine instead
  of among the model cards, since the registry can never supply it.

- `skulk --offline` keeps the model registry out of reach, as
  `SKULK_OFFLINE=true` does. Before, the flag only logged the mode, and the
  card catalog still tried the network.
- On the model store host, the node's own association pass gives a legacy
  model in the canonical store its card record, instead of waiting for
  reconciliation to scan the store.

- A node that cannot reach the model registry, however long it has been
  offline, gives a model downloaded before card records existed its record
  from the last verified registry catalog it cached. Before, only the
  cards shipped inside Skulk could. The cached catalog is never listed or
  placed from; a model it matches gains its own card record and is then
  listed and served like any other installed model. Association now runs
  on every node, with or without a model store, and a model it records is
  listed at once rather than after the next restart.

- A plugin update that only rewords a setting, changes a setting's default, or
  adds an optional setting now installs in place and keeps the installation's
  settings, for plugins built with plugin SDK protocol 3 or later. Before, any
  change to a plugin's settings schema refused the update with "configuration
  schema requires migration", even a new description.
- A disabled plugin reads "Disabled" in the plugin list instead of "Status
  unavailable".
- The Plugins page names each installed plugin by its signed release, for
  example "Skulk Video Studio" with its version, sequence and publisher,
  instead of its local `managed.<id>`. A plugin whose process stopped says
  why, such as a release built for a different Skulk build, and reads
  "Needs attention" instead of "Status unavailable".
  `GET /v1/plugins/managed` gains a `release` field for each installation.
- Video renders on AMD (the ComfyUI engine's ROCm lane) keep their models
  loaded between renders and memory-map weight files up to 64 GB. Before,
  every render rebuilt the text encoder, transformer and VAEs. ComfyUI's
  cache is told to keep 40% of host RAM free, because at its default the
  text encoder and transformer evicted each other on every new prompt. On
  Strix Halo a 480x480 four-step MiniMax H3 render with a new prompt drops
  from about 210 s to about 105 s once the models are loaded. The output
  matches the old path as closely as two runs of the old path match each
  other. A card with a weight file above 64 GB still loads without memory
  mapping.
- A superseded plugin manager runtime that could not be fully removed is
  retried after five minutes. Before, a partial removal was recorded as
  done, and the rest waited for a restart.
- The ComfyUI engine's build identity in `NodeResources.engine_builds` names
  the torch build beside the checkout commit
  (`comfy@<commit>/torch@<version>`): the same checkout on cu130 and on ROCm
  serve differently, and a signed engine-support claim must name exactly
  what serves. `skulk doctor` prints the identity so it can be copied into a
  claim. The engine-build inventory now runs in a worker thread when node
  resources are gathered, so a slow or hung engine probe no longer stalls
  the worker's event loop.

### Added

- Phone pairing works without configuration: the first **Pair a phone** (or
  `skulk operator pair`) registers the node with Foxlight's relay at
  `relay.foxlight.ai`. `connectivity.relay.registration_url` selects a
  self-hosted relay, and `connectivity.relay.enabled: false` keeps pairing on
  LAN and Tailscale.

- A gateway can register its own relay route, so pairing a phone from the
  command line needs no file from the relay operator. When the gateway has no
  route, `skulk operator pair` generates the gateway's connector key and carrier
  credentials, sends the relay only their fingerprints, stores the route, and
  starts remote access without a restart. The relay comes from the new
  `connectivity.relay` section of `skulk.yaml` (`registration_url`, `enabled`)
  or the build's default; offline nodes never register. The new
  `skulk operator forget-relay` turns remote access off again. Remote access
  now also starts, stops, and follows a replaced route without restarting
  Skulk, retries after an unexpected failure, and stops for good when the relay
  revokes the route or refuses it for ten minutes.

- The dashboard pairs a phone in one step. **Pair a phone** under
  **Devices & pairing** registers the node with the relay the first time,
  waits for the relay connection, and shows the code; before the first
  registration the panel notes that traffic between the cluster and the
  paired app is end to end encrypted. The
  panel shows whether the relay connection is up, why this node cannot
  register (registration off, offline, or no relay configured), and offers
  **Turn off**, which also revokes codes made for the relay. In
  a multi-node cluster the node where pairing was turned on advertises it, and
  every other node's dashboard says where pairing is managed instead of
  starting a second one.

- The Skulk operator app for iOS and Android can operate a cluster remotely,
  with no VPN on the phone. One API node acts as the operator gateway:
  `skulk operator configure-relay --provisioning-file <file>` installs the
  route a relay service supplies and generates the gateway's TLS identity,
  and after a restart the gateway connects outward to the relay and serves the
  ordinary Skulk API to paired devices on a loopback-only TLS listener
  (`--operator-api-port`, default 52417). TLS ends at the gateway, so the
  relay forwards bytes it cannot read. Every request is checked against the
  device's scopes: `cluster:read` or `models:read` for reads, `chat:write` for
  inference, `operations:write` for changes, and `devices:manage` for device
  management. When the gateway or the relay is down, only remote access
  stops; the local API keeps serving.

- Devices pair with the gateway by QR code. `skulk operator pair` prints a
  single-use QR valid for five minutes; `--valid-for` (up to `90d`) or
  `--max-pairings` (1 to 20, default 10) creates a reusable invitation
  instead, and each scan gets its own five-minute attempt. `--qr-output`
  also writes an owner-only PNG, and `skulk operator invitations list` and
  `skulk operator invitations revoke <id>` manage invitations without printing
  their secret. With a relay configured the QR carries what the app needs to
  reach the gateway; `--exchange-url` names a direct HTTPS address instead.
  The QR never holds an access or refresh credential: the app proves its key
  through `POST /v1/auth/pairing-sessions/challenge` and
  `POST /v1/auth/pairing-sessions/exchange`, then receives a 15-minute access
  token and a 30-day refresh token that `POST /v1/auth/token` rotates.
  `GET /v1/auth/devices` and `DELETE /v1/auth/devices/{device_id}` list
  devices and revoke them immediately; revoking an invitation leaves devices
  that already paired connected.

- Settings has a **Devices & pairing** view. It lists paired devices with a
  confirmed **Revoke**, and **Generate pairing code** creates an invitation
  valid for 5 minutes to 90 days for 1 to 20 devices, showing its QR for five
  minutes with **Copy code**, **Save QR** and **Revoke now**, beside recent
  invitations and their state. These actions apply at once, not at
  **Save changes**. Invitations can be managed only on the gateway with its
  relay configured, from a browser on that machine or over Tailscale (its
  MagicDNS name or Tailscale address, confirmed by the gateway's own
  Tailscale); ordinary LAN, proxied, cross-site and relay requests are refused
  with directions. The routes are `POST` and `GET /v1/auth/pairing-invitations`
  and `DELETE /v1/auth/pairing-invitations/{invitation_id}`.

- `POST /admin/restart` accepts `node_install_id`, a stable identity each node
  creates once and reports in `GET /state` under
  `nodeIdentities[*].nodeInstallId`. Skulk resolves it to the node's current
  runtime ID just before sending the restart, so a process restart cannot
  leave a client targeting an ended session. An unknown identity returns 404,
  an ambiguous one 409, and adding `node_id` returns 400; `node_id` alone works
  as before.

- A Hugging Face token entered once in any node's dashboard
  (**Settings → HuggingFace → API Token**) now reaches every node, including
  the model store host and nodes that join later. Before, it stayed on the
  node where it was typed, so gated models failed on the store host while the
  dashboard reported a token as set. It travels over the encrypted fabric in
  the Settings broadcast, the store host's formation broadcast and the
  join-time bootstrap, is stored owner-only, and takes effect without a
  restart. A blank field never erases a token, `GET /config` still reports
  only `has_hf_token`, and an `HF_TOKEN` exported at node start keeps
  precedence on that node. A new `skulk doctor` check, `hf-token`, names the
  token's source without printing it and warns only on a node that downloads.

- **Settings → Devices & pairing** lists paired operator devices and revokes
  one after confirmation, immediately rather than on **Save changes**.
  `GET /v1/auth/devices` and `DELETE /v1/auth/devices/{device_id}` accept the
  direct dashboard (a browser on the node or a verified Tailscale peer) as
  well as a `devices:manage` bearer.

- Text-to-music generation through asynchronous jobs. `POST /v1/music` takes
  `model`, `prompt`, `seconds`, and optional `lyrics` and `seed`, and returns
  a queued job. `GET /v1/music` lists jobs, and `GET /v1/music/{music_id}`
  reports status and, on completion, the WAV's measured duration, sample
  rate, channels, size, and SHA-256. `GET /v1/music/{music_id}/content`
  downloads the WAV, `POST /v1/music/{music_id}/cancel` cancels, and
  `DELETE /v1/music/{music_id}` deletes. The signed catalog carries MiniMax
  Music 3 Q4 (lyrics required) and ACE-Step 1.5 Turbo BF16 (lyrics optional),
  both for 10 to 60 second targets, and `GET /v1/models` gains a `music`
  object with each card's lyric rule and duration bounds. Each API node keeps
  finished WAVs for up to 24 hours, 2 GiB in total. A job for a model that is
  not mounted fails.

- A separately provisioned audio.cpp v0.8.2 music engine. Mounting a music
  model makes one eligible worker download, verify, and cache a
  SHA-256-pinned engine package from Foxlight's package index; the model's
  weights download separately. Packages cover Apple Silicon macOS 15 or newer
  (CPU and Metal), Linux amd64 (CPU, Vulkan, and CUDA for compute capability
  8.9), and Linux arm64 (CPU, and CUDA for NVIDIA GB10). Skulk tries CUDA,
  then Vulkan, then CPU or Metal, and falls back to a CPU lane with its own
  support claim when GPU setup fails. Restarts reuse the verified cache, even
  offline. `SKULK_AUDIO_CPP_BIN`, `SKULK_AUDIO_CPP_VULKAN_BIN`,
  `SKULK_AUDIO_CPP_CUDA_BIN`, and `SKULK_AUDIO_CPP_SPECS_DIR` point at an
  operator's own builds, and `SKULK_AUDIO_CPP_BACKENDS` limits the advertised
  lanes. The CPU, Metal, and Vulkan packages carry a fix for an upstream
  MiniMax sampling bug that could collapse a song into a held note or noise.

- Exact admission for music. A model mounts only where a signed `supported`
  claim matches the card, the node's running engine executable, and its
  hardware class; managed CUDA packages also require exactly one NVIDIA GPU of
  the compute class they were built for. Admission adds measured workspace to
  the weights (10 GiB for ACE-Step; 2 GiB for MiniMax on CUDA and Vulkan, 5
  GiB on Metal), so an undersized node is refused before loading. Node
  resources now include AMD PCI chip classes such as `amd:pci-1002-1586`
  (Strix Halo).

- Plugins can run as separately supervised capability runtimes.
  `skulk-plugin-service setup` registers a per-host plugin manager as a system
  service (Apple Silicon macOS, or Linux with a running systemd). The
  **Plugins** page, the `/v1/plugins` routes and `skulk-plugin-service
  install-plugin` then install a signed release from an owner-configured
  source, activate it with explicit permission consent, and configure, check,
  disable, uninstall or recover it. Rerun on an installation,
  `install-plugin` stages and, with consent, activates a newer release, and
  refuses an older one as a rollback.
  - Paired browsers get plugin access only through explicit `plugins:read`,
    `plugins:manage` and `plugins:approve` grants
    (`PUT /v1/auth/plugin-grants/{device_id}`, owner only). A plugin's own
    proposals, such as paid work, run only through **Approve and execute
    reviewed proposal**, which needs `plugins:approve` or direct owner access.
  - The manager follows a Skulk update by staging a runtime for the new build
    and restarting on it, without rerunning setup.
  - A release outside the host's protocol window is refused by name, with
    HTTP 409 and the same sentence in the terminal.
  - Capability authors can declare `owner`, `manage` and `setup` launchers in
    a signed wheel under the `skulk.capability_runtime` entry-point group
    instead of shipping `__owner__.py`, `__manage__.py` and `__setup__.py`.

- The signed catalog behind **Browse** is also available from a terminal and
  the API: `skulk-plugin-service catalog`, `skulk-plugin-service
  install-plugin --from-catalog BUNDLE_ID [--sequence N] [--platform FAMILY]`,
  `GET /v1/plugins/managed/catalog`, and the owner-only
  `POST /v1/plugins/managed/catalog/source` and
  `POST /v1/plugins/managed/catalog/install`. Reading a catalog installs
  nothing.

- Managed plugin installations appear as topology satellites with no extra
  plugin code; the host marks an owner unavailable when it stops answering and
  withdraws its nodes when the owner stops.

- Managed plugins can serve streaming capabilities. A plugin speaking plugin
  protocol 4 is routed for `server_streaming`, `client_streaming` and
  `bidirectional` capabilities through `POST /v1/capabilities/stream` and
  `ExtensionContext.stream_capability`, like an in-process provider: raw media
  up to 1 MiB per frame, one deadline per call, input half-close, and no
  replay. Older plugins keep their unary behavior; deploy this release before
  enabling streaming plugin releases.

- Skulk can prepare actions for an operator to approve. A `skulk/steward`
  conversation with operator authority can propose placing a model, stopping
  or restarting an instance, or cancelling a download, with its evidence; a
  proposal expires after ten minutes. Nothing happens until an operator
  (loopback, a direct private-LAN or Tailscale peer, or the operator gateway)
  approves that exact proposal with **Approve** or
  `POST /v1/steward/proposals/{proposal_id}/decision`;
  `GET /v1/steward/proposals` returns the audit. The elected master consumes
  each approval once and revalidates it first, the resident instance is never
  eligible, and `dispatched` means the command was accepted, not finished.
  `SKULK_FABRIC_CAPABILITIES_DISABLE=1` on the elected master fails every
  approval. Installed plugins can add bounded read tools and inert proposal
  tools (`StewardToolProvider`); neither approves spending.

- Skulk answers from fresh evidence. Every turn, follow-ups included, starts
  from a validated cluster-state observation, and a turn without one ends in
  an error instead of an answer. Standalone node-count, download, version and
  capability-inventory questions are answered straight from observations,
  with unknown or partial coverage said plainly.

- `SKULK_PRESERVE_VENV_EXTRAS=1` keeps separately installed extension packages
  across supervised service restarts, whose exact `uv sync` otherwise removes
  them.

- Model cards come from Foxlight's signed model registry. Nodes read a
  TUF-signed catalog from `https://registry.foxlight.ai/`, verify it against
  a root embedded in Skulk, and refresh it at most every 60 seconds, so cards
  arrive and are corrected without a Skulk release. A card names one exact
  artifact under an immutable content-derived ID, and its `model_id` may be
  an alias of the repository that holds the bytes. During an outage a node
  keeps the last verified catalog for up to 30 days. `/v1/models` and the
  model picker show each card's `registry_provenance` (Foxlight, agent, or
  community), and `SKULK_MODEL_REGISTRY_URL`, `SKULK_MODEL_REGISTRY_ENABLED`,
  `SKULK_MODEL_REGISTRY_CACHE_DIR`, `SKULK_MODEL_REGISTRY_REFRESH_SECONDS`,
  `SKULK_MODEL_REGISTRY_TIMEOUT_SECONDS` and
  `SKULK_MODEL_REGISTRY_MAX_STALE_DAYS` configure the client.

- Signed engine-support claims can make an exact artifact placeable on one
  engine build and hardware class without a new card. Nodes advertise their
  `engine_builds` and `hardware_classes`; experimental, unsupported,
  stale-build and hardware-mismatched claims never widen placement, and
  empirical claims bind the exact card that was tested. Previews report
  `compatibility_source`, and `SKULK_ENGINE_BUILDS` overrides a node's build
  identity.

- `GET /models/requirements?model_id=...&context_tokens=...` returns a
  model's card digest, storage, memory estimate, required capabilities and
  matching engine claims without reserving anything, for external
  controllers. Launchable placement previews carry the same `card_digest`.

- `GET /state` keeps the newest 64 terminal instance failures in
  `instanceFailures`, each with a stable `errorCode`; ordinary stops are not
  recorded. `POST /place_instance` returns `instance_id`, equal to its
  `command_id`, so concurrent placements of one model can be told apart. A
  failed artifact identity check ends the placement as `model_trust_rejected`
  without retrying.

- `DELETE /store/models/{model_id}/download`, also offered in the Add model
  dialog, cancels a model store download and keeps its partial files for a
  later resume.

- `GET /store/registry` lists `cached_on_nodes` and a `cache_inventory` state
  on any API node, including caches held by `--no-api` nodes.

- `skulk doctor` reports installed models that lack their card record
  (`installed-card-records`). A downloaded model's own card record is what
  keeps it servable without the network; a model downloaded before those
  records existed gets one when Skulk starts with network access and
  recognizes it. Incomplete downloads are counted, not flagged. The audit
  covers the model directories and the model store's canonical and staging
  directories. `GET /v1/diagnostics/node` now runs the doctor checks off
  the event loop, so a slow check no longer stalls the API.
- A plugin can serve its own screens to every machine on the tailnet. When a
  node runs Tailscale, Skulk hands the node's Tailscale address to the
  plugins it runs. A plugin built for this serves there and on loopback,
  never on the local network. Skulk picks the address up in the background,
  and restarts the node's plugins once when it first sees it or when it
  changes.

- Plugins can be managed on any node from any machine on the tailnet:
  - A capability's **Manage on** entry, followed by its host's name, in its
    topology flyout and its details, links to that host's own dashboard at
    its Tailscale address, opened on the plugin. It was only a hint before.
  - **Plugins** lists the cluster's other nodes, each linking to its own
    Plugins page.
  - `/plugins?plugin=<id>` opens that plugin's details.

- The Plugins page has a Browse tab for installing plugins from a signed
  catalog:
  - Connect a catalog with an invitation code, or its address and publisher
    key.
  - Review a release's signed facts, its permissions and whether it can spend
    money, then install or update it with one consent.
  - Follow the download, staging and activation in place. Leaving the page and
    coming back picks the install up where it was, without repeating it.
  - A setup step then shows what each of the plugin's nodes reports, offers
    its setup checks and settings when one needs attention, and opens its
    screens once they are ready.

- `kill -USR1 <pid>` makes any Skulk node or runner process write every
  thread's Python stack to its log and keep running. A runner stuck in
  native code shows only C frames to an OS sampler, and a Python profiler
  needs root on macOS.

- `GET /v1/models` publishes every engine setting a video card's jobs
  accept, with its default: the sampler and scheduler lists, the card's
  trained video and audio shifts (and each adapter's own) with the accepted
  range, reference sizing for `ref2va` cards, and the codecs. A client can
  offer each setting without a copy of the engine's lists.

- Video jobs can steer the engine. `POST /v1/videos` accepts `sampler`,
  `scheduler`, `video_shift`, `audio_shift`, `reference_fidelity` (ref2va),
  `styles` (the card's style embeddings) and `codec` (h264 or AV1), each
  defaulting to what the ComfyUI template used before. Samplers that cannot
  serve distilled H3 are refused with the reason. A finished job reports the
  settings it actually ran with in `stats.engine`, the seed included when the
  request gave none, and `GET /v1/models` lists each video card's styles.

- Video jobs can steer the render with the card's ControlNet. A multipart
  `POST /v1/videos` accepts a `control` clip, a `mask` whose white marks
  what to regenerate, and a `source_video` behind that mask, with
  `control_strength`, `control_start` and `control_end`. The control clip is
  ordinary footage: the render derives the guide from it, as ComfyUI's H3
  ControlNet template does, by `control_kind` (`pose` by default, `depth`,
  or `edges`). `GET /v1/models` lists the guides each video card derives and
  the weights they load. A card without a ControlNet for the mode, or
  without the weights for a guide, refuses them, and `stats.engine` records
  what the ControlNet ran with. On CUDA the ComfyUI engine runs on PyTorch's
  own allocator (`--disable-cuda-malloc`): on the async allocator ComfyUI
  would otherwise choose, a ControlNet render aborted the engine on the
  GB10.

- Video cards can pin companions hosted in other repositories. A new
  `preprocessor` companion kind carries the weights that derive a guide video
  from an ordinary clip (`role`: `pose_estimator`, `person_detector`, or
  `depth_estimator`) and the `license` its repository declares. They download
  with the card at their pinned revisions, count toward the card's
  completeness, are protected from eviction while the card is in use, and the
  ComfyUI engine searches each staged repository. The registry's MiniMax H3
  cards pin SDPose, its RT-DETR person detector, and Depth Anything 3.

- Placements choose their context window. llama-server, in-process llama.cpp
  and vLLM reserve the whole window's memory when a model loads, and since the
  unified-memory fix they were sized to the card's full context (262144 for
  the steward), reserving memory most workloads never use. They now get a fleet
  default, `inference.served_context_tokens` (32768, editable in Settings),
  unless the placement asks for a window: `context_tokens` on
  `POST /place_instance`, or the new context field in the dashboard's
  placement dialog, which shows the maximum the chosen nodes hold and roughly
  how much memory the window reserves. A request above the maximum is refused
  with the maximum named; repair re-placements keep the request. MLX, which
  grows its cache per request, keeps the full memory fit. Placement previews
  add `max_context_tokens`, `default_context_tokens`,
  `reserves_context_at_load`, and `kv_bytes_per_token`.

- An installed model can take the signed card the registry publishes for it
  from the Downloads page: an Update action beside "Update available" asks
  the store for the current signed card, and when the bytes already
  installed are that card's bundle the store swaps the sidecar without a
  download. When a custom card overrode the alias, an operator-authorized
  update retires that exact custom card once the store has adopted the
  signed one, after the download when bytes had to move. The store's
  "update available" now also covers a generation installed under a custom
  or legacy card, which it previously read as current.
- Video generation is a capability the dashboard knows: `video_gen` joins the
  model browser's capability filter and chips with its own tint, so a
  catalog video card can be filtered and badged.

- Uninstalled managed plugins can be removed. `DELETE
  /v1/plugins/managed/installations/{plugin_id}`, `skulk-plugin-service
  purge-plugin <plugin_id>` and the plugin card's "Remove uninstalled plugin"
  purge an installation that is uninstalled, or that never selected a
  release, with everything it retained; a live installation is refused. The
  Plugins page now lists an uninstalled installation under Uninstalled
  instead of "Status unavailable".
- Capability nodes in the dashboard topology. A plugin that runs a managed
  child with its own user interface publishes a bounded, credential-free
  `CapabilityNodeSummary` (status, link surfaces, manifest actions) through
  `ExtensionContext.publish_capability_node`; hosts gossip it on the
  telemetry plane as `NodeCapabilityNodes`, `GET /state` projects it as
  `capabilityNodes`, and the dashboard draws each node as a satellite of its
  host with a flyout that opens surfaces in a new tab, runs descriptor
  actions on the local host, and opens a capability panel built on the
  shared `RightDrawer` chrome now also used by the observability panel.
  `SKULK_TEST_CAPABILITY_NODE=<url>` publishes a stand-in node for trying
  the layer without a plugin; `VITE_CAPABILITY_SATELLITES=0` builds the
  dashboard without it.
- Video jobs accept timed keyframes: repeatable `keyframe` parts, each paired
  with a `keyframe_at` time in seconds, anchor frames anywhere in the clip
  (one H3 guide per frame), alongside or instead of the first and last frame.
- Video jobs take their canvas from an attached keyframe: with no `size` and
  no `aspect_ratio`, the `first_frame` (else `last_frame`) image sets the
  shape, read from its header alone, so a keyframe keeps its framing.
- Audio-video generation substrate and the `/v1/videos` job API. Model
  cards gain a `[video]` section (modes `t2va` / `fl2va` / `ref2va`,
  duration and frame grid, canvas rules, audio output, reference limits,
  pinned LoRA / model-patch / embedding / graph-template companions) and a
  `[license]` section, gated behind `SKULK_ENABLE_VIDEO_MODELS`; the
  MiniMax H3 cards are published in the signed model registry. A `VideoGeneration` command and task
  place on a single-host instance whose card serves the requested mode,
  reference attachments ride the vision media plane as raw slot-keyed bytes
  with per-slot digest verification, render progress rides `DATA` as
  `VideoChunk`, and the finished container returns on the new
  `OUTPUT_MEDIA` plane into the API node's expiring, byte-bounded
  `VideoStore`. The OpenAI-shaped job routes create (JSON or multipart with
  `input_reference`, `first_frame`, `last_frame`, and repeated `reference`
  parts), list, retrieve, download (`content` with a `variant`), cancel,
  and delete jobs; a job completes only when the render's terminal report
  and the verified container both arrive. A deterministic test video engine
  (`SKULK_TEST_VIDEO_ENGINE`, whose card `foxlight/test-video` ships beside
  the engine) renders
  seeded synthetic clips through every stage of the pipeline so the
  substrate works end to end on nodes without a GPU. The `comfy` engine's
  provisioning lands first: a pinned ComfyUI checkout (v0.35.0) in a
  managed environment with a hash-pinned torch wheel set (cu130 from the
  PyTorch index on NVIDIA; on AMD Strix Halo, AMD's stable ROCm 10.0.0
  channel with torch's gfx1151 device packages, whose BLAS libraries carry
  every kernel H3 reaches, where the rocm7.2 wheel's did not; installs are
  keyed by pin and wheel-set digest so a wheel change reprovisions),
  provisioned on Linux NVIDIA and AMD nodes that enable video models or by
  `skulk doctor --fix`, advertised as `comfy-cuda` or `comfy-rocm` (the
  ROCm lane launches ComfyUI with `--bf16-vae` and `--cache-ram` keeping 40%
  of host RAM free so models stay resident between renders, adding
  `--disable-mmap` only for a weight file above 64 GiB), with
  `SKULK_COMFY_BIN` and
  `SKULK_COMFY_ROOT` for hand-built installs. The ComfyUI runner drives that install headless:
  it exposes the staged H3 artifact through an `extra_model_paths.yaml`,
  binds each request onto ComfyUI's own MiniMax H3 node graph (text, first
  and last frame, and numbered image, video, and audio references; named
  turbo adapters with their trained step counts and sigma shifts), follows
  step progress on the WebSocket, cancels mid-render, and delivers the
  H.264/AAC container with a first-frame thumbnail. H3 cards place on
  `comfy-cuda` and `comfy-rocm` nodes.
- `GET /v1/models` entries carry two additive sections from the card: `video`
  (the declared video contract: modes, clip length range, frame grid and
  canvas rules, audio output, default steps, reference limits, and the named
  adapters selectable through a video job's `lora` field) and `license`
  (name, URL, SPDX id, notice, and the product display name a license may
  require), so a client such as the Video Studio capability can plan a valid
  render and show the required attribution from the running node's catalog
  instead of a copy of the card. Both are null where the card declares none.
- Muse Glimmer (Meta, August 2026) is a first-class model family on the MLX,
  llama-server and vLLM lanes. The capability resolver now derives the family's wire
  contract from the card family or model id, the same way it does for
  Gemma 4 and gpt-oss, so a registry or auto-imported card with no explicit
  tooling or runtime sections resolves to always-on channel-delimited
  reasoning (no toggle, default strength high), ATEM tool calling, and the
  new `muse_glimmer` output parser. The MLX engine gains a streaming parser
  for the `to=self` / `to=user` / `to=<tool>` channels and Meta's ATEM
  markup, the shared text dialect reader and the no-tools scaffolding scrub
  learn ATEM, and every engine's request path translates `reasoning_effort`
  onto the template's `reasoning_strength` kwarg (`minimal` becomes `low`,
  `xhigh` is honored; a disable request is ignored as on every no-toggle
  model, because the template opens the reasoning channel unconditionally,
  so callers steer with an explicit effort). Model cards gain
  `runtime.vllm_reasoning_parser`
  (explicit only, like the tool-call parser), mapped to vLLM's
  `--reasoning-parser` so a card can pin `muse_glimmer` for both. The
  in-process llama.cpp engine is not enabled for this family: the pinned
  llama-cpp-python binding vendors a llama.cpp build that predates the
  architecture, so placement and the worker's engine resolution subtract
  that engine in code (platform truth, keyed on the resolved family) and a
  registry card listing every llama.cpp lane lands on `llama_server` only.

- Authenticated operator workflows can now install one complete pinned model
  card through `POST /models/add-card` for pre-publication qualification. Skulk
  preserves the exact artifact bundle while stripping registry identity and
  provenance, so testing cannot impersonate signed registry truth; the explicit
  exact-card add authorizes its pinned repository code. Headless registry automation
  may use the narrowly scoped `SKULK_EXACT_CARD_QUALIFICATION_TOKEN` for only
  this immutable temporary install and server-owned custom-card cleanup
  lifecycle; only service-authenticated installs receive the ownership marker,
  and the credential cannot replace or delete any other card. The elected
  master rechecks that precondition at the serialized ordering boundary, and
  success waits for local persistence of the indexed event carrying the exact
  originating command ID. Cleanup preserves downloaded artifact bytes without
  allowing their temporary installed sidecar to re-enter the catalog, and later
  signed-registry refreshes update the master's ownership guard. Qualification
  downloads additionally pin the immutable v2 bundle identity through both the
  API node and canonical store, preventing a later alias replacement from
  redirecting the bytes under test.

- The dashboard has a new Integrations page that generates ready-to-paste
  configuration for connecting external tools to the cluster: Claude Code,
  OpenCode, Codex, Hermes, OpenClaw, Pi, AnythingLLM, Open WebUI, n8n and
  Firefox. Snippets are built from live cluster state rather than being static
  examples, so they carry the ids of models that currently have a ready
  instance, those models' real context windows, and their capability flags
  (image input is declared for vision models, and models that mark their
  reasoning are configured to send it back on later turns). The address in a
  snippet is the node's routable address rather than `localhost`, with a
  chooser between the local network and Tailscale when both are available, and
  Docker recipes rewrite a loopback address to `host.docker.internal`.

- Signed registry-v2 cards can now describe one exact immutable artifact bundle
  inside a shared upstream repository. Skulk downloads only the required file
  allow-list, verifies sizes and available upstream object identities, preserves
  directory layout, loads engines from the declared artifact root, and retains
  bundle identity in installed sidecars and store generations. Existing v1
  cards retain their previous behavior.

- Served GGUF vision now uses one truthful model card for the base quant,
  immutable projector, vision capability, and native MTP behavior. New cards
  pin one exact projector path and size; downloads retain only that projector,
  the runner verifies it against the installed manifest before launching
  `llama-server --mmproj`, and CPU placement disables projector offload. Vision
  plus MTP degrades to serial serving until concurrent multimodal qualification.
  Homogeneous CUDA, ROCm, and Vulkan RPC placements reserve the projector on
  their selected driver and route image media only there; legacy cards continue
  through the in-process llama.cpp path.

- Placement now keeps heterogeneous engine choice planner-owned: model cards may
  declare an open set of compatible backends and an ordered fallback preference,
  and the planner automatically falls through when an earlier engine or host is
  unavailable. Previews expose stable failure categories and placement
  responses add `X-Skulk-Placement-Failure` without replacing their readable
  error message. Synchronized settings atomically retain owner-only config
  permissions.

- The managed CUDA llama-server wheel now ships for Linux aarch64 as well as
  x86_64. The aarch64 lane is built natively with CUDA 12.9 for compute
  capability 12.1, allowing Grace Blackwell and GB10 nodes to use the CUDA
  served engine instead of falling back to Vulkan.

- Supervised startup now preserves an installed managed CUDA or Vulkan
  llama-server wheel across its routine `uv sync`; previously the exact sync
  could prune the installer-managed wheel on the first service restart and
  silently return the node to tarball provisioning.

- Intelligent Fabric now speaks and identifies as Skulk rather than presenting
  a separate Steward character. The dashboard streams answer prose through a
  ready TTS model only when its voice catalog contains the signature `skulk`
  voice, pins that voice on every sentence, and keeps speech failure isolated
  from authoritative text generation. Internal steward route, role, and model
  identifiers remain compatible for existing clients.

- Skulk now ships its signature voice: a new bundled reference profile named
  Skulk, constructed synthetically like the existing ten and paired with the
  same shared conditioning transcript. It appears in the voice catalog of
  every validated cloning card and replaces Kite as the default voice, so any
  synthesis request that does not choose a voice, including speech spoken on
  behalf of the steward, speaks as Skulk. The reference-voices README now
  also records how bundled profiles are authored.

- Model artifacts are now self-describing and air-gap durable: canonical and
  staged copies retain their complete model card, immutable selection,
  verification state, companion ownership, and SHA-256 manifest in an atomic
  installed-card sidecar. The authoritative store automatically inventories
  existing node caches and can import missing artifacts through resumable,
  capability-bound peer transfers without returning to Hugging Face. The Model
  Store dashboard exposes cache placement, verified versus local-legacy truth,
  reconciliation progress, available updates, and signed warn-only advisories.
  Durable deletion tombstones prevent missed node-cache evictions from
  resurrecting removed models or their companion artifacts. Partial legacy
  directories are never promoted from a name match, resumable peer imports
  account only for missing bytes, capability exports enforce their transfer
  ceiling, artifact eviction immediately clears stale installed state, startup
  polling survives the delayed first scan, and companion recovery selects the
  generation belonging to the current signed owner card. Internal peer imports
  reject proxy-forwarded loopback requests, while omitted immutable card IDs
  retain their documented current-generation compatibility behavior.

- The dashboard voice loop now narrates code blocks: when a fenced code block
  streams during live generation, the assistant voice speaks a short opener,
  occasional fillers while the block streams, and a closer when it ends,
  instead of leaving dead air where the unspoken code would be. Fillers fire
  only when the voice has actually run out of queued speech, so narration can
  never stack behind prose or chatter on a fast stream; adjacent blocks
  continue without a false finish, replayed messages stay silent about code
  by construction, and the Narrate code toggle beside Auto speech turns the
  behavior off.

- Intelligent Fabric mode gives the cluster a resident steward: an assistant
  the fabric itself keeps placed as a hidden system instance, ready to answer
  operator questions about cluster health, models, downloads, and diagnostics.
  The steward investigates through read-only tools before answering and
  holds no tool that changes the cluster; it can only propose actions for an
  operator to approve. It is off by default; enabling it in Settings
  makes the master establish the placement as a planner invariant: placed on
  the best available nodes from a benched preference list (with a GGUF
  universal floor so every fleet can serve one), re-placed after node loss or
  master failover, and protected from ordinary deletion. Clients talk to it
  through the standard OpenAI-compatible chat surface as the virtual model
  `skulk/steward` (streaming included, no steward-specific client code), poll
  readiness at `GET /v1/steward`, and see it flagged with
  `system_role: "steward"` in `GET /v1/models` so pickers can badge or
  separate it. The dashboard gains a Skulk fabric-chat page, chat-middleware extensions
  run on steward turns exactly as on ordinary completions, and a steward that
  is still being placed answers with a clean 503 status payload instead of
  failing mid-answer.
  The resident now converges upward when better capacity appears: an improved
  brain must remain placeable for five minutes, stages before replacement, and
  waits for a 30-second idle window. The parser-pinned 35B FP8 vLLM card joins
  the default tier; explicit `NodeResources.api_available` telemetry elects one
  canary owner while still covering `--no-api` worker hosts;
  and node-scoped diagnostics include each node's doctor findings.

### Fixed

- A cluster keeps one phone-pairing gateway, so its five-device limit holds.
  `skulk operator pair` now asks the node on its machine (`--api-port`,
  default 52415) and refuses when another node already manages phone pairing,
  as the dashboard does. A node that turns pairing off now repeats that
  withdrawal about once a minute, so another node that missed it stops saying
  pairing is managed there instead of waiting for a restart.

- A new install from the Mac app or the Linux packages can download models.
  Without a `skulk.yaml` a node had no model store, so **Download** failed
  with `Store not configured`, and turning the store on in Settings left its
  host and path blank and refused the save until both were filled in. Only
  `install.sh` wrote the single-node store default, so source installs never
  saw it. Now:
  - a node that starts without `skulk.yaml` writes the same default: a store
    on that machine in Skulk's data folder (`~/.skulk/model-store` on macOS,
    `~/.local/share/skulk/model-store` for the Linux packages). An offline
    node writes none, because the store's downloader would reach Hugging
    Face;
  - turning the store on in Settings fills in this machine's hostname and
    the default path, and a save with blank fields takes the same values;
  - with the store off, **Download** saves the model onto the node you are
    using, the same download a launch starts. Requests only a store can
    serve, such as companion artifacts, answer `409` with how to turn it on.

  A fresh install also no longer logs a disk-usage warning every 30 seconds
  before its first download creates the models folder.

- An NVIDIA node installed from the Ubuntu or Debian packages now serves GGUF
  models with the CUDA engine. The packaged runtime is read-only and has no
  `uv`, so it could not install the CUDA llama-server wheel. Instead it fell
  back to the Vulkan engine archive, which on a GPU container's compute-only
  driver stack finds no device, so the node served on the CPU. When the
  runtime's own environment cannot take the wheel, Skulk now installs it for
  the user that runs the node. It downloads the pinned wheel from the
  Foxlight index by exact URL, checks the SHA-256 the index publishes, and
  installs it with the runtime's `pip` into that user's engines directory,
  with NVIDIA's runtime libraries from PyPI. The engine then runs through
  launchers that put those libraries on the loader path. The first online
  start downloads several gigabytes once; an offline node downloads nothing.

- Rerunning the installer upgrades a source install again. The dashboard
  build's `npm install` rewrites `dashboard-react/package-lock.json` inside the
  checkout, and git refuses to switch to a release whose lock file differs:
  with a pinned commit the installer aborted at checkout, and with a branch
  such as `main` the failed fast-forward was swallowed, so the installer
  reported success while the install stayed on its old version. The
  supervised startup script's boot-time `git pull` stalled the same way with
  only a warning. Both now restore that build-rewritten file, with a log line,
  before they switch versions.

- A model store download no longer fails at the moment it completes because
  the artifact inventory recorded the same directory at the same time. Both
  wrote the model's installed-card record through one temporary file named
  after the process, so whichever renamed second found the file already
  consumed and the download failed with `FileNotFoundError`. Every record
  write now stages through a temporary file of its own, and the inventory
  leaves alone a record that the store wrote while the inventory was still
  hashing the files.

- A node holding two copies of one model, such as a store host with an
  older staged copy beside its store copy, no longer refuses to load it
  after the registry replaces the model's card. The download step vouched
  for the copy that matched the new card, but the runner opens the copy it
  resolves itself, whose sidecar still named the previous card, and the
  load failed for good with `model_trust_denied`. The load check now adopts
  the current card for that copy under the same proof the download step
  uses (same repository, revision and files, covered by its verified
  manifest), so the copy verified is the copy loaded. A card that needs
  bytes the copy lacks is still refused.

- Gemma vision works again on the MLX engine. Since the MLX stack moved to
  mlx-vlm 0.6.17, every image sent to a Gemma 4 model crashed its runner and
  came back as an empty answer: Skulk still replaced the model's vision tower
  with a pooling fix that mlx-vlm now makes itself, and the replacement could
  not accept mlx-vlm's new arguments. The replacement is gone. Gemma 3n read
  small text in images poorly because Skulk framed each image without the
  blank lines the model's own processor puts around it; images are now framed
  the same way, and Gemma 3n reads the qualification card's code, color and
  shape correctly.

- A fresh install no longer downloads the whole git history of Skulk's
  mflux fork (about 177 MB) to build one commit. The Foxlight forks of
  mflux and mlx-lm now install as small wheels built from their pinned
  commits and published to the Foxlight package index
  (`mflux 0.19.1.post1`, `mlx-lm 0.32.0.post1`), so a slow or throttled
  connection to GitHub no longer stretches an install by an hour.

- `skulk operator configure-relay` no longer reports "None relay lanes"
  for a version 2 provisioning file. Version 2 routes open relay
  connections on demand, and the command now says so; version 1 routes
  still report their lane count, with "1 relay lane" in the singular.

- A gated or private model that fails to download now says why.
  `GET /store/downloads` used to drop failed entries, leaving the Model Store
  with a frozen bar or nothing; it now keeps them, with their `error`, until a
  retry replaces them, and the row shows **Download failed** with the reason,
  raises one toast and keeps Launch available for a retry. Messages
  distinguish no token, a rejected token, unaccepted terms and terms accepted
  on another account, and a missing-token message names the node that needs
  one. **Find Models** toasts show the server's reason, and `POST /models/add`
  gives the same guidance instead of the Hub's "log in".

- A Grace Blackwell (GB10) node reports its chip instead of "Unknown Chip":
  ARM Linux omits `model name` from `/proc/cpuinfo`, so Skulk falls back to
  the NVIDIA device name.

- Linux runners no longer load the MLX library while stopping or recording
  memory diagnostics. Linux installs include a CPU build of MLX that these
  runners never use, and loading it during shutdown could crash the runner as
  it exited.

- Long-running llama.cpp, llama-server, and vLLM runners no longer keep every
  request ID they have ever handled; they keep the latest 4,096 to detect
  duplicates.

- Background work an extension starts from `on_start` keeps running. Skulk
  built the node on one event loop and served it on another, so tasks created
  at startup could be lost; `on_start` now runs on the serving loop.

- A better election proposal that arrives after the timeout now corrects the
  result; before, two nodes could both stay master until membership changed.

- A download reports complete only once the model can load: completion waits
  for its card record, a GGUF file in a subfolder is recorded at the
  repository root, and a cached status no longer vouches for removed files.

- Removing the model store configuration during reconciliation no longer
  stops the node.

- vLLM retries a lost server port race instead of failing the placement, and
  a forced named `tool_choice` returns its call instead of an empty response.

- The CUDA engine loads on fresh hosts: its wheel installs NVIDIA's NCCL
  runtime and is built without the build machine's CPU features. Before, such
  hosts could fail to start it.

- mlx-lm runs a model configuration's `model_file` code only when the card
  sets `trust_remote_code` (CVE-2026-5843); before, a card that did not allow
  repository code could still run it.

- The dashboard's English string catalog, the file seeded into Tolgee for
  translation, is current again. Its exporter had failed since mid-September
  (one key carried two different English texts, and the Integrations page
  built tool-description keys at runtime, which the exporter cannot read),
  so about 300 strings added since then never reached translators. Both are
  fixed, the exporter also reads calls made through an object such as
  `context.t(...)`, and the catalog is regenerated; nothing changes in
  English.

- A plugin request refused from an ordinary LAN address now says how
  plugins are managed: from a browser on the node itself, the node's
  dashboard over Tailscale, or, where a route accepts one, a paired device
  granted plugin access. Every plugin route, reads included, used to
  refuse a LAN browser with the text about managing pairing invitations
  from the operator gateway. An owner-only change sent with a paired
  credential now says to choose "Use direct host access". The
  dashboard's release source form also suggests `release.json`, the record
  name releases use and the terminal installer defaults to; it suggested
  `runtime.json`.

- A runner's last events are no longer lost when it exits. The channel from
  a runner process to its worker discarded whatever the runner had sent but
  the worker had not yet read as soon as the runner closed it. Stopping a
  model therefore sometimes stalled for 15 seconds and recorded the shutdown
  as timed out instead of complete. Everything a runner sends before closing
  is now delivered.

- A refused plugin catalog read, source change or install now says why.
  The catalog routes answered every refusal with "local plugin operation
  refused", and `skulk-plugin-service catalog` told the operator to
  configure a catalog that was already configured, including when the
  host simply could not reach the catalog address. Each refusal now has
  one sentence, shared by the API and the terminal, that names the cause
  (unreachable, not configured, the server's HTTP status, an untrusted
  publisher, an expired catalog, a superseded listing, and others) and
  what to do next, without the catalog address or credential. The guided
  installer also names a catalog outside the host's protocol window.

- A node no longer copies the models it was serving from the store again
  after a restart, an update or a master election it wins. The startup
  cleanup ran before any runner existed, so every staged model competed for
  the 40 GiB recent-use budget, and a model larger than the budget (a 45 GiB
  video model, for one) was always deleted. In-use models now refresh their
  last-use time every minute and the startup cleanup keeps any copy used in
  the last 30 minutes, whatever its size. A model placed on a node is also
  kept while its runner is retried; an RPC donor placement, which never
  reads the model, keeps nothing.

- The dashboard no longer opens to a blank page after a Skulk update. Its
  HTML shell was served without a cache policy, so browsers kept an old
  shell that asked for script bundles the new build no longer had. The
  shell and other unhashed files are now revalidated on every load, and
  the content-hashed bundles under `assets/` are cached as immutable, also
  when a browser revalidates one.

- Active instance cards name the engine that serves each instance, with
  its accelerator ("ComfyUI · ROCm", "vLLM · CUDA", "llama.cpp ·
  Vulkan"). The dashboard guessed the engine from the model card's first
  compatible backend and labelled every engine other than llama.cpp
  "Pipeline · MLX Ring", including video models on AMD nodes; it now
  reads the backend the master resolved for the placement.

- Cancelling a steward answer by its command ID now works.
  `POST /v1/cancel/{command_id}` with the ID a steward response advertises
  used to return 404, because each investigation step runs under an internal
  ID. It now stops the step that is generating and ends the turn, so the
  steward starts no further steps or tool calls.

- The steward's liveness canary now fails a probe that starts answering and
  then stalls. A probe that produced some text before its two-minute
  deadline used to count as healthy, so a steward that wedged mid-answer
  never reached the three-failure replacement.

- The steward is placed only on models that can serve it. A card in
  `steward_models` that is not a tool-calling text model (an embedding,
  image, or speech model, or a text model that cannot call tools) is now
  skipped with a warning and the next candidate is tried. It used to be
  placed as a steward that failed every turn.

- The error for a tool request to a vLLM model without a pinned tool-call
  parser no longer points at a family default that does not exist. It names
  `runtime.vllm_tool_call_parser`, the only way to enable tools on vLLM.

- A node no longer crashes when a peer restart changes the master. The
  node closes its worker's event channel before replacing the worker, and
  a topology update sent in that window raised out of the worker and
  stopped the whole node, taking every model instance it hosted with it.
  Both topology tasks now end quietly when their channel closes, as the
  worker's other senders already did.

- The Plugins page works when the dashboard is opened over plain HTTP from
  another machine on the network. Add plugin, Configure, credential
  changes, setup actions, proposal approvals, and runtime install or
  activation all minted their operation IDs with `crypto.randomUUID`,
  which browsers only provide on HTTPS or localhost pages, so each of
  those buttons failed silently on a LAN dashboard.

- On an AMD Strix Halo node, a Vulkan model (such as the resident steward)
  is no longer counted against host RAM as well as the VRAM carve it
  occupies. Admission subtracted a loaded one from both, so a node with room
  refused a MiniMax H3 video engine beside the steward (about 48 GB offered
  of a 128 GB node). The worker's pre-load check did the same to a Vulkan
  model being loaded, and refused the steward beside a video engine holding
  host RAM while the carve sat empty. A Vulkan model still loading is
  charged as before, and a ROCm (HIP) model, which does allocate host RAM,
  is unchanged.
- A single-node placement whose runner dies is relaunched, and given up
  with a recorded failure if it keeps dying, instead of staying dead behind
  a live instance. Only a peer's failure used to shut a runner down, so a
  one-node runner killed or crashed outside a GPU wedge left the placement
  serving nothing, never retried and never failed, until someone deleted it.
  The shutdown of a runner that already died no longer waits out its
  15-second acknowledgement deadline.

- The plugin service no longer keeps a full copy of Skulk for every update.
  Each Skulk update stages a new manager runtime of about 1.7 GB, and none
  was ever removed; one capability host held eleven. Once the manager runs
  the runtime staged for the current build, the host removes the others. It
  keeps that runtime, any a running manager still uses, and the one before
  it, for going back to the previous build.

- A managed plugin's owner that exits unexpectedly is started again. The
  plugin manager restarts it after growing waits (5 s to 300 s, then every
  five minutes while it keeps failing), so an owner stopped by a condition
  that clears later comes back by itself; before, an owner that died, for
  example when its host's disk filled, stayed down until the manager itself
  restarted.

- Browsing the plugin service root in Finder no longer stops the plugin
  manager. The `.DS_Store` and AppleDouble files Finder leaves behind are
  ignored by the manager's installation scan, the build fingerprint, the core
  runtime copy, the pre-start runtime check and the installed seal; before,
  one such file refused every manager request, and one rewritten inside the
  core runtime made the manager fail to start.

- A repair re-placement of an exact `POST /instance` placement keeps the
  window the instance was stamped with instead of falling back to the fleet's
  served context default.

- A vLLM model now starts on a GPU that another model already uses. Skulk
  used to launch vLLM with a fixed share of the GPU (90% unless configured),
  and vLLM refuses to start unless that much memory is free, so any other
  resident model stopped it even when placement had found room. The share is
  now sized to the memory placement reserved for the instance, and vLLM uses
  the part of it that weights and runtime memory leave as KV cache.
  `SKULK_VLLM_GPU_MEMORY_UTILIZATION` still pins a fixed share: set it on a
  GPU dedicated to vLLM to keep giving the KV cache the rest of the device.
  The share always covers the model's KV cache at its own geometry, read from
  its `config.json`, so wide-head models such as Gemma 4 still fit their
  window, and it never exceeds the previous 0.90.

- Served GGUF models on unified-memory nodes (every Mac, a Strix Halo, a
  GB10 running llama-server) no longer serve a fixed 8192-token window. The
  master sizes the window from the live available memory it admitted the
  placement against, capped at the node's GPU working-set ceiling and the
  static memory fit, never below the 8192 floor; the worker's pre-spawn guard
  still refuses a window its current free memory cannot hold. Placement on
  system RAM now also charges placements the master has committed but
  telemetry does not show yet, the way discrete VRAM already did, so two
  back-to-back placements cannot each claim the whole node. The lift was
  previously reserved for discrete-VRAM GPUs, which made a served chat model
  on a Mac unusable for anything longer than a short exchange.

- Deleting a custom model card evicts it on every node. A node that held the
  custom entry only in memory (no file backed it, or the file was named
  otherwise) kept serving the deleted card until restart, because a custom
  entry survives every catalog rebuild; the replicated delete now evicts the
  entry whether or not a file exists and lets the rebuild restore the signed
  or installed card.
- A signed registry card this Skulk build cannot read is skipped with a
  warning instead of failing the whole catalog. The registry publishes new
  card classes (video cards first) ahead of the Skulk builds that read them;
  one such card made an older node discard every signed card and fall back
  to its bundled copies. Integrity checks on the snapshot stay atomic.

- Cancelling a video render works while another render is queued behind it.
  The ComfyUI runner acknowledged a render only when its server got to it,
  so a second render queued behind a running one held the worker's control
  loop until the first finished, and no cancel could reach either: the API
  reported both cancelled while the GPU rendered them to the end. The runner
  now dispatches through the shared served-runner loop at width one: renders
  stay serial, every render is acknowledged on admission, a render cancelled
  while it waits is never sent to the server, and one cancelled while it runs
  is interrupted at the next step. The node diagnostics route no longer fails
  on a runner whose process has already been reaped.
- A request llama-server refuses reaches the caller with the server's own
  reason. The served engine raised httpx's status error, which names only
  the status and the URL, so a prompt past the context window came back as
  "Client error '400 Bad Request'" with the reason left in the body. The
  runner now reads the body's message into the error, and a context-size
  refusal is answered by the API as a 400 `context_length_exceeded`, as its
  own admission check is, rather than as an internal error.

- `enable_thinking` is honored on the in-process llama.cpp engine for text
  models whose GGUF chat template reads it (the Qwen3-family shape). The
  binding's `create_chat_completion` offers no template-kwarg channel, so
  the control was silently ignored and a thinking-default model reasoned on
  every request regardless; the runner now wraps the default Jinja
  formatter with a per-request slot. Guessed family formats, vision
  handlers, and templates without the control are untouched, and an
  unexpected library shape degrades loudly to the previous behavior. The
  engine's reasoning parser follows the toggle: a thinking-off prompt
  pre-closes the think block, so the generation starts outside it, and the
  parser no longer assumes the mid-reasoning start (which misrouted the
  whole plain answer into `reasoning_content` and starved tool recovery of
  its visible text).

- A `tool_choice` that forces a function name matching none of the offered
  tools (or arrives with no tools at all) is now rejected with a 400 at the
  API boundary, on every engine. The in-process engines never see
  `tool_choice`, so such a request previously answered from the full tool
  list with no report of the mismatch, and only the served engines surfaced
  the caller's error.

- A plain JSON answer from an unmarked-dialect model (Llama on MLX) streams
  incrementally again. The message-opening brace provisionally opens a
  tool-call block whose closing token is a generation stop that never arrives
  as text, so the whole answer was held until the terminal chunk and
  time-to-first-token grew to the full generation time. The open is now
  provisional: the buffered prefix is released the moment it can no longer be
  a call, bounded by the first decisive key, and a real call still parses
  exactly as before.

- A quoted argument containing the dialect's own closing marker (an
  HTML-writing tool passing `"</tool_call>"`) no longer truncates the block
  and errors the generation, on the streaming paths whose block interior is
  known: Gemma 4's quoting and templates that render arguments as JSON.
  Interiors with other quoting rules (Qwen3 XML) keep the previous scan.

- Chained Llama `<|python_tag|>` calls are no longer split inside a quoted
  argument: a semicolon in a shell command, SQL, or prose is data, and the
  chained objects are now read as successive balanced JSON spans.

- Visible text a model writes around its call is delivered as content
  alongside the tool calls, instead of being swallowed with the markup, for
  the dialects that know where their markup ends: the unmarked call object
  and the Mistral `[TOOL_CALLS]` array, on both the MLX streaming path and
  the llama.cpp text-recovery path. Mistral's displaced upstream
  `NAME[ARGS]` form keeps parsing through the inner parser, with no
  remainder.

- Gemma 4 models can now call tools on the in-process llama.cpp engine. The
  engine's bundled chat handler does not parse Gemma 4's call format, and the
  text-recovery path had no dialect for it, so well-formed calls streamed to
  the caller as raw markup (observed live on the GGUF card with tools
  offered). The shared text parser gains the dialect, backed by the same
  implementation the MLX engine already used, so both engines read it
  identically.

- An enabled model store with a blank `store_host` or `store_path` is now
  refused loudly at config validation instead of running crippled. The blank
  shape matches no node, so no store server ever started while every client
  built unusable `http://:12415` URLs, and the resulting failure was
  misclassified as "model not in store", starving downloads against a host
  that can never answer instead of taking the direct Hugging Face fallback.
  The refusal covers a hand-edited `skulk.yaml` at node startup; the Settings
  save fills blank fields with the node's own defaults instead (see Fixed
  above), and a URL that cannot even be
  requested now classifies as store-unreachable immediately, with no retry
  delay, so the fallback engages even if a bad address reaches the client
  through another path.

- The Mistral tool-call dialect now works on the MLX engine. The shared text
  parser has read `[TOOL_CALLS]` arrays since they were added, but no MLX
  tokenizer wiring selected it: Mistral templates carry no `<tool_call>`
  marker, so requests fell through every wiring branch and the model's calls
  leaked as content. Templates speaking `[TOOL_CALLS]` now wire the Mistral
  whole-block parser, closed at end of generation the way the unmarked
  dialect closes. A model registry card for a small Mistral
  (`mlx-community/Ministral-8B-Instruct-2410-4bit`) makes the dialect
  testable on a 24GB node.

- The Qwen3.6 FP8 cards now enable tool calling on the vLLM engine. Qwen3.6
  emits the XML function format, which vLLM's `qwen3_xml` parser reads; the
  parser name was validated live on an A100-class GPU with the full served
  tool suite on both cards, which is what the cards' own deferral note asked
  for before pinning.

- The no-tools marker protection now covers every engine. The scan below was
  in-process MLX only: the served engines' servers never parse without tools
  in the request, and the llama.cpp recovery branch is likewise skipped, so a
  model that wrote a call anyway leaked its dialect markers to the caller as
  content (observed live with a gemma card and `tool_choice: "none"`). The
  `llama_server`, `vllm`, and `llama_cpp` runners now stream no-tools content
  through a shared scaffolding scrub that removes the cross-dialect marker
  vocabulary, holding partial markers across chunk boundaries.

- A request offering no tools still has its markers stripped. Skipping the scan
  entirely when none were offered, which is what keeps `tool_choice: "none"`
  from producing a call, also meant nothing recognized a block the model wrote
  anyway, so its markers went straight to the caller. The block is now always
  recognized; whether it may become a call is what depends on the request.

- A tool call handed back as content no longer carries the model's control
  tokens. When a call names no offered tool it is delivered as text so the
  caller can see what the model did, but the block was handed back verbatim, so
  `<|python_tag|>` and `<tool_call>` markers ended up in the answer. The
  markers are stripped from an answer; a response already flagged as an error
  still carries the raw block, since there it is the evidence of what was
  malformed.

- gpt-oss and DeepSeek V3.2 no longer return a tool the caller never offered.
  Those two families parse their calls out of the token stream themselves and
  are selected before the marker path, so the offered-tools rule never saw
  them: a gpt-oss request sending `tool_choice: "none"`, which removes the
  tools, still came back with a call, and its name carried the model's own
  namespace prefix. Their output now passes through the same rule, and a
  rejected call is delivered as content so the caller sees what the model did
  rather than a blank answer.

- A model's parallel tool calls all reach the caller. Several families write
  each call in its own block, and the stream consumer stops at the first chunk
  carrying a finish reason, so one response per block delivered the first call
  and dropped the rest. The calls of every block in a message are now coalesced
  into a single response carrying a `tool_calls` array, which is the shape
  OpenAI clients expect, and any text after the calls is released without a
  finish reason so the tool response stays the terminal chunk.

- Reasoning no longer hides a tool call on the MLX engine. Tool parsing runs
  downstream of the thinking parser, so a model that reasons before calling a
  tool sent its reasoning through the tool parser first; that text decided the
  message was not a call, and the marker that followed was never examined, so
  the caller received the raw markup as content. Reasoning chunks now pass
  straight through without taking part in that decision. This also means a call
  a model only contemplated inside its reasoning is no longer executed, matching
  the behavior the llama.cpp engine already had.

- `tool_choice` is now honored on the in-process engines. Only the served
  engines forwarded it to a server that acts on it, so an MLX or llama.cpp
  model ignored it entirely: a request sending `"none"` and asking for the tool
  by name returned the tool call on every attempt. The option is now applied
  before dispatch, so it means the same thing on every engine. `"none"` removes
  the tools from the request, and naming a single function narrows the offered
  tools to that one so the model cannot call a different tool than the caller
  asked for. `"required"` remains a best-effort instruction on the in-process
  engines, since forcing a call there would need constrained decoding.

- Tool calls whose markers arrive split across chunks are now recognized. A
  generation chunk is whatever the streaming detokenizer could resolve that
  step, not a token, so an opening marker that is a single token id still
  reaches the parser in pieces: `<tool`, `_`, `c`, `all>`. The parser tested
  each chunk on its own, so for most models the block never opened and the
  caller received the raw markup as message content with a `stop` finish
  reason. Observed on a Qwen model served by the MLX engine, where the model
  emitted a perfectly well formed call. Text is now scanned across chunk
  boundaries by carrying forward only the trailing run that could still become
  a marker, and the closing marker is matched against the accumulated block.
  That run is shorter than the longest marker, so ordinary answers stream with
  at most a few characters of latency, and the scan keeps looking after
  ordinary text has been released, so a model that writes a sentence before
  calling ("I'll check that.") still has its call recognized. The unmarked
  dialect opens on a brace, which also appears in prose, so there a call is
  recognized only at the start of the message; its distinctive marker still
  opens one anywhere. Text the model writes after closing a call is delivered
  rather than swallowed into the block, and a second call in the same message
  is recognized.

- Tool calling now works for Llama models on the MLX engine, and the shared
  text parser recognizes the dialects the other families write. Llama declares
  only its end-of-turn token as a stop token, not `<|eom_id|>`, which is how it
  ends a message that hands off to a tool, so generation ran past the end of
  the call and wrote the next turn's header into the answer text. Llama also
  writes the call as a bare JSON object with no opening marker, so nothing
  recognized it as a call at all: a caller offering a tool received JSON in
  `content`, `finish_reason` of `stop`, and no `tool_calls`. Skulk now stops at
  the message boundary for any model whose vocabulary has that token, and reads
  the whole block with a set of cross-family dialects covering Llama
  `<|python_tag|>` calls, Mistral `[TOOL_CALLS]` arrays, GLM
  `<arg_key>`/`<arg_value>` pairs, and an unmarked call object that is the
  entire message, alongside the harmony channels and `<tool_call>` blocks
  already supported.

- A model reaching for one of its own built-ins no longer surfaces as a tool
  call. Llama answers some plain questions with a call to `print`, and gpt-oss
  has `python` and `browser`; a caller has no implementation for those names,
  so a response naming no offered tool is now returned as ordinary content. A
  request that declares no tools may never receive `tool_calls`: the response
  is still scanned so a recognized block's dialect markers are stripped rather
  than delivered, but nothing comes back as a call, so a model writing
  something call-shaped, which is what a request asking for JSON output
  invites, cannot return `tool_calls` to a caller who offered none. Relatedly, text that opens
  like a call but does not parse as one, which is what a model answering in
  JSON looks like when tools are also offered, is returned as content instead
  of being reported as a generation error.

- Chat completions never return an empty body, and streaming responses always
  terminate. A task that ended without producing any output, for example after
  being cancelled, previously tripped an assertion inside the response
  generator; because the status is committed before the body streams, callers
  received HTTP 200 with zero bytes and every OpenAI-compatible client failed
  while parsing rather than reporting the real problem. The non-streaming path
  now returns the standard error object as its body, and the streaming path
  emits an error frame followed by `data: [DONE]` instead of closing without
  a terminator, which a client cannot distinguish from a dropped connection. A
  turn that produced text but never reported a finish reason is also treated
  as a failure rather than returned as a silently truncated completion.

- Streaming chat completions now carry `"object": "chat.completion.chunk"`.
  Every SSE frame previously carried `"chat.completion"`, the non-streaming
  discriminator, because one response model served both paths. Clients that
  read `choices[0].delta` directly were unaffected, which is why this went
  unnoticed, but clients that validate the discriminator reject such a stream
  outright, including the Vercel AI SDK's openai-compatible provider. The
  streaming and non-streaming responses are now separate models so the two
  cannot drift again. This changes bytes on the wire for streaming responses,
  toward the documented OpenAI format rather than away from it.

- Model execution authorization now follows the action that introduced the
  exact card. Signed registry publication authorizes repository code for every
  provenance class, explicit external-model addition authorizes its pinned
  card, and an installed card recorded from a card an earlier Skulk release
  shipped stays authorized by that release. Hugging Face
  additions that omit a revision resolve `main` once to a full immutable
  commit. Read and launch paths no longer fetch or persist unknown Hub cards as
  a side effect, and caller-specified exact placements must match current
  catalog truth rather than merely reuse its alias. The historical Model
  trust config, state, wire fields, and endpoints remain deprecated and inert
  for rolling compatibility. Historical executable custom cards with
  no immutable revision fail closed until re-added, and ordinary model-add
  responses now wait for their exact ordered catalog mutation before returning.
  Image, embedding, and speech inference endpoints translate an unknown catalog
  alias to HTTP 404 instead of leaking the strict lookup failure as HTTP 500.
  The elected master also revalidates quick and exact placement cards against
  command-ordered catalog truth, closing replacement/deletion races after an
  API node has prepared a placement.
  Executable installed cards without a registry identity must pin an
  immutable source revision, and
  installed custom-card sidecars no longer recreate catalog authorization after
  the operator deletes the custom card.
  Separate processor, vision-weight, assistant, and speculative-draft
  repositories must also carry their matching immutable revisions.
  The low-level explicit-download endpoint now requires operator authority and
  rejects shard cards that do not exactly match authorized catalog truth.
  Authorization comparison ignores only the signed snapshot publication stamp.
  Signed-card, revision, installed-sidecar, and artifact-manifest verification
  still fail closed.

- Pre-publication qualification cleanup now names the complete temporary card
  it owns, and the elected master compares that exact card before deleting the
  alias. An older or retried job can no longer remove a newer qualification
  replacement that reused the same model ID.

- Same-artifact signed card replacements now run the card-only installed-sidecar
  refresh before a staged-cache fast path can report the model ready. This
  prevents a newly approved replacement card from passing placement and then
  failing runner startup against the prior installed identity, without
  retransferring unchanged model bytes.

## [1.5.1] - 2026-08-30

### Changed

- Published the current stable `main` runtime through one coordinated desktop
  release: a signed and notarized Apple Silicon app, direct `amd64` and `arm64`
  Debian packages, the signed Foxlight APT repository, and the Homebrew cask
  all carry the same Skulk version and exact source provenance.
- The macOS menu-bar app now checks the canonical stable release manifest and
  offers the signed DMG when a newer stable version is available.
- The APT release gate now proves a clean `sudo apt install skulk` journey on
  both supported Linux architectures without starting or joining a cluster.

Skulk runtime and wire behavior are unchanged from 1.5.0; this patch release
provides a stable version boundary for the completed desktop distribution path.

## [1.5.0] - 2026-08-07

### Changed

- Redesigned the dashboard's dark mode around the Foxlight operator design
  system's Den palette, replacing the previous high-contrast scheme: indigo
  surfaces over a deep night canvas, a starlight accent for everyday
  interaction, and amber reserved for work actually in flight (RAM a model is
  holding, downloads in progress, attention badges). Light mode is unchanged.
  Both palettes share one token vocabulary, so components never branch on the
  theme name. Building the dashboard with `VITE_NIGHT_SKY=1` additionally
  crowns dark mode with the brand valley's star field (occasional shooting
  stars included, and the abstract mesh stands down); the default build ships
  a CSS-only night gradient with the mesh.

### Added

- Bundled ten checksummed English reference voices (Angus, Ember, Hannah, Ian,
  Jake, Kite, Rufus, Samson, Sydney, and Sylvie) for the validated Qwen Base,
  LongCat, and Fish voice-cloning cards. They appear through the ordinary voice
  catalog and resolve to local conditioning audio plus its exact transcript only
  inside the selected worker, with Kite as the shipped default. Qwen Base now
  ships the stable six-bit conversion; the unstable 0.6B CustomVoice and
  four-bit Base cards are no longer offered.

### Fixed

- Dashboard speech now prepares model turns for synthesis structurally rather
  than sentence-by-sentence alone: an unpunctuated block such as a bold story
  title gains terminal punctuation so it no longer bleeds into the following
  sentence, Markdown block and heading boundaries end a spoken segment even
  when the model omitted punctuation, emoji are stripped instead of being
  read aloud, and a horizontal rule becomes a brief audible pause on the
  streaming playback timeline instead of spoken dashes.

- Dashboard speech now sends completed turns and replay requests to batch-only
  TTS models as one synthesis call. Sentence-sized request queues remain
  reserved for cards that truthfully advertise streaming PCM, avoiding the
  repeated full-generation overhead that made LongCat and Fish playback
  unnecessarily slow.

- Supervised Linux updates now rebuild the dashboard with Skulk's bundled
  Node.js runtime. The launchd/systemd startup wrapper previously used bare
  `npm` even though the official installer uses the required pinned runtime.
  Linux nodes without a system Node.js installation therefore kept serving an
  old dashboard after successful code updates while logging non-fatal npm
  failures. Boot-time prep now reserves headless mode for explicitly API-only
  nodes and retains system npm only as a recovery fallback.

- Dashboard speech now sends the same deterministic seed for every generated
  sentence and replay segment. The public speech API and built-in TTS provider
  also accept an optional unsigned 32-bit seed, which the speech runner applies
  immediately before model generation; callers that omit it retain upstream
  advancing-random-stream behavior.

- Dashboard realtime STT Auto-send now submits final transcripts through the
  same chat-completions path as typed prompts. Voice turns retain the complete
  dashboard conversation, use normal generation limits, and share the same
  streaming, cancellation, and sentence-paced TTS behavior instead of creating
  a separate socket-local conversation capped at 256 output tokens.

- Omitted TTS `max_tokens` no longer inherits undersized upstream model
  defaults that hard-cut ordinary speech mid-word. Speech runners now apply a
  4096-token serving budget only to models that explicitly declare the control,
  while preserving caller-supplied limits and leaving unsupported models alone.

- The dashboard model-store page now retries transient registry and download
  request failures until it has both a successful registry snapshot and no
  active downloads. A brief API connection reset during a fresh-install model
  download can no longer leave the page stuck at "0 models in store" after the
  model was registered successfully.

- Disabled the Qwen3.5 2B MLX card's MTP sidecar after clean-install text and
  vision journeys showed repetitive generation until the output limit. The
  same shipped model now uses vanilla decoding, which completes both journeys
  normally while retaining its text, thinking-toggle, and vision capabilities.

- Fresh multi-node installs now converge their per-node bootstrap model stores
  on the elected master's routable store endpoint. Followers retry
  authoritative config sync through the startup window, stop superseded local
  store servers, and update dashboard and worker clients together, preventing
  dashboard download followed by placement on another node from downloading
  the same multi-gigabyte model from Hugging Face twice.

- Routed text-only requests on native MLX-VLM models through their language
  model instead of the multimodal outer model. This prevents Qwen3-VL text
  chats from producing long corrupted repetition while preserving the native
  image-generation path.

- Prevented a fresh node's startup download-progress scan from exhausting
  Hugging Face API limits by fetching metadata for every shipped model card.
  The scan now validates only models that have local files to resume or
  recover, so a user's first selected model receives the available request
  budget.

- Realtime STT admission no longer reports a ready runner as overloaded while
  cache-miss download lifecycle state is still converging across API nodes.

- Prevented the dashboard Settings panel from crashing when it reads the
  sparse `model_store` configuration generated by a fresh installation.

- Stopped unreachable per-interface IPv6 link-local probe candidates from
  flooding normal logs with misleading peer-down warnings.

- Fixed fresh Apple installs returning HTTP 500 for MP3, FLAC, OGG, and Opus
  speech output because `mlx-audio` expected an external `ffmpeg` executable.
  Skulk now ships a platform encoder dependency and exposes its bundled binary
  to speech runners when no system `ffmpeg` is installed.

- Fixed store-backed model launches exhausting a worker's filesystem while
  recently used staging data was still inside the 40 GiB warm-cache budget.
  Store transfers now serialize exact capacity admission with the byte
  transfer, include base and companion repositories, count resumable manifest
  bytes, and treat same-filesystem hardlinks as zero allocation. Skulk protects
  every active model transaction and live runner, evicts only idle copies in
  least-recently-used order until the exact additional allocation fits, and
  preserves 10 GiB of operating-system headroom. Canonical model-store
  downloads use the same serialized exact-byte admission without ever evicting
  authoritative artifacts, and direct Hugging Face fallback applies it to the
  actual model-cache filesystem instead of the unrelated staging cache. If any
  destination cannot meet its target, the placement receives an actionable
  failure before any more bytes are written.

- Kept fixed-window llama.cpp contexts at the safe 8192-token floor on
  unified-memory AMD APUs. Placement still uses their combined VRAM/GTT pool,
  but no longer misclassifies that pool as discrete VRAM and lets a large
  startup KV allocation OOM the node and its co-hosted model store. The shipped
  systemd unit also contains any future runner OOM to the child process instead
  of stopping the entire Skulk service.

- Fixed the documented launchd/systemd install step failing immediately after a
  successful one-command install because `uv` lived under `~/.local/bin` but
  the parent shell had not reloaded its PATH. Both service installers now
  resolve the same user-space tool locations as the runtime wrapper.

- Fixed fresh-install model-store startup failures caused by the old `58080`
  listener racing normal outbound connections in operating-system dynamic
  client-port ranges. The runtime, installer-generated config, dashboard, and
  docs now use the explicit `12415` default; existing configurations that set
  `store_port` remain unchanged.

- Fixed Fish Audio S2 synthesis returning speech unrelated to the input by
  pinning a minimal `mlx-audio 0.4.3.post1` maintenance carry of the upstream
  hidden-state generation fix.

- Fixed HTTP model-store staging progress to use the canonical registry byte total across fresh and resumed multi-file transfers, restoring the bounded fraction gate that prevents progress telemetry from flooding the ordered control plane (#520).

### Changed

- Redesigned the dashboard's Find Models dialog. Catalog rows now lead with the
  card's human-readable model name over a family monogram tile, show capability
  chips shared with the store table plus size and context metadata, and label
  store state with an explicit "In store" chip instead of bare check and arrow
  glyphs. Downloads start only from a labeled Download button (per quantization
  in the expanded size list), so clicking a row can no longer silently kick off
  a multi-hundred-gigabyte transfer. The family sidebar dropdown became a chip
  rail, and Hugging Face results gained author and popularity metadata lines.
  Rows carry the model's brand mark (or a monogram when no vector or bundled
  raster mark exists), quantization and artifact-format tiles, and a
  fleet-first ordering: models the local fleet can serve list first, and
  models needing more capacity move to a "Needs burst capacity" section with
  an amber Burst chip explaining whether size or artifact format exceeds the
  fleet. Burst rows stay fully downloadable; Hugging Face size verdicts prefer
  exact GGUF artifact sizes and metadata parameter counts, falling back to
  name-derived estimates marked as such. The Hugging Face trending list now
  sorts by Hugging Face's trending score instead of all-time downloads, gains
  a "Show more" pager, and rows surface task chips, gated-license markers,
  parameter counts, artifact sizes, and context lengths from the enriched
  `/models/search` response. Results also carry derivation lineage
  (finetune, quantized, merge, adapter, shown as a small classification
  tile on the row), tagged papers, languages, and architecture, and every
  discovery row links its exact Hugging Face repository. The row's info
  popover became a real dossier: it lazily fetches the model card's own
  description through the new `GET /models/card-summary` endpoint and shows
  lineage with a link to the parent repository, architecture, languages,
  license, and arXiv papers. A task chip rail on the search tab filters
  trending and search results by Hugging Face task (text, vision, STT,
  TTS, embedding, image generation) via the endpoint's `pipeline_tag`
  parameter. GGUF results expand into a per-quantization download chooser
  backed by the new `GET /models/gguf-quants` endpoint, and default GGUF
  selection now ranks companion artifacts (speculative drafters such as
  dspark/dflash files, imatrix calibration data) behind every real quant,
  so adding a repository can no longer silently stage a 10 GB drafter
  wearing the model's name.

- **Concurrent slots on the served llama.cpp engine no longer shrink each
  request's context window.** `SKULK_LLAMA_SERVER_PARALLEL` asks a node to serve
  N generations at once. Until now that came with a hidden cost: llama.cpp gave
  each slot only an equal share (`n_ctx / N`) of the model's context window,
  while Skulk's API kept advertising and admitting against the full window, so a
  prompt that fit could be truncated by the engine rather than refused. Skulk
  compensated by silently capping the requested slot count, which meant an
  operator asking for 8 slots could quietly get 2. The runner now launches the
  server with a unified KV cache above one slot, which gives every slot the
  whole window at no extra memory cost, and the declared slot count is honored
  exactly with no cap. Fresh installs now use the release-qualified 16-slot
  width instead of silently serving every request serially; an explicit
  `SKULK_LLAMA_SERVER_PARALLEL=1` retains the prior serial behavior. Above one
  slot, the slots share a single pool instead of holding private shares. Before
  each generation Skulk asks llama-server for the exact rendered prompt length,
  reserves that input plus the bounded maximum output, and queues until the sum
  fits. Reservation waiters are admitted FIFO so sustained short traffic cannot
  starve an earlier long request. A failed token-count probe reserves the whole
  pool and runs alone. This preserves real concurrency for bounded requests
  without allowing aggregate long-context traffic to terminate the server
  (#689).

- **The service template no longer pins a cluster namespace.** The installed
  `skulk.env` template used to set `SKULK_LIBP2P_NAMESPACE=foxlight-main`,
  which put every template-based install on one shared namespace while nodes
  launched manually with `uv run skulk` landed on the default namespace, so a
  serviced node and a manual node on the same network could silently fail to
  form a cluster. The template now leaves the namespace unset (the shipped
  default for every launch path) and documents it as the opt-in isolation
  knob for running multiple Skulk clusters on one network. Existing installs
  keep their env files; only fresh installs see the new template.

- **Speech translation is now a standard capability.** `POST
  /v1/audio/translations` no longer requires `SKULK_ENABLE_EXPERIMENTAL_MODE`
  or the `experiments.speech_translation` config flag; like every other speech
  endpoint, its only gates are model truth (a mounted card declaring
  `audio.supports_translation = true`) and instance availability. With this
  graduation no built-in experiment remains active: the entire `experiments`
  config section (`tts_streaming`, `stt_realtime`, `speech_translation`) is
  deprecated accepted-but-ignored compatibility surface, and the dashboard no
  longer renders an Experiments settings section. The experimental-mode gate
  machinery stays in place for future features.

- **Fresh installs now use the same Zenoh data plane as the E2E qualification
  fleet.** An unset `SKULK_ZENOH_DATA_PLANE` selects Zenoh instead of silently
  falling back to gossipsub. Zero-config startup binds a specific
  private-LAN or CGNAT fabric IPv4 (loopback when offline or public-only) and
  enables local multicast scouting; public listeners require an explicit
  `SKULK_ZENOH_LISTEN`. An explicit `SKULK_ZENOH_CONNECT` list retains the
  multicast-off routed-fleet posture. `SKULK_ZENOH_DATA_PLANE=0` remains the
  explicit compatibility fallback. The native bindings version advances so
  service updates rebuild the new discovery-aware Zenoh constructor before
  startup.

### Added

- **Stale machine-generated model cards no longer shadow bundled cards.**
  Cards generated by `POST /models/add` now carry a `generator_revision`
  stamp. At load, a stamped custom card older than the running generator is
  superseded by the bundled card for the same model id with a loud warning
  (a generated card is cached metadata plus generator logic, not operator
  intent; a stale one silently pinned models to outdated engine selection).
  Hand-authored cards, which carry no stamp, keep full override precedence,
  and stale generated cards with no bundled counterpart still serve with a
  regenerate suggestion.

- **A Zenoh-isolated node is now named, not silently broken.** Every node
  advertises `zenohConnectedPeers` on `nodeResources`: the live peer-transport
  count of its Zenoh data-plane session, sampled at each advertisement behind
  a startup grace window so normal mesh formation never trips it. A node
  advertising Zenoh with a trustworthy count of 0 while other live nodes run
  Zenoh receives the error-level `zenoh_isolated` health reason in `GET
  /state` (dashboard badge included) and logs a recurring local warning with
  the fix, closing the shape where a member that multicast scouting cannot
  reach (for example one joined over a routed or overlay network) looks
  healthy while every remote stream through it dies with transport errors.
  The native bindings version advances so service updates rebuild the
  peer-count introspection before startup.

- **Laguna S 2.1 on the llama.cpp engines.** The managed llama-server pin
  advances to b10092, whose window landed the Laguna 2 model family and the
  native DFlash speculative arc upstream. The served engine gains the
  `draft_dflash` speculative type for models upstream's DFlash drafter arch
  supports. A bundled card serves Poolside's official Laguna S 2.1 Q4_K_M
  (one 128 GB unified-memory node, or pooled across several llama-server
  nodes via RPC); the card ships plain decode because upstream's DFlash
  drafter arch does not yet implement Laguna's gated attention, so no
  available drafter artifact can load (#676 tracks re-enabling).

- **Custom GGUF cards use both llama.cpp engines.** Cards generated by
  `POST /models/add` for a GGUF repo previously stamped only the in-process
  `llama_cpp` backends, so they never used a node's llama-server (losing
  its concurrency slots) and were silently ineligible for every multi-node
  GGUF placement, since only the served engine pools nodes via RPC.
  Generated cards now mirror the bundled GGUF cards: both engines
  compatible, served tags preferred.

- **Remote members join the fabric as first-class nodes.** A node whose
  advertised addresses are unreachable from its peers (a NAT'd or proxied
  cloud container reachable only through the connection it dialed in on) is
  no longer a floating, unplaceable entry in the topology. Every node now
  records its live, authenticated fabric connections as topology edges in
  their own right, annotated `session: true` in `GET /state`; placement can
  select such a member while host selection never mistakes the session's
  observed endpoint for a dialable address. Advertised addresses that keep
  failing their reachability probe drop to a slower retry cadence instead of
  being probed every sweep, so a remote membership no longer floods logs
  probing paths that can never work (#662).

- **Nodes that cannot reach the model store download directly from Hugging
  Face.** Store staging previously assumed every member could reach the
  store host; a remote node outside the store's network starved with a
  placement it could never fill. The availability probe now distinguishes a
  store that answered from a store that is unreachable at the transport
  level (including persistent mid-transfer dropouts), and an unreachable
  store routes the download to the model's origin on Hugging Face with the
  card's pinned revision preserved, logged loudly so a misrouted LAN node is
  still noticed. A reachable store answering with an error remains a store
  failure and never silently bypasses the store as the source of truth
  (#657).

- **Bare-install NVIDIA nodes complete the CUDA engine lane on demand.** A
  GPU-cloud container or plain checkout that never ran the installer's
  engine step previously degraded to a CPU-tagged engine while the hardware
  probe plainly saw the GPU. Provisioning now installs the pinned Foxlight
  CUDA engine wheel on demand (gated on the wheel's compiled compute-
  capability floor, with resolution pinned to the Foxlight and PyPI indexes
  and immune to host-level index overrides), verifies the installed wheel
  before claiming success, and degrades to the Vulkan/tarball chain with a
  copy-paste remediation when anything fails (#661).

- **Wire-version discipline makes incompatible builds fail loudly at
  connect.** The networking layer's private-network key now always derives
  from a `NETWORK_VERSION` constant (with the optional cluster namespace
  layered on top), so two builds whose wire protocols differ refuse to
  connect instead of half-working as a node that syncs events yet never
  appears in membership. Every wire-surface change must bump the version or
  record a wire-neutral judgment in `rust/networking/WIRE_COMPAT.md`,
  enforced by CI. The service startup script now rebuilds the Rust bindings
  whenever a pulled commit touches the Rust tree or workspace manifests and
  re-executes itself after a self-update, so an auto-updating node cannot
  keep running stale wire code while reporting itself current (#659).

- **Telemetry diagnostics count publishes that reached nobody.**
  `GET /v1/diagnostics/telemetry` now reports `noPeerPublishes` (publishes
  that found no peers subscribed on the telemetry protocol) separately from
  transport-pressure failures, and a node with live fabric connections whose
  telemetry has sustainedly reached nobody logs a rate-limited warning
  naming the consequence: the node will not appear in membership. A lone
  node, where no-peer outcomes are the normal state, stays quiet (#660).

- **The speech fabric: text-to-speech, transcription, and realtime voice.**
  Mounted TTS models serve OpenAI-compatible `POST /v1/audio/speech`
  (including streamed MP3/PCM for cards with proven streaming support,
  static voice catalogs via `GET /v1/audio/voices`, and bounded multipart
  reference audio for supporting cards); mounted STT models serve
  `POST /v1/audio/transcriptions` (with typed SSE or progressive NDJSON
  streaming where a card proves it) and standard
  `POST /v1/audio/translations`. A realtime transcription provider pins a
  session to a mounted speech worker and feeds a true upstream streaming
  session over bounded ingress; `WS /v1/realtime` is the OpenAI-compatible
  multi-turn adapter over it (24 kHz PCM16, optional server VAD with
  barge-in, and an optional response pipeline through a mounted chat model
  and TTS voice), and `WS /v1/fabric/chains/speech` exposes the same bridge
  as an explicit speech-to-chat-to-speech composition surface. A built-in
  WebRTC VAD provider emits typed turn boundaries on every production API
  node. The dashboard gains a full voice loop: assistant speech playback
  and microphone capture that uses realtime transcription when the mounted
  card supports it. Speech input and output ride dedicated node-addressed
  data paths, never the event log.

- **The vLLM served engine: the GPU concurrency fast path.** The worker can
  launch an external `vllm serve` process and proxy its OpenAI HTTP API as
  a second served-backend engine. Continuous batching and paged attention
  hold latency flat under concurrent load where single-stream engines
  collapse; the engine coexists with the llama.cpp engines and placement
  picks per hardware and expected concurrency. Single-node text generation
  in this first slice; enable per node with `SKULK_VLLM_BIN` or the
  installer's `--with-vllm`.

- **Concurrent serving on llama-server, with dynamic context.** The served
  llama.cpp engine now dispatches requests concurrently (`--parallel`
  slots behind a shared bounded-dispatch mixin), and the serving context is
  sized dynamically from placement-time memory fit instead of a fixed
  ceiling: discrete-VRAM nodes lift to the card's maximum where it fits,
  while nodes without discrete VRAM keep the conservative floor. GGUF model
  cards now prefer the served engine so concurrent serving is the default
  GGUF path.

- **Performance envelopes (observe-only).** The API node records one
  observation per completed generation into a bounded in-memory registry
  keyed by hardware, model, engine, and quantization, bucketed by in-flight
  concurrency at admission: p50/p90 time-to-first-token, decode rate,
  aggregate throughput, and a knee estimate. Exposed at
  `GET /v1/diagnostics/performance-envelopes` (with a cluster fan-out) and
  the dashboard Performance tab; deliberately off the event log and
  telemetry gossip.

- **Generated output rides an explicit stream lifecycle.** `DATA`-plane
  frames now carry `started -> chunk* -> completed|failed|cancelled` with
  per-command sequencing: the API orders and deduplicates frames, converts
  unresolved gaps into terminal transport errors with producer
  cancellation, and remote egress uses bounded independent per-command
  workers so one slow consumer cannot stall another stream. Extension
  provider media has the same contract on its own `PROVIDER_DATA` family,
  including client-streaming and bidirectional providers with caller
  half-close.

- **Model search across Hugging Face from the dashboard.** The model-store
  search can look up repositories and files directly on Hugging Face,
  so adding a model no longer requires leaving the dashboard to find the
  artifact.

- **Node Facts, derived capability, doctor, engine provisioning, and a
  one-command installer (the "skulk just works" program, #614).** Detection
  now creates serving capability and configuration overrides it, with every
  disagreement loud. One probe pass per process gathers a typed record of
  observed hardware (all GPUs, all vendors), observed software (importable
  dependencies, engine binaries and what they can drive via
  `llama-server --list-devices`), and declared `SKULK_*` configuration;
  backend derivation consumes it and advertises capability conflicts on node
  telemetry, `nodeHealth`, and the dashboard. A GPU node without backend env
  no longer serves silently on CPU (#609); an NVIDIA node missing
  `nvidia-ml-py` is loudly degraded and the binding is now a hard Linux
  dependency (#612); an invalid engine-binary override is named instead of
  read as unset (#462). `skulk doctor` runs the environment contract on
  demand with consequence-stating verdicts and `--fix` remediation, and its
  documentation is generated from the check registry. On Linux, Skulk
  provisions a pinned, checksum-verified upstream llama-server build on
  demand (`SKULK_LLAMA_SERVER_BIN` still overrides;
  `SKULK_NO_ENGINE_AUTOPROVISION=1` opts out), and `install.sh` takes a
  fresh macOS or Linux box to a working node in one command. On NVIDIA
  Linux GPU nodes, the preferred managed engine source is a pip-installable
  wheel built from pinned upstream source in Skulk's own CI:
  `skulk-llama-server-cuda` (NVIDIA; CUDA runtime from NVIDIA's official
  PyPI packages) and `skulk-llama-server-vulkan` (AMD; Khronos loader
  bundled), both carrying sigstore build provenance and published to the
  Foxlight wheel index at `wheels.foxlight.ai` (the authoritative source;
  the Vulkan wheel is additionally mirrored to PyPI), with a workflow guard
  keeping the engine pin, wheel versions, and installer in lockstep.

- **Explicit, auditable cluster heartbeat.** Nodes now publish a dedicated
  telemetry heartbeat instead of making liveness an accidental side effect of
  collector cadence. The master warns before the prune window, retains ordinary
  telemetry and control events as fallbacks, and records every deciding signal
  age in `NodeTimedOut` so a removal remains explainable after replay (#448).

- **Telemetry can no longer congest correctness-critical control traffic.**
  Local producers enter a bounded latest-value admission map and telemetry uses
  its own Python egress loop plus a dedicated gossipsub protocol and per-peer
  handler queues. Intermediate download progress now rides this lossy plane;
  only completed and failed outcomes remain in event-sourced `State`, with
  attempt identities preventing a late progress sample from overriding a
  terminal or reset decision. `GET /v1/diagnostics/telemetry` reports aggregate
  admission, coalescing, drop, queue, failure, byte, and age metrics (#565).

- **Placement previews expose every valid host, not just the ranking
  winner.** `GET /instance/previews` now includes per-host single-node
  previews marked `alternative: true` for each host that passes admission
  but lost the planner ranking, and the dashboard placement dialog derives
  node eligibility from the planner's answers instead of a chip-family
  heuristic. Previously a heterogeneous fleet showed only the ranked pick
  (typically the largest free GPU) as placeable, and the heuristic rendered
  a CUDA node's pill as unable to run GGUF while the planner was placing
  GGUF on it (#557).

- **Nodes can name themselves, and CUDA devices get their own topology tile.**
  `SKULK_NODE_NAME` overrides the gossiped display name ahead of the
  hostname/Computer Name fallback, so containers and rented GPU pods (whose
  runtime-random hostnames cannot be changed without privileges) identify
  themselves properly in the dashboard. Nodes whose telemetry reports an
  NVIDIA accelerator now render as a spark-style CUDA device tile with the
  NVIDIA wordmark, in the same visual family as the Mac and AMD tiles,
  instead of the generic hexagon (#555).

- Prebaked CUDA pod image (`deployment/cuda/Dockerfile`, published to GHCR as
  `skulk-cuda-pod` by the `cuda-image` workflow): carries the CUDA
  llama-cpp-python wheel, `llama-server` + `ggml-rpc-server` binaries, uv,
  and the Rust toolchain, so a rented GPU pod goes from create to serving in
  minutes (`/opt/skulk/pod-bootstrap.sh <ref>`) instead of the ~1 hour
  install recipe. The recipe (`install-deps.sh`) remains the from-scratch
  path for arbitrary driver-equipped machines.

- NVIDIA / CUDA node support (platform plumbing): a passive NVML telemetry
  collector (`utils/info_gatherer/nvidia_gpu.py`) fills the normalized
  accelerator profile on NVIDIA nodes (the Linux GPU monitor tries AMD
  sysfs first, then NVML), and `deployment/cuda/install-deps.sh` provisions
  a driver-equipped machine (e.g. a rented GPU pod) into a serving node
  with the CUDA llama-cpp-python build and optional CUDA `llama-server`.
  Backend advertisement reuses the existing `SKULK_LLAMA_CPP_BACKENDS=cuda`
  declaration with build cross-checking.

- Opt-in field telemetry (off by default): a first-run dashboard consent
  modal and permanent Settings toggles control anonymous performance and
  reliability samples (model id, hardware class, timing, token counts,
  failure classes; never prompts, outputs, or machine identity). Consent
  persists in `skulk.yaml`; `GET /v1/telemetry/preview` shows the exact
  pending batch; `SKULK_TELEMETRY_DISABLE=1` hard-disables per node.

- **Extensions can call capabilities (the generic call verb).** The unary loop
  of the provider surface is complete: a provider extension that implements
  `handle_call` becomes callable, and any extension invokes a discovered
  capability with `ExtensionContext.call_capability(node, id, version,
  revision, payload)`. Calls are node-addressed and direct (the master is never
  in the hot path; nothing is event-sourced), pin the exact `id@version` plus
  the descriptor revision digest from discovery so a drifted contract is
  rejected instead of misinterpreted, and are schema-validated in both
  directions (bounded JSON Schema 2020-12 validation that never fetches remote
  references). Every failure is a typed, machine-readable error code on the
  result rather than an exception. Calls are bounded: a deadline (default
  30s), 1 MiB payload and result caps, and a per-node concurrency bound that
  rejects excess calls as `overloaded` instead of queueing them. Served over
  the new `POST /v1/capabilities/call` endpoint; calling the local node is an
  in-process fast path with identical guards. The reference echo provider now
  serves calls end to end.

- **Extensions can serve self-describing capabilities (the provider role).**
  Skulk cannot enumerate future plugin capabilities, so it standardizes the
  description instead: a provider extension publishes one `CapabilityDescriptor`
  per capability it serves, carrying the capability id, a semantic version, a
  human/LLM-readable description, JSON Schemas for input and output, the call's
  I/O mode (`unary`, `server_streaming`, `client_streaming`, `bidirectional`),
  and a content revision digest that detects any drift in the published shape.
  Discovery is two-layered: the descriptor's id is auto-advertised as the node's
  telemetry capability tag (cheap, gossiped), and the full descriptors travel on
  demand via `ExtensionContext.describe_node(node_id)` or the new
  `GET /v1/capabilities` endpoint (heavy, fetched). Providers get an `on_start`
  startup hook (a pure provider has no chat hook through which to reach the
  context), and `withdraw_capability(tag)` reverses an advertisement, with the
  telemetry publisher emitting one final empty reading when a node's last tag is
  withdrawn so peers clear their entry instead of holding a stale value. A
  reference provider lives at `examples/extensions/echo-provider/`.

- **Extensions get telemetry-plane access (read + advertise).** First-class
  fabric citizenship expressed as plane access: a plugin can now both discover
  the cluster it belongs to and announce what it offers.
  - `ExtensionContext.read_cluster()` returns an immutable, per-node snapshot of
    the telemetry plane: each node's backends, participation role, accelerator
    vendor, Skulk version, RAM, liveness, and any capability tags peers
    advertise. The call is a pure in-memory snapshot (no network I/O, no
    mutation), and every field is `None`/empty until that reading has arrived.
  - `ExtensionContext.advertise_capability(tag)` publishes an opaque capability
    tag (for example `"memory"`) onto the telemetry plane so peers discover it
    the same way native nodes advertise their backends. The tag surfaces in
    every peer's `read_cluster()` snapshot under `ClusterNodeView.capabilities`.
    Advertising is additive and idempotent; the tag keeps being gossiped
    (last-write-wins) until the node leaves the cluster.

### Fixed

- **Topology nodes minted by an edge alone are reaped with their last
  edge.** A fabric connection can be the first the cluster hears of a peer,
  creating its topology entry before the peer publishes any node
  information. A peer that disconnected without ever becoming a member left
  that entry behind forever, because the membership timeout only reaps nodes
  it has heard from; a crash-looping box could litter the graph with a new
  phantom entry per restart attempt. Deleting the last edge pointing at a
  never-a-member node now removes the node itself, cascading through any
  dangling edges the dead peer emitted that nobody remains to delete; real
  members are untouched. Session edges are additionally emitted only for
  current members, and each node re-emits its live member edges if state
  loses them, so a timed-out peer's lingering socket cannot re-mint a
  phantom while a recovering peer's edge returns within one sweep of its
  membership republication (#671).

- **The dashboard node card shows VRAM for discrete-GPU nodes.** The card's
  memory figure treated any reported VRAM as a unified-memory carve-out and
  added it to system RAM, so a discrete-GPU node on a big-memory host
  displayed host RAM plus VRAM (a 45GB A40 on a 512GB cloud host read
  548.5GB) when VRAM governs what the node can serve. Discrete GPUs now show
  their VRAM pool used/total with an explicit label, classified by the same
  GTT-aperture signature placement uses, so discrete AMD cards are handled
  correctly alongside NVIDIA; unified-memory nodes (Apple, AMD APU
  carve-out) are unchanged. Placement admission was never affected (#669).

- **Automatic repair re-placements honor the operator's node exclusions.** A
  placement created with `excluded_nodes` stamps those exclusions onto the
  instance, so when a node dies and the master re-places the instance, the
  repair search still avoids the operator's excluded nodes instead of
  silently forgetting them (#658).

- **A served-MTP model with a missing speculative draft serves without
  speculation instead of crashing.** When a served card declares a
  cross-repo draft (`served_spec_draft_repo`/`served_spec_draft_file`) whose
  GGUF is not on disk, the `llama_server` runner used to raise `FileNotFoundError`
  at launch and crash the instance. The draft is a best-effort companion (a
  failed cross-repo co-fetch is swallowed and the base is still marked
  complete), so a declared-but-absent draft now degrades to plain decode: the
  runner drops `--spec-type`/`--model-draft` and logs a warning rather than
  failing a loadable model (#574, sharpens #554).

- **The CUDA pod entrypoint wires an injected `HF_TOKEN`.** A Hugging Face
  token passed as the `HF_TOKEN` pod environment variable (same pattern as
  `PUBLIC_KEY`) is now persisted to the canonical Hugging Face token file so
  skulk's downloader authenticates every model fetch. Without it, downloads
  from gated or Xet-backed repos fail and a `--ensure-store-downloads` run
  stalls on a download that never starts (#575). The prebaked image must be
  rebuilt to pick up the new entrypoint.

- **Multi-homed peers no longer churn connections on every weak ping or dead
  link-local retry (#401).** mDNS still tries every advertised path once so a
  reachable Thunderbolt link is retained, but once another path connects,
  failed link-local addresses retry once per minute instead of every five
  seconds. A socket now requires three consecutive five-second ping failures
  before teardown. Routable paths, API reachability discovery, and real peer
  loss retain their normal behavior.

- **Retained event-log replay no longer arrives as an unpaced 10k-event
  burst.** The master coalesces replay requests onto one background worker,
  emits the retained tail in bounded paced chunks without blocking command
  processing, and warns when the event log grows at an elevated rate while
  the cluster has no active task or download. This removes the replay
  amplifier that could turn slow periodic event growth into follower flaps
  and repeated state-sync storms (#449).

- **Realtime Fabric speech replies cannot generate indefinitely before TTS.**
  Automatic chat responses now enforce a configurable 1-4096 output-token
  ceiling (256 by default) and disable hidden reasoning unless explicitly
  requested, so a model that does not emit EOS or spends its budget reasoning
  cannot consume the entire WebSocket deadline or leave the selected speech
  participant without visible text.

- **Abandoned Zenoh DATA streams no longer retain admission forever.** Each
  remote command queue has a renewed-on-frame 30-minute resource lease. An
  omitted terminal now tombstones and closes the stream, releases owner and
  process admission, best-effort emits a correctly sequenced typed failure, and
  increments global/per-owner `idleStreamReclaims` diagnostics instead of
  leaving an empty active queue until process restart (#567).

- Control-plane saturation can no longer starve master election: election messages
  use dedicated Python egress plus an isolated libp2p gossipsub protocol and
  handler queue, while a deduplicated legacy copy preserves rolling upgrades.
  Repository download callbacks are bounded, coalesced, terminal-ordered, and
  aggregate-only on the event path; queue-pressure logs are rate-limited and
  omit failed payloads.

- **GPU llama.cpp nodes self-heal a pruned inference wheel at startup.** A node
  that declares a GPU llama.cpp backend builds its `llama-cpp-python` wheel
  from source; `uv sync --inexact` preserves a present wheel, but could not
  restore one that a plain `uv sync` (run by hand or another tool) had pruned,
  leaving the node silently unable to import `llama_cpp` and dropping it out of
  all GGUF and served-MTP placement with no error. The startup script now
  verifies the wheel after sync on a GPU node and rebuilds it from source once
  (Vulkan for AMD, CUDA for NVIDIA) if it is missing or CPU-only. Non-fatal and
  single-shot: the node still serves without the in-process GGUF engine if the
  rebuild fails, and the common case (wheel present) skips it (#568).

- **Cluster observability answers fast and accounts for every node.** The
  diagnostics fan-out probed each peer address with a patient retry policy
  meant for targeted lookups, so a single unroutable advertised address
  (an overlay-joined node, a docker bridge, a dead interface) stalled the
  whole observability surface for ~18 seconds; fleet-wide sweeps now use a
  fail-fast single-attempt policy (measured 18.4s -> 3.3s on a six-node
  fleet with unroutable candidates). Peers with no reachable API route now
  appear in the response as explicit failures instead of silently vanishing,
  so a node that joined over an overlay keeps an observability presence
  (#558).

- Text-generation compatibility endpoints now reject mounted TTS-only and
  STT-only model cards before command dispatch, preventing modality mistakes
  from reaching or restarting speech runners.

- **llama.cpp engines now report generation statistics.** Chat completions
  served by the in-process `llama_cpp` engine and the served `llama_server`
  proxy attach real `generation_stats` (prompt/generation token counts and
  tokens-per-second) to the terminal chunk, as the MLX engine always has.
  `llama_server` uses the server's own engine-side timings when available
  (requested via `timings_per_token`), falling back to proxy-side wall-clock
  phases; the in-process engine measures prefill/decode phases around its
  stream. Previously every request from these engines carried
  `stats=None`, leaving the dashboard, field telemetry, and harness
  `skulk_*_tps` metrics blind on GPU/Linux nodes (#532).

- **Store-host staging no longer doubles disk usage.** Staging a model from a
  local store into the worker staging directory hardlinks each file instead
  of copying when both live on the same filesystem (store files are immutable
  once registered and staged files are never mutated in place), falling back
  to a copy across filesystems. Previously a 26GB GGUF needed 52GB of free
  disk to stage on a store-host node, and the staging copy could fail with
  ENOSPC after a successful store download (#533).

- **Pooled (multi-node) GGUF placement no longer caps unified-memory nodes at
  their BIOS VRAM carve.** Admission for RPC placements previously sized each
  node against a VRAM-carve-only figure, which falsely refused pooled models
  on AMD Strix Halo nodes: the carve is not an allocation boundary on a
  unified-memory APU (the GPU maps system RAM through GTT), and the figure
  was further deflated by transient `vram_used` readings. Pooled admission
  now uses the same UMA-aware usable-GPU figure as single-node placements.
  Proven live on a Strix Halo pair: a pooled gpt-oss-120b placement,
  previously refused with the donor capped at "17.7GB (usable GPU VRAM)",
  loaded 40.6GB on the driver and 22.8GB on the donor and served coherently
  at 44 tok/s decode. A node in an RPC cycle whose accelerator telemetry has
  not arrived still surfaces as info-pending rather than falling back to the
  system-RAM formula.

## [1.4.1] - 2026-07-06

### Added

- **The dashboard works from a phone.** At phone widths (480px and below)
  every view adapts to a single-column layout: the header collapses into an
  animated hamburger menu carrying the navigation, observability, settings,
  and theme controls; the model store table becomes stacked cards; the
  conversation-history and active-instances panels open as drawers over the
  content (one at a time, fully opaque, dismissed by tapping the dimmed
  backdrop); observability takes over the full screen and sizes itself to the
  real visible area on iOS Safari; the cluster topology scales its node cards
  and thins the background mesh for the smaller canvas; and the chat input
  reflows with the model selector on its own line. Verified with headless
  sweeps at 360px, 390px, and 414px showing no horizontal overflow on any
  view. A new documentation page, "Manage Your Cluster from a Phone"
  (`website/docs/mobile-dashboard.md`), covers the mobile layout and
  remote access, with Tailscale as the recommended remote-access shape.

### Fixed

- **The chat scroll-to-bottom button works.** In any fresh session, the
  scroll-position restore logic re-armed itself off the user's own scrolling
  and yanked the pane back, cancelling in-flight smooth scrolls; the button
  visibly did nothing. It also passed its click event where a scroll behavior
  belongs, and stacked above the mobile drawers instead of beneath them. All
  three fixed; smooth scrolling in chat is reliable again generally.

- **The observability Node tab reports each node's own Tailscale state.** It
  previously queried the dashboard-serving node's local Tailscale status and
  displayed it for every node in the cluster. The reading now rides each
  node's diagnostics bundle. The Tailscale probe is TTL-cached on the API
  node, and a probe child that outlives its timeout is killed and reaped
  instead of leaking one stuck subprocess per poll. A spurious "current
  master is not a placement node" warning that fired on normal topologies
  was removed.

- **GGUF engines now report runner phases to observability.** The `llama_cpp`,
  `llama_server`, and RPC-donor runners emitted no runner-phase diagnostics at
  all, so the dashboard's observability Live tab sat at "created" forever for
  any placement on those engines (every GGUF placement on a GPU/Linux node).
  All three now record the same lifecycle the MLX runner does: task
  acknowledgement, model load (server spawn for the served and donor shapes),
  ready, generation start, completion or cancellation, errors including a
  server subprocess dying behind the runner, and shutdown teardown.

- **The dashboard header shows the real Skulk version.** The UI version was
  baked at build time from the dashboard's own `package.json`, which had
  silently drifted (it still said 1.3.0 through two releases). The build now
  reads the version from the repo root `pyproject.toml`, the single source
  of truth the release process bumps, so the UI can never drift again. The
  dashboard `package.json` version is no longer read by anything.

## [1.4.0] - 2026-07-05

### Added

- **Multi-node GGUF inference: memory pooling across GPU nodes.** A GGUF model
  that fits no single GPU node but fits the combined GPU memory of several
  `llama_server` nodes now places and serves as a driver-plus-donors pair: one
  driver node runs `llama-server --rpc donor:port,...` and holds the model
  file, each donor runs a small `ggml-rpc-server` that lends its GPU memory,
  and llama.cpp splits the weights and KV across the pooled devices itself.
  Placement admits pooled models against each node's VRAM carve (measured:
  RPC allocations never use the Strix UMA/GTT spill), picks the biggest-VRAM
  node as the driver, and stamps routable donor endpoints chosen from the
  observed connectivity (preferring a USB4/Thunderbolt link when present;
  link-local addresses are rejected). Single-node placement is always
  preferred whenever the model fits one node. The multi-node cycle rule also
  fixes a latent placement hole where a card compatible with several engines
  could admit a cycle mixing nodes that cannot form one ring (#414).
  Text-generation GGUF model cards gained `llama_server` compatibility so the
  catalog can pool; per-card backend preferences are unchanged pending
  in-process vs served single-node measurements. New env var:
  `SKULK_RPC_SERVER_BIN` (optional; defaults to the `ggml-rpc-server` next to
  `SKULK_LLAMA_SERVER_BIN`). (#328)

- **Cards declare model truth; platform limitations moved to code.** A model
  card's `compatible_backends` now records only which engines the model's
  artifacts run on. Capabilities our runners cannot yet exploit (currently:
  the served llama.cpp engine cannot load a vision model's projector) are
  gated in a code-level capability table (`platform_compatible_backends`)
  applied by placement and worker engine resolution, so a vision model never
  lands where its advertised capability would silently degrade, and cards
  need no edits when the platform catches up. Backend fallback resolution
  now orders CPU compute tags after GPU tags when a card expresses no
  explicit preference.

- **Extension (plugin) API.** Skulk now discovers separately installed Python
  packages through the `skulk.extensions` entry-point group at startup and
  calls them at well-defined serving-path hooks: a chat-request transform
  before cluster dispatch and a completed-response observer after streaming
  ends, with an `ExtensionContext` giving in-process access to the cluster's
  embedding serving. Extension calls are guarded (a raising extension is
  logged and skipped rather than failing the request), extensions never own the
  response stream (Skulk accumulates and hands observers an immutable
  summary), and version gating refuses plugins whose `skulk_requires`
  specifier does not match the running Skulk. `SKULK_EXTENSIONS_DISABLE=1`
  is a node-local kill switch. No extension installed = Skulk unchanged.

### Fixed

- **Joining a cluster no longer triggers a connectivity-gossip storm.** Workers
  previously re-emitted their connectivity readings on every gather tick, so a
  long-lived cluster accumulated a huge replay tail that a joining node had to
  ingest all at once, saturating send queues and flapping nodes (worst on AMD
  nodes joining a mostly-Mac fleet). Connectivity events are now emitted only
  when the readings actually change, and node liveness (pruning plus the
  dashboard health indicator) rides telemetry freshness instead of event-log
  heartbeats. (#447)
- **Linux network interfaces are now typed.** Interface classification
  previously worked only on macOS, so every Linux NIC reported `unknown` and
  the Thunderbolt-first address prioritiser could never fire between two Linux
  nodes. Linux interfaces are now classified via sysfs (thunderbolt, ethernet,
  wifi), so a USB4/Thunderbolt link between GPU nodes is preferred
  automatically. (#450)
- **Placement previews report the instance shape that would actually serve.**
  A preview used to echo the requested instance meta even when placement would
  mint a different shape; the preview now derives its meta from the minted
  instance itself. (#452)
- **A node's failed download no longer poisons future placements.** Recovery
  from a terminally failed model download now resets that node's download
  record; previously the stale failure lingered in session state and condemned
  every later placement of the same model touching that node (observed live:
  one out-of-disk error kept killing fresh placements long after space was
  freed, until a whole-fleet restart). (#454)
- **A worker refusing a placement now falls back instead of giving up on
  heterogeneous clusters.** When a node refuses its shard (for example the
  memory fit guard) and no wider cycle exists, the master now retries the
  model at single-node width excluding the refuser, instead of tearing the
  placement down permanently. A refusal against that fallback is terminal
  (bounded at two hops, never an oscillation), and terminal teardown also
  cancels the model downloads the doomed placement started. (#455, #456)
- **Cluster listener ports moved out of the OS ephemeral range.** Ring,
  coordinator, and RPC donor ports are now allocated from a reserved band
  below both the Linux and macOS ephemeral floors and exclude ports already
  held by live instances, eliminating bind collisions with short-lived OS
  connections; port exhaustion now fails placement loudly instead of looping.
  (#457)
- **A served engine or RPC donor process that dies between requests is now
  detected.** The worker polls subprocess liveness between tasks, so a
  crashed `llama-server` or `ggml-rpc-server` marks the runner failed (with
  the subprocess log tail in the error) instead of leaving a Ready runner
  over a zombie that wedges the next request. (#451)
- **Bundled model cards audited end to end; every finding fixed and gated.**
  A full audit of the 136 bundled cards (schema, cross-field invariants,
  capability resolution, and a live check of all 148 referenced Hugging Face
  repos and file paths) found and fixed: the Ornith 1.0-35B MLX card pointed
  at a deleted repo and now uses the official `mlx-community` conversion
  (structurally identical, values re-derived from the new artifacts); the
  Qwen3 family capability default forced a thinking contract onto
  instruct-only variants that explicitly declare no thinking (five bundled
  Instruct-2507 / Next-Instruct cards resolved wrong; the resolver now
  respects explicit card capabilities while keeping the auto-imported-card
  default); seven cards (DeepSeek V3.1/V3.2, gemma-3n, gemma-4-e4b) were
  missing `context_length` and three Nemotron-3-Nano cards were missing
  `num_key_value_heads`, all filled from each repo's real config; and two
  GLM-5 card filenames did not match their model IDs. Every static audit
  invariant now runs as a per-card test gate, so a bad bundled card fails CI
  instead of shipping.

## [1.3.1] - 2026-07-01

### Added

- **Complete, capability-accurate model cards for the whole store.** Every model in
  the store now has a card, and every committed card is complete against the current
  `ModelCard` schema with each property derived from the model's real capabilities
  (structural fields from the HF `config.json` via `fetch_from_hf`, capability fields
  from the HF model card). Added cards for previously-uncarded store models
  (Qwen3-4B / Qwen3-4B-Instruct-2507 / Qwen3.6-35B-A3B, Devstral-Small-2-24B,
  Moonlight-16B-A3B, and the GGUF serving models gpt-oss-20b/120b, Qwen2.5-7B,
  Llama-3.3-70B, Qwen3-Coder-30B, gemma-4-31B, Llama-3.2-1B, Qwen2-VL-2B). Audited
  and corrected the existing cards, including capability fixes grounded in the real
  models: Step-3.5-Flash is always-reasoning (no thinking toggle) and several Qwen
  VLMs were missing their vision section. Cards advertise only what the serving
  engine can actually deliver, so served-MTP GGUF cards stay text-only (the
  llama_server engine has no vision projector) and the gemma-4 GGUF card keeps its
  reasoning even though the in-process llama_cpp path does not yet split it.

- **Dashboard renders AMD Ryzen AI Max nodes as their own device.** The topology
  graph and cluster cards now draw a dedicated AMD Strix Halo glyph (detected from
  the SoC/chip string) instead of a generic node or a Mac, and AMD APU nodes report
  their full unified memory (the VRAM carve-out plus system RAM) the same way Macs
  report unified memory, rather than only the system-RAM slice.
- **Running-instance cards show every placement node and its status.** A multi-node
  instance card now lists all of its nodes with per-node state (ready, loading,
  failed, and so on) instead of a single node, so a lagging node is obvious during
  load.
- **`GET /v1/models` reports a model's speculative-decoding companions.** Each
  entry's `runtime` section now includes `mtp_sidecar_repo`, `assistant_model_repo`,
  and `served_spec_draft_repo` when the card declares them, so clients can tell a
  placeable model apart from its drafter or MTP-head companion.

- **Store-delete now evicts worker-staged copies cluster-wide (#427).** Deleting a
  model from the store (`DELETE /store/models/{model_id}`) previously removed only
  the store host's canonical copy; workers cache their own staged shards
  independently, so the deleted model lingered on worker disk until LRU pressure.
  The API now broadcasts a fleet-wide `EvictStagedModel` command after a successful
  store-delete: every node drops its local staged copy and the model's download
  entries are cleared from cluster `State`, so the planner re-stages on a future
  placement instead of loading deleted files.

- **Served-backend engine (`llama_server`) with native MTP speculative decoding.**
  A new inference-engine class that launches an external `llama-server` subprocess
  and proxies its OpenAI HTTP API, coexisting with the in-process `mlx` and
  `llama_cpp` runners. This unlocks llama.cpp's native multi-token-prediction
  (`--spec-type draft-mtp`) for models that ship MTP heads (Qwen3.6, DeepSeek,
  GLM, Kimi, Nemotron), which is not reachable from the in-process Python binding.
  Routed per model via a card's `compatible_backends` and configured with the
  `served_spec_type` / `served_spec_n_max` runtime fields; enabled on a node by
  pointing `SKULK_LLAMA_SERVER_BIN` at a `llama-server` binary. Measured 2.19x on a
  dense Qwen3.6-27B on a Strix Halo (Radeon/Vulkan).

### Changed

- **The placement modal only offers options that apply to the model.** Networking
  (MLX Ring / Jaccl) is hidden for single-node GGUF models (the llama.cpp and served
  engines have no MLX transport to pick); the node selector (exclusion pills and the
  count slider) appears only when more than one node can host the model; and nodes
  that cannot run the model (wrong engine or hardware) are shown disabled instead of
  clickable.
- **The model store no longer presents drafters and MTP-head sidecars as launchable
  models.** Speculative-decoding companion repos (a separate draft model, or an MTP
  prediction-head sidecar) now carry a "Drafter" or "Sidecar" badge and have no
  launch, placement, or optimize actions, because they are downloaded and loaded
  automatically with their parent model. The OptiQ (mlx-optiq) optimize action is
  also hidden for GGUF models, since it only applies to MLX weights.
- **The bundled Qwen3.6-27B MTP card now points at `unsloth/Qwen3.6-27B-MTP-GGUF`**
  instead of a small community mirror that HuggingFace throttled to roughly 1 MB/s.
  The 17 GB weights previously never finished downloading into the store (they were
  re-attempted from near-scratch on every placement); the well-provisioned unsloth
  repo downloads and finalizes in a few minutes so the store copy persists and
  re-stages instantly. Same base model, same native multi-token-prediction heads,
  same `--spec-type draft-mtp` path.

### Fixed

- **Correct engine labels and device glyphs across the dashboard.** Served
  (llama.cpp / `llama-server`) instances were mislabeled "Pipeline / MLX Ring" and
  were missing their MTP badge on the instance card, the model-store card, and the
  store's ready-hover card. The engine is now derived from the model card's backends,
  so GGUF and served models read as "llama.cpp" and draw the correct AMD device glyph.

- **Large model downloads no longer time out mid-transfer.** The download session's
  `long` timeout profile applied a fixed 30-minute `total` cap to the entire file
  transfer, so a multi-GB GGUF that was downloading fine failed partway through
  once it outlasted the cap (a 17 GB model at ~7.5 MB/s hit the cap at ~80%,
  surfacing only as an empty-string `TimeoutError`; larger models like the 62 GB
  gpt-oss-120B GGUF would fail sooner in percentage terms). Large file-body
  downloads now have no `total` cap and are instead policed by `sock_read` /
  `sock_connect` inactivity timeouts: a genuinely stalled connection still times
  out and retries (resuming from the `.partial`), while a slow-but-alive transfer
  of any size completes. The worker-side wait for a store download
  (`request_and_wait_for_download`) is likewise now progress-aware: its timeout
  is a stall timeout (max time without progress), not a total cap, so the worker
  no longer gives up on a live, still-progressing multi-hour download and lets
  the master tear the placement down. Store download failures also now record the
  exception type instead of an empty error string.

- **Store re-download after a delete no longer silently no-ops.** `ModelStore`
  caches per-model download status in memory; `delete_model` removed the registry
  entry and on-disk files but left a stale `"complete"` status behind, so a later
  `request_download` short-circuited on it and never re-fetched. The model would
  then appear "complete" while absent from the registry and disk, and a worker
  staging it failed with "not found in store". `delete_model` now clears the
  cached status, and `request_download` treats a cached `"complete"` as stale
  whenever the model is no longer actually in the store (a backstop for any cause
  of files-gone, including out-of-band removal). This unblocks re-provisioning a
  model after a store-delete (e.g. the download/delete/re-download cycle the test
  harness drives for served-MTP GGUFs).

### Documentation

- **Comprehensive docs correctness and beginner-readability sweep.** Corrected the
  AMD/Strix Halo docs to state the inference backend is llama.cpp Vulkan (Mesa RADV),
  not ROCm (ROCm is optional, used only for the `rocminfo` diagnostic); fixed a
  fabricated native-MTP model list and a macOS-only log-path claim; added in-site
  install and first-run commands so a newcomer can reach a running node without
  leaving the docs; removed internal roadmap, PR, and incident lore from user-facing
  pages; and removed em dashes from the docs prose.

## [1.3.0] - 2026-06-25

This release makes Skulk a **heterogeneous** inference fabric: alongside Apple
Silicon (MLX), an AMD or other Linux GPU node can now join the same cluster and
serve GGUF models through a new llama.cpp engine (Vulkan / ROCm). It also lands
the control / telemetry / data plane separation (with an optional Eclipse Zenoh
data-plane transport), a centralized model store, vision GGUF support, and
cross-engine reasoning (gpt-oss harmony and `<think>` parsed into a separate
reasoning channel), plus a large amount of placement, failover, and stability
hardening. See `website/docs/release-notes/1.3.0.md` for the user-facing summary.

### Fixed

- **`<think>` reasoning no longer leaks into the answer for reasoning models on
  the llama.cpp engine.** A token-delimited reasoning model (e.g. Qwen3.5-MoE /
  Ornith) emits its chain-of-thought inside `<think>...</think>`; llama.cpp hands
  back already-detokenized text, so the whole reasoning block flooded the visible
  `content` (the answer buried after it) and nothing reached `reasoning_content`.
  The llama.cpp runner now reparses the marker stream from strings, mirroring what
  the MLX engine does at the token level: text inside the markers becomes
  `reasoning_content`, the answer becomes clean `content`, and the markers are
  stripped. This generalizes the gpt-oss harmony fix to plain `<think>` reasoning;
  the parser is dependency-free (no MLX) so it runs on non-Mac GPU nodes.

### Changed

- **The llama.cpp engine now loads models with Flash Attention by default.** It
  is the modern llama.cpp default and matters most for models whose per-layer V
  embeddings differ (gemma's interleaved sliding-window attention): without it
  llama.cpp pads the V cache and falls back to a full-size sliding-window cache,
  wasting VRAM and slowing attention. Set `SKULK_LLAMA_CPP_FLASH_ATTN=0` to
  disable on a backend whose compiled build lacks Flash Attention kernels.

### Fixed

- **The model store now advertises a routable IP, so downloads no longer fail
  on Thunderbolt-meshed fleets.** The store host broadcast its `store_http_host`
  as a bare hostname (e.g. `kite3.local`); on a fleet where nodes are also linked
  over Thunderbolt, mDNS could resolve that name to the host's link-local TB
  address (`169.254.x`), which a peer lacking a direct TB link to it cannot route
  to. That peer's model downloads then failed (`Cannot connect to host
  kite3.local:58080`) even though it could reach the store fine over the LAN. The
  store host now broadcasts its own best routable IPv4 (a private LAN address is
  preferred over a Tailscale/CGNAT address; loopback and link-local are skipped),
  and an operator-supplied routable IP in `store_http_host` is still honored
  verbatim.

- **gpt-oss conversations no longer wedge on follow-up turns when the history
  carries raw harmony markers.** A gpt-oss assistant turn captured before the
  output was channel-parsed (or echoed back by any client) keeps `<|channel|>`
  markers in its `content`, and llama.cpp's gpt-oss chat template rejects that
  with a hard error, so every later turn of the conversation returned no
  response. The llama.cpp runner now strips harmony markers from assistant
  history (reducing it to the final-channel text) before handing it to the
  template, so a client can never wedge inference by replaying the model's own
  output format and existing conversations resume cleanly.

- **Dashboard: gpt-oss chats render cleanly and stop leaking harmony markers.**
  The chat reasoning/content splitter now also understands gpt-oss "harmony"
  channel markers (`<|channel|>analysis...final...`), so the analysis channel
  shows as collapsible reasoning and the answer renders without raw `<|...|>`
  scaffolding. This also heals conversations that stored marker-laden assistant
  turns before the server-side parsing landed, so they display correctly.
- **Dashboard: no more `404 /i18n/skulk/en.json`.** English ships bundled in the
  app, so the Tolgee CDN fetch is now only enabled when an additional language is
  configured; the default English-only build no longer requests (and 404s on) the
  runtime translations endpoint.

- **gpt-oss models on the llama.cpp engine no longer leak raw "harmony" markers
  into the answer, and their reasoning is now separated from content.** llama.cpp
  hands back already-detokenized text whose content still contains the literal
  harmony channel scaffolding (`<|channel|>analysis<|message|>...<|end|>`
  `<|start|>assistant<|channel|>final<|message|>...`); the runner forwarded it
  verbatim, so users saw the control tokens and the analysis (reasoning) channel
  mixed into the response. The llama.cpp runner now reparses the marker stream
  from strings, mirroring what the MLX engine does at the token level: the
  `analysis` channel is emitted as `reasoning_content`, the `final` channel as
  clean `content`, and every control marker is stripped. The parser is
  dependency-free (no MLX / openai_harmony) so it runs on non-Mac GPU nodes.

- **Cluster formation no longer livelocks under connection churn (#400).**
  Master election restarted its whole campaign on every libp2p connection
  update, and because peers are multi-homed (link-local, LAN, and overlay
  addresses) and libp2p pings/re-dials every few seconds, those updates can
  arrive faster than the election timeout. A campaign was then cancelled and
  restarted before it could ever finish, so no master was elected and the
  cluster never formed (most visible when several nodes start at once, e.g. a
  fresh three-machine setup). Election now ignores connection updates that do
  not change the set of connected peers, and lets an in-flight campaign finish
  before starting the next one, so steady churn can no longer starve
  convergence. Reducing the churn at its source (skipping unreachable
  link-local dials, ping tuning) is tracked separately (#401).

- **A placement right after a teardown is no longer spuriously refused on
  gossip-lagged memory (#314).** Node memory rides the telemetry plane
  (last-write-wins), so for a few gossip rounds after a runner teardown the
  freed memory is not yet reflected in `ramAvailable` (or the GPU-wireable
  figure). A back-to-back placement (test harness, rapid model swap) reads the
  stale, deflated availability and is refused with "no candidate cycle fits"
  until a ~20-30s settle. The master now credits a just-deleted instance's
  per-node footprint (estimated with the same accounting placement admits
  against) back to the fit-check inputs for a short grace window
  (`RECENTLY_FREED_MEMORY_GRACE_SECONDS`), so the placement admits immediately;
  the credit expires so a genuine shortfall reasserts, and the worker's live
  pre-load fit guard (#383) remains the OOM backstop.

- **A logprobs request to a llama.cpp node without `logits_all` now fails with a
  clear error instead of silently returning none (#385).** Per-token logprobs on
  the llama.cpp engine require loading the model with `logits_all=True`, which is
  off by default because it pre-allocates a large logits buffer; a request asking
  for `logprobs`/`top_logprobs` against a node that did not enable it used to
  "succeed" with empty logprobs. The runner now refuses such a request with an
  actionable message naming `SKULK_LLAMA_CPP_LOGITS_ALL=1` (delivered to the
  client as an error chunk), so the limitation is legible rather than silent.
  Enabling logprobs remains opt-in per node (`SKULK_LLAMA_CPP_LOGITS_ALL=1`,
  buffer bounded by `SKULK_LLAMA_CPP_LOGITS_ALL_N_CTX`).

- **The model store no longer registers a vision GGUF without its projector.**
  A vision GGUF (LLaVA/Qwen-VL/Gemma-VLM style) ships its multimodal projector
  as a separate `mmproj` file; without it the llama.cpp runner cannot load the
  model. The selective store download already keeps the projector glob, but a
  store entry registered before that logic landed could list only the LM quant,
  so staging it to a worker produced an unloadable model that failed only as a
  runner crash at load time on a remote node. The store host now verifies the
  projector actually landed before registering a vision GGUF and refuses with a
  clear error otherwise, so an incomplete vision model can never be registered.
  An existing stale entry self-heals: a download request for an in-store vision
  GGUF whose entry lacks the projector re-downloads (reusing the already-present
  weights and fetching only the missing projector) instead of being
  short-circuited as "complete", so the failure becomes a loud, fixable download
  error on the store host instead of a confusing crash elsewhere.

- **A borderline multi-node placement is no longer refused on sub-GB memory
  jitter (#383).** The master admits a placement on each node's *gossiped* usable
  memory, but the worker's pre-load guard re-measures *live* at load; on a tight
  multi-node split the live reading can sit a few hundred MB below the admitted
  estimate, so the worker refused a placement the master had just admitted, the
  master could not re-place wider (no spare node), and the model never loaded. A
  24B model split across a 3-node ring was observed refusing at the load re-check
  by 0.2GB (2%). The footprint already includes a 1.30x overhead factor, a full
  KV reservation, and a flat floor, so a marginal miss is within that pad; the
  guard now applies a 10% fit tolerance and refuses only on a shortfall beyond
  it (the signature of a node that genuinely lost memory since admission),
  preserving the leak-on-OOM guard while letting borderline placements load.

### Added

- **The cluster topology now shows per-node health with the fix (#388).** When
  the master recovers a node that could not pull its shard or whose download
  failed, the reason used to be invisible: the node looked normal while
  placements quietly routed around it. `GET /state` now carries a derived
  `nodeHealth` map (per node: a `level` of `ok`/`warn`/`error` plus `reasons`,
  each with a `message` and a `remediation`), computed read-only from state
  already in the response (terminal download failures, low or full models-volume
  disk, and late heartbeats) so it adds no new polling or gossip. The dashboard
  renders an amber/red badge on the affected node whose hover names the problem
  and how to fix it.
- **macOS Local Network permission is now diagnosable and the denial warning is
  actionable (#267).** macOS attributes Local Network access to the responsible
  app in the launch chain (a terminal when run interactively, "Python" over SSH
  / launchd / headless), so generic "grant the app you launched from" advice is
  the part users get wrong. A new read-only probe, `uv run
  skulk-macos-local-network-probe` (text or `--json`), walks the process tree,
  resolves each process's nearest `.app` bundle identity, runs the existing
  reachability check, and reports exactly which identity macOS will attribute the
  grant to. A companion `skulk-build-macos-local-network-probe-app` builds a
  throwaway ad-hoc-signed probe `.app` (with `NSLocalNetworkUsageDescription`) to
  compare terminal vs Skulk-named attribution during development. The startup
  DENIED warning now names the detected app to enable (e.g. "enable 'iTerm2'" or
  "enable 'Python'") instead of generic advice, and points at the probe command.

- **Auto-imported Qwen3 reasoning models no longer return empty content (#384).**
  A Qwen3-family model with no built-in card (a fresh quant imported on demand,
  e.g. `Qwen3.6-35B-A3B-nvfp4`) arrived with empty capabilities, so its resolved
  profile reported no thinking and no thinking toggle. Thinking is on by default
  for Qwen3, so the model reasoned unconditionally and a normal chat request
  spent its whole token budget on the reasoning channel, returning empty
  `content`. Capability resolution now recognizes the Qwen3 / Qwen3.5 / Qwen3.6
  family (token-delimited `<think>` toggle), so an auto-imported variant is
  treated as toggle-capable and the dashboard/API off-by-default path can
  suppress thinking. Built-in cards keep their explicit declarations, an explicit
  `reasoning` section still overrides the family default, and Coder variants
  (instruct-only, no thinking) are excluded.

- **Context-length and other runner errors now surface as structured errors on
  the Claude, Responses, and Ollama wire formats (#276).** Those adapters
  previously raised on a runner error (a 500 on the non-streaming path) or broke
  out of the stream and then emitted an empty successful completion (a bogus
  success for what is actually a clean request rejection). Since the API streams
  every response (the HTTP status is committed to 200 before generation), each
  adapter now emits a structured error envelope in the body and stops, reusing
  the same `error_chunk_response` mapping the OpenAI chat-completions surface
  uses: a `context_length_exceeded` rejection becomes an `invalid_request_error`
  (400), everything else an internal error (500). No more empty-success-on-error
  for clients feeling out context limits.

- **A runner that never reports after spawn no longer stalls an instance forever
  (#272).** A runner frozen between spawn and its first status report (a
  SIGSTOP, a hang in early import or device init) left the instance stuck in
  pre-init coordination indefinitely: `ConnectToGroup` is only planned once
  every rank has reported, and the crash breaker never tripped because the
  process was alive. The worker now applies a first-status-report deadline
  (`_RUNNER_FIRST_REPORT_DEADLINE_SECONDS`, 120s); a runner silent past it gives
  the instance up through the same circuit breaker, so the placement fails and
  recovers instead of hanging. The deadline is generous enough for slow imports
  and weight mmaps.

- **A rank's failed download no longer wedges a multi-node instance forever
  (#381).** If one rank's model download failed terminally (disk full, a
  transient Hugging Face or network error), the ring still formed and every rank
  waited for all ranks to become load-ready; the failed rank never would, and
  nothing failed or recovered the instance, so it sat "loading" at
  `RunnerConnected` indefinitely until a manual restart. The master's plan loop
  now detects this from replicated state (a not-yet-ready instance whose any rank
  node carries a terminal `DownloadFailed` for the model), fails any in-flight
  request bound to it with the download error surfaced, tears the instance down,
  and re-places the model at the same width excluding the failed node(s). A
  transient or single-node failure self-heals onto healthy nodes; a cluster-wide
  shortfall fails cleanly with the reason (`PlacementError` is terminal, bounding
  recovery to the available nodes) instead of hanging.

- **Node logs are now bounded and cannot fill the disk (#382).** Two paths grew
  without limit: the durable `~/.skulk/logs/skulk.log` rotated only once at
  startup, so a long-lived node grew it forever; and the service-manager capture
  files (`skulk.stderr.log` / `skulk.stdout.log`) accumulated across restarts,
  reaching tens of GB on the fleet. Now `skulk.log` rotates at 100 MB with the
  last few runs kept as compressed archives; the capture files are truncated on
  each restart (keeping a 5 MB tail of the previous run as `*.log.1`, tunable via
  `SKULK_CAPTURE_KEEP_BYTES`); the console sink drops ANSI color when stderr is
  not a terminal so captured logs are plain and greppable; and the service now
  launches at info verbosity by default instead of `-v` debug (the libp2p
  transport firehose was the bulk of the volume). Set `SKULK_VERBOSITY=-v` to opt
  back into verbose logging while debugging.

- **The centralized store now honors a card's pinned GGUF quant on download
  (#344).** A store-routed download re-derived the quant from the model id alone
  (the default preference), so a custom card pinning a non-default quant (e.g.
  `Q8_0`, `Q3_K_M`) silently got the default instead. The store download request
  now carries the card's `gguf_file`: the worker's store client sends it in the
  `POST /models/{id}/download` body, the store fetches that quant's shard group,
  and a pin absent from the repo falls back to the default. Auto-built cards
  (whose pin matches the default) are unaffected.

- **A llama.cpp request between the KV budget and the model's context ceiling is
  now cleanly rejected instead of failing at the runner (#362).** The llama.cpp
  runner allocates its KV cache up front and caps the loaded context to
  `KV_CONTEXT_BUDGET_TOKENS` (8192; `_serving_n_ctx`), but the API's admission
  ceiling (`instance_context_token_limit`) was the memory/card value, often tens
  of thousands of tokens. A request above the budget was therefore admitted and
  then failed or truncated at generation. The admission ceiling for a
  GGUF/llama.cpp instance is now capped to the same budget, so the API returns a
  clear `context_length_exceeded` up front and admission matches what the runner
  serves. (Enabling logprobs lowers the runner window further; this was the
  originally reported case, now subsumed. A node that overrides
  `SKULK_LLAMA_CPP_LOGITS_ALL_N_CTX` *below* the budget remains a narrow per-node
  residual, since the master cannot see node-local env at placement.)

### Added

- **Vision GGUF VLMs now run on the llama.cpp engine (#128).** A vision GGUF
  (LLaVA / Qwen-VL style, with a separate `mmproj` projector) can be served on a
  llama.cpp node: the runner loads the projector through llama-cpp-python's
  multimodal chat handler (the general `MTMDChatHandler` by default, or a
  family-specific handler selected from the card's vision `model_type`), and an
  image request's content is passed inline so the handler splices the image
  features itself. A GGUF repo is marked vision-capable from its `config.json`
  vision section when present, or, for the many GGUF VLM repos that ship no
  `config.json`, from the mere presence of an `mmproj` projector. Validated live
  on an AMD Strix Halo (Vulkan) node serving `Qwen2-VL-2B-Instruct-GGUF`
  (reads text in images and describes structured scenes). `image_token_id` on
  the vision card config is now optional: it is required only by the MLX vision
  path; the llama.cpp handler inserts image features without it.

### Fixed

- **Vision GGUF models now download their multimodal projector (#346).** The
  selective GGUF allow-list (`gguf_allow_patterns`, used by both the direct-
  HuggingFace download and the centralized store) only matched the selected LM
  quant's shard group, so a LLaVA-style vision GGUF fetched its weights but not
  its separate `mmproj-*.gguf` projector, and llama.cpp could not do image
  inference. The allow-list now always includes a `*mmproj*.gguf` glob: it
  matches nothing on a text-only repo (no cost) and pulls the projector on a
  vision repo. Foundation for vision GGUF VLMs on llama.cpp (#128).

### Changed

- **The placement single-node constraint is now a named engine capability
  (#328 groundwork).** The hard-coded "llama.cpp is single-node only" check in
  the planner became `engine_supports_multi_node` (MLX yes; llama.cpp not until
  its RPC backend is wired into the runner). Behavior is unchanged today: a
  model whose only compatible engine is single-node is still pinned to a
  one-node cycle, and a card that also allows a multi-node engine (MLX) still
  places across nodes. This is the single hinge to flip when multi-node
  llama.cpp (RPC) lands.

- **Placement now records the resolved backend on each shard (#330).** The master
  resolves which backend a node will use (the card's `compatible_backends`
  intersected with that node's advertised backends, ordered by
  `backend_preference`) at placement time and stamps the winning tag onto the
  node's shard as `resolved_backend`. The worker reads it at runner-spawn instead
  of re-probing its own backends, so engine dispatch is deterministic from
  replicated state and cannot disagree with the placement decision; it also lets
  a card resolve to different engines per node on a heterogeneous cycle. The
  worker falls back to its local probe when the field is absent (a node whose
  resources had not yet gossiped at placement). Foundation for pluggable engines
  (#284) and multi-node llama.cpp (#328).

### Removed

- **The `EXO_*` environment-variable deprecation runway is gone (#324).** Legacy
  `EXO_*` env vars from the pre-rename (exo to skulk) deployments are no longer
  honored: the package-import alias shim (`skulk/__init__.py`), every `EXO_*`
  fallback in `constants.py` and across the worker/API/store, and the
  `~/.exo` path fallbacks (home dir, model staging, download staging) were
  removed. Only the `SKULK_*` names and `~/.skulk/` paths are read now. The
  whole fleet must run the same Skulk version, so re-set any `EXO_*` vars to
  their `SKULK_*` names before upgrading. (The libp2p private-network pre-shared
  key still derives from the `exo_discovery_network` seed in `swarm.rs`; changing
  that is a wire-compatibility break handled separately as a coordinated
  fleet-wide upgrade.)

### Changed

- **The libp2p private-network key seed is now `skulk_discovery_network` (#324).**
  `swarm.rs` derived the PNET pre-shared key from the literal
  `exo_discovery_network` (an exo-rename residue). The seed is now
  `skulk_discovery_network`. **This is a wire-compatibility break**: a node built
  with the new seed cannot form a libp2p cluster with a node built on the old
  seed, so it must roll out as a single coordinated whole-fleet rebuild and
  restart (do not roll nodes one at a time). The Zenoh data-plane namespace is
  unaffected (it derives from `NETWORK_VERSION` / `SKULK_LIBP2P_NAMESPACE`, not
  this seed).

- **Zenoh data plane is now soft default-on (#315).** The `DATA` topic (per-token
  generation output) uses the Eclipse Zenoh transport by default when a node is
  configured for it. `SKULK_ZENOH_DATA_PLANE` is now tri-state
  (`_resolve_zenoh_enabled`): `1`/`true`/`yes`/`on` forces Zenoh on (still requires
  an explicit `SKULK_ZENOH_LISTEN`, #308), `0`/`false`/`no`/`off` forces gossipsub,
  any other non-empty value is rejected, and
  **unset** is the soft default (Zenoh when `SKULK_ZENOH_LISTEN` is set, else
  gossipsub). A bare node with no Zenoh config (e.g. a fresh `uv run skulk`) stays
  on gossipsub rather than failing the listen requirement, so the listen endpoint
  is the opt-in signal under the default. Control, telemetry, and election planes
  stay on libp2p. Validated by a full e2e suite over Zenoh (coherence across
  dense/MoE single- and multi-node, churn/soak/refusal, master-failover
  continuity).

### Added

- **AMD / Linux GPU nodes can join a cluster and serve GGUF models through
  llama.cpp (#325, #331).** A non-Mac box (validated on an AMD Ryzen AI Max+ 395
  "Strix Halo", `gfx1151`, via the Vulkan backend) joins as a worker that serves
  GGUF models on its GPU alongside Apple Silicon nodes serving MLX. Backends are
  self-describing `<engine>-<compute>` tags (`mlx-metal`, `llama_cpp-vulkan`,
  ...); a model card declares `compatible_backends` (a hard placement filter) and
  `backend_preference` (a soft, graceful-fallback ranking), so a GGUF model lands
  only on a llama.cpp node and an MLX model only on the Macs, automatically. The
  llama.cpp runner is single-node and streams tokens onto the existing data
  plane. See `website/docs/amd-strix-halo-nodes.md`.

- **The llama.cpp engine matches MLX on logprobs and tool calling (#356).** GGUF
  models served on an AMD node support per-token `logprobs` / `top_logprobs`
  (opt-in via `SKULK_LLAMA_CPP_LOGITS_ALL=1`, which loads the model retaining
  per-token logits and caps the served context so the logits buffer stays
  bounded; off by default) and tool calling (a request's `tools` are forwarded;
  a structured tool call is emitted when the model returns one, else its prose).
  Multi-token prediction / speculative decoding remains MLX-only: GGUF models
  advertise no MTP capability, so an AMD node serves plain autoregressive without
  promising a speedup it cannot deliver.

- **Collector-agnostic accelerator telemetry (#353, #354).** Node telemetry now
  carries a vendor-neutral `accelerator` block (vendor / utilization / VRAM /
  power / temperature / clock) filled at the collector boundary: mactop on Apple,
  and a passive-sysfs collector for AMD/Linux GPUs, so a non-Mac GPU node is not a
  telemetry blind spot. The dashboard renders it in a vendor-aware accelerator
  panel.

- **Heterogeneous-node identity in the topology (#355).** A Linux node reports a
  real model / chip / OS (DMI + `/proc/cpuinfo` + `os-release`) instead of
  "Unknown", and the dashboard labels non-Mac nodes correctly rather than
  prefixing "macOS".

- **The model store downloads only the selected GGUF quant (#339).** When the
  store host downloads a multi-quant GGUF repo from HuggingFace on a worker's
  behalf, it now fetches exactly what the direct-HuggingFace path fetches: the
  preferred quant's shard group plus `config.json`, and nothing else (not the
  other quantizations, not `original/*` full-precision weights, not `metal/*`
  artifacts). This matches the selective allow-patterns
  (`resolve_allow_patterns`) the direct path already applies, so a store-routed
  download is no larger than a direct one. Non-GGUF repos are unaffected.

- **GGUF cards can be built from the binary header when no `config.json` is
  present (#327).** A GGUF repo that ships only the `.gguf` weights (no
  `config.json`) now has its structural fields (layer count, hidden size,
  KV-head count, context length) read directly from the selected file's GGUF
  metadata header via a ranged read of the file start, instead of failing the
  card build. Repos that ship `config.json` (most community GGUF repos) still
  use it; the header read is the fallback. Completes the selective-quant GGUF
  download/load path so more llama.cpp repos work without a hand-written card.

- **Zenoh data-plane hardening toward default-on (#308 + #309).** Security
  (#308): the Zenoh session now sets a **namespace** (a collision-resistant
  SHA-256 hash of the exact token libp2p isolates on: `SKULK_LIBP2P_NAMESPACE`
  when set, else the `NETWORK_VERSION` default `v0.0.1`, mirroring `swarm.rs`) so
  foreign peers on a different namespace cannot subscribe to this fleet's `data`,
  restoring parity with the libp2p private namespace; and `SKULK_ZENOH_LISTEN` is
  now **required explicitly** when the plane is enabled rather than silently
  defaulting to `0.0.0.0` (an explicit `0.0.0.0` still works but warns). TLS/ACL
  stay operator-configurable for untrusted networks (documented; not built in).
  Robustness (#309): the DATA plane egresses on its **own outbound loop**, so its
  `CongestionControl::Block` backpressure can no longer stall the shared
  control-plane publish loop (commands/events); and `ZenohSession` publish/
  subscribe no longer hold the publishers/subscribers mutex across the
  `declare`/`put` await, so per-command concurrent publishes don't serialize.

- **Data-plane reorder buffer is now transport-conditional (#279 Phase 3).** The
  per-command `sequence` reorder buffer (the #301 fix for gossipsub reordering
  multi-node output) is now skipped when the DATA plane rides Zenoh, which
  delivers each command's chunks per-publisher FIFO, so output dispatches in
  arrival order, eliminating the per-token buffering/reordering hop. The buffer
  stays ON for the gossipsub default (which reorders). The API selects this from
  the transport (`data_plane_zenoh`, from `SKULK_ZENOH_DATA_PLANE`);
  `SKULK_DATA_REORDER_BUFFER` (`1`/`0`) overrides explicitly. Validated 20/20 on
  a 3-node sampled-MTP coherence matrix with the buffer off. The full removal of
  the `sequence` field and reorder machinery is deferred until Zenoh is the
  default DATA transport.

- **Optional Eclipse Zenoh transport for the data plane (experimental, default
  off).** When `SKULK_ZENOH_DATA_PLANE` is set, the `DATA` topic (per-token
  generation output) rides a Zenoh `peer` session instead of gossipsub; control,
  telemetry, and election planes stay on libp2p. Endpoints are per-node and
  explicit via `SKULK_ZENOH_LISTEN` / `SKULK_ZENOH_CONNECT` (multicast scouting
  off, gossip on, the macOS Local Network Privacy-safe posture). The swap is
  transparent above the transport: `DataChunk`, the per-command `sequence`, and
  the reorder buffer are unchanged, so the two transports are interchangeable
  behind the flag. Publishers use `Reliable` + `Block` on a single priority for
  per-key FIFO. With the flag unset, behavior is identical to before. Foundation
  for #279's data-plane evolution (later phase: removing the app-layer reorder
  buffer once Zenoh's per-publisher ordering is relied on).
- **Zenoh data plane is key-addressed per owner (#279 Phase 2), killing the
  cluster-wide fan-out.** The owning API node stamps its node id on the serving
  command (`owner_node`); the master carries it onto the worker task, and the
  rank-0 supervisor stamps it onto each `DataChunk`. On Zenoh the `DATA` topic
  now publishes to the key `data/<owner_node>` and each node subscribes only to
  `data/<own_node_id>`, so generation output reaches just the owning API node
  instead of every node in the cluster. On gossipsub (flag off) `owner_node` is
  ignored and the topic broadcasts as before, so the transports stay
  interchangeable behind the flag.

### Fixed

- **Placement now counts a unified-memory GPU node's GTT-mapped system RAM, not
  just its BIOS VRAM carve-out, and uses a lighter overhead factor for GGUF.** On
  an AMD APU (Strix Halo / Ryzen AI Max) the GPU addresses the BIOS VRAM
  carve-out plus system RAM through GTT, so a model larger than the carve-out
  runs there. `usable_vram_by_node` now detects a unified-memory node (its GTT
  aperture spans the whole system: `gtt_total_bytes > vram_total_bytes` AND
  `gtt_total_bytes ≥ ram_total`, which a discrete card whose GTT default merely
  equals VRAM does not satisfy) and counts working-set-capped VRAM plus
  GTT-mappable system RAM (minus a 16 GB OS headroom) toward the usable pool. The
  weight-overhead factor is now engine-aware: GGUF/llama.cpp models use
  1.10 (lighter C++ runtime) instead of MLX's 1.30. Together these let large GGUF
  MoEs place on a 128 GB Strix Halo node (e.g. a 58.5 GiB gpt-oss-120B on a node
  with a 64 GiB VRAM carve-out). The worker's local pre-spawn guard mirrors the
  same unified-memory math so it never refuses a placement the master admitted.

- **Placement now admits GPU-offload nodes against their discrete VRAM, not
  system RAM.** The memory fit check capped every node at
  `GPU_WORKING_SET_FRACTION` (0.75) of *system* RAM, a Metal/Apple-unified-memory
  assumption. On a discrete-VRAM node (a Strix Halo box whose BIOS carves 128 GB
  into ~64 GB system + 64 GB GPU VRAM) that refused models that fit fine in the
  64 GB VRAM the llama.cpp/Vulkan engine actually allocates from (e.g.
  `Llama-3.3-70B` at ~40 GB: "needs 54.2 GB but can use 46.1 GB"). Placement now
  detects discrete VRAM from the node's accelerator telemetry
  (`usable_vram_by_node`: AMD/NVIDIA `vram_total_bytes`) and admits against
  `min(vram_total − vram_used, GPU_VRAM_WORKING_SET_FRACTION (0.90) × vram_total)`.
  Apple unified-memory nodes are unchanged (they report no discrete VRAM). This
  is engine-agnostic, so it carries forward to vLLM/CUDA nodes.

- **A large-context GGUF no longer OOM-kills the node on load.** The llama.cpp
  runner loaded models with `n_ctx=0`, which sizes the KV cache for the model's
  full trained context (e.g. gemma-4's 128k) instead of the per-instance context
  budget placement actually reserved memory for. On a memory-tight node (observed
  loading gemma-4-31B on a Strix Halo Vulkan node) the kernel OOM-killed the whole
  worker process, so the instance vanished instead of failing cleanly. The runner
  now bounds `n_ctx` to the KV budget placement actually reserved memory for
  (`KV_CONTEXT_BUDGET_TOKENS`, 8192 tokens), clamped down by the instance's
  admission ceiling (#145) on a smaller node, so the up-front KV cache never
  exceeds what the cluster sized for the placement. (Serving llama.cpp beyond that
  budget needs placement to reserve the larger KV footprint, tracked separately
  with VRAM-aware admission.)

- **llama.cpp logprobs no longer OOM a node on load.** Defaulting the runner to
  `logits_all=True` for logprobs parity made llama.cpp pre-allocate an
  `n_ctx * vocab * 4` logits buffer at the model's full trained context, e.g.
  `131072 * 152064 * 4` = 74 GiB for a Qwen2.5-7B GGUF, failing the load with an
  allocation error. logprobs is now opt-in (`SKULK_LLAMA_CPP_LOGITS_ALL=1`) and,
  when enabled, caps the served context (`SKULK_LLAMA_CPP_LOGITS_ALL_N_CTX`,
  default 8192) so the buffer stays bounded; with it off the served context is
  the instance's admission ceiling, not the model's full trained context.

- **The source-built GPU llama.cpp wheel survives `uv sync` (#358).** On a node
  that declares a GPU llama.cpp backend, the service entrypoint now runs
  `uv sync --inexact`, so a routine sync no longer prunes the out-of-resolution
  source-built wheel (which previously dropped the node to CPU-only until a manual
  rebuild). As a safety net, the node cross-checks a declared GPU backend against
  the actual build (`llama_cpp.llama_supports_gpu_offload()`): if the wheel has no
  GPU offload compiled in, it advertises only `llama_cpp-cpu` so GPU work is never
  routed to a degraded build. `SKULK_AUTO_UPDATE=0` is no longer required as a
  workaround on GPU nodes.

- **The llama.cpp tool path honors cancellation (#357).** A tool-enabled request
  runs one blocking, uninterruptible `create_chat_completion`; it now checks
  cancellation at the boundaries around that call (skip if already cancelled,
  suppress the result if a cancel landed while it ran), so a cancelled tool
  request neither delivers output nor is marked complete, matching the streaming
  path's cancellation semantics.

- **Headless/non-Mac nodes boot without the built dashboard (#333).** A worker
  node with no `dashboard-react/dist` (for example a Linux node with no node/npm
  to build the UI) previously failed to start: `constants.py` resolved
  `DASHBOARD_DIR` at import and raised `FileNotFoundError`, and the API's
  `StaticFiles` mount raised when the directory was absent. `DASHBOARD_DIR` is
  now `None` when the assets are absent and no `SKULK_DASHBOARD_DIR` override is
  set, and the API skips serving the dashboard (logging a notice) while serving
  the full API. Nodes that have the assets, or set `SKULK_DASHBOARD_DIR`, serve
  the UI unchanged.

- **Embedding tasks reach a clean terminal state (#326).** The embedding runner
  held `RunnerReady` across the `TextEmbedding` forward pass, but the supervisor
  asserts the runner is in an active state when it forwards a task's terminal
  status, so a completing embedding task tripped the assertion and aborted the
  event forwarder. The runner now holds `RunnerRunning` across the forward pass
  and returns to `RunnerReady` only after the terminal status is emitted,
  matching the MLX and llama.cpp text runners.

- **The failover-seed event round-trips through the disk event log again.** A
  `StateSnapshotHydrated` (the failover seed, indexed as event 0) is read back
  through the `Event` TypeAdapter, whose `TaggedModel` wrap validator unwraps the
  `{ClassName: inner}` envelope by re-validating the inner payload as a *python*
  object. Under `State`'s `strict=True` that path skips JSON-mode coercion, so
  the ISO datetime strings JSON produced for `last_seen` were rejected
  (`datetime_type`) and `DiskEventLog.read_range` halted at the seed. The
  phantom-node fix (#291) had started re-stamping `last_seen` on the seed, so
  every carried seed now hit this. `State` now coerces `last_seen` strings back to
  `datetime` in a field-scoped `before` validator (it does not force the whole
  model into python-mode validation, unlike a model-level validator). This
  unblocks event-log replay across a failover and is a prerequisite for #279
  Phase 3 snapshot/truncate (snapshots persist a full `State`, `last_seen`
  included).

- **Multi-node generation output is no longer silently reordered (#279 Phase 2b
  sequencing).** #279 Phase 2a moved per-token output (`ChunkGenerated`) off the
  master-indexed control plane (where the monotonic event `idx` gave every chunk
  a total order) onto the best-effort `DATA` gossip topic, which has no ordering
  key. When the producing rank-0 worker and the owning API node are different
  nodes, the gossip mesh can deliver a command's chunks out of order, and the API
  consumed them in arrival order, silently transposing tokens/sub-words in the
  response (`"Question"` -> `"Qesution"`). It was specific to multi-node *sampled*
  speculative decoding (single-node is local/in-order; greedy emits steadily) and
  hit ~90% of responses at temperature 0.2; the model battery never caught it
  because it only checked `finish_reason` and token count, never output
  coherence. `DataChunk` now carries a per-command monotonic `sequence` stamped
  by the producing supervisor, and the API reorders by it in a small per-command
  buffer before dispatch (releasing strictly in order, dropping duplicates). A
  genuinely dropped sequence on the best-effort topic is bounded two ways so it
  can never stall a stream: a size cap skips the gap if chunks pile up behind it,
  and a periodic sweep releases a gap left unfilled for `_REORDER_GAP_FLUSH_SECONDS`
  even when no later chunk arrives to trigger the cap (the dropped-seq-0 case,
  where the stream's own idle backstop never arms because nothing was yielded
  yet). The buffer is created only while a command has a live stream and cleared
  with it, so late chunks after finalize don't leak; the producer drops its
  per-command sequence counter on the terminal chunk for the same reason.

- **Deleting an instance no longer leaks its runner records (unbounded
  `State.runners` growth).** Runner status records were only removed by a
  terminal `RunnerStatusUpdated(RunnerShutdown)`, but that final status is
  unreliably delivered: the worker's Shutdown handler cancels the supervisor's
  event forwarder (`runner.shutdown()`) as soon as the Shutdown task
  completes/times out, usually before the runner process's `RunnerShutdown` is
  forwarded, and on a master-failover teardown the forwarder is torn down
  outright. Every instance delete therefore leaked one `RunnerShuttingDown`
  record per rank (one per node for a multi-node instance), so `State.runners`
  grew without bound over the cluster's lifetime, bloating state-sync snapshots.
  Two changes close it: `apply_instance_deleted` now prunes the deleted
  instance's runner records directly (mirroring `apply_node_timed_out`), and
  `apply_runner_status_updated` ignores updates for a runner that belongs to no
  instance, so the late `RunnerShuttingDown` that races behind `InstanceDeleted`
  can no longer resurrect the record. Deletion is now atomic and independent of
  the shutdown handshake. The actual runner-process teardown is driven
  separately by the Shutdown task, so dropping the status record early is safe.

- **Master failover no longer silently kills a healthy serving instance on a
  memory-tight node.** On a master-election transition the winning node tears
  its worker down (`worker.shutdown()`) and rebuilds it; that cancels each
  `RunnerSupervisor.run()`, whose teardown `finally` reaps the runner process so
  Metal reclaims its wired GPU memory on exit. The teardown was not shielded
  from cancellation, so the first `await` in it (the process join) re-raised
  immediately and the runner process was never reaped, so it lingered holding
  its GPU memory. The replacement worker then planned `CreateRunner` for the same
  carried shard, the pre-load memory guard saw the not-yet-reclaimed memory,
  falsely refused, and the #290 re-place-wider path deleted the carried instance
  (every subsequent request 404'd until a manual re-place). The teardown is now
  wrapped in a shielded `CancelScope`, so the runner process is fully joined
  (memory reclaimed) before `worker.shutdown()` returns and the replacement
  worker admits against true post-reclaim availability. Only bites when the
  election winner also hosts a rank of a carried instance and is memory-tight
  (common on small clusters); restores the documented "survives master failover"
  guarantee. The terminate/kill joins are now also off-thread (`to_thread`)
  instead of blocking the event loop.

- **Data-plane streams can't hang on a dropped final chunk (#279 Phase 2b).**
  Output chunks ride the best-effort `DATA` topic (no replay), so a dropped
  final chunk would leave a streaming response blocked on `receive()` forever.
  `_token_chunk_stream` now applies a per-receive idle timeout
  (`_STREAM_IDLE_TIMEOUT_SECONDS`, 120s): once the first real output token has
  arrived, a gap longer than the timeout closes the stream with a terminal error
  instead of hanging. The timeout wraps only the receive (not the yield), so it
  measures producer silence, never a slow client. Time-to-first-token is left
  unbounded, so a request queued behind a long decode or in a slow prefill never
  trips it (prefill-progress chunks are not treated as output and do not arm the
  timer). A stall whose task has already reached a terminal status is a dropped
  *final* chunk, so it cleans up via the normal `TaskFinished` path; a stall on a
  still-active task sends `TaskCancelled` to tear the stuck runner down (avoiding
  both an orphaned runner and a leaked master task/command mapping).

### Changed

- **Plane separation #279 Phase 2a: generation output chunks move to a data
  plane, off the master.** Per-token output (`ChunkGenerated`) used to flow
  worker → master (index + disk write + cluster-wide rebroadcast) → owning API,
  for data that never mutates `State` and is only ever read by that one API
  node. It now travels a new `DATA` topic as `DataChunk` (`{command_id, chunk}`)
  directly from the serving rank-0 worker to the owning API node, which demuxes
  by `command_id` into the per-command stream queues. The master no longer
  indexes, persists, or rebroadcasts output chunks; the API event log no longer
  records the per-token firehose (it had grown ~54MB in 9 idle hours). This
  removes the per-token master hop + disk write that dominated event-log volume
  and was the #278 storm vector. Inbound vision chunks (`InputChunkReceived`)
  stay on the control plane for now. Producer split lives in
  `RunnerSupervisor._emit`; the API consumes in `API._apply_data`.

- **Plane separation #279 slice 3: observational node readings move to the
  telemetry plane.** `node_identities`, `node_disk`, and `node_rdma_ctl` now ride
  the last-write-wins `TELEMETRY` topic into the node-owned `TelemetryView`
  instead of being event-sourced into `State` (joining `node_resources` from
  slice 1 and `node_memory`/`node_system` from slice 2). They are no longer
  persisted in the event log or carried in the failover seed; `GET /state`
  merges them back in so the dashboard wire shape is unchanged. The
  **connectivity** readings (`node_network`, `node_thunderbolt`,
  `node_thunderbolt_bridge`, and the derived `thunderbolt_bridge_cycles`)
  deliberately stay on the control plane — they define the topology graph
  (`apply()` builds RDMA edges and TB-bridge cycles from them, and the planner
  reads `node_network` for host selection), so they remain ordered rather than
  unordered telemetry.

### Fixed

- **Tight multi-node placements no longer silently vanish (#290).** The
  master admits placements on the gossiped (telemetry-plane, last-write-wins)
  available memory, while each worker's pre-spawn OOM guard reads a fresh live
  GPU-wireable figure at load time. On a borderline split the live reading can
  sit just below what the master admitted, so the master placed a cycle the
  worker then refused, and the instance was torn down ("instance vanished")
  with no recovery. The worker now sends a new `RefuseInstancePlacement`
  command for the memory-refusal case (distinct from a crash or GPU wedge,
  which still `DeleteInstance`), and the master re-places the same model one
  node wider (`min_nodes` = refused width + 1) so each node holds a smaller
  share. The loop is bounded: once even a full-width split raises
  `PlacementError` the master stops at the deletion. Refusals for
  already-removed instances are no-ops, so redelivery and operator deletes are
  safe.

## [1.2.0] - 2026-06-11

### Fixed

- **Abandoned requests can no longer storm the event log into election
  churn (#278).** An idle SequentialGenerator re-reported every
  ever-cancelled task id on every step without pruning the set, and the
  runner supervisor converted each re-report into a fresh
  `TaskStatusUpdated(Cancelled)` + `TaskDeleted` pair — observed live at
  ~800 events/s with 12,000+ events minted for a single dead task. The
  flood drowned replica apply loops, starved liveness into cascading
  elections, and silently lost placements. Five-layer fix: the idle
  generator now reports each cancellation exactly once (preserving the
  forward-looking CANCEL_ALL marker); the supervisor forwards a terminal
  status at most once per task; the master refuses to index task-lifecycle
  events for tasks absent from state (capping any future emitter at zero
  amplification); the event router's delivery retry gains exponential
  backoff and a max-attempts cap instead of unbounded fixed-interval
  resend; and the disk event log refreshes its diagnostic metadata file on
  a coarse cadence instead of one open/truncate/write/close per appended
  event (previously the dominant physical-write term of every indexed
  event, cluster-wide).

- **Long-context requests are rejected cleanly instead of OOM-crashing the
  runner (#145, phase 1).** The within-request KV cache grew one entry per
  token with no bound and no preflight check, so a request whose prompt plus
  output exceeded what the hosting node(s) could hold killed the runner
  mid-generation with an unhandled Metal OOM (SIGABRT, broken stream or 500
  for the client, wired GPU memory leaked). Each placed instance now carries
  a static context-token ceiling — the smaller of the card's advertised
  context length and the KV tokens that fit beside the weight share on every
  hosting node — computed deterministically from gossiped node memory so all
  ranks of a multi-node instance enforce the identical limit. Requests are
  admitted against it before prefill: explicit `max_tokens` overflow and
  window-filling prompts get an OpenAI-style `context_length_exceeded`
  invalid-request error (400 at the API when detectable pre-dispatch), and an
  omitted `max_tokens` is clamped to the remaining window so generation ends
  with `finish_reason: "length"`. Unquantized KV only; quantized-KV budget
  math is phase 2.

- **Instance placements survive master failover (#273).** A newly-elected
  master previously always started its session from an empty state: the
  empty snapshot propagated to every follower, each worker's plan loop saw
  no instances and shut down its healthy runners, and every placed model
  silently became a 404 until an operator re-placed it — a full serving
  outage from a single master restart (found live when a churn test
  happened to bounce the master). The promoted node now seeds the new
  session from its prior replicated state: instances, downloads, node info,
  and the tracing flag carry over, while in-flight tasks, runner statuses,
  topology, and liveness timestamps are deliberately dropped (they are
  session-scoped or must come from live gossip — a carried topology would
  keep a dead node's edges forever). Workers re-create runners for the
  carried instances through the ordinary plan loop, so serving resumes
  after a model-reload-sized gap with no operator action. The master's
  liveness-based instance pruning is suppressed for a 60-second
  topology-settle grace after promotion so carried instances aren't deleted
  while connection gossip is still rebuilding the topology; instances whose
  ranks lived on the dead master are pruned normally after the grace. A
  freshly-booted election winner seeds empty, exactly as before.

- **A stalled distributed group can no longer hang an instance forever, and
  ring transport selection follows operator intent (#265).** Two changes:
  (1) `mx.distributed.init` now runs under a hard deadline (default 120s,
  `SKULK_GROUP_CONNECT_DEADLINE_SECONDS`) — the ring backend with
  `strict=True` blocks indefinitely when a neighbor socket fails its
  post-TCP rank handshake, which left a 4-node placement looping request
  timeouts and cancels for 30+ minutes with no recovery; expiry now exits
  the runner via the wedge path, the worker gives the instance up on the
  first failure, and the fresh placement mints a new ring port (also
  clearing stale-socket handshake collisions from same-port retries).
  (2) VPN/overlay addresses (Tailscale CGNAT `100.64/10` and
  `fd7a:115c:a1e0::/48`, detected by address since utun interfaces gossip
  as "unknown") now rank strictly last in ring transport selection —
  Tailscale exists for external reachability and may be DERP-relayed (a
  ring link between two machines on the same switch was observed riding
  the Dallas relay); a pair with any Thunderbolt/LAN candidate never
  selects the overlay, while genuinely cross-network pairs still work.
  First test coverage for `get_mlx_ring_hosts_by_node` and the transport
  ranking.
- **The Thunderbolt interface label survives classification (#222).** The
  hardware-port parser set "thunderbolt" from the port header, then the
  device-line branch unconditionally rewrote every en2+ device to
  `maybe_ethernet` — and Mac Thunderbolt ports are always en2+, so the
  thunderbolt label could never exist on macOS and the ring's TB-first
  transport priority was dead code (it worked only because maybe_ethernet
  happened to outrank ethernet). The downgrade now applies only to the
  genuinely ambiguous case (a generic "Ethernet Adapter" port on en2+, which
  may be a USB dongle); specifically-classified ports keep their labels, and
  unclassified ports (e.g. an iPhone tether) stay at lowest priority instead
  of being promoted.
- **Peer churn can no longer crash healthy bystander nodes (#266).** When a
  master transition replaced the worker, the telemetry forwarder exited first
  (its event stream closes), and the InfoGatherer's next send raced into the
  closed channel — the unhandled `BrokenResourceError` took the entire
  process down (observed twice in one night, once on the cluster hub). A
  closed/broken telemetry channel is now treated as the stop signal it is:
  the gatherer exits cleanly (the replacement worker brings a fresh one), and
  the per-monitor `except Exception` blocks — which exist to survive flaky
  *gathering* — explicitly re-raise channel closure instead of swallowing it
  and spinning on a dead channel.

- **GPU-wedge runner deaths are no longer retried (wired-memory leak).**
  Contrary to every other crash class, a runner hard-exited by the warmup
  deadline watchdog while its main thread is parked in a faulted Metal eval
  does NOT get its wired GPU memory reclaimed on exit — measured live
  (4-node matrix testing, 2026-06-09): each wedge-exit left ~5GB wired
  behind, recoverable only by reboot, and two automatic retries cost a 24GB
  node ~10GB. Worse, wedges take ~300s each so the 3-failures-in-60s crash
  breaker never trips — unattended, the relaunch loop leaks the node to
  death. The watchdog now exits with a distinct code (`WEDGE_EXIT_CODE`),
  the supervisor marks the failure (`gpu-wedge-deadline` in the runner's
  failure message — a string marker keeps the gossiped status type
  wire-compatible during rolling upgrades), and the worker gives the
  instance up on the FIRST wedge death with a log that names the leak and
  the reboot remedy.
- **`MLX_METAL_FAST_SYNCH` now defaults OFF cluster-wide.** The old ON default
  had no measured upside (vanilla dense decode: 20.8 tok/s off vs 20.7 on) and
  a catastrophic failure mode for any model without a curated card pin:
  hybrid-SSM models wedge at warmup under the flag — gpt-oss hit the 300s
  warmup deadline (#236, card-pinned off on 2026-06-07) and NemotronH-9B did
  exactly the same (#259) — and the resulting deadline kill mid-GPU-work leaks
  ~5GB of wired memory per attempt and degrades the node until reboot. With
  the flag off, Nemotron-Nano-9B warms in seconds and decodes at 19+ tok/s.
  All NemotronH/Nemotron-3-hybrid and gpt-oss cards also carry an explicit
  `runtime.metal_fast_synch = false` pin now, and any model that measurably
  benefits from FAST_SYNCH can pin it on per card; the operator override
  (`--fast-synch`/`--no-fast-synch`) is unchanged.

### Added

- **The dashboard now shows speculative-decoding status per instance.** Active
  instances with an MTP sidecar or assistant drafter display an `MTP D{n}`
  badge next to the status badge — depth from the card's `mtp_max_depth`,
  with the drafter kind spelled out in a hover tooltip.
  The status is derived from the model card's runtime section already present
  in cluster state — the rank-invariant source of truth for whether drafting
  engages (#254) — so no new wire data is needed. Cards that block multi-node
  speculation (`speculative_multi_node=false`) show no badge on multi-node
  placements, matching the runtime behavior.

### Fixed

- **Tensor-parallel placements of sidecar-MTP models no longer crash on the
  first request (#263).** The decider-only sidecar load introduced with the
  explicit lockstep protocol (#254) regressed tensor placements: draft
  logits go through the TP-sharded lm_head, an all-rank collective the idle
  receiver ranks never join, so the lone TP decider GPU-timed-out inside its
  first draft round and SIGABRT'd in the Metal completion block while the
  receivers hung to the eval watchdog. Deterministic on a homogeneous M4
  pair (plain TP decode on the same instance worked; only the speculative
  path wedged). Tensor placements now load the sidecar on every rank and
  draft rank-symmetrically — the same envelope assistants use on TP and the
  configuration the published +31% TP benchmark measured — while the
  decider protocol remains in force for pipeline placements. The drafter
  agreement still disables speculation symmetrically if any TP rank fails
  to produce a working drafter.
- **Placement no longer refuses models whose weights sit in the macOS file
  cache (cache-deflated availability).** The gossiped `ram_available` came
  from mactop's `available` (free + inactive + speculative), which counts
  reclaimable file cache as *used* — so immediately after downloading a model,
  availability was deflated by roughly the model's full size and placement
  refused fits that run comfortably (observed on a 24 GB node: 11.6 GB of
  just-downloaded weights in cache dropped "available" to ~12 GB while
  ~14.6 GB was genuinely wireable). On macOS, `ram_available` is now the
  GPU-wireable figure `total − wired − anonymous − compressor`, taken from a
  `vm_stat` snapshot alongside each telemetry sample; macOS reclaims file
  cache the moment Metal wires pages, so this is what a runner can actually
  use. The metric deliberately does not credit compression of idle anonymous
  memory, preserving the conservative posture of the oversized-placement OOM
  hardening (#243). The worker's local pre-spawn fit guard judges with the
  same metric (it previously used psutil's free + inactive, which would veto
  the very placement the master had just correctly admitted). Value-only
  change to the gossiped figure — the wire shape is unchanged, so
  mixed-version clusters interoperate.
- **Dashboard deep links and browser refresh no longer 404.** The dashboard is
  a SPA that restores its active view from the URL path, but the API served
  `index.html` only at `/` — refreshing on `/chat` (or following a shared link
  to `/cluster`, `/model-store`, `/operator`) returned a bare
  `{"detail":"Not Found"}`. The API now serves the SPA shell for the four
  client routes (kept in sync with the dashboard's `NavRoute`).
- **Multi-node speculative decoding no longer crashes on heterogeneous
  clusters (explicit cross-rank lockstep, #252/#254).** Distributed MTP kept
  ranks in sync by *assuming* every rank independently recomputed bit-identical
  accept/reject decisions from its own logits. Heterogeneous chips break that
  assumption (M5 vs M4 GEMM kernels differ; M5 additionally runs reduced-
  precision B≥2 matmuls), so mixed-chip pipelines desynced: ranks committed
  different token counts, fell out of the collective schedule, and one rank
  SIGABRT'd inside the Metal command-buffer completion block while the other
  waited on a `MTLSharedEvent` forever. The protocol is now explicit: the
  decider (last) rank alone holds the drafter, drafts, and decides; draft
  tokens and the per-round accept outcome (`[prefix_len, bonus_token]`) are
  broadcast via fixed-shape `all_sum` collectives, and receiving ranks apply
  the broadcast decisions to their own cache slices without ever sampling or
  comparing logits. The same applies to the request's first sampled token, and
  the non-MTP pipeline fallback broadcasts each step's token the same way (its
  per-rank sampling silently desynced heterogeneous ranks). Sidecar drafter
  weights now load only on the decider rank (matching assistants), saving
  drafter memory on every other rank.
- **Crash circuit breaker now trips once per crash loop, not once per failure.**
  `CrashWindow.record()` is edge-triggered: it returns `True` only when the
  in-window failure count *crosses* the threshold and stays latched (returning
  `False`) until the window drains below it, and `_give_up_on_instance` no
  longer clears the window. Previously the trip was level-triggered and the
  window was cleared on give-up, so a doomed instance lingering in replicated
  state before its `DeleteInstance` landed could re-accumulate and re-trip,
  emitting duplicate `DeleteInstance` commands and "giving up on instance" logs.
  `InstanceId`s are unique, so the retained failure history can never collide
  with a future instance, and the worker reclaims breaker entries for deleted
  instances each planning tick (`CrashWindow.retain`) so the history can't grow
  unbounded. (Follow-up to #243.)
- **Oversized model placements no longer brick a node.** Placing a model whose
  shard does not fit a node's memory previously passed an over-optimistic
  admission check (1.05x weights against gossiped `ram_available` only),
  OOM-aborted during load, and orphaned wired GPU memory reclaimable only by
  reboot — then the worker relaunched the doomed runner every ~1.5s with no
  backoff, compounding the leak (the GLM-4.7-Flash incident). Three changes
  harden this: (1) placement estimates a realistic footprint — weights x 1.30,
  an explicit KV-cache reservation for an 8192-token planning budget, and a
  per-node cap at the Metal GPU working-set ceiling (~75% of RAM) — and shards
  proportionally to fit heterogeneous clusters rather than refusing what fits;
  (2) the worker refuses a shard that won't fit *local, current* memory before
  spawning the runner, failing cleanly instead of OOM-aborting; (3) a crash
  circuit breaker gives up after 3 runner failures within 60s and deletes the
  instance instead of looping. Estimation lives in one shared module
  (`skulk.shared.models.memory_estimate`) used by both the master admission
  check and the worker guard so the two never disagree.
- **macOS node telemetry no longer crashes MLX inference (macmon → mactop).**
  Skulk's `InfoGatherer` spawned `macmon` at 1 Hz for hardware metrics on every
  macOS node. macmon reads the GPU via IOKit/IOGPUFamily — the same interface
  Metal uses for command-buffer completion — so sampling it concurrently with
  an in-flight MLX command buffer put the GPU into an error state that
  `mlx::core::gpu::check_error` threw inside the Metal completion-dispatch
  block: either an uncaught `abort()` (SIGABRT) or a silent GPU hang. On macOS
  the wedged GPU then starved WindowServer past its watchdog and **rebooted the
  node**. (Confirmed upstream as exo-explore/exo#2088 / #1823.) Replaced macmon
  with [`mactop`](https://github.com/metaspartan/mactop), which reads Apple's
  IOReport/SMC counters (not IOGPUFamily), needs no root, emits newline-
  delimited JSON (`--headless --format json`), and exposes a superset of the
  metrics (GPU util %, power breakdown, temps, DRAM bandwidth, system RAM).
  Validated on M4 hardware running sustained MLX inference with zero crashes.
  Provisioning moved with it: `README`/`CONTRIBUTING` (`brew install mactop`),
  the nix dev shell + package wrapper (`pkgs.mactop`), and the PyInstaller
  bundle. When mactop is absent the gatherer still falls back to psutil for
  memory. (mactop's reported `available` RAM equals `total − used`, the same
  figure macmon derived, so placement margins are unchanged.) The gossiped
  `NodeGatheredInfo` event keeps a decode-only `MacmonMetrics` shim so a
  newly-upgraded node still applies telemetry from macOS workers on the
  pre-mactop build during a rolling upgrade. A blank or unparseable line from
  mactop is now skipped rather than tearing down and respawning the subprocess.
- **Topology GPU bar no longer renders 100× too high.** The dashboard treated
  `SystemPerformanceProfile.gpuUsage` (a 0–100 percent) as a 0–1 fraction and
  re-multiplied it by 100, so e.g. 8.66% GPU showed as 866%. It is now
  converted to a fraction when populating the node's monitoring snapshot.

### Changed

- **The codebase is now Skulk all the way down (exo -> skulk rename).**
  The Python package is `skulk`, the Rust bindings crate is
  `skulk_pyo3_bindings`, the wire identity fields are
  `skulkVersion`/`skulkCommit`, and environment variables use the
  `SKULK_*` prefix. Backward compatibility is explicit: legacy `EXO_*`
  environment variables are aliased at startup (an explicit `SKULK_*`
  value always wins), the legacy `exo.yaml` config name is still
  honored, a populated pre-rename `~/.exo/staging` directory keeps
  being used when staging is unconfigured, and the dashboard migrates
  saved favorites/recents once. The deprecated `uv run exo` alias is
  removed — the command is `uv run skulk`. Upstream attribution (the
  "forked from exo" acknowledgment and exo's license copyright) is
  deliberately preserved.

### Fixed

- **Empty `messages` (and non-positive `max_tokens`) are rejected with
  400 instead of crashing the runner.** An empty message array was
  accepted, then `apply_chat_template([])` raised `IndexError` inside the
  runner — taking down the process serving that instance. A single
  renderability guard at the shared text-generation dispatch chokepoint
  (covering chat, Claude, Ollama, and Responses wire formats) now returns
  400 before the request reaches a runner. Found by the post-rename
  torture battery (#233).

- **Requests no longer hang when a node dies mid-generation.** When an
  instance was lost (node disconnect, crash, or deletion with a request
  in flight), the master tore the instance down but left the task
  orphaned — the API never received a terminal chunk, so the open HTTP
  connection hung until the client's own timeout. The master's plan loop
  now emits `TaskFailed` for in-flight API tasks whose instance is gone,
  and the API turns that into a terminal error chunk: streaming
  responses close with an error event, non-streaming requests return a
  500. Found by the 2026-06-07 node-kill drill (#223).

- **Master failover no longer strands open requests.** Killing the
  master mid-generation starts a new cluster session that cannot carry
  the old session's tasks, and the API's session reset replaced its
  command-queue maps without closing the old streams — a guaranteed
  permanent hang that the orphaned-task sweep above structurally could
  not cover. The API now fails every open command stream at the session
  boundary with an error explaining the session changed and asking the
  client to retry.
  Verified end-to-end: clients receive the error within ~4–6 seconds of
  a node kill (master or worker rank), versus an indefinite hang before.

### Changed

- **Speculative-decoding draft depths are now per-card measured optima.**
  A production depth sweep (3×200-token greedy A/Bs per cell) moved the
  gemma E-series assistant cards from depth 3 to depth 2 — E2B-8bit
  37.7 → 54.0 tok/s (+43%, was +20% at depth 3), E4B-8bit 19.5 → 25.4
  (+30%) — and Qwen3.5-27B from depth 2 to depth 1 (6.3 → 10.5 tok/s on
  a 2-node pipeline, +67%; depth 2's run-to-run spread was the
  GDN/SSM deferred-replay tax). Mechanism: on M4-class GPUs verifying up
  to 2 candidate tokens per step is effectively free, but each candidate
  beyond width 2 costs ~36% of a full forward pass — so drafting deeper
  than depth 2 over-spends on every model measured, and SSM-hybrid
  models pay an additional replay tax even at depth 2. Rule of thumb:
  gemma assistant cards depth 2, Qwen GDN sidecar cards depth 1.

- **A bare `repetition_penalty` no longer crashes the runner.** Requests
  carrying `repetition_penalty` without `repetition_context_size` passed
  the request's None straight into mlx-lm's processor builder, overriding
  its default of 20; the penalty processor's `tokens[-None:]` slice then
  raised and killed the runner on the first penalized request. Both call
  sites now coerce None to the default. Found by the 2026-06-06
  before/after benchmark matrix; applies to every model and every client
  that sends a penalty alone (many do by default).

### Added

- **Staged model copies now have a lifecycle, and nodes can report their
  storage.** With the model store on, staged copies previously survived
  instance deletion and node crashes forever (58-70 GB piles; one node
  died of a full disk in the launch smoke). `cleanup_on_deactivate` now
  defaults to true with a recent-use grace budget
  (`staging_keep_recent_gb`, default 40 GiB): when an instance shuts
  down — and at node startup, which reconciles copies orphaned by a
  crash — not-in-use staged models are kept newest-first by last use up
  to the budget and evicted beyond it. In-use detection includes
  companion repos (MTP sidecar / assistant / vision weights) of active
  models, so eviction can never corrupt a live runner. The grace budget
  is deliberate: node deaths, restarts, and repeated place/delete cycles
  of the same model do not re-pay the staging copy. New
  `GET /store/storage` returns the local node's breakdown: staged models
  with size/last-use/in-use, event-log bytes, and disk free.

### Fixed

- **Event logs can no longer eat the disk or kill nodes on a full one.**
  The API-side event log — which records per-token chunk events and backs
  only the `GET /events` diagnostic — had NO retention and grew for the
  life of the session (54 MB in 9 idle hours on every node; the file a
  node died writing during the launch smoke). It now ring-compacts past
  256 MiB, keeping the most recent 20k events. Archive rotation is capped
  by total bytes (1 GiB) in addition to count — five archives of
  unbounded size defeated the count cap in practice (3.5 GB observed).
  The remaining unguarded ENOSPC sites (`DiskEventLog.__init__` and
  `compact()` — the former is exactly where a node died) now degrade to
  the counting-only mode instead of crashing, and a proactive free-space
  floor (2 GiB, checked every 1024 appends) degrades persistence BEFORE
  the disk hits zero — a master on a full disk previously throttled the
  whole cluster to ~0.5 tok/s before dying. Log noise that bloats piped
  logs was also trimmed (per-minute download-coordinator path dumps), and
  the speculative-decoding enable line now reports the card's actual
  draft depth instead of a hardcoded "(D=1)".
- **Speculative decoding now engages for models that were already on
  disk.** Three of the model-store downloader's four resolution paths
  (already-staged fast path, store staging, direct-from-store) returned
  the base model without fetching the card's companion repos (MTP
  sidecar / assistant model / vision weights) — a staged model would
  load and silently run without speculation (observed in the launch
  smoke). Every `ensure_shard` resolution now also ensures companions
  through the same store-first path (so sidecars are served from the
  store when present), optional-companion fetch failures (MTP
  sidecar / assistant) log loudly without failing the base load, while
  split vision weights stay load-bearing, and the previously triplicated companion
  construction in the HF downloader is shared via
  `companion_download_specs`.
- **A wedged warmup no longer silently disables a node.** A faulted
  Metal eval can park warmup forever at 0% CPU (uninterruptible from
  Python); the runner then sat in `RunnerWarmingUp` indefinitely while
  every API request queued and timed out with no surfaced error. Warmup
  now runs under a hard deadline (default 300s,
  `SKULK_WARMUP_DEADLINE_SECONDS`): on overrun the runner logs a
  CRITICAL diagnosis (including the reboot-if-GPU-wedged guidance) and
  exits, the supervisor reports `RunnerFailed`, and the node keeps
  dispatching.
- **Disabled speculation is no longer near-silent.** Requests carrying
  logits processors (typically a `repetition_penalty` — some client
  libraries send one by default) fall back to plain decode; that
  fallback now logs a WARNING naming the cause and the fix instead of
  an easy-to-miss INFO line. The gemma 4 E-series pipeline rejection
  also explains itself in operator terms (place on a single node)
  instead of internals-speak.

- **Multi-node placement is now reliable and placement failures are
  visible.** Four compounding issues fixed in the placement path:
  (1) memory admission is per node instead of summed across the cycle —
  Tensor sharding splits weights evenly, so a 16+24 GB pair whose *sum*
  covered the model could be admitted with the even split overloading the
  smaller node; (2) admission requires runtime headroom
  (weights x 1.05 + 256 MB per node) on top of raw weight bytes — an
  exact weights-equal-free-memory fit previously produced a silent
  thrash (observed: 12-token prefill in 1230 s) instead of a refusal;
  (3) placing immediately after cluster formation no longer fails with a
  false "insufficient memory" — cycles touching nodes whose memory info
  has not been gossiped yet are now reported as info-pending, and
  `POST /place_instance` waits up to 15 s for the info before returning
  503; (4) impossible placements now fail loudly at the API with the
  specific typed reason (400) instead of returning "Command received"
  and silently failing on the master, leaving clients with unexplained
  404s. The old catch-all "No cycles found with sufficient memory" error
  (which fired for topology gaps, exclusions, startup races, AND real
  shortfalls alike) is split into per-stage `PlacementError` messages
  that include the per-node GB arithmetic.
- **Production MTP no longer runs ~20-46x slower than plain decode.**
  `FAST_SYNCH_CLUSTER_DEFAULT = True` silently applied
  `MLX_METAL_FAST_SYNCH=1` to every MTP runner, collapsing the
  speculative loop (Qwen3.5-9B-4bit on M4, mlx 0.31.2: 27.7 tok/s with
  the flag off vs 0.6 tok/s with it on) while leaving vanilla decode
  untouched (20.8 vs 20.7 tok/s). Probe harnesses never set the flag,
  which is why isolated measurements showed +26-50% while the production
  stack inverted. `resolve_metal_fast_synch` now defaults to OFF for any
  card that declares a speculation mechanism (`mtp_heads`,
  `mtp_sidecar_repo`, or `assistant_model_repo`); operator overrides and
  explicit card pins keep their precedence. Validated end-to-end:
  production Qwen 9B MTP went from 9.5 to 27.7-28.5 tok/s on a 16GB M4
  (~+55% over plain decode, 82-84% acceptance).

### Added

- Distributed gemma4 assistant drafting + gemma4 pipeline sharding (#201
  Track 2b): assistant-model speculation now runs on pipeline placements
  via LAST-RANK drafting — the assistant cross-attends the target's last
  full-attention/sliding KV layers (resident on the final slice by
  construction) and post-norm hidden (already all-gathered), and every
  rank joins one fixed-shape `all_sum` per round carrying the draft
  tokens (plus the drafter's effective distribution under sampling, so
  ratio-acceptance runs identically everywhere; drafting-rank draws use
  explicit per-round keys to keep global RNG streams aligned). Assistants
  load on the last pipeline rank only. En route, gemma4 pipeline sharding
  itself was made to work at all: decoder layers return (hidden, kvs,
  offset) tuples the wrappers now carry, and layer_types/previous_kvs/
  make_cache are re-keyed per slice — slices cutting a KV-sharing edge
  (E-series) fail loud, since those models fit single-node anyway. Two
  cross-attention correctness bugs found and fixed (masked by mlx-vlm's
  native rollback): deferred replay starved assistant drafters of
  committed tokens (74% -> 28% acceptance; the Drafter protocol gains
  `reads_target_cache` and the loop flushes immediately for such
  drafters), and the drafter held a COPY of the cache list that froze its
  view at the first reject-restore (progressive 56% -> 26% decay; it now
  holds the live sequence). Gemma4 coverage grew three validated cards —
  12B (2.03x single-node, 95%-of-single across 2 nodes), 31B (2.48x
  single; the pipeline flagship: 2x16GB nodes lift vanilla 3.8 -> 5.6 and
  MTP reaches 7.75 tok/s), E2B (1.56x) — with assistant-pipeline lockstep
  regression tests (greedy + sampled) alongside the Track 1/2a ones.

- Pipeline speculative decoding (#201 Track 2a): sidecar MTP now runs on
  pipeline-sharded placements with NO new distributed protocol — pipeline
  decode was already rank-symmetric (`pipeline_auto_parallel` slices only
  layers; embed/norm/head load in full everywhere, and decode-mode
  `PipelineLastLayer` all-gathers the final hidden to every rank), so the
  existing bonus-driven loop runs identically on each rank. Lockstep
  validated like Track 1: greedy byte-parity (depths 1-2) and
  seeded-sampled trace parity over 300-token generations, on a localhost
  ring and on real two-node hardware; pipeline acceptance matches
  single-node (79% on the 2B — full-precision slices, unlike TP's
  resharded reductions). Drafting is rank-local against replicated
  embed/head and overlaps the pipeline's sequential bubble; the K+1-wide
  verify pays one hop-set regardless of width, so inter-node latency
  amortizes per committed token — the placement where speculation helps
  most. Safety rails: a per-request `all_sum` keeps the speculate-or-not
  choice symmetric when a rank's sidecar is missing, and mid-request
  drafter failures abort loudly on multi-rank placements instead of
  silently forking the collective schedule. Assistant drafters (gemma4)
  cross-attend the target's KV — which a pipeline shard only holds for
  its own layers — and stay single-node/TP (#201 Track 2b). Pipeline
  lockstep regression tests (greedy + sampled) join the TP ones.

- Tensor-parallel speculative decoding (#201 Track 1): the #200
  single-node guard is lifted for TP placements after lockstep was
  validated on real hardware — greedy byte-parity and seeded-sampled
  trace-hash parity across ranks, on both a localhost ring and a real
  two-node cluster (kite1+kite2, Qwen3.5-2B TP=2, 150–300-token
  generations, multiple seeds, depths 1–2). The two invariants that make
  it safe: TP collectives give every rank identical logits (embeddings
  and lm_head are replicated, only layer internals shard), and
  `mlx_generate` already seeds the RNG per request from the shared task,
  so sampled accept/reject draws are aligned with zero extra
  communication — unseeded ranks fork on the first draw (measured), which
  is why the probe validates the production seeding contract. Pipeline
  placements still disengage speculation pending the distributed
  draft/verify design (#201 Track 2). A two-rank lockstep regression test
  (greedy + sampled) guards the invariant.

- Bonus-driven MTP rounds: the speculative loop was restructured to the
  cadence the reference implementations use — every round verifies
  `[bonus, drafts]` in one forward and the very next round drafts from
  the correction position, instead of skipping post-correction drafts
  (statistically the easiest ones; the old cadence forfeited ~25pp of
  acceptance on identical inputs). Two companion optimizations close the
  hybrid-SSM gap the new cadence exposed: *deferred replay* (on a reject,
  restored-but-committed tokens ride at the front of the next verify
  forward instead of paying a dedicated replay pass — extra verify width
  is free on memory-bound decode, measured 46.6ms 2-wide vs 47.8ms 1-wide
  on Qwen3.5-9B) and *quantize-on-load sidecars* (the builder quantizes
  the bf16 sidecar block + fc to the target's `(group_size, bits)`; the
  unquantized block was ~10.7ms of the round budget). Re-measured
  2026-06-05 on M4/24GB, superseding all earlier figures in this section:
  Qwen3.5-9B 79% acceptance / 1.38x greedy (1.43x at T=0.7), Qwen3.5-27B
  depth-2 82% / 10.5 tok/s (1.87x), gemma-4-26B-A4B 84% / 35.1 tok/s
  (~2.2x vs warm vanilla), gemma-4-E4B depth-3 1.86x — beating upstream
  mlx-vlm (1.43x/1.66x) on identical artifacts. This RETRACTS the earlier
  "chained depth does not pay on quantized targets" finding below: it was
  an artifact of the old cadence's skipped drafts, not of quantized
  hiddens (E4B's carded depth is now 3).

- Gemma 4 assistant speculative decoding (gemma4-mtp Phase C): the
  separate 4-layer assistant models Google publishes per Gemma 4 target
  now draft through Skulk's Drafter protocol — the assistant cross-attends
  over the target's KV cache (shared-KV extraction with RotatingKVCache
  temporal restore), consumes the target's post-norm hidden, and loads
  bf16-enforced when a card declares `assistant_model_repo` (single-node,
  same #200/#201 envelope; forces SequentialGenerator like MTP). Measured
  on M4/24GB: gemma-4-26B-A4B-it-4bit 55% acceptance, 28.8 tok/s vs
  15.5–17.8 vanilla (1.6–1.85×); gemma-4-e4b-it-8bit 48%, 1.26×. Notable
  finding: chained depth does NOT pay on quantized targets (the assistant
  is trained against bf16 hiddens; chain acceptance decays to ~30% and MoE
  verify cost grows with block size) — depth 1 is the default and the
  measured optimum for the carded quants. Also fixed en route: the
  pre-norm trunk wrapper is gated to qwen-shaped trunks (it would build
  wrong masks for gemma4's sliding/full layers), and the companion-repo
  download-completeness gap (#185 flag) — cached bases now fetch newly
  declared sidecars/assistants.
- Sampled-decoding support for MTP speculative decoding (issue #180 item 1):
  at temperature > 0 the loop switches from argmax-prefix acceptance to
  Leviathan-Chen probability-ratio rejection sampling over the *effective*
  sampler distributions (temp + top_p + min_p + top_k, computed by reusing
  mlx-lm's own filter functions so they cannot drift), with residual
  resampling on reject — distribution-preserving by construction and
  verified by a 40k-draw statistical unit test. Depth is forced to 1 under
  sampling (the drafter's internal chain is greedy). Measured at T=0.7
  with default min_p: 9B 87% acceptance / 1.33x, 2B 71% / 1.09x; greedy
  path regression-checked identical. MTP previously disengaged entirely
  for any temperature > 0 — this extends every speedup to default-
  temperature chat traffic.

- Depth-K chained MTP drafting: the speculative loop now verifies up to
  `mtp_max_depth` chained drafts in a single K+1-token forward, committing
  the longest matching prefix (plus the verifier's correction on partial
  rejects). The Qwen drafter chains by recursing its block on its own
  output hidden — measured conditional acceptance decays fast beyond one
  step (86.8% / 39.2% / 28.2% at depths 1-3 on Qwen3.5-9B), so depth 2 is
  the practical ceiling for the single trained block; deeper gains need
  heads trained for chaining (or the Gemma 4 assistant drafter). On a full
  accept the next main token now comes straight from the verify logits,
  eliminating a redundant lm_head pass per accepted cycle. Measured: the
  recompute fix alone lifts 9B depth-1 from 1.20x to 1.30x; depth 2 lifts
  Qwen3.5-27B to 1.92x (from 1.73x, 78% chained acceptance, parity OK) but
  is SLOWER than depth 1 on the 9B (1.15x vs 1.30x) — depth only pays when
  the trunk dwarfs the drafter, so `mtp_max_depth` is set per card (2 on
  27B-class, 1 elsewhere).

- Phase 2 MTP speculative decoding behind a modular `Drafter` protocol
  (`src/skulk/worker/engines/mlx/drafters/`). The generation loop now talks to
  a mechanism-agnostic drafter seam (`begin_request` / `observe` / `draft`)
  so Qwen sidecar heads, DeepSeek heads, and the planned Gemma 4 assistant
  drafter all plug into the same verify/accept/reject machinery. The
  Qwen3.5 drafter applies the three empirically isolated fixes from issue
  #192 — +1.0 zero-centered norm shift, `embed_first` fc concat order, and
  running the sidecar's `mtp.layers.0` transformer block with a private KV
  cache — measured live at ~58–66% draft acceptance on Qwen3.5-2B (0%
  before). Model cards gain optional `mtp_norm_convention` /
  `mtp_concat_order` runtime overrides keyed to layout-detected family
  defaults, and the loop logs a periodic `MTP acceptance so far` line as
  the production acceptance signal. Model cards for Qwen3.5 2B-4bit (69%
  acceptance, 1.26x), 9B-MLX-4bit (88%, 1.20x), and 27B-4bit (1.75x) now
  declare MTP sidecars, validated by a per-model sweep plus a 10-prompt
  exact-attempt acceptance suite. All shipped sidecars use base heads: a
  750-draft/arm comparison measured base vs instruct heads as
  statistically indistinguishable (87.6% vs 87.3% on 9B), so one base
  sidecar serves every variant of a backbone. Qwen3.6-27B-4bit (88%
  acceptance, 1.73x) is carded too — Qwen3.6 ships model_type=qwen3_5
  and works through the existing stack with zero code changes. MTP is
  skipped when logits processors are active (repetition penalty, bench
  EOS ban): accepted drafts commit from raw verifier logits, so
  processor-aware verification is required first (tracked follow-up). Known property: on hybrid (GDN) models, MTP greedy output is
  semantically greedy but not guaranteed byte-identical to non-MTP decode —
  the batched verify/replay chunked-scan numerics drift the recurrent state
  and can flip near-tie tokens.

### Fixed

- MTP is explicitly single-node for now: distributed placements (any group
  size > 1) disengage speculation with a logged fallback. Pipeline sharding
  was already excluded; tensor-parallel would mechanically run but
  accept/reject decisions consume per-rank RNG and cross-rank lockstep is
  unvalidated — a divergent decision would silently corrupt every rank's
  cache. Distributed MTP (TP lockstep validation, then pipeline
  draft/verify) is the next workstream.
- MTP terminal responses (EOS / max-tokens break paths) now finalize the
  detokenizer exactly once before yielding, matching the non-MTP path —
  sentencepiece-backed tokenizers buffer partial byte sequences until
  finalize() and could drop the last token's tail bytes (#180 item 4;
  latent for current tiktoken-backed targets).
- MTP drafting consumed post-final-norm hidden states; the trunk accessor
  now returns pre-norm hiddens (what the heads were trained on) and folds
  the final norm into the head callable, keeping main-path logits
  unchanged. Also fixed the accept-path token-history divergence (a
  never-emitted sampled token entered logits-processor history — PR #191
  review finding) and the pure-KV reject path dropping the emitted main
  token from processor history.

- Boot-time auto-update for the Skulk service: the LaunchAgent now runs
  `git pull`, `uv sync`, and the dashboard build through a wrapper
  (`deployment/install/skulk-startup.sh`) before exec'ing skulk. Failures of
  the pull / sync steps are non-fatal (logged to
  `~/.skulk/logs/skulk.prep.log` and the service boots whatever revision is
  on disk); a missing `dashboard-react/dist/` is fatal because the API has
  no UI to serve. Toggle with `SKULK_AUTO_UPDATE=0` in `~/.skulk/skulk.env`.
- Operator-editable env file at `~/.skulk/skulk.env`, copied from
  `deployment/install/skulk.env.example` on first install and never
  overwritten on re-run. Surfaces `SKULK_LIBP2P_NAMESPACE`,
  `SKULK_VERBOSITY`, `PYTHONUNBUFFERED`, debug toggles, and external-logging
  knobs without requiring a plist edit.
- Separate `foundation.foxlight.skulk-vector` LaunchAgent that runs Vector
  as its own process (via `deployment/install/vector-startup.sh`). Vector
  tails the captured `~/.skulk/logs/skulk.stdout.log` instead of piping
  through Skulk's process, so a slow VictoriaLogs sink can no longer
  backpressure inference threads. Opt out with `--no-vector` on the
  installer.
- `SKULK_LOGGING_EXTERNAL=1` mode in `exo.shared.logging`: structured JSON
  goes to stdout for an external shipper to consume, and Skulk does not
  spawn its own internal Vector subprocess. The launchd installer turns
  this on by default. JSON sink is now `enqueue=True` so log producers are
  decoupled from the sink's I/O.
- New operator guide at `website/docs/external-logging.md` covering the
  full Vector + VictoriaLogs + Grafana stack: central-host install, per-node
  configuration, JSON schema, and troubleshooting.

### Fixed

- Phase 1 MTP speculative decoding repaired on the post-ladder stack (it had
  never been validated end-to-end): the GDN softplus patch no longer probes
  foreign lazy modules (transformers 5.10 resolved a `compute_g` probe into
  an aria image-processing import requiring torchvision, crashing every GDN
  runner at startup); tied-embedding models (Qwen3.5 small variants) locate
  their output head via `embed_tokens.as_linear`; the MTP loop feeds the
  trunk correctly-shaped token batches; rejects snapshot/restore SSM
  (ArraysCache) state instead of zeroing it — the bug that degenerated
  hybrid-model output; and `mtp.safetensors` sidecars resolve via a new
  `build_sidecar_path` (sidecar repos have no `config.json`, so the model
  resolver rejected them and MTP silently never engaged). Verified
  end-to-end: greedy parity is byte-exact with MTP on vs off
  (Qwen3.5-2B-4bit + the FoxlightAI bf16 sidecar). Draft acceptance is
  currently 0% — the Phase 1 head intentionally omits the sidecar's
  transformer block (Phase 2); tracked separately.

### Changed

- mlx-vlm 0.5.0 → 0.6.1 (Gemma 4 MTP initiative Phase B). 0.6.1 ships the
  speculative-drafter catalog Phase C consumes (`gemma4_assistant`,
  `gemma4_unified_assistant`, `gemma4_dflash` — plus upstream
  `qwen3_5_mtp` and `deepseek_v4_mtp` drafters relevant to #194 and the
  DeepSeek sidecar path). All Skulk touchpoints verified against 0.6.1
  (prompt_utils, load_image_processor, dynamic `mlx_vlm.models.*` imports);
  dependency floors were already satisfied by the #188/#190 ladder.

- Web framework migrated to starlette 1.x (1.2.1) / fastapi 0.136, unified
  across darwin and linux. Test code uses `httpx2` for starlette's
  `TestClient` (the httpx-backed client is deprecated in 1.x); production
  HTTP-client code remains on `httpx`. This unblocks the mlx-vlm 0.6.x bump
  (which floors `starlette>=1.0.1`).
- MLX dependency version ladder (darwin): `mlx` 0.31.1 → 0.31.2, `mlx-vlm`
  0.4.4 → 0.5.0, `transformers` cap lifted to `>=5.5,<6`, and the Foxlight
  `mlx-lm` fork reconciled onto upstream v0.31.3 (`0.31.3.post1`, rev
  `e2f7ddcd`). The fork now carries only two non-upstream fixes (ArraysCache
  leak, DeepSeek-V3.2 lightning-indexer batch>1); float32 logprobs, GDN
  precision, and left-padding eval are absorbed upstream. mlx-vlm 0.5.0
  brings the `gemma4_assistant` drafter as a maintained dependency. (The
  ladder initially held `starlette<1.0`; the starlette 1.x migration above
  landed as its own change and removed that constraint.)
- Distributed/prefix-cache slow tests now select their model by available
  GPU working-set size: GPT-OSS-20B on machines that fit it, otherwise
  Llama-3.2-1B (override with `SKULK_TEST_DISTRIBUTED_MODEL`). Previously
  the hardcoded 20B memory-exhausted 16 GB machines.
- `test_batch_generate` B=1 vs B=2 equivalence is now teacher-forced with a
  relative logit tolerance instead of bit-exactness. Root cause of the
  divergence: M5-class Neural Accelerators run float32 GEMM (batch ≥ 2) at
  TF32-style reduced precision by default while GEMV (batch 1) stays full
  fp32 (ml-explore/mlx#3534; `MLX_ENABLE_TF32=0` opts out and restores
  bit-exactness). The test asserts under default precision — what
  production runs.
- The `opt_batch_gen` top-logprobs precompute patch is version-gated: it
  no-ops with a warning on mlx-lm ≥ 0.31.3 (BatchGenerator split) and
  `extract_top_logprobs` falls back to its synchronous path. Re-port
  tracked in #187.
- Two Vector configs now exist for the two transport modes:
  `deployment/logging/vector.yaml` keeps the original `stdin` source for
  the in-process subprocess shipper (used by Linux systemd installs and
  macOS `--no-vector` installs); `deployment/logging/vector-external.yaml`
  carries a `file` source tailing `~/.skulk/logs/skulk.stdout.log` plus a
  `remap` transform that drops non-JSON lines, used by the launchd
  `skulk-vector` agent.
- `deployment/install/install-launchd.sh` now installs both agents by
  default, manages `~/.skulk/skulk.env` (auto-flipping
  `SKULK_LOGGING_EXTERNAL` to match the chosen mode on `--no-vector`),
  supports `--no-vector` and `--uninstall`, drops `bash -lc` from the
  plist (so repo paths with spaces work), and produces a more useful
  post-install summary.
- `deployment/install/install-systemd.sh` and
  `deployment/systemd/skulk.service` now use the same wrapper +
  `~/.skulk/skulk.env` integration as macOS, with
  `EnvironmentFile=-%h/.skulk/skulk.env` so the unit picks up env-file
  knobs.
- `website/docs/run-skulk-as-a-service.md` updated for the auto-update,
  env-file customization, and Vector agent flow.

## [1.1.0] - 2026-05-03

### Added

- Headless-resilience deployment kit: a systemd user unit
  (`deployment/systemd/skulk.service`) with `Restart=on-failure` plus
  start-limit backoff, a macOS LaunchAgent
  (`deployment/launchd/foundation.foxlight.skulk.plist`) with conditional
  `KeepAlive`, and one-shot installers for each
  (`deployment/install/install-systemd.sh`, `install-launchd.sh`). The
  Linux installer enables user lingering so headless boxes autostart Skulk
  across reboots without an active login session.
- Startup port preflight (`exo.startup_recovery.preflight_api_port`) runs
  before component boot and exits with `EX_TEMPFAIL` (75) when the API
  port is held by a previous instance, so the service supervisor can
  retry with backoff instead of producing a confusing bind error mid-run.
- Tailscale connectivity layer (`exo.connectivity.tailscale`): detection via
  `tailscale status --json`, `TailscaleConnectivityConfig` in `skulk.yaml`,
  `GET /v1/connectivity/tailscale` API endpoint, and a status row in the
  dashboard's Node tab Runtime section. Cluster nodes can now span multiple
  physical networks over Tailscale (or Headscale).
- Operator panel — a mobile-first `/operator` route in the dashboard for
  remote cluster control: cluster-wide memory/GPU/temperature summary, per-node
  health cards, and a tap-twice-to-confirm node restart button that calls
  `POST /admin/restart`.
- `copyToClipboard()` helper (`dashboard-react/src/utils/clipboard.ts`) with
  a `document.execCommand` fallback so copy affordances work over plain HTTP,
  not just `localhost` or HTTPS.
- Operator-facing "Run Skulk as a service" guide at
  `website/docs/run-skulk-as-a-service.md` — quickstart-first,
  copy-paste install per platform, day-to-day operations table, reboot
  verification, troubleshooting, uninstall, and an advanced
  system-level systemd variant for niche server setups.
- Tailscale setup and troubleshooting guide at `website/docs/tailscale.md`.

### Fixed

- Dashboard `crypto.randomUUID()` replaced with the `uuid` npm package so chat
  session IDs generate correctly over plain HTTP (secure-context restriction).
- `StartLimitBurst` / `StartLimitIntervalSec` moved from `[Service]` to `[Unit]`
  in `skulk.service` — these directives are silently ignored in `[Service]`.
- API port preflight now gated behind `spawn_api` so `--no-api` worker nodes
  don't fail a port check they'll never bind.
- macOS log directory corrected to `~/.skulk/logs` in both the installer script
  and the ops-table in the user guide (was incorrectly `~/.cache/skulk/logs`).
- Tailscale status fields serialized as camelCase (`selfIp`, `dnsName`) to
  match FastAPI's default `by_alias=True` encoding; dashboard hook updated to
  match.
- Removed the unwanted selected-bar highlight (blue stroke) from the trace
  waterfall renderer.

## [1.0.3] - 2026-05-02

### Added

- Per-placement node exclusion. `POST /place_instance` accepts an optional
  `excluded_nodes` array; the master's planner treats those nodes as if
  absent from the topology when scoring candidate cycles for that single
  placement. Already-running instances on the listed nodes are unaffected.
  The dashboard's placement modal exposes click-to-toggle pills under
  "Available Nodes" so operators can mark exclusions before launch.
- `excluded_node_ids` query parameter on `GET /instance/previews` so the
  preview endpoint produces previews against the post-exclusion topology
  and the dashboard's cluster preview reflects the operator's intent
  pre-launch.
- Observability surface consolidation under one panel: Live (cluster health
  + cross-rank flight-recorder timeline + tracing toggle), Node (per-node
  diagnostics with a node selector that defaults to the master), Traces
  (saved-trace browser with inline filtering, expandable rows, native
  waterfall renderer; legacy traces page deleted).
- API trace janitor — hourly background task that drops saved trace files
  older than `tracing.retention_days` (default 3 days; configurable via
  `skulk.yaml`).
- New theme tokens: `errorFill` / `errorOnFill` / `warningFill` /
  `warningOnFill` (palette-independent solid-callout colors for
  iconography) and `errorOnSurface` / `warningOnSurface` (palette-aware
  text colors for callout body copy).

### Changed

- Snapshot bootstrap for follower recovery so newer nodes can hydrate
  cluster state from a master-published snapshot and replay only the retained
  tail instead of rebuilding from event `0`.
- Bounded live master replay retention so long-lived sessions no longer
  need to grow the active `events.bin` without limit.
- Dashboard state migrated from Zustand to Redux Toolkit + RTK Query. Same
  shapes, same persistence, native dedup / polling / cache invalidation.

### Docs

- Architecture documentation overhauled: `architecture.md` (narrative)
  and `architecture-reference.md` (dense fact-sheet) now both exist and
  are kept in sync as architectural shape changes land.
- Documented the rollout caveat for snapshot bootstrap plus bounded retention:
  mixed-version clusters are acceptable during upgrade, but all nodes should be
  upgraded before operators rely on compacted replay history as the steady
  state.

## [1.0.2] - 2026-04-19

### Added

- Explicit runtime notes and capability metadata for DeepSeek V3.2 trusted quantizations.
- Public model-behavior documentation for DeepSeek V3.2.
- A first release-notes workflow for Skulk, including this changelog and public docs release pages.

### Changed

- Hardened model-by-model capability handling across Gemma 4, Nemotron, Qwen 3.5, GPT-OSS, Llama Nemotron Nano, and DeepSeek V3.2 so more model behavior now comes from explicit cards and normalized runtime contracts instead of family-only fallbacks.
- Clarified the macOS build contract: `uv` is the canonical runtime path, and Nix is now documented as the reproducible tooling and validation path rather than a hidden alternate MLX runtime.
- Unified the Darwin Nix environment with the `uv` runtime contract by removing the stale MLX source-build override that no longer matched Skulk's official `mlx` + `mlx-metal` wheel path.
- Updated the README logo asset and related top-level presentation.

### Fixed

- Drove branch-wide `basedpyright` to zero with production-code fixes and tighter tests instead of suppressions.
- Fixed multiple MLX runtime and test-contract issues uncovered during the strict-typing cleanup, including native vision wrapper behavior, parser typing, warmup-path narrowing, and realistic test doubles.
- Fixed download re-download behavior when the model search path has not yet been configured at coordinator startup.
- Restored Python/Rust constructor compatibility for `NetworkingHandle` by giving the Python-facing API the same default bootstrap/listen behavior used elsewhere in the stack.

### Docs

- Updated contributor and agent guidance so build, formatting, and release-note expectations are explicit.
- Added dedicated build/runtime documentation describing how `uv` and Nix align and where they intentionally differ.
