---
id: dashboard
title: The dashboard
---

<!-- Copyright 2025 Foxlight Foundation -->

The dashboard is Skulk's web interface: a single-page React application that
every node with built assets serves at its own address (port 52415 by
default). It is a client of the same HTTP API that any other tool uses, so it
holds no cluster authority of its own: it reads the cluster state, sends the
same commands an API client would, and keeps a few things (chat history,
preferences, a browser signing key) in the browser. This page covers how it is
built and served, how data flows through it, how it stores chats, and how its
main areas map onto the rest of Skulk. How to use it is in the
[dashboard guide](../dashboard.md).

## How it works

### Built once, served by the API

The source lives in `dashboard-react/` (React 19, TypeScript, styled-components,
Redux Toolkit, built with Vite). `npm run build` writes static files to
`dashboard-react/dist/`. The build reads Skulk's version from the repository's
`pyproject.toml` and bakes it into the header, so the UI and the Python package
always report the same version.

Node.js is not something an operator has to install. Skulk's Python
environment includes the pinned `nodejs-wheel-binaries` package (macOS and
Linux), and `scripts/run_bundled_npm.py` runs npm from it. Both `install.sh` and
the supervised startup wrapper (`deployment/install/skulk-startup.sh`, used by
the launchd and systemd services) build the dashboard with that bundled
runtime, and fall back to a system `node`/`npm` only when the bundled one
cannot start. The startup wrapper rebuilds after each update, so the UI follows
the code.

At startup `shared/constants.py` resolves `DASHBOARD_DIR`: the
`SKULK_DASHBOARD_DIR` override if set, otherwise `dashboard-react/dist` in the
source tree, otherwise the `dashboard` folder inside a packaged desktop build
(`utils/dashboard_path.py`). If none exists, `DASHBOARD_DIR` is `None`. A
**headless** node (one deliberately built without the UI, for example with
`install.sh --headless` or `SKULK_HEADLESS=1` in the service wrapper) still
boots and serves every API route; it just logs that the dashboard is absent.
Operators open the dashboard from any node that has it.

When the assets exist, `API.__init__` in `api/main.py` mounts them at `/` with
`DashboardStaticFiles`. Content-hashed bundles under `assets/` are served with
a one-year immutable cache header, and everything else (the `index.html` shell)
with `no-cache`, so a browser picks up a new build on its next load. Each
top-level view has a path (`/chat`, `/model-store`, `/plugins` and so on), and
the API serves the shell for those paths too, so a refresh or a deep link lands
on the right view instead of a 404.

### Navigation without a router

The dashboard does not use a routing library. The current view is the
`activeRoute` value in the UI slice (`store/slices/uiSlice.ts`), whose type is
the `NavRoute` union in `components/layout/HeaderNav.tsx`: `cluster`,
`model-store`, `chat`, `steward`, `integrations`, `plugins`, `operator`.
`App.tsx` renders one page per value, writes the matching path with
`history.pushState`, and on load reads `location.pathname` back into the
route. Adding a view means updating the union, the header and mobile menu,
`App.tsx`'s allowlist and render branch, and the API's list of shell paths
together.

### Data flow

```mermaid
flowchart LR
  subgraph Browser
    UI["Components<br/><sub>pages, panels, drawers</sub>"]
    Hooks["Hooks<br/><sub>useClusterState, useConfig, ...</sub>"]
    RTK["RTK Query apiSlice<br/><sub>one cache, tagged</sub>"]
    Slices["ui and chat slices"]
    Session["operatorSession.fetch"]
    IDB[("IndexedDB<br/><sub>chat history, documents,<br/>client key</sub>")]
  end
  API["Node API<br/><sub>/state, /v1/..., /config</sub>"]
  UI --> Hooks --> RTK --> Session --> API
  UI --> Slices
  Slices <--> IDB
```

All server data goes through one Redux Toolkit store (`store/index.ts`) with
three parts: the `ui` slice (view, panels, theme), the `chat` slice
(conversations), and a single RTK Query slice (`store/api.ts`) that owns every
cached server response. Feature modules under `store/endpoints/` inject their
endpoints into that one slice (`cluster.ts`, `config.ts`, `observability.ts`,
`plugins.ts`, `steward.ts`, `engines.ts`, `devices.ts`, `pairing.ts`,
`remotePairing.ts`), and cache invalidation uses a fixed list of tags declared
in `api.ts`. Components call hooks rather than service objects, so two views
that need the same data share one cache entry and one request.

The heartbeat of the dashboard is `GET /state`. `useClusterState`
(`hooks/useClusterState.ts`) polls it every second and turns it into a
topology view. `/state` is the replicated cluster `State` (topology, instances,
runners, downloads) merged on the API with projections of the node's
**telemetry view** (each node's latest readings, which are not part of `State`;
see [State and events](./state-and-events.md) and
[Networking](./networking.md)): `nodeIdentities`, `nodeMemory`, `nodeSystem`,
`nodeResources`, `nodeDisk`, `nodeRdmaCtl`, `capabilityNodes`, and a derived
`nodeHealth` summary per node (see
[Diagnostics](./diagnostics.md#node-health)). The hook joins those maps by node
ID, chooses which memory pool to show for each node (unified RAM, an AMD APU's
RAM plus its carved-out VRAM, or a discrete GPU's VRAM, using the same unified
memory signature placement uses), and only reports the connection as lost after
three consecutive failed polls, so one slow poll does not flash a banner.
Other panels poll their own endpoints at slower rates (diagnostics, plugins,
devices, pairing), most of them pausing while the tab is not focused.

Every request leaves through `operatorSession.fetch` (`auth/operatorSession.ts`),
which RTK Query uses as its fetch function. In the ordinary **direct** mode it
passes the request through unchanged; the API decides authority from the
connection (loopback, a trusted LAN or Tailscale peer). In **paired** mode it
adds a bearer token (see [Operator session](#operator-session) below).

### Theming

Styling is driven by theme tokens. `theme/theme.ts` builds two palettes from
one shape: Night (`darkTheme`) and Noon Ridge (`lightTheme`), both using
Instrument Sans and JetBrains Mono. Components read tokens such as
`theme.colors.textMuted`; they never test which theme is active, so a palette
change never needs a component change. The theme choice is stored in
`localStorage` and falls back to the browser's colour-scheme preference;
`App.tsx` also writes it to `html[data-theme]` for surfaces outside
styled-components (code highlighting, scrollbars).

The background is a token too. A build with `VITE_NIGHT_SKY=1` sets the Night
palette's `scene` token to a star-field image, which turns on the
`SceneBackdrop` and `ShootingStars` layers; when `scene` is `none` the app
draws the animated `NetworkMesh` instead. Another build flag,
`VITE_CAPABILITY_SATELLITES=0`, turns off capability satellites in the
topology (`featureFlags.ts`).

### Localization

Every visible string goes through Tolgee (`i18n/tolgee.ts`). Code calls
`t(key, englishFallback)` from `useSkulkTranslation()`, always in the `skulk`
namespace, never the `<T>` component, so a missing translation still shows
English. English ships in the bundle (`i18n/en/skulk.json`, loaded as static
data). `VITE_TOLGEE_AVAILABLE_LANGUAGES` lists extra languages at build time
(English is always included); only when it names a non-English language does
the app fetch translations at runtime from `VITE_TOLGEE_CDN_PREFIX` (default
`/i18n`), falling back to the bundle if the fetch fails. Tolgee remembers and
detects the reader's language in the browser.

### Chat history storage

Chat history never leaves the browser except as part of a request. It lives in
one IndexedDB database, `skulk-chat-history-v2` (`store/chatDatabase.ts`),
with three object stores:

- `snapshot`: the canonical conversation history, as one record with a
  monotonically increasing revision.
- `documents`: the bytes of text and PDF attachments, as blobs keyed by a
  random ID. History holds only references to them.
- `recoveries`: retained local edits that lost a conflict (at most 64).

Keeping all three in one database lets one transaction check document
references, save history, and claim newly referenced documents together, so a
saved chat can never point at a missing file.

**Writes are field-level compare-and-swap.** When the chat slice changes,
`subscribeChatPersistence` (`store/slices/chatSlice.ts`) computes the exact
fields that changed and hands them to `writeChatStorage` in
`store/chatCoordination.ts`. That function queues writes within the tab, takes
a browser lock (Web Locks) across tabs where one is available, and in one
transaction checks that each changed field still holds the value this tab last
saw before applying the change. Two tabs editing different conversations
therefore never overwrite each other. After each commit it mirrors the
snapshot to `localStorage` under `skulk-chat-v2` (a bootstrap cache for fast
startup, never the authority, and a separate key so older dashboard tabs that
still write whole snapshots under the old key cannot replace it) and announces
the commit on a `BroadcastChannel`. Other tabs adopt the committed snapshot
only after their own pending local changes have settled, and only if its
revision is newer than the last one they adopted.

A conversation's model is part of its identity. A conversation keeps the model
it was created for even while empty, and any substantive field write also
compares the model, so an older tab that reassigned a conversation cannot
graft one model's history onto another. If another tab deletes a conversation
or moves its model to a different conversation, this tab does not recreate it:
it asks the person to choose again and keeps their draft. Transient per-message
data (token counters, in-progress images, inline file bytes) is stripped before
saving and so can never cause a false conflict.

On first open, `openChatDatabase` (schema version two) imports any history
still under the older `skulk-chat` key, then copies blobs from the older
document database one per transaction, with a durable cursor stored beside the
snapshot. A crash resumes the copy, and a second tab running the same
migration can neither move the cursor back nor re-import a blob that has since
been collected. Only after every blob is copied is the old database deleted.

**A conversation has one writer at a time.** While a turn is running
(preparing the request, generating, running client tools, saving the result),
`acquireChatConversation` holds a per-conversation lock, so another tab cannot
send into the same conversation; other conversations stay free. On plain HTTP
(no secure context) the browser has no Web Locks, so ownership is per tab and
IndexedDB transactions alone serialize saves.

**Conflicts are kept, not dropped.** If a save finds that another tab changed
the same conversation first, the tab's version is written to `recoveries`
(`store/chatRetainedEdits.ts`) before its failed write is released, so the tab's
other conversations can carry on. The `ChatRetainedEdits` component shows the
local and saved messages side by side and the person chooses. **Adopt** keeps
the saved version and removes only the retained copy. **Fork** creates a new
conversation with a fresh ID from the retained version's visible history and
document references; continuation grants, attempts and receipts, opaque
provider tool turns and any origin affinity are not carried over. The choice
and any new document references commit in one transaction, so a failed or
competing resolution leaves both versions intact. If the retained copy cannot
be written (for example the browser is out of quota), the edit stays as
unsaved intent in the tab and is never reported as saved. A save that fails for
other reasons (database unavailable, transaction aborted) likewise stays in
memory as pending work, with its compare-and-swap preconditions, and is
retried on the next save.

**Documents** (`store/chatDocuments.ts`) are checked before they are read (at
most eight per request, 8 MiB each, 16 MiB per request; valid UTF-8 text or a
PDF header), then stored as staged blobs owned by the tab. A staged blob that
no history ever claims expires after 24 hours. When a request is sent, the
referenced bytes are read back for that one request only and are never saved
inline. Saving a snapshot that newly refers to a blob claims that blob in the
same transaction; a reference to a blob the browser no longer has refuses the
save and asks for the file again. Clean-up reads the canonical and retained
references in the same write transaction as the deletion. It removes expired
unclaimed blobs, and blobs dropped by a successful save, but never another
tab's unexpired staged upload; if any reference record cannot be read, it
aborts and keeps every byte.

**Continuation keys** for signed client continuation (see
[Native calls](./native-calls.md)) live in a separate database,
`skulk-chat-client-v1` (`store/chatContinuation.ts`): one non-extractable
Ed25519 key per browser origin, created only after an explicit action, which
needs HTTPS or localhost. Conversation history stores only the public pieces:
the enrollment, the target model, receipts, and the fence for a pending
attempt. A pending or uncertain attempt is never replayed automatically: the
person recovers it (receipt lookup, rechecked against the refreshed history
while holding the conversation's writer ownership) or abandons it. If a send
is cancelled before its HTTP request starts, the previous attempt is restored;
if that restore fails, the pending fence stays. The signing, proof and receipt
contract is on [Native calls](./native-calls.md).

Per-tab choices (the selected conversation and models) go to
`sessionStorage`. Unsent drafts stay in component memory.

### Operator session

A browser can also act as a **paired device**, the same way the phone app
does (see [Operator identity](./operator-identity.md)). `OperatorSession` in
`auth/operatorSession.ts` decodes a `skulk://pair` invitation, shows the
cluster's name and fingerprint for review, generates a non-extractable Ed25519
key, signs the pairing challenge, and checks that the cluster key returned
matches the reviewed fingerprint. It refuses to pair except over HTTPS or
localhost. The resulting access and refresh tokens live only in that module's
memory: never in Redux, never in browser storage, so a reload ends the
session. Refreshes are serialized, a token close to expiry is renewed before a
request, a 401 ends the session, and a failed request is never retried
automatically (it could be a paid action). Leaving paired mode requires an
explicit choice to return to direct host access, and every identity change
resets the RTK Query cache so one session's data never shows in another. The
panel for this is `OperatorAccessPanel`, opened from the Plugins page.

### The main areas

| Area | What it shows | Owned by |
|---|---|---|
| Cluster (topology) | Nodes, links, memory, health dots, capability satellites around their hosts, the restart-recovery banner | [Cluster](./cluster.md), [Extensions](./extensions.md), [Restart recovery](./restart-recovery.md) |
| Model store | Search the catalog and Hugging Face, download, place, watch downloads, the instance panel | [Model catalog](./model-catalog.md), [Model store](./model-store.md), [Placement](./placement-and-memory.md) |
| Chat | Text, image and speech chat against ready models, including capability chat models | [Text inference](./text-inference.md), [Media](./media.md), [Native calls](./native-calls.md) |
| Steward | The resident assistant as a drawer, a page, or a virtual model in Chat | [Steward](./steward.md) |
| Integrations | Copy-paste setup recipes for outside tools, built from ready models | [Text inference](./text-inference.md) |
| Plugins | Installed and catalog capabilities, setup, configuration, proposals | [Extensions](./extensions.md) |
| Operator | A phone-sized health summary with per-node restart | [Cluster](./cluster.md) |
| Observability panel | Live health, per-node diagnostics, traces, performance envelopes | [Diagnostics](./diagnostics.md) |
| Settings | Cluster configuration, telemetry consent, and drawers for devices and pairing, inference access, and add-on engines | [Operator identity](./operator-identity.md), [Add-on engines](./add-on-engines.md) |

A few ownership rules hold across these areas:

- **The Steward has one conversation owner.** `StewardControllerProvider`
  (`components/pages/StewardChatView.tsx`) sits above every page, so the
  header drawer, the Steward page and Chat's virtual Steward model share one
  set of messages, drafts, stream cancellation, speech and proposal decisions.
  Steward messages are ordinary chat history. A reply is pinned to the
  conversation it started in, and deleting or switching away from that
  conversation cancels its stream. Opening a view never sends a prompt.
- **Settings keeps its draft.** Unsaved settings survive opening the Devices
  drawer; Save is the single commit. Device revocation and invitation actions
  are separate, immediate operations, and pairing codes and QR payloads stay
  in component state and vanish when the drawer closes.
- **Operation IDs outlive the drawer that started them.** Plugin and managed
  runtime cards keep install and activation submission IDs outside their
  detail drawers, so closing a drawer cannot lose track of an operation whose
  result is uncertain. The dashboard observes such operations again after a
  reconnect; it never repeats a mutation whose response was lost.
- **Presentation is not evidence.** Copying an integration snippet is not
  proof of a connection, and a downloaded model, its signature and its fit on
  the cluster are shown as separate facts.
- `useModalFocus` lets one modal own focus at a time and restores focus when
  it closes.

## Where the code is

Paths are under `dashboard-react/src/` unless they say otherwise.

| Module | What it does |
|---|---|
| `main.tsx`, `App.tsx` | Mounts Tolgee and Redux; the app shell, route rendering, path sync, theme, drawers. |
| `store/index.ts`, `store/api.ts` | The Redux store; the single RTK Query slice and its cache tags. |
| `store/endpoints/` | Endpoint modules injected into the slice, one per area. |
| `store/slices/uiSlice.ts` | View, panels, theme, observability panel state and their persistence. |
| `store/slices/chatSlice.ts` | Conversations, and `subscribeChatPersistence`, which writes and adopts history. |
| `store/chatDatabase.ts` | Opens `skulk-chat-history-v2`, migrates older storage, validates document references on save. |
| `store/chatCoordination.ts` | Field-level compare-and-swap saves, cross-tab locks, per-conversation writer ownership. |
| `store/chatRetainedEdits.ts` | Retained conflicting edits and their adopt-or-fork resolution. |
| `store/chatDocuments.ts` | Document limits, staging, hydration for one request, clean-up. |
| `store/chatContinuation.ts` | The browser's continuation key, request signing, receipts. |
| `hooks/useClusterState.ts` | Polls `/state`, builds the topology view and connection status. |
| `hooks/useChatModelCatalog.ts` | Merges ready instances with capability chat models for the model picker. |
| `auth/operatorSession.ts` | Browser pairing, token custody and refresh, the fetch every request uses. |
| `theme/theme.ts` | The two palettes and shared tokens. |
| `i18n/tolgee.ts`, `i18n/en/skulk.json` | Localization setup and the bundled English strings. |
| `components/` | Pages (`pages/`), topology, chat, observability, layout (header, Settings and its drawers), Steward. |
| `src/skulk/api/main.py` | `DashboardStaticFiles`, the shell paths, CORS. |
| `src/skulk/utils/dashboard_path.py`, `src/skulk/shared/constants.py` | Finding the built assets; `DASHBOARD_DIR`. |
| `scripts/run_bundled_npm.py`, `install.sh`, `deployment/install/skulk-startup.sh` | Building with the bundled Node.js runtime. |

## What it stores

| What | Where | Owner |
|---|---|---|
| Built assets | `dashboard-react/dist/` on the node (or inside a desktop bundle) | The installer and startup wrapper |
| Server data cache | Memory, RTK Query | The `api` slice; reset on operator identity change |
| Conversation history, attachment blobs, retained conflicts | IndexedDB `skulk-chat-history-v2`, per browser origin | `chatCoordination`, `chatDocuments`, `chatRetainedEdits` |
| Chat bootstrap cache | `localStorage` `skulk-chat-v2` | `chatCoordination`; never authoritative |
| Continuation signing key | IndexedDB `skulk-chat-client-v1`, non-extractable | `chatContinuation` |
| Theme, observability panel width, telemetry consent "seen" marker, language | `localStorage` | `uiSlice`, `TelemetryConsentModal`, Tolgee |
| Current view, open panels, scroll, selected conversation and models | `sessionStorage` (`skulk-ui` and the chat session key) | `uiSlice`, `chatSlice` |
| Paired-browser tokens | Module memory only | `OperatorSession` |
| Drafts, pairing codes, new client bearers | Component memory only | The owning component |

The dashboard keeps no server-side state of its own. Everything it changes on
the cluster goes through ordinary API endpoints: `skulk.yaml` through
`PUT /config`, placements through `/place_instance`, and so on.

## How it connects

- **Endpoints it reads most:** `GET /state` (every second), `/node_id` and
  `/node/identity` (which node this browser is talking to), `/config`,
  `/models`, `/v1/steward`, `/v1/diagnostics/*`, `/v1/traces*`, `/v1/plugins*`,
  `/v1/engines`. See the [API guide](../api-guide.md).
- **Endpoints it writes:** `PUT /config` (Settings), `/place_instance` and
  `DELETE /instance/{id}`, downloads, `POST /admin/restart`,
  `PUT /v1/tracing`, chat and media endpoints, plugin lifecycle routes, Steward
  proposal decisions, device and invitation routes, and `/v1/auth/*` for
  pairing.
- **Telemetry, indirectly:** it never subscribes to a pub/sub topic. Node
  readings reach it only through the API's `/state` projection of the
  telemetry view ([Networking](./networking.md)).
- **CORS:** the API allows browser requests without credentials from loopback,
  private LAN (RFC 1918), Tailscale's `100.64.0.0/10` range and `.local`
  names. It does not trust `*.ts.net` as a wildcard, because Tailscale Funnel
  publishes public sites under that name; same-origin MagicDNS access needs no
  CORS, and `SKULK_CORS_ALLOWED_ORIGINS` adds exact extra origins.
- **Development:** `npm run dev` serves on port 3000 and proxies `/state`,
  `/config`, `/models`, `/v1` (including WebSockets) and the other API paths to
  `localhost:52415`.

## Rules it keeps

- **Components never branch on the theme name.** All visual variation is in
  tokens, so adding or changing a palette touches one file.
- **Every string has an English fallback in code.** A missing or failed
  translation load can never leave a blank label.
- **The dashboard has no authority of its own.** It can do only what the API
  lets the connection or the paired device do, so a dashboard bug cannot grant
  access.
- **IndexedDB is the authority for chat history; `localStorage` is only a
  cache.** A quota failure on the cache can never undo or misreport a saved
  transaction.
- **A save is field-level and compare-and-swap.** A stale tab cannot overwrite
  a conversation it did not change.
- **Local intent is never silently discarded.** A conflicting edit is written
  to `recoveries` before its failed write is released, and a failed save stays
  pending rather than being reported as saved.
- **Missing documents are never silently dropped.** A send that refers to a
  blob the browser no longer has is refused with a request to reattach it.
- **Credentials and private keys stay out of Redux and persistent storage.**
  Paired tokens live in module memory and signing keys are non-extractable, so
  neither can leak through a state dump or a storage export.
- **A mutation whose response was lost is observed, not repeated.** Retrying a
  plugin install or a paid action could do it twice.
- **A missing dashboard never stops a node.** `DASHBOARD_DIR` may be `None`,
  and the API still serves.

## Limits

- **Chat history is per browser.** It does not sync between browsers or
  devices, and clearing site data deletes it. Continuation and paired mode need
  HTTPS or localhost; on plain HTTP, cross-tab writer ownership is reduced to
  per-tab ownership.
- **Polling, not push.** The topology view polls `/state` once a second rather
  than subscribing to changes, so what it shows can be up to a second old, and
  every open tab adds its own poll.
- **The view list is duplicated** across `NavRoute`, the header, the mobile
  menu, `App.tsx` and the API's shell paths; they must be changed together.
- **No Experiments section is rendered.** `GET /config` reports
  `effective.experimental_mode_enabled`, but no settings section reads it
  today because no experiment is active (see
  [Diagnostics](./diagnostics.md#experimental-features)).
- **Build-time switches:** `VITE_NIGHT_SKY`, `VITE_CAPABILITY_SATELLITES`,
  `VITE_TOLGEE_AVAILABLE_LANGUAGES`, `VITE_TOLGEE_CDN_PREFIX`. Runtime:
  `SKULK_DASHBOARD_DIR`, `SKULK_HEADLESS` (service wrapper),
  `SKULK_CORS_ALLOWED_ORIGINS`. See the
  [reference](../architecture-reference.md#dashboard).
- **Storybook** (`dashboard-react/.storybook/`) renders components against an
  isolated store with an allowlisted fetch interceptor, so the gallery never
  operates a real cluster.
