---
id: release-next
title: Next release
sidebar_position: 0
---

Changes merged after Skulk 2.0.2 appear here. The
[2.0.2 release notes](2.0.2.md) describe the release itself.

A web page can no longer make a node act on its behalf. Requests that change
something, and realtime WebSockets, now need a browser origin the node
trusts: a private-network address, the node's own hostname or MagicDNS name,
a loopback page on the same machine, or an origin listed in
`SKULK_CORS_ALLOWED_ORIGINS`. The dashboard, CLI, SDKs, other nodes and the
phone app are unaffected. See the [API guide](../api-guide.md#browser-origin-policy).

This release also carries security updates for the networking stack
(including a gossipsub fix against unbounded backoff state from peers), image
parsing (Pillow 13), certificate roots, and dashboard rendering (KaTeX 0.18).

Skulk now uses python-tuf 7.0.1, which fixes a Windows-only flaw in how TUF
delegation paths were matched (GHSA-qp9x-wp8f-qgjj). The model registry,
capability store and engine-trust clients behave as before. The bundled
preservation core moves to 0.41.0.

If a remote model's output connection is known to be disconnected, Chat and
API requests now end with an actionable `data_plane_unavailable` error instead
of waiting indefinitely. The error points to data-plane setup; active work is
cancelled and request state is released. Healthy requests can still wait for
queued work or a long prefill without a first-token deadline.
