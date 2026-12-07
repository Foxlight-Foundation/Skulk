---
id: release-next
title: Next release
sidebar_position: 0
---

Changes merged after Skulk 2.0.3 appear here. The
[2.0.3 release notes](2.0.3.md) describe the release itself.

If a remote model's output connection is known to be disconnected, Chat and
API requests now end with an actionable `data_plane_unavailable` error instead
of waiting indefinitely. The error points to data-plane setup; active work is
cancelled and request state is released. Healthy requests can still wait for
queued work or a long prefill without a first-token deadline.
