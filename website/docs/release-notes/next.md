---
id: release-next
title: Next release
sidebar_position: 0
---

Changes merged after Skulk 2.5.0 appear here. The
[2.5.0 release notes](2.5.0.md) describe the release itself.

- Placement previews and running model cards use the engine Skulk selected.
  TensorFold, Strata and newly installed engines no longer appear as MLX.
  A running instance with no reported engine is labeled accordingly.
- On supported Macs, Skulk can reserve the memory a verified engine package
  needs for loading and serving while reading part of the model from disk.
  Other configurations keep the full weight estimate.
- These memory reservations also work with management-only nodes and engines
  that report their estimates through version 2 of the engine protocol.

## Fixes

- **FLUX models downloaded directly from Hugging Face load.** When the model
  store could not be reached, a FLUX image model downloaded completely but
  never counted as present, so it never loaded. It now loads like any other
  downloaded model.
