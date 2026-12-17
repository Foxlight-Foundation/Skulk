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

- **The model store is reachable when its machine has a second private
  address.** A store machine with a Thunderbolt link or a VPN could advertise
  that address instead of its home-network one, so other machines downloaded
  every model from Hugging Face and the dashboard's store view stayed empty.
  Skulk now picks the home-network address and corrects a Thunderbolt address
  an earlier release saved. A saved VPN address is kept, because some clusters
  use one on purpose; if yours was picked by mistake, set the store machine's
  home-network address under **Settings → Model Store → HTTP host**.
- **FLUX models downloaded directly from Hugging Face load.** When the model
  store could not be reached, a FLUX image model downloaded completely but
  never counted as present, so it never loaded. It now loads like any other
  downloaded model.
- **A second install on the store's machine starts normally.** When another
  account on the model store's machine also ran Skulk in the same cluster, its
  install took itself for the store host, could not read the store folder and
  restarted over and over. It now runs as an ordinary client of the store and
  logs the reason.
- **A new machine no longer wipes your cluster's settings.** When a freshly
  installed Skulk happened to be master, machines that joined it lost their
  settings, including the Steward switch and the model store location. Your
  saved settings now stay put, and the new machine takes them on instead.
- **Voice input works on Macs without ffmpeg.** Transcribing what you say
  in the dashboard failed with "ffmpeg not found" on Macs that never
  installed ffmpeg themselves. Skulk now uses the ffmpeg it ships with.
- **The Mac app starts without waiting for a download.** On a first start,
  the app no longer sits at "Starting" while Skulk downloads the engine for
  GGUF embedding models; that download now happens in the background.

## Security note

On the default cluster name, any Skulk on the same network can join your
cluster. On an open or shared network, give your cluster a private name in
**Cluster Settings** on every machine; see
[keeping other machines out](../cluster-communication.md#keep-other-peoples-machines-out-of-your-cluster).
