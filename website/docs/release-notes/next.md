---
id: release-next
title: Next release
sidebar_position: 0
---

Changes merged after Skulk 2.5.0 appear here. The
[2.5.0 release notes](2.5.0.md) describe the release itself.

## Fixes

- **The model store is reachable when its machine has a second private
  address.** A store machine with a Thunderbolt link or a VPN could advertise
  that address instead of its home-network one, so other machines downloaded
  every model from Hugging Face and the dashboard's store view stayed empty.
  Skulk now picks the home-network address and corrects a Thunderbolt address
  an earlier release saved. A saved VPN address is kept, because some clusters
  use one on purpose; if yours was picked by mistake, set the store machine's
  home-network address under **Settings → Model Store → HTTP host**.
