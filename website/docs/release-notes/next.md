---
id: release-next
title: Next release
sidebar_position: 0
---

Changes merged after Skulk 2.5.0 appear here. The
[2.5.0 release notes](2.5.0.md) describe the release itself.

## Fixes

- **The model store is reachable when its machine has a second private
  address.** A store machine with a Thunderbolt link, a VPN, or WSL and
  Hyper-V adapters could advertise that address instead of its home-network
  one, so other machines downloaded every model from Hugging Face and the
  dashboard's store view stayed empty. Skulk now picks the home-network
  address and corrects an address an earlier release saved. The 2.5.0
  workaround is no longer needed.
