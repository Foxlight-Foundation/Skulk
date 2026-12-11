---
id: install
title: Install Skulk
sidebar_position: 2
description: Install the signed Skulk desktop app on macOS or Windows, or the packaged app and runtime on Ubuntu and Debian.
---

<!-- Copyright 2025 Foxlight Foundation -->

The packaged Skulk apps are the recommended way to install and operate Skulk.
They give the runtime a stable application identity, include the matching
dashboard and native components, and let you start, stop, inspect, and open a
node without managing a source checkout or Python environment.

Choose the path that matches the machine:

| Machine | Recommended install |
| --- | --- |
| Apple Silicon Mac running macOS 15 or newer | Signed and notarized Skulk menu-bar app through a DMG or Homebrew |
| Ubuntu or Debian desktop, `amd64` or `arm64` | Skulk app and runtime through the Foxlight APT repository |
| Headless Ubuntu or Debian, `amd64` or `arm64` | Runtime-only APT package |
| Contributor workstation, development branch, or another Linux distribution | [Source installer](#source-and-development-installs) |
| Windows 11 PC (`x86_64`) | Signed per-user [Skulk for Windows (.msi)](#windows) notification-area app, or [source checkout](windows-nodes.md) |

## macOS

Download the pinned Skulk 2.5.0 signed and notarized app directly:

**[Download Skulk 2.5.0 for Apple Silicon (.dmg)](https://releases.foxlight.ai/desktop/macos/2.5.0/1/Skulk-2.5.0-1-macOS-arm64.dmg)**

Open the DMG, drag **Skulk** to **Applications**, eject the DMG, and open Skulk
from Applications. macOS verifies the Developer ID signature and stapled
notarization ticket before launch.

Homebrew is an equally supported install and update channel:

```bash
brew install --cask Foxlight-Foundation/skulk/skulk
```

Skulk is a menu-bar app: it does not keep a window or Dock icon open. After
launch, click the Skulk fox in the macOS menu bar. The menu shows the node state
and provides **Start Skulk**, **Stop Skulk**, **Open Dashboard**, and
**Reveal Runtime Log**. The app includes the exact Skulk runtime and dashboard
built for its release, so you do not need to install or approve `uv`, Python,
Node.js, or a source tree.

### First run on macOS

1. Open **Skulk** from Applications. The menu initially reports **Stopped**;
   that is expected because Skulk waits for you to choose to start.
2. Click the Skulk menu-bar fox and choose **Start Skulk**.
3. Approve macOS **Local Network** access. Skulk needs it to discover and
   communicate with nodes on your LAN. Skulk does **not** require Screen &
   System Audio Recording; deny that permission and [report the app
   version](https://github.com/Foxlight-Foundation/Skulk/issues) if macOS ever
   presents it.
4. Wait for the menu to report **Ready**, then choose **Open Dashboard**.
5. Confirm that your Mac appears in the topology. A single Mac is a complete
   one-node cluster, so you can launch a model and chat before adding more
   machines.

### Update or remove the Mac app

Choose **Check for Updates…** from the Skulk menu. When a newer version is
available, **Download _version_…** opens its signed DMG. Install it through the
same Applications-folder flow. Skulk also checks at app startup and never
silently replaces itself.

If you use Homebrew, update with `brew upgrade --cask
Foxlight-Foundation/skulk/skulk`. To remove a DMG installation, quit Skulk and
move **Skulk** from Applications to the Trash. Homebrew users can instead run
`brew uninstall --cask skulk`, which also removes the plugin service. If you
removed a DMG installation that had plugins set up, turn off Skulk's plugin
service under **System Settings → General → Login Items & Extensions → Allow in
the Background**.

## Ubuntu and Debian

Install the Foxlight repository keyring, refresh APT, and install Skulk:

```bash
curl -fLO https://apt.foxlight.ai/foxlight-archive-keyring.deb
sudo apt install ./foxlight-archive-keyring.deb
sudo apt update
sudo apt install skulk
```

When `sudo` asks for your Linux login password, type it and press Enter. The
terminal deliberately shows no dots or other characters while you type.

The public keyring package contains only the repository's public signing key
and APT source definition. The repository's private signing key is never
distributed.

The `skulk` package installs both the desktop controller and the matching
runtime. Open **Skulk** from the application menu and select **Start Skulk**.
The app enables and starts the packaged `skulk.service` user unit, then gives
you controls for the dashboard, logs, node lifecycle, and cluster namespace.
Installing the package alone does not start the service without your action.

### First run on Linux desktop

1. Open **Skulk** from the application menu.
2. Choose **Start Skulk** and wait for the status to report **Ready**.
3. Choose **Open Dashboard**.
4. Confirm that the local machine appears. One machine is a valid one-node
   cluster; add more machines only after this first node works.

The runtime package contains the exact reviewed Skulk source, locked Python
environment, built dashboard, native bindings, launcher, and user service unit
for that release. Linux inference engines are selected from the hardware Skulk
detects; see the [NVIDIA](nvidia-cuda-nodes) and
[AMD](amd-strix-halo-nodes) guides for hardware-specific preparation.

To update later:

```bash
sudo apt update
sudo apt install skulk
```

To uninstall the app and runtime:

```bash
sudo apt remove skulk skulk-desktop skulk-runtime
```

If you set up plugins, remove the plugin service **before** uninstalling the
runtime packages (or clean it up by hand afterward). It runs under your own
account rather than as part of the packages, so removing the packages alone
leaves it running until you log out:

```bash
# Before removing skulk-runtime (with Skulk stopped):
skulk-plugin-service remove

# Or by hand after removing skulk-runtime:
systemctl --user disable --now foundation.foxlight.skulk.plugins.service
rm -f ~/.config/systemd/user/foundation.foxlight.skulk.plugins.service
systemctl --user daemon-reload
rm -rf ~/.skulk/managed-service ~/.local/state/skulk/plugin-service
```

### Headless Ubuntu or Debian

On a machine with no graphical session, install only the runtime after adding
the repository above:

```bash
sudo apt install skulk-runtime
systemctl --user daemon-reload
systemctl --user enable --now skulk
```

A systemd user service normally runs only while that user has a session. For an
unattended node that must survive logout, an administrator can enable lingering
for the service account:

```bash
sudo loginctl enable-linger "$USER"
```

## Windows

Download the signed per-user **Skulk for Windows** installer:

**[Download Skulk 2.5.0 for Windows 11 x64 (.msi)](https://releases.foxlight.ai/desktop/windows/2.5.0/1/Skulk-2.5.0-build1-windows-x64.msi)**

Every executable and
native library inside the installer is Authenticode-signed by FoxlightAI Inc., and
the MSI installs under `%LOCALAPPDATA%\Programs\Skulk` without requiring
administrator privileges. On a clean Windows installation without the
**[Microsoft Visual C++ 2015–2022 Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe)**,
install it once so managed `llama-server.exe` and `audiocpp_server.exe` sidecars
can load `MSVCP140.dll` and `VCOMP140.DLL`.

To run from a source checkout instead, follow [Windows nodes](windows-nodes.md).

### First run on Windows

1. Run the downloaded `Skulk-*-windows-x64.msi` installer.
2. Open **Skulk** from the Start menu. It places a Skulk icon in the Windows
   notification area near the clock.
3. Click the notification-area icon and choose **Start Skulk**. If Windows
   Firewall prompts for network access, allow **Private networks** so peers on
   your LAN can discover this node.
4. Wait for the menu to report **Running**, then choose **Open Dashboard**.
5. Optional: tick **Start Skulk When I Sign In** in the notification-area menu
   if you want Skulk to launch automatically when you log in, or open **Cluster
   Settings** to set a custom cluster namespace.

To update later, choose **Check for Updates** in the notification-area menu and
run the newer `.msi` installer; it stops any running node cleanly, upgrades in
place, and resumes. If you want to tear down a configured plugin service before
uninstalling, stop Skulk and run
`& "$env:LOCALAPPDATA\Programs\Skulk\python\Scripts\skulk-plugin-service.exe" remove`
in an ordinary PowerShell window. Uninstalling **Skulk** in **Windows Settings →
Apps → Installed apps** removes the application folder while leaving
`%USERPROFILE%\.skulk` and any remaining plugin service intact. See
[Windows nodes](windows-nodes.md) for supported GPU engines (`llama-server`,
`audio.cpp`, `stable-diffusion.cpp`), firewall rules, and plugin service
details.

## Form a cluster

1. Get one node to **Ready** and confirm it in the dashboard.
2. Install the same Skulk version on every additional machine.
3. Start Skulk on each machine from the app or service manager.
4. Open the dashboard from any running node and confirm the machines appear in
   the topology.
5. Pick and launch a model. Skulk places it on compatible hardware and begins
   serving when the placement is ready.

Nodes on the same network use Skulk's shared default namespace and discover one
another automatically. You do not need to invent an identifier for an ordinary
cluster. If multiple independent Skulk clusters share a network, set a custom
namespace in the app on **every** node that should belong together. Nodes with
different namespaces cannot form one cluster.

## What success looks like

The dashboard first shows every connected node and its available memory. Start
with one node, then add machines one at a time so a discovery or permission
problem is easy to isolate.

*These captures show the actual dashboard connected to a live cluster.*

![Skulk dashboard topology showing connected nodes and ready model placements](./imgs/dash-1.png)

After a model reports ready, open Chat and send a short prompt. The response is
generated by your own Skulk node or cluster.

![Skulk dashboard chat ready for a new conversation with a placed model](./imgs/dash-3.png)

## Configure Skulk from the dashboard

Choose **Open Dashboard** from the desktop app, then open **Settings**. Expand
the section you need and select **Save changes** when finished. You do not need
to edit a configuration file for ordinary setup. The
[Settings guide](configuration) covers model storage, downloads, inference,
Hugging Face access, logging, Intelligent Fabric, telemetry, and pairing.

### Add a Hugging Face token

Public repositories normally need no token. Gated or private repositories require
an account with access; accept any model terms using that same account first.

1. Create a token with model-read access in your
   [Hugging Face account](https://huggingface.co/settings/tokens).
2. Open dashboard **Settings → HuggingFace** on any node.
3. Paste it into **API Token** and select **Save changes**.
4. Reopen the section to confirm **Token is configured**, then retry the download.

The token synchronizes across the cluster, including the model-store host and
nodes that join later. A dashboard-supplied token takes effect without restarting
Skulk. Leaving the token field blank retains the saved value; it does not erase
another node's token.

<details>
<summary>Advanced: headless token setup and launch overrides</summary>

An explicit `HF_TOKEN` supplied when a node starts overrides the dashboard's
token on that node. If your administrator configured such an override, changing
the dashboard token will not replace it. The administrator must change or remove
the launch override and restart that node.

Headless operators can use `hf auth login` to populate the Hugging Face token
file when no environment or configured token takes precedence. That file is read
at download time. Run `skulk doctor` on the downloading node to inspect the token
source without printing the secret. The [runtime guide](build-and-runtime)
covers launch environments and service configuration.

</details>

## Add capabilities (optional)

Capabilities such as Skulk Video Studio are separately installed plugins. They
install from the dashboard on every kind of install: the Mac app, Homebrew, the
Windows app, the Linux packages, and the source installer. Open the dashboard
on the host that will run the plugin and choose **Plugins**:

1. The first time, Skulk sets up that host's plugin service for your user and
   shows its progress. It needs no terminal and no administrator password, and
   takes a few minutes. On Linux it needs systemd.
2. **Browse** lists the Foxlight capability store at
   [skulkapps.foxlight.ai](https://skulkapps.foxlight.ai/). Skulk verifies the
   store's signatures by itself, and each card says whether a release fits this
   host.
3. Choose **Review and install**, check what the plugin may do (its
   permissions, its screens, and whether any action can spend money), and
   install it with one consent.

[Capabilities and Plugins](capability-nodes.md) covers setup inside a plugin,
private catalogs, updates, and removal. Plugins need Skulk 2.0.1 or later.

## First-run troubleshooting

| What you see | What to do |
| --- | --- |
| Skulk opened but no window appeared on macOS | Click the Skulk fox in the menu bar. A persistent Dock window is intentionally not shown. |
| The menu remains at **Stopped** on first launch | Choose **Start Skulk**. The initial startup is deliberately user-triggered. |
| The runtime does not reach **Ready** | Choose **Reveal Runtime Log** on macOS or **Open Runtime Log** in the Linux app. Headless operators can inspect `journalctl --user -u skulk`. |
| A second local node never appears | Confirm every node uses the same version and namespace. On macOS, enable **System Settings → Privacy & Security → Local Network → Skulk**, then stop and start Skulk. |
| macOS asks for Screen & System Audio Recording | Deny it. That permission is not part of the Skulk desktop contract. Include the app version when reporting the prompt. |
| The dashboard opens but shows only one node | That is a working one-node cluster. Start the other nodes, then troubleshoot discovery only if they do not join. |
| A gated model fails to download | Open **Settings → HuggingFace**, enter a token, and choose **Save changes**. Accept the model terms on the token's account, then retry the download. If it still fails, ask the administrator to check for a launch-time token override. |
| `sudo` looks frozen while asking for a password | Type the Linux account password and press Enter; no typing feedback is shown. |

Neither the macOS app nor the Windows app starts Skulk automatically at login
by default; on Windows, tick **Start Skulk When I Sign In** in the
notification-area menu to enable login startup. On Linux desktop, choosing
**Start Skulk** enables the user service, so it normally starts again at later
logins. Linux headless operators can explicitly enable the user service as
described above.

## Source and development installs

Use the source installer when you are contributing to Skulk, testing the
development branch, installing on a Linux distribution that the packages do
not cover, or need direct control over the source environment:

```bash
curl -fsSL https://raw.githubusercontent.com/Foxlight-Foundation/Skulk/main/install.sh | bash
```

The stable installer targets `main`. To install the development branch that
matches the `/next/` documentation:

```bash
curl -fsSL https://raw.githubusercontent.com/Foxlight-Foundation/Skulk/main/install.sh | bash -s -- --ref dev
```

See [Source builds and runtime paths](build-and-runtime) for deterministic
commit pins, manual setup, and the exact work performed by the installer.
