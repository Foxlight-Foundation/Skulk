# Windows nodes

A Windows 11 (`x86_64`) PC can join a Skulk cluster as a **full inference node**
or as a **management node**. By default it serves GGUF text, vision, and
embedding models through the pinned `llama-server` build (CUDA on NVIDIA GPUs,
Vulkan on AMD and Intel GPUs, or CPU), speech synthesis and transcription
models through pinned `audio.cpp` `v0.9.7` speech packages (`cpu`, `vulkan`,
`cuda`), music and stem-separation models through pinned `audio.cpp` (`cpu`,
`vulkan`, `cuda`), native `ace_step` (`cpu`, `cuda`), and native `demucs`
(`cpu`) packages, native image models through pinned `stable-diffusion.cpp`
packages (`vulkan`, `cuda`), and ComfyUI LTX video models on NVIDIA CUDA GPUs,
hosts signed `windows-x86_64` capabilities from the built-in store, serves the
dashboard and the API, and takes part in model placement and master election
like a Linux or macOS node.

This page covers what a Windows node does, how to install and start one (through
the signed per-user `.msi` app or a source checkout), how its plugin service
works, and what has and has not been tested.

## What a Windows node does

- **Joins the cluster.** It finds the other nodes on the same network by
  itself, syncs the cluster's state and connects the data transport. If it
  does not, you can give it another node's address by hand; see
  [Troubleshooting](#troubleshooting).
- **Serves GGUF models through `llama-server`.** At startup Skulk downloads and
  verifies the pinned `llama-server` release archive for your hardware into
  `%USERPROFILE%\.skulk\engines\llama-server\` (CUDA + `cudart` on NVIDIA,
  Vulkan on AMD and Intel GPUs including integrated graphics, or CPU when no
  usable GPU backend is present). Pass `--no-worker` or set
  `SKULK_NODE_PARTICIPATION=management` to run as a coordinator/API-only
  management node instead.
- **Serves speech, music, stem-separation, native image, and CUDA video models
  on demand.** When a supported media model is placed on the Windows node, Skulk
  fetches and verifies the pinned `win_amd64` engine package (`audio.cpp`
  `v0.9.7` speech for `cpu`, `vulkan`, or `cuda`; `audio.cpp` music for `cpu`,
  `vulkan`, or `cuda`; `skulk-ace-step` for `cpu` or `cuda`; `skulk-demucs` for
  `cpu`; `stable-diffusion.cpp` for `vulkan` or `cuda`; or managed ComfyUI CUDA
  video runtime on NVIDIA GPUs) from the Foxlight engine channel and binds each
  sidecar server to a kill-on-close Win32 Job Object so no orphan server
  survives an abrupt runner exit.
- **Serves the dashboard and the API** on port 52415, for this machine and for
  others on the network.
- **Takes part in choosing the master.** A default (`full`) Windows node is an
  ordinary election candidate; a Windows node started with `--no-worker` or
  `SKULK_NODE_PARTICIPATION=management` campaigns as a last-resort candidate
  only when no inference node is present.
- **Keeps its own plugin service and installs `windows-x86_64` capabilities**,
  described [below](#plugins-on-windows).

## What it does not do

- **Platform-specific macOS/Linux engines stay on macOS or Linux.** Apple
  Silicon `mlx` / `mlx_audio` / `mlx_video` and Linux `vllm` engines run on
  macOS or Linux nodes; a Windows node in the same cluster still routes requests
  to and from those nodes transparently.
- **Local Model Preservation byte-worker jobs run on a macOS or Linux model-store
  host.** The signed `foxlight.model-preservation` capability installs and runs
  on Windows, while local preservation byte-worker jobs require a macOS or Linux
  model-store host (requests from a Windows node forward to the cluster's
  model-store host automatically).
- **There is no machine-wide Windows service.** In the packaged app you can tick
  **Start Skulk When I Sign In** in the notification-area menu so Skulk launches
  in your signed-in desktop session; from a source checkout it runs for as long
  as its terminal window is open. [Run Skulk as a service](run-skulk-as-a-service.md)
  covers unattended background daemons on macOS and Linux.

## Install

### Packaged app (recommended)

For most Windows 11 (`x86_64`) PCs, install the signed per-user **Skulk for
Windows** `.msi` from [Install Skulk](install.md#windows). Every executable and
native DLL in `%LOCALAPPDATA%\Programs\Skulk` is Authenticode-signed by
FoxlightAI Inc. (with Microsoft's signed Visual C++ and OpenMP runtime DLLs
bundled inside the packaged Python runtime), so you do not need Git, `uv`,
Node.js, or Smart App Control workarounds for unsigned virtual-environment
launchers.

The engine programs Skulk downloads later, such as `llama-server.exe` and
`audiocpp_server.exe`, do not use those bundled DLLs. If an engine fails to
start because `MSVCP140.dll` or `VCOMP140.DLL` is missing, install the
**[Microsoft Visual C++ 2015–2022 Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe)**
once.

### Source checkout (for contributors and custom branches)

For a source checkout you need:

- **Windows 11 on an x86-64 PC.** Windows on ARM64 has not been tried.
- **[Git](https://git-scm.com/download/win)** and
  **[uv](https://docs.astral.sh/uv/getting-started/installation/)**. uv
  installs the right Python itself.
- **[Node.js](https://nodejs.org/)**, to build the dashboard once: version
  20.19 or newer in the 20 line, or 22.12 or newer. The dashboard's build tool
  refuses anything older.
- **No compiler.** The networking and capability-kernel components come as
  prebuilt `win_amd64` packages. On a clean Windows installation without the
  **[Microsoft Visual C++ 2015–2022 Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe)**,
  install it so managed `llama-server.exe` and `audiocpp_server.exe` sidecars
  find `MSVCP140.dll` and `VCOMP140.DLL`.
- **The same Skulk build as the rest of the cluster.** Every node in a cluster
  must run the same version of Skulk.
- **The same network as the other nodes**, for them to find each other
  automatically.

In PowerShell, from the folder you want Skulk in:

```powershell
git clone https://github.com/Foxlight-Foundation/Skulk.git
cd Skulk
git checkout main
uv sync --locked
cd dashboard-react
npm ci
npm run build
cd ..
```

Check out the same branch or commit your other nodes run. `uv sync --locked`
installs exactly the packages the checkout names. It needs no compiler,
because the networking component is installed as a prebuilt package. On the
test machine it took 17 seconds.

Use an ordinary PowerShell window, not one opened with **Run as
administrator**. The plugin service refuses to be set up or to run as an
administrator.

## Start it

```powershell
uv run skulk
```

The first time, Windows Firewall has to allow Skulk to accept connections from
your network. If Windows asks, allow it on **private** networks. If it does not
ask and the other nodes cannot reach this one, add the permission by hand:
open **Windows Security**, then **Firewall & network protection**, then
**Allow an app through firewall**, and add the `python.exe` Skulk runs on.
This prints where it is:

```powershell
uv run python -c "import os, sys; print(os.path.realpath(sys._base_executable))"
```

The permission belongs to that exact file. Its folder is named after the
Python version, so after a Python update Windows has to be told again.

Then open `http://localhost:52415` in a browser. On the test machine the page
answered about 20 seconds after the start, and the node listed another node on
the network between half a minute and two minutes after the start.

To stop the node, press **Ctrl+Break** or **Ctrl+C** in its window. It leaves
the cluster and exits within a few seconds.

## Where Skulk keeps its files

| What | Where |
| --- | --- |
| The packaged Windows app (MSI install) | `%LOCALAPPDATA%\Programs\Skulk` |
| Packaged app settings (`settings.env`) and runtime logs | `%LOCALAPPDATA%\Skulk\Desktop` |
| The cluster's settings, `skulk.yaml` | `%USERPROFILE%\.skulk` in the packaged app, or the folder you start Skulk from in a source checkout |
| The node's own settings, data and cache | `.skulk` in your user folder (`%USERPROFILE%\.skulk`) |
| The plugin service | `%LOCALAPPDATA%\Skulk\plugins` |

Set `SKULK_HOME`, to a folder name inside your user folder or to a full path,
to keep the node's own settings, data and cache somewhere else. It moves
nothing else: `skulk.yaml` is still read from the folder you start Skulk in,
the ports stay the same, and your account still has one plugin service, which
belongs to the first configuration that set it up.

## Plugins on Windows

The first time you open the **Plugins** page in a dashboard on the Windows PC
itself, at `http://localhost:52415`, Skulk starts setting up the plugin
service and shows its progress, as it does on macOS and Linux. It does not ask
first.

A dashboard opened from another machine on the network, or on the PC through
its network address, does not start setup and cannot manage plugins; it says
to open Plugins on the host itself. On macOS and Linux a dashboard reached
over Tailscale counts as being on the host too. That has not been tried on
Windows.

On Windows, setup:

1. Copies Skulk's own Python environment into
   `%LOCALAPPDATA%\Skulk\plugins`, about 450 MB.
2. Registers one scheduled task for your account in Task Scheduler. This needs
   no administrator prompt.
3. Starts the service and waits until it answers.

On the test machine this took four to four and a half minutes, most of it the
copy.

Things to know about the service:

- **It runs as you, and only while you are signed in.** Windows gives an
  ordinary account no other way to keep a program running. A service for the
  whole machine is not offered.
- **A restart can take up to a minute.** Task Scheduler starts the task once a
  minute. While the service is running, each of those starts finds it there
  and ends at once, so Task Scheduler shows the task as running. After the
  service stops, or after you sign in, the next start brings it back.
- **Its task is named after your account**:
  `foundation.foxlight.skulk.plugins.` followed by your account's identifier
  (it begins `S-1-5-21-`). Two people on one PC each get their own.
- **Stopping it is done by setup**, which switches the task off and asks the
  service to stop. Ending the task in Task Scheduler also stops it, but the
  next minute starts it again unless the task is disabled.
- **It stays after Skulk is stopped.** The copy and the task belong to your
  account, not to the node's window or the checkout. Stopping the node, or
  deleting the checkout, removes neither.

### Stop or remove the plugin service

To stop the service and keep it stopped: open **Task Scheduler**, select
**Task Scheduler Library**, find the task whose name begins
`foundation.foxlight.skulk.plugins.`, and choose **Disable**, then **End**, in
that order. Disabled first, the task is not started again by the next minute.
Enable it again to bring the service back.

To remove the plugin service completely (with Skulk stopped first), run one
command in an ordinary PowerShell window:

```powershell
# Packaged Windows app:
& "$env:LOCALAPPDATA\Programs\Skulk\python\Scripts\skulk-plugin-service.exe" remove

# Source checkout:
uv run skulk-plugin-service remove
```

`skulk-plugin-service remove` verifies that the task and service folder belong
to this account and Skulk configuration, stops the manager and any running
plugin owners, deletes the Task Scheduler task, removes the local connection
record (`%USERPROFILE%\.skulk\managed-service\connection.json`), and deletes
`%LOCALAPPDATA%\Skulk\plugins`. After that the node reads as never set up, and
opening **Plugins** sets the service up again from nothing.

If you ever need to remove the three parts by hand instead (with Skulk stopped):

1. Stop the node (**Stop Skulk** in the notification-area menu, or
   **Ctrl+Break** in its window).
2. In Task Scheduler, **Disable**, **End** and then **Delete** the task.
3. Delete `%USERPROFILE%\.skulk\managed-service` (the node's connection record)
   and `%LOCALAPPDATA%\Skulk\plugins` (if Windows says a file is in use, wait a
   few seconds for the service to finish exiting and try again). Always delete
   `managed-service` too so a later setup does not see a stale profile record.

### If setup says a path is too long

Windows limits a file's path to 259 characters unless long paths are switched
on for the machine, and they are off by default.

The plugin service lives in your user folder, at
`C:\Users\` your user name `\AppData\Local\Skulk\plugins`, and cannot be put
anywhere else. The copy of Skulk inside it has deeply nested files. With the
environment a source checkout gives today, the copy fits when that folder's
path is 59 characters or shorter, which means a user name of about 22
characters or fewer.

If it does not fit, setup stops before it copies anything and says how many
characters too long the path is. By then it has made the service's folder and
a record of the attempt inside it, and nothing else: there is no copy and no
scheduled task, and the Plugins page shows the failure with a **Try again**
button.

The way out is to switch long paths on in Windows: the **Enable Win32 long
paths** policy, or the `LongPathsEnabled` value in the registry. Either needs
an administrator. Trying again after that has not been tested on a machine
where setup was first refused. The only other way is a user folder with a
shorter name.

Installing a plugin has the same kind of check, with its own message, for the
folder the plugin goes into. Signed `windows-x86_64` releases in the built-in
store (`skulkapps.foxlight.ai`) are verified against this limit before any files
are staged.

## Troubleshooting

**"could not listen for peers on TCP port 52416".** Skulk could not take the
port it uses to talk to other nodes. The message goes on to give Windows' own
reason, with an error number; read that first. Most often another program
holds the port: the default lies in the range Windows hands out to programs
that ask for any free port, so this can happen by chance. In that case start
Skulk again, or give it another port with `--libp2p-port` or
`SKULK_LIBP2P_PORT`. If the reason is something else, a different port may not
help.

**The node runs but sees no other node.** Check, in this order: that Windows
Firewall allows Skulk on your network (see [Start it](#start-it)); that the
machines are on the same network; that every node uses the same
`SKULK_LIBP2P_NAMESPACE`, or none; and that every node runs the same Skulk
build.

If all of that holds and the nodes still do not list each other, give this
node another node's address before you start it, in the same PowerShell
window:

```powershell
$env:SKULK_BOOTSTRAP_PEERS = "/ip4/192.168.1.20/tcp/52416"
$env:SKULK_ZENOH_CONNECT = "tls/192.168.1.20:7447"
uv run skulk
```

Put the other node's address in place of `192.168.1.20`. The first line is for
the connection the nodes coordinate over: `52416` is the other node's
`--libp2p-port`, which is 52416 unless it was changed. The second is for the
link that carries a model's answers: the other node's log names that address
and port in the line that says `Zenoh DATA plane ENABLED on`, and the port is
7447 unless it was changed. Set both. Each takes several addresses separated
by commas, and with `SKULK_ZENOH_CONNECT` set this node no longer searches for
that link by itself. Only a cluster of two nodes has been run this way.

On the test machine the two nodes found each other by themselves in all eleven
runs on two days. On a third day they did not within five minutes. That was a
fault in the test and not in the Windows node: the Mac node had been started
in a way that left it unable to send multicast packets, so no node could find
it. Its log said so every minute, in a line that says
`error sending packet on iface address`. With both lines set the nodes
connected.

**A chat request through this node gets no answer.** The nodes list each
other, a model loads on the other node, and a request sent to this node waits
without an answer and without an error. This is what happens when the nodes
are connected for coordination and the link that carries answers is missing.
Both nodes say so in their logs a minute or two after the start, in a line
that says `Zenoh data plane ISOLATED`, and `/state` lists a `zenoh_isolated`
health error. Set `SKULK_ZENOH_CONNECT` as shown above and start the node
again. On the test machine this happened when the node was given
`SKULK_BOOTSTRAP_PEERS` alone.

**Running without local model placement.** Pass `--no-worker` or set
`SKULK_NODE_PARTICIPATION=management` before `uv run skulk` if you want the
Windows PC to serve only the dashboard and API while models stay on other nodes.

**Windows blocks `uv run`.** The message is "An Application Control policy
has blocked this file". On the test machine, with Smart App Control switched
on, Windows blocked the small launcher uv creates
(`.venv\Scripts\python.exe`) on two days. On the first it was blocked three
times within a few seconds and ran again hours later. On the second it was
blocked in all seven tries over 19 minutes, though it had run on that machine
before, and it was still blocked about 19 hours later.

At that later time Windows also refused to load Skulk's networking library
(`skulk_pyo3_bindings`, then version 0.2.12, which was not signed) in all six
tries over six minutes. The same file had loaded about 19 hours earlier. A start that gets as
far as that library ends with
`ImportError: DLL load failed while importing skulk_pyo3_bindings` and the
same message, and the node does not run.

From version 0.2.13 the library in the Windows wheel is signed by FoxlightAI
Inc. On the test machine, with Smart App Control on, the signed library
loaded in all four tries. The unsigned library of the same build loaded in the
same four tries, so those tries do not show that the signature is what
prevents a refusal. The launcher uv creates is not Skulk's to sign.

The cause was not established, and Skulk has no setting that avoids all Smart
App Control blocks. When Smart App Control blocks only the generated script
trampoline (`.venv\Scripts\skulk.exe`) while allowing the Python Software
Foundation's signed `.venv\Scripts\python.exe` launcher, start Skulk through
Python directly:

```powershell
uv run python -c "from skulk.main import main; main()"
```

Try again before changing Windows security settings, and expect that an initial
Smart App Control / Windows Defender scan of the provisioned `llama-server.exe`
can add 15–20 seconds to the very first device probe.

## What has been tested

On a Windows 11 PC (x86-64, Intel integrated Vulkan graphics) and a discrete
NVIDIA L4 (`sm_89`) Windows x86-64 machine, running with ordinary user rights
(`LongPathsEnabled = 0`):

- Installing without a compiler, and starting as an ordinary user.
- Auto-provisioning the pinned Windows `llama-server` CUDA + `cudart`, Vulkan,
  and CPU `.zip` builds, pinned `audio.cpp` `win_amd64` CPU, Vulkan, and CUDA
  packages, and pinned `stable-diffusion.cpp` `win_amd64` Vulkan and CUDA
  packages, NVML + DXGI + PDH GPU / power / OS / processor telemetry,
  non-streaming and streaming GGUF chat completions (`llama_server-cuda` and
  `llama_server-vulkan`), GGUF embeddings (`llama_server-vulkan` and
  `llama_server-cpu`), `audio.cpp` CPU / Vulkan / CUDA server readiness,
  `stable-diffusion.cpp` Vulkan (`Vulkan0`) and CUDA (`CUDA0`) runtime probes,
  and Win32 Job Object cleanup when a runner exits abruptly.
- Upgrading the signed per-user Windows `.msi` package in place while Smart App
  Control actively blocked unsigned local executables, verifying `Skulk.exe`
  checks and interactive cluster join.
- Discovering all five `windows-x86_64` capability bundles from the live
  built-in store (`skulkapps.foxlight.ai`) and installing, activating, and
  opening a live `windows-x86_64` capability surface as an ordinary user.
- Joining a Mac node by discovery alone, syncing state, connecting the data
  transport, staying up while the other node left and came back, and leaving
  cleanly.
- Joining a four-node heterogeneous cluster alongside macOS (Apple Silicon),
  Linux AMD, and Linux NVIDIA nodes over Tailscale with mutual-TLS Zenoh,
  staging verified GGUF bundles from a remote Linux model store onto the
  Windows worker, serving cross-node `/v1/embeddings` and streaming
  `/v1/chat/completions` back over Zenoh, rendering the Windows topology badge
  alongside the Apple, AMD, and NVIDIA nodes, and leaving cleanly without
  disturbing running instances.
- A chat request through the Windows node to a model on a Mac node: the model
  was placed through the Windows node's API, and one whole answer and one
  streamed answer came back from it. In this run the Windows node was given
  the Mac's addresses by hand.
- The dashboard and the API, from the machine itself and from another machine
  on the network.
- Setting up the plugin service from nothing to ready, reconnecting to it
  after the node restarted, and stopping it.
- Removing the plugin service by hand and setting it up again.

## What has not been tested

- Windows on ARM64.
- Live hardware runs on a discrete AMD or Intel Arc GPU (unit tests cover the
  archive pinning, variant fallback, discrete VRAM sizing, and Intel Sysman /
  AMD `atiadlxx.dll` temperature and board-power telemetry).
- An account that was never an administrator. The test account is an
  administrator that runs Skulk with ordinary rights.
- The plugin service coming back after signing out and in again.
- Removing the plugin service by hand with a plugin installed.
- Multi-node GGUF sharding (`LlamaRpc`) spanning a Windows node and another
  Linux or Windows node.
- A chat request with the nodes left to find each other by themselves.
- Chat from the dashboard's chat page, a long answer, tools, images,
  cancelling a request, or several requests at once through a Windows node.
