---
id: engines
title: Built-in engines
---

<!-- Copyright 2025 Foxlight Foundation -->

The engines Skulk names in its own code: MLX, llama.cpp, llama-server, vLLM, Comfy, stable-diffusion.cpp, audio.cpp, ACE-Step, Demucs and MLX video, and how each is provisioned.

This page is being written. Until it is, this part is described in these
sections of the [architecture narrative](../architecture.md):

- [Managed engine provisioning](../architecture.md#managed-engine-provisioning)
- [Native image engine](../architecture.md#native-image-engine)
- [Managed vLLM first-use runtime](../architecture.md#managed-vllm-first-use-runtime)
- [Native Apple video runtime](../architecture.md#native-apple-video-runtime)
- [ComfyUI engine provisioning](../architecture.md#comfyui-engine-provisioning)
- [ComfyUI runner](../architecture.md#comfyui-runner)
- [Trusted Comfy workflow extensions](../architecture.md#trusted-comfy-workflow-extensions)
- [NVIDIA / CUDA nodes](../architecture.md#nvidia--cuda-nodes)
- [KV cache backends](../architecture.md#kv-cache-backends)

See the [system map](./overview.md) for how this part fits with the rest.
