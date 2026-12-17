/** Engine identifier, including future packages. "served" denotes llama-server. */
export type ServingEngine = string;

/** The engine and accelerator resolved for a shard. */
export interface ServingBackend {
  engine: ServingEngine;
  accelerator: string | null;
}

const ACCELERATORS = new Map(Object.entries({
  metal: 'Metal', cuda: 'CUDA', rocm: 'ROCm', vulkan: 'Vulkan', cpu: 'CPU',
}));

const NAMES = new Map(Object.entries({
  mlx: 'MLX', mlx_audio: 'MLX Audio', llama_cpp: 'llama.cpp', served: 'llama-server',
  tensorfold: 'TensorFold', strata: 'Strata', vllm: 'vLLM', comfy: 'ComfyUI',
  audio_cpp: 'audio.cpp', stable_diffusion_cpp: 'stable-diffusion.cpp',
}));

/** Preserve unfamiliar engine and hardware tags verbatim. */
export function parseBackendTag(tag: string | null | undefined): ServingBackend {
  const [name, lane] = (tag ?? '').split('-', 2);
  return {
    engine: name === 'llama_server' ? 'served' : name,
    accelerator: lane ? ACCELERATORS.get(lane) ?? lane : null,
  };
}

/** Name a placement choice without requiring package-specific UI support. */
export function backendLabel(tag: string): string {
  const { engine, accelerator } = parseBackendTag(tag);
  const name = NAMES.get(engine) ?? engine;
  return accelerator ? `${name} · ${accelerator}` : name;
}

function record(value: unknown): Record<string, unknown> | undefined {
  if (typeof value === 'object' && value !== null) return value as Record<string, unknown>;
}

/** Read the planner's shard tags from the existing tagged preview response. */
export function previewBackends(instance: unknown): string[] {
  const envelope = record(instance);
  if (!envelope) return [];
  if (envelope.LlamaRpcInstance) return ['llama_server'];
  const body = record(envelope.MlxRingInstance ?? envelope.MlxJacclInstance);
  const assignments = record(body?.shardAssignments ?? body?.shard_assignments);
  const shards = record(assignments?.runnerToShard ?? assignments?.runner_to_shard);
  const tags = new Set<string>();
  for (const wrapped of Object.values(shards ?? {})) {
    const shard = record(Object.values(record(wrapped) ?? {})[0]);
    const backend = shard?.resolvedBackend ?? shard?.resolved_backend;
    if (typeof backend === 'string' && backend) tags.add(backend);
  }
  return [...tags].sort();
}
