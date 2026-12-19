/** Engine identifier, including future packages. */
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
  mlx: 'MLX', mlx_audio: 'MLX Audio', llama_cpp: 'llama.cpp', llama_server: 'llama-server',
  tensorfold: 'TensorFold', strata: 'Strata', vllm: 'vLLM', comfy: 'ComfyUI',
  audio_cpp: 'audio.cpp', stable_diffusion_cpp: 'stable-diffusion.cpp',
}));

/** Preserve unfamiliar engine and hardware tags verbatim. */
export function parseBackendTag(tag: string | null | undefined): ServingBackend {
  const [name, lane] = (tag ?? '').split('-', 2);
  return {
    engine: name,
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

/**
 * Read resolved tags from either a live instance or a placement preview.
 * Telemetry can be incomplete on some ranks. RPC donors do not serve the model.
 */
export function instanceBackends(instance: unknown): string[] {
  const envelope = record(instance);
  if (!envelope) return [];
  const pooled = record(envelope.LlamaRpcInstance);
  const body = pooled ?? record(envelope.MlxRingInstance ?? envelope.MlxJacclInstance);
  const assignments = record(body?.shardAssignments ?? body?.shard_assignments);
  const shards = record(assignments?.runnerToShard ?? assignments?.runner_to_shard);
  const drivers = record(assignments?.nodeToRunner ?? assignments?.node_to_runner);
  const driver = pooled?.driverNode ?? pooled?.driver_node;
  const driverRunner = typeof driver === 'string' ? drivers?.[driver] : undefined;
  const tags = new Set<string>();
  for (const [runner, wrapped] of Object.entries(shards ?? {})) {
    if (pooled && driverRunner && runner !== driverRunner) continue;
    const metadata = record(wrapped);
    if (!metadata || metadata.RpcDonorShardMetadata) continue;
    const shard = record(Object.values(metadata)[0]);
    const backend = shard?.resolvedBackend ?? shard?.resolved_backend;
    if (typeof backend !== 'string' || !backend) continue;
    if (pooled && parseBackendTag(backend).engine !== 'llama_server') continue;
    tags.add(backend);
  }
  if (pooled && !tags.size) return ['llama_server'];
  return [...tags].sort();
}
