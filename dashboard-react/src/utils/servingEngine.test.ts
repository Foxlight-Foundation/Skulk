import { describe, expect, it } from 'vitest';
import { instanceBackends, parseBackendTag } from './servingEngine';

describe('parseBackendTag', () => {
  it('names every engine and its accelerator', () => {
    expect(parseBackendTag('comfy-rocm')).toEqual({ engine: 'comfy', accelerator: 'ROCm' });
    expect(parseBackendTag('vllm-cuda')).toEqual({ engine: 'vllm', accelerator: 'CUDA' });
    expect(parseBackendTag('llama_server-vulkan')).toEqual({ engine: 'llama_server', accelerator: 'Vulkan' });
    expect(parseBackendTag('llama_cpp-cpu')).toEqual({ engine: 'llama_cpp', accelerator: 'CPU' });
    expect(parseBackendTag('stable_diffusion_cpp-cuda')).toEqual({ engine: 'stable_diffusion_cpp', accelerator: 'CUDA' });
    expect(parseBackendTag('stable_diffusion_cpp-metal')).toEqual({ engine: 'stable_diffusion_cpp', accelerator: 'Metal' });
    expect(parseBackendTag('audio_cpp-metal')).toEqual({ engine: 'audio_cpp', accelerator: 'Metal' });
    expect(parseBackendTag('mlx_audio-metal')).toEqual({ engine: 'mlx_audio', accelerator: 'Metal' });
    expect(parseBackendTag('test_video')).toEqual({ engine: 'test_video', accelerator: null });
    expect(parseBackendTag('mlx')).toEqual({ engine: 'mlx', accelerator: null });
  });

  it('keeps unknown identities distinct from MLX', () => {
    expect(parseBackendTag(undefined)).toEqual({ engine: '', accelerator: null });
    expect(parseBackendTag('')).toEqual({ engine: '', accelerator: null });
    expect(parseBackendTag('tensorfold-cuda')).toEqual({ engine: 'tensorfold', accelerator: 'CUDA' });
    expect(parseBackendTag('strata-rocm')).toEqual({ engine: 'strata', accelerator: 'ROCm' });
    expect(parseBackendTag('future_engine-npu')).toEqual({ engine: 'future_engine', accelerator: 'npu' });
  });
});

describe('instanceBackends', () => {
  it('reads the stamped rank even when the first rank lacks telemetry', () => {
    expect(instanceBackends({ MlxRingInstance: { shardAssignments: { runnerToShard: {
      a: { PipelineShardMetadata: {} },
      b: { PipelineShardMetadata: { resolvedBackend: 'mlx-metal' } },
    } } } })).toEqual(['mlx-metal']);
  });

  it('keeps RPC pooling without inventing an accelerator from a donor', () => {
    expect(instanceBackends({ LlamaRpcInstance: { shard_assignments: { runner_to_shard: {
      a: { RpcDonorShardMetadata: { resolved_backend: 'llama_server-cuda' } },
    } } } })).toEqual(['llama_server']);
  });

  it('keeps a package named served distinct from llama-server', () => {
    expect(parseBackendTag('served-vulkan').engine).toBe('served');
  });
});
