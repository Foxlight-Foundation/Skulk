import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { ThemeProvider } from 'styled-components';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { darkTheme } from '../../theme/theme';
import { RunningInstanceCard, type RunningInstanceCardProps } from './RunningInstanceCard';

Object.defineProperty(globalThis, 'IS_REACT_ACT_ENVIRONMENT', { value: true, configurable: true });

vi.mock('../../i18n/tolgee', () => ({
  useSkulkTranslation: () => ({
    t: (_key: string, fallback: string) => fallback,
  }),
}));

let root: Root | null = null;
let container: HTMLDivElement | null = null;

async function renderCard(props: RunningInstanceCardProps): Promise<void> {
  container = document.createElement('div');
  document.body.append(container);
  root = createRoot(container);
  await act(async () => {
    root?.render(
      <ThemeProvider theme={darkTheme}>
        <RunningInstanceCard {...props} />
      </ThemeProvider>,
    );
  });
}

afterEach(async () => {
  await act(async () => root?.unmount());
  container?.remove();
  root = null;
  container = null;
});

const readyCard: RunningInstanceCardProps = {
  instanceId: 'instance-1',
  modelId: 'org/model',
  sharding: 'Pipeline',
  instanceType: 'MlxRing',
  engine: 'mlx',
  nodeStatuses: [{ name: 'node', state: 'ready' }],
  status: 'ready',
  onChat: vi.fn(),
};

describe('RunningInstanceCard engine label', () => {
  it.each([['tensorfold', 'TensorFold'], ['strata', 'Strata'], ['future', 'future'], ['served', 'served']])(
    'renders %s with its actual accelerator', async (engine, name) => {
      await renderCard({ ...readyCard, engine, accelerator: 'Metal' });
      expect(container!.textContent).toContain(name + ' · Metal');
      expect(container!.textContent).not.toContain('MLX Ring');
    },
  );

  it('distinguishes missing placement telemetry from a known MLX instance', async () => {
    await renderCard({ ...readyCard, engine: '' });
    expect(container!.textContent).toContain('Engine unreported');
    expect(container!.textContent).not.toContain('MLX Ring');
  });

  it('names a non-MLX engine and its accelerator instead of an MLX ring', async () => {
    await renderCard({ ...readyCard, modelId: 'org/video', engine: 'comfy', accelerator: 'ROCm', supportsTextChat: false });
    expect(container!.textContent).toContain('ComfyUI · ROCm');
    expect(container!.textContent).not.toContain('MLX Ring');
  });

  it('names the native image engine and its accelerator', async () => {
    await renderCard({ ...readyCard, engine: 'stable_diffusion_cpp', accelerator: 'CUDA', supportsTextChat: false });
    expect(container!.textContent).toContain('Image engine · CUDA');
    expect(container!.textContent).not.toContain('MLX Ring');
  });

  it('keeps the MLX sharding and transport label', async () => {
    await renderCard({ ...readyCard, supportsTextChat: true });
    expect(container!.textContent).toContain('Pipeline · MLX Ring');
  });

  it('names served llama.cpp with its accelerator', async () => {
    await renderCard({ ...readyCard, engine: 'llama_server', accelerator: 'Vulkan', supportsTextChat: true });
    expect(container!.textContent).toContain('Served (llama.cpp) · Vulkan');
  });
});

describe('RunningInstanceCard chat action', () => {
  it('shows chat for a ready text-generation model', async () => {
    await renderCard({ ...readyCard, supportsTextChat: true });

    expect([...container!.querySelectorAll('button')].some((button) => button.textContent?.includes('Chat'))).toBe(true);
  });

  it('hides chat for a ready speech-only model', async () => {
    await renderCard({ ...readyCard, modelId: 'org/tts', supportsTextChat: false });

    expect([...container!.querySelectorAll('button')].some((button) => button.textContent?.includes('Chat'))).toBe(false);
  });
});

describe('RunningInstanceCard in-progress spinner', () => {
  it('shows a spinner beside an engine install, which has no progress bar', async () => {
    await renderCard({
      ...readyCard,
      status: 'loading',
      statusMessage: 'Installing engine (about 1 GB)...',
      onChat: undefined,
    });
    expect(container!.textContent).toContain('Installing engine (about 1 GB)...');
    expect(container!.querySelector('[role="status"]')).not.toBeNull();
  });

  it('leaves the spinner out while a progress bar shows the load moving', async () => {
    await renderCard({ ...readyCard, status: 'loading', loadProgress: 40, onChat: undefined });
    expect(container!.querySelector('[role="status"]')).toBeNull();
  });

  it('shows no spinner on a ready instance', async () => {
    await renderCard(readyCard);
    expect(container!.querySelector('[role="status"]')).toBeNull();
  });
});
