import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { ThemeProvider } from 'styled-components';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { darkTheme } from '../../theme/theme';
import { ModelStorePage } from './DownloadsPage';

Object.defineProperty(globalThis, 'IS_REACT_ACT_ENVIRONMENT', { value: true, configurable: true });

vi.mock('../../i18n/tolgee', () => ({
  useSkulkTranslation: () => ({
    t: (_key: string, fallback: string, params?: Record<string, unknown>) =>
      fallback.replace(/\{(\w+)\}/g, (match, name: string) =>
        params && name in params ? String(params[name]) : match),
  }),
}));

vi.mock('../../hooks/useToast', () => ({
  addToast: vi.fn(),
}));

vi.mock('../layout/StoreRegistryTable', () => ({
  StoreRegistryTable: ({
    entries,
    onLaunch,
    onPlacement,
  }: {
    entries: Array<{ model_id: string }>;
    onLaunch?: (modelId: string) => void;
    onPlacement?: (modelId: string) => void;
  }) => (
    <div>
      <div data-testid="store-registry">
        {entries.map((entry) => entry.model_id).join(',')}
      </div>
      <button data-testid="placement" onClick={() => onPlacement?.('org/test')} />
      <button data-testid="mock-quick-launch" onClick={() => onLaunch?.('org/video-model')} />
    </div>
  ),
}));

vi.mock('./ModelSearchModal', () => ({
  ModelSearchModal: ({ onDownloadStarted }: { onDownloadStarted?: (modelId: string) => void }) => (
    <button
      data-testid="mock-download-start"
      onClick={() => onDownloadStarted?.('meta-llama/gated')}
    />
  ),
  readAcceptedDownload: async () => ({ rejected: false, reason: null }),
  extractErrorDetail: async () => null,
}));

vi.mock('../cluster/PlacementManager', () => ({
  PlacementManager: ({ onLaunch }: import('../cluster/PlacementManager').PlacementManagerProps) => (
    <button data-testid="place-strict" onClick={() => onLaunch({
      modelId: 'org/test', sharding: 'Pipeline', instanceMeta: 'MlxRing', minNodes: 1,
      excludedNodes: [], engineOrder: ['tensorfold'], requiredEngine: 'tensorfold',
    })} />
  ),
}));

let root: Root | null = null;
let container: HTMLDivElement | null = null;

function jsonResponse(payload: object): Response {
  return new Response(JSON.stringify(payload), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
  });
}

function reconciliationResponse(state = 'complete'): Response {
  return jsonResponse({
    state,
    inventory_only: false,
    scanned_nodes: 2,
    discovered_artifacts: 1,
    pending_imports: 0,
    imported_artifacts: 1,
    failures: [],
    last_verified_at: '2026-08-10T12:00:00Z',
  });
}

async function renderModelStore(withTopology = false): Promise<void> {
  container = document.createElement('div');
  document.body.append(container);
  root = createRoot(container);
  await act(async () => {
    root?.render(
      <ThemeProvider theme={darkTheme}>
        <ModelStorePage
          topology={withTopology ? { nodes: {}, edges: [] } : null}
          downloads={{}}
          nodeResources={{}}
          instances={{}}
          runners={{}}
        />
      </ThemeProvider>,
    );
  });
}

async function flushEffects(): Promise<void> {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

afterEach(async () => {
  await act(async () => root?.unmount());
  container?.remove();
  root = null;
  container = null;
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

describe('ModelStorePage registry convergence', () => {
  it('retries an initial registry failure and renders the recovered model', async () => {
    vi.useFakeTimers();
    let registryRequests = 0;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path === '/models') return jsonResponse({ data: [] });
      if (path === '/store/downloads') return jsonResponse({ downloads: [] });
      if (path === '/store/reconciliation') return reconciliationResponse();
      if (path === '/store/registry') {
        registryRequests += 1;
        if (registryRequests === 1) throw new TypeError('connection reset');
        return jsonResponse({
          entries: [{
            model_id: 'org/recovered-model',
            total_bytes: 1024,
            files: ['model.gguf'],
            downloaded_at: '2026-07-31T00:00:00Z',
          }],
        });
      }
      throw new Error(`unexpected fetch: ${path}`);
    }));

    await renderModelStore();
    await flushEffects();
    expect(container?.textContent).not.toContain('org/recovered-model');
    expect(registryRequests).toBe(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
    });
    await flushEffects();

    expect(container?.textContent).toContain('org/recovered-model');
    expect(registryRequests).toBe(2);
  });

  it('keeps polling when the final download check succeeds but registry refresh fails', async () => {
    vi.useFakeTimers();
    let registryRequests = 0;
    let downloadRequests = 0;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path === '/models') return jsonResponse({ data: [] });
      if (path === '/store/downloads') {
        downloadRequests += 1;
        return jsonResponse({
          downloads: downloadRequests === 1 ? [{ model_id: 'org/new-model' }] : [],
        });
      }
      if (path === '/store/reconciliation') return reconciliationResponse();
      if (path === '/store/registry') {
        registryRequests += 1;
        if (registryRequests === 2) throw new TypeError('empty response');
        return jsonResponse({
          entries: registryRequests >= 3 ? [{
            model_id: 'org/new-model',
            total_bytes: 2048,
            files: ['model.gguf'],
            downloaded_at: '2026-07-31T00:00:00Z',
          }] : [],
        });
      }
      throw new Error(`unexpected fetch: ${path}`);
    }));

    await renderModelStore();
    await flushEffects();
    expect(registryRequests).toBe(1);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
    });
    await flushEffects();
    expect(registryRequests).toBe(2);
    expect(container?.textContent).not.toContain('org/new-model');

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
    });
    await flushEffects();

    expect(container?.textContent).toContain('org/new-model');
    expect(registryRequests).toBe(3);
  });

  it('does not restart polling when an in-flight refresh finishes after unmount', async () => {
    vi.useFakeTimers();
    let registryRequests = 0;
    let resolveRegistry: ((response: Response) => void) | undefined;
    const pendingRegistry = new Promise<Response>((resolve) => {
      resolveRegistry = resolve;
    });
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path === '/models') return jsonResponse({ data: [] });
      if (path === '/store/downloads') return jsonResponse({ downloads: [] });
      if (path === '/store/reconciliation') return reconciliationResponse();
      if (path === '/store/registry') {
        registryRequests += 1;
        return pendingRegistry;
      }
      throw new Error(`unexpected fetch: ${path}`);
    }));

    await renderModelStore();
    expect(registryRequests).toBe(1);

    await act(async () => root?.unmount());
    root = null;
    resolveRegistry?.(new Response(null, { status: 503 }));
    await flushEffects();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10_000);
    });

    expect(registryRequests).toBe(1);
  });

  it('keeps polling while reconciliation is still importing', async () => {
    vi.useFakeTimers();
    let registryRequests = 0;
    let reconciliationRequests = 0;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path === '/models') return jsonResponse({ data: [] });
      if (path === '/store/downloads') return jsonResponse({ downloads: [] });
      if (path === '/store/reconciliation') {
        reconciliationRequests += 1;
        return reconciliationResponse(
          reconciliationRequests === 1 ? 'importing' : 'complete',
        );
      }
      if (path === '/store/registry') {
        registryRequests += 1;
        return jsonResponse({
          entries: registryRequests >= 2 ? [{
            model_id: 'org/imported-model',
            total_bytes: 4096,
            files: ['model.gguf'],
            downloaded_at: '2026-08-10T12:00:00Z',
          }] : [],
        });
      }
      throw new Error(`unexpected fetch: ${path}`);
    }));

    await renderModelStore();
    await flushEffects();
    expect(container?.textContent).not.toContain('org/imported-model');
    expect(registryRequests).toBe(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
    });
    await flushEffects();

    expect(container?.textContent).toContain('org/imported-model');
    expect(registryRequests).toBe(2);
  });
});

describe('ModelStorePage failed-download surfacing', () => {
  const GATED_REASON =
    "Access to 'meta-llama/gated' is restricted and this node sent no Hugging Face token.";

  it('toasts the store reason when a download transitions to failed, then converges', async () => {
    vi.useFakeTimers();
    const { addToast } = await import('../../hooks/useToast');
    let downloadRequests = 0;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path === '/models') return jsonResponse({ data: [] });
      if (path === '/store/downloads') {
        downloadRequests += 1;
        return jsonResponse({
          downloads: downloadRequests === 1
            ? [{ modelId: 'meta-llama/gated', progress: 0.1, status: 'downloading' }]
            : [{ modelId: 'meta-llama/gated', progress: 0.1, status: 'failed', error: GATED_REASON }],
        });
      }
      if (path === '/store/reconciliation') return reconciliationResponse();
      if (path === '/store/registry') return jsonResponse({ entries: [] });
      throw new Error(`unexpected fetch: ${path}`);
    }));

    await renderModelStore();
    await flushEffects();
    expect(addToast).not.toHaveBeenCalled();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
    });
    await flushEffects();

    expect(addToast).toHaveBeenCalledWith(expect.objectContaining({
      type: 'error',
      message: expect.stringContaining(GATED_REASON),
    }));

    // The failed entry is terminal: the 2s poll must stop instead of spinning
    // on a listing that now permanently includes it.
    const requestsAfterToast = downloadRequests;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(6000);
    });
    expect(downloadRequests).toBe(requestsAfterToast);
  });

  it('does not toast a failure already listed on the first fetch', async () => {
    vi.useFakeTimers();
    const { addToast } = await import('../../hooks/useToast');
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path === '/models') return jsonResponse({ data: [] });
      if (path === '/store/downloads') {
        return jsonResponse({
          downloads: [{ modelId: 'meta-llama/gated', progress: 0, status: 'failed', error: GATED_REASON }],
        });
      }
      if (path === '/store/reconciliation') return reconciliationResponse();
      if (path === '/store/registry') return jsonResponse({ entries: [] });
      throw new Error(`unexpected fetch: ${path}`);
    }));

    await renderModelStore();
    await flushEffects();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(4000);
    });
    await flushEffects();

    expect(addToast).not.toHaveBeenCalled();
  });
});

describe('ModelStorePage failed-download retry', () => {
  it('toasts again when a retry fails before ever being observed as live', async () => {
    vi.useFakeTimers();
    const { addToast } = await import('../../hooks/useToast');
    const REASON = "Access to 'meta-llama/gated' is restricted and this node sent no Hugging Face token.";
    let downloadRequests = 0;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path === '/models') return jsonResponse({ data: [] });
      if (path === '/store/downloads') {
        downloadRequests += 1;
        return jsonResponse({
          downloads: downloadRequests === 1
            ? [{ modelId: 'meta-llama/gated', progress: 0.1, status: 'downloading' }]
            : [{ modelId: 'meta-llama/gated', progress: 0.1, status: 'failed', error: REASON }],
        });
      }
      if (path === '/store/reconciliation') return reconciliationResponse();
      if (path === '/store/registry') return jsonResponse({ entries: [] });
      throw new Error(`unexpected fetch: ${path}`);
    }));

    await renderModelStore();
    await flushEffects();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
    });
    await flushEffects();
    expect(addToast).toHaveBeenCalledTimes(1);

    // Retry: the store accepts the new attempt, but it fails again before any
    // poll observes a live status. Forgetting the model on accept means the
    // repeat failure toasts instead of being treated as already known.
    const retryButton = container?.querySelector('[data-testid="mock-download-start"]') as HTMLButtonElement;
    await act(async () => {
      retryButton.click();
    });
    await flushEffects();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
    });
    await flushEffects();

    expect(addToast).toHaveBeenCalledTimes(2);
  });
});

describe('ModelStorePage quick launch', () => {
  function stubLaunch(placement: object): void {
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path === '/models') return jsonResponse({ data: [] });
      if (path === '/store/downloads') return jsonResponse({ downloads: [] });
      if (path === '/store/reconciliation') return reconciliationResponse();
      if (path === '/store/registry') return jsonResponse({ entries: [] });
      if (path === '/place_instance') return jsonResponse(placement);
      throw new Error(`unexpected fetch: ${path}`);
    }));
  }

  it('passes an explicit engine constraint through to the placement API', async () => {
    stubLaunch({ message: 'Command received.' });
    await renderModelStore(true);
    await flushEffects();
    await act(async () => container!.querySelector<HTMLButtonElement>('[data-testid=placement]')!.click());
    await act(async () => container!.querySelector<HTMLButtonElement>('[data-testid=place-strict]')!.click());
    await flushEffects();
    const request = vi.mocked(fetch).mock.calls.find(([path]) => path === '/place_instance');
    expect(JSON.parse(String(request?.[1]?.body))).toMatchObject({
      model_id: 'org/test', engine_order: ['tensorfold'], required_engine: 'tensorfold',
    });
  });

  async function quickLaunch(): Promise<void> {
    await renderModelStore();
    await flushEffects();
    await act(async () => {
      container?.querySelector<HTMLButtonElement>('[data-testid="mock-quick-launch"]')?.click();
    });
    await flushEffects();
  }

  it('says the video engine installs with the model when the placement installs it', async () => {
    const { addToast } = await import('../../hooks/useToast');
    stubLaunch({
      message: 'Command received.',
      command_id: 'c-1',
      instance_id: 'c-1',
      engine_install: {
        engine: 'comfy',
        node_ids: ['node-a'],
        approximate_download_bytes: 7 * 1024 ** 3,
        detail: 'server wording',
      },
    });

    await quickLaunch();

    expect(addToast).toHaveBeenCalledWith({
      type: 'success',
      message:
        'Launching org/video-model. The video engine (about 7 GB) will be installed with this model, so placement will take longer.',
      duration: 10000,
    });
  });

  it('keeps the plain launch toast when nothing installs', async () => {
    const { addToast } = await import('../../hooks/useToast');
    stubLaunch({ message: 'Command received.', command_id: 'c-2', instance_id: 'c-2', engine_install: null });

    await quickLaunch();

    expect(addToast).toHaveBeenCalledWith({ type: 'success', message: 'Launching org/video-model' });
  });
});
