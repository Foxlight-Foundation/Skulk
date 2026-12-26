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

vi.mock('../layout/StoreRegistryTable', async (importOriginal) => {
  const { StoreRegistryTable } = await importOriginal<typeof import('../layout/StoreRegistryTable')>();
  return {
    StoreRegistryTable: (props: React.ComponentProps<typeof StoreRegistryTable>) => (
      <div>
        <div data-testid="store-registry">
          {props.entries.map((entry) => entry.model_id).join(',')}
        </div>
        <button data-testid="mock-delete" onClick={() => props.onDelete(props.entries[0]!, false)} />
        <button data-testid="mock-quick-launch" onClick={() => props.onLaunch?.('org/video-model')} />
        {props.sovereign?.entries.length ? <StoreRegistryTable {...props} /> : null}
      </div>
    ),
  };
});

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
  PlacementManager: () => null,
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

async function renderModelStore(): Promise<void> {
  container = document.createElement('div');
  document.body.append(container);
  root = createRoot(container);
  await act(async () => {
    root?.render(
      <ThemeProvider theme={darkTheme}>
        <ModelStorePage
          topology={null}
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

describe('ModelStorePage follows downloads started elsewhere', () => {
  type LiveDownload = { modelId: string; progress: number; status: string };

  function renderWithLiveDownloads(
    liveStoreDownloads: LiveDownload[],
    instances: React.ComponentProps<typeof ModelStorePage>['instances'] = {},
  ): Promise<void> {
    return act(async () => {
      root?.render(
        <ThemeProvider theme={darkTheme}>
          <ModelStorePage
            topology={null}
            downloads={{}}
            nodeResources={{}}
            instances={instances}
            runners={{}}
            liveStoreDownloads={liveStoreDownloads}
          />
        </ThemeProvider>,
      );
    });
  }

  function stubStore(state: { registry: string[]; downloads: LiveDownload[] }) {
    const registryRequests = { count: 0 };
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path === '/models') return jsonResponse({ data: [] });
      if (path === '/store/downloads') return jsonResponse({ downloads: state.downloads });
      if (path === '/store/reconciliation') return reconciliationResponse();
      if (path === '/store/registry') {
        registryRequests.count += 1;
        return jsonResponse({
          entries: state.registry.map((modelId) => ({
            model_id: modelId,
            total_bytes: 1024,
            files: ['model.safetensors'],
            downloaded_at: '2026-12-17T00:00:00Z',
          })),
        });
      }
      throw new Error(`unexpected fetch: ${path}`);
    }));
    return registryRequests;
  }

  it('reads the store again when the header sees a new download', async () => {
    const store = { registry: ['org/existing'], downloads: [] as LiveDownload[] };
    const registryRequests = stubStore(store);
    container = document.createElement('div');
    document.body.append(container);
    root = createRoot(container);

    await renderWithLiveDownloads([]);
    await flushEffects();
    const settledRequests = registryRequests.count;
    expect(container.querySelector('[data-testid="store-registry"]')?.textContent).toBe('org/existing');

    // A test or another dashboard starts a download; the store lists it.
    const started = { modelId: 'org/started-elsewhere', progress: 0.05, status: 'downloading' };
    store.registry = ['org/existing', 'org/started-elsewhere'];
    store.downloads = [started];
    await renderWithLiveDownloads([started]);
    await flushEffects();

    expect(registryRequests.count).toBeGreaterThan(settledRequests);
    expect(container.querySelector('[data-testid="store-registry"]')?.textContent)
      .toBe('org/existing,org/started-elsewhere');
  });

  it('deletes a stored model only after confirmation', async () => {
    stubStore({ registry: ['org/big'], downloads: [] });
    const inner = globalThis.fetch;
    const deleted: string[] = [];
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method !== 'DELETE') return inner(input, init);
      deleted.push(String(input));
      return jsonResponse({ modelId: 'org/big', deleted: true });
    });
    await renderModelStore();
    await flushEffects();
    const press = async (find: () => HTMLElement | null | undefined) => {
      const button = find();
      if (!button) throw new Error('button missing');
      await act(async () => button.click());
      await flushEffects();
    };
    const inDialog = (name: string) => () =>
      [...container!.querySelectorAll<HTMLElement>('dialog button')].find(button => button.textContent === name);
    const askAgain = () => container!.querySelector<HTMLElement>('[data-testid="mock-delete"]');

    await press(askAgain);
    expect(container?.querySelector('dialog')?.textContent).toContain('Delete org/big?');
    await press(inDialog('Cancel'));
    expect(container?.querySelector('dialog')).toBeNull();
    expect(deleted).toEqual([]);

    // Another client starts the model while the question is open.
    await press(askAgain);
    await renderWithLiveDownloads([], {
      one: { MlxRingInstance: { instanceId: 'one', shardAssignments: { modelId: 'org/big', runnerToShard: {}, nodeToRunner: {} } } },
    });
    await press(inDialog('Delete model'));
    expect(container?.querySelector('dialog')).toBeNull();
    expect(deleted).toEqual([]);
    await renderWithLiveDownloads([]);

    await press(askAgain);
    await press(inDialog('Delete model'));
    expect(container?.querySelector('dialog')).toBeNull();
    expect(deleted).toEqual(['/store/models/org%2Fbig']);
  });

  it('does not read the store again when only the progress changes', async () => {
    vi.useFakeTimers();
    const running = { modelId: 'org/running', progress: 0.1, status: 'downloading' };
    const store = { registry: ['org/running'], downloads: [running] };
    const registryRequests = stubStore(store);
    container = document.createElement('div');
    document.body.append(container);
    root = createRoot(container);

    await renderWithLiveDownloads([running]);
    await flushEffects();
    const before = registryRequests.count;

    await renderWithLiveDownloads([{ ...running, progress: 0.6 }]);
    await flushEffects();

    expect(registryRequests.count).toBe(before);
  });
});

it.each([false, true])('starts only the reviewed Library copy with owner approval required = %s', async (owner) => {
  vi.useFakeTimers();
  const { addToast } = await import('../../hooks/useToast');
  const starts: unknown[] = [];
  const observations: unknown[] = [];
  const review_id = 'b'.repeat(64);
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, options?: RequestInit) => {
    const path = String(input);
    if (path === '/store/sovereign') return jsonResponse({
      models: observations.length === 3 && owner ? [] : [{ model_id: 'sovereign/local-123', repository: 'org/local', file_count: 12, review_id, requires_owner_approval: owner, revision: 'c'.repeat(40), quantization: 'Q4', size_bytes: 1024 }],
    });
    if (path === '/store/sovereign/place') {
      starts.push(JSON.parse(String(options?.body)));
      if (owner) throw new TypeError('first reply lost after acceptance');
      return jsonResponse({ state: 'starting' });
    }
    if (path === '/store/sovereign/status') {
      observations.push(JSON.parse(String(options?.body)));
      if (observations.length === 2) {
        if (owner) throw new TypeError('offline');
        return new Response(null, { status: 503 });
      }
      return jsonResponse({ state: observations.length === 1 ? 'starting' : owner ? 'ready' : 'failed' });
    }
    if (path === '/models') return jsonResponse({ data: [] });
    if (path === '/store/downloads') return jsonResponse({ downloads: [] });
    if (path === '/store/reconciliation') return reconciliationResponse();
    return jsonResponse({ entries: [] });
  }));
  await renderModelStore();
  await flushEffects();
  const section = container?.querySelector('[aria-label="From Sovereign"]');
  expect(section?.textContent).toContain('org/local');
  expect(section?.textContent).toContain('Q4');
  expect(section?.textContent).toContain('12');
  expect(container?.textContent).not.toContain('No models in store.');
  expect(container?.textContent).not.toContain('0 models in store');
  expect(container?.textContent).toContain('1 from Sovereign');
  const play = section?.querySelector<HTMLButtonElement>('[aria-label="Use org/local from Sovereign"]');
  expect(starts).toEqual([]);
  await act(async () => play?.click());
  if (owner) {
    expect(starts).toEqual([]);
    const dialog = container?.querySelector('dialog[open]');
    expect(dialog?.textContent).toContain('cccccccccccc');
    expect(dialog?.textContent).toContain('sovereign/local-123');
    await act(async () => dialog?.querySelector('button')?.click());
    expect(starts).toEqual([]);
    await act(async () => play?.click());
    const approve = [...container!.querySelectorAll('dialog[open] button')].find(b => b.textContent === 'Approve and start');
    await act(async () => (approve as HTMLButtonElement).click());
  }
  await flushEffects();
  expect(starts).toEqual([owner ? { review_id, approve_owner_copy: true } : { review_id }]);
  expect(section?.textContent).toContain('Starting…');
  expect(play?.disabled).toBe(true);
  await act(async () => {
    window.dispatchEvent(new Event('focus'));
    await vi.advanceTimersByTimeAsync(2000);
  });
  expect(observations).toEqual([{ review_id }]);
  expect(play?.disabled).toBe(true);
  expect(addToast).not.toHaveBeenCalled();
  await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
  expect(observations).toEqual([{ review_id }, { review_id }]);
  expect(addToast).toHaveBeenCalledWith(expect.objectContaining({ type: 'info' }));
  expect(play?.disabled).toBe(true);
  expect(section?.textContent).toContain('Starting…');
  await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
  expect(observations).toEqual([{ review_id }, { review_id }, { review_id }]);
  expect(starts).toHaveLength(1);
  expect(addToast).toHaveBeenCalledWith(expect.objectContaining({ type: owner ? 'success' : 'error' }));
  if (owner) expect(container?.textContent).not.toContain('org/local');
  else expect(container?.querySelector<HTMLButtonElement>('[aria-label="Use org/local from Sovereign"]')?.disabled).toBe(false);
});

it('releases Library controls when a start never arrived and refreshes without retrying placement', async () => {
  vi.useFakeTimers();
  const { addToast } = await import('../../hooks/useToast');
  let starts = 0, checks = 0, reads = 0;
  const review_id = 'b'.repeat(64);
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, options?: RequestInit) => {
    const path = String(input);
    if (path === '/store/sovereign') {
      reads++;
      return jsonResponse({ models: [{ model_id: 'org/local', repository: 'org/local', review_id, revision: 'c'.repeat(40), quantization: 'Q4', size_bytes: 1024 }] });
    }
    if (path === '/store/sovereign/place') {
      starts++;
      throw new TypeError('offline before delivery');
    }
    if (path === '/store/sovereign/status') {
      if (JSON.parse(String(options?.body)).review_id === review_id) checks++;
      return new Response(JSON.stringify({ detail: 'start_unconfirmed' }), { status: 409 });
    }
    if (path === '/models') return jsonResponse({ data: [] });
    if (path === '/store/downloads') return jsonResponse({ downloads: [] });
    if (path === '/store/reconciliation') return reconciliationResponse();
    return jsonResponse({ entries: [] });
  }));
  await renderModelStore();
  await flushEffects();
  const play = () => container?.querySelector<HTMLButtonElement>('[aria-label="Use org/local from Sovereign"]');
  const before = reads;
  await act(async () => play()?.click());
  expect(play()?.disabled).toBe(true);
  await act(async () => { await vi.advanceTimersByTimeAsync(30000); });
  await flushEffects();
  expect(checks).toBe(4);
  expect(starts).toBe(1);
  expect(reads).toBeGreaterThan(before);
  expect(play()?.disabled).toBe(false);
  expect(addToast).toHaveBeenCalledWith(expect.objectContaining({ type: 'info', message: expect.stringContaining('couldn’t confirm whether org/local started') }));
});
