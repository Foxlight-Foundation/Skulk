import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { ThemeProvider } from 'styled-components';
import { expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { darkTheme } from '../../theme/theme';
import { ModelSearchModal } from './ModelSearchModal';

Object.defineProperty(globalThis, 'IS_REACT_ACT_ENVIRONMENT', { value: true, configurable: true });

vi.mock('../../i18n/tolgee', () => ({
  useSkulkTranslation: () => ({ t: (_key: string, fallback: string, values?: Record<string, unknown>) =>
    fallback.replace(/\{(\w+)\}/g, (match, key: string) => values?.[key] === undefined ? match : String(values[key])) }),
}));

it('offers native artifacts for download while excluding delegated chat models', async () => {
  const requests: string[] = [];
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    requests.push(url);
    if (url === '/models') return new Response(JSON.stringify({ data: [
      { id: 'org/native-artifact', name: 'Native artifact', base_model: 'Native artifact', storage_size_megabytes: 100 },
      { id: 'capability/fixture.chat/remote', name: 'Delegated provider', base_model: 'Delegated provider', inference_capability: {
        contract: 'chat.completions@0.1.0', expires_at: Date.now() / 1000 + 60,
      } },
    ] }));
    if (url.startsWith('/models/search')) return new Response('[]');
    return new Response(JSON.stringify({ status: 'ok' }));
  }));
  const container = document.createElement('div'); document.body.append(container);
  const root = createRoot(container);
  const started = vi.fn();
  try {
    await act(async () => { root.render(<ThemeProvider theme={darkTheme}>
      <ModelSearchModal open onClose={vi.fn()} existingModelIds={new Set()} activeDownloads={[]} onDownloadStarted={started} />
    </ThemeProvider>); });
    await expect.poll(() => container.textContent).toContain('Native artifact');
    expect(container.textContent).not.toContain('Delegated provider');
    await act(async () => { await userEvent.click(container.querySelector<HTMLButtonElement>('[aria-label="Download org/native-artifact"]')!); });
    await expect.poll(() => started.mock.calls).toEqual([['org/native-artifact']]);
    expect(requests.some(url => url.includes('capability'))).toBe(false);
  } finally {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  }
});

it('downloads the compiled alias, pinned revision and first shard returned by Add Model', async () => {
  const revision = 'a'.repeat(40);
  const downloads: Array<[string, unknown]> = [];
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, options?: RequestInit) => {
    const url = String(input);
    if (url === '/models') return Response.json({ data: [] });
    if (url.startsWith('/models/search')) return Response.json([{
      id: 'org/tiny', author: 'org', downloads: 10, likes: 1, tags: [],
      last_modified: '2026-10-01', matched_file: 'Q8-00002-of-00002.gguf',
    }]);
    if (url === '/models/add') return Response.json({
      id: 'org/tiny@q8', artifact_file: 'Q8-00001-of-00002.gguf', source_revision: revision,
    });
    if (url.endsWith('/download')) downloads.push([url, JSON.parse(String(options?.body))]);
    return Response.json({ status: 'downloading' });
  }));
  const container = document.createElement('div');
  document.body.append(container);
  const root = createRoot(container);
  const started = vi.fn();
  try {
    await act(async () => { root.render(<ThemeProvider theme={darkTheme}>
      <ModelSearchModal open onClose={vi.fn()} existingModelIds={new Set()} activeDownloads={[]} onDownloadStarted={started} />
    </ThemeProvider>); });
    const tab = Array.from(container.querySelectorAll('button')).find(button => button.textContent?.includes('Hugging Face'))!;
    await act(async () => { await userEvent.click(tab); });
    const add = () => container.querySelector<HTMLButtonElement>('[aria-label="Add and download org/tiny"]');
    await expect.poll(add).toBeTruthy();
    await act(async () => { await userEvent.click(add()!); });
    expect(downloads).toEqual([['/store/models/org%2Ftiny%40q8/download', {
      gguf_file: 'Q8-00001-of-00002.gguf', source_revision: revision,
    }]]);
    expect(started).toHaveBeenCalledWith('org/tiny@q8');
  } finally {
    await act(async () => { root.unmount(); });
    container.remove();
    vi.unstubAllGlobals();
  }
});

it('says the list is loading, then why it is empty, instead of "no models match"', async () => {
  let answer: (response: Response) => void = () => {};
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => String(input) === '/models'
    ? new Promise<Response>(resolve => { answer = resolve; })
    : Response.json([])));
  const container = document.createElement('div');
  document.body.append(container);
  const root = createRoot(container);
  const show = (open: boolean) => act(async () => { root.render(<ThemeProvider theme={darkTheme}>
    <ModelSearchModal open={open} onClose={vi.fn()} existingModelIds={new Set()} activeDownloads={[]} onDownloadStarted={vi.fn()} />
  </ThemeProvider>); });
  try {
    await show(true);
    await act(async () => { await userEvent.fill(container.querySelector('input')!, 'native'); });
    expect(container.textContent).toContain('Loading models…');
    expect(container.textContent).not.toContain('No models match');
    expect(container.textContent).not.toContain('0 model groups');

    await act(async () => { answer(new Response('busy', { status: 503 })); });
    await expect.poll(() => container.textContent).toContain('The model list could not be loaded');

    await show(false);
    await show(true);
    await act(async () => { answer(Response.json({ data: [
      { id: 'org/native-artifact', name: 'Native artifact', base_model: 'Native artifact', storage_size_megabytes: 100 },
    ] })); });
    await expect.poll(() => container.textContent).toContain('Native artifact');
    expect(container.textContent).toContain('1 model groups');
  } finally {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  }
});
