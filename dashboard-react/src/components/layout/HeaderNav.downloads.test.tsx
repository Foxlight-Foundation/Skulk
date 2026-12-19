import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { ThemeProvider } from 'styled-components';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { darkTheme } from '../../theme/theme';
import { HeaderNav, type HeaderDownloadProgress } from './HeaderNav';

Object.defineProperty(globalThis, 'IS_REACT_ACT_ENVIRONMENT', { value: true, configurable: true });

vi.mock('../../i18n/tolgee', () => ({
  useSkulkTranslation: () => ({
    t: (_key: string, fallback: string, params?: Record<string, unknown>) =>
      fallback.replace(/\{(\w+)\}/g, (match, name: string) =>
        params && name in params ? String(params[name]) : match),
  }),
}));

vi.mock('../../store/hooks', () => ({
  useAppDispatch: () => vi.fn(),
  useAppSelector: () => false,
}));

vi.mock('../../store/endpoints/steward', () => ({
  useGetStewardStatusQuery: () => ({ data: undefined }),
}));

let root: Root | null = null;
let container: HTMLDivElement | null = null;

afterEach(async () => {
  await act(async () => root?.unmount());
  container?.remove();
  root = null;
  container = null;
});

async function renderHeader(downloadProgress: HeaderDownloadProgress | null): Promise<void> {
  await act(async () => {
    root?.render(
      <ThemeProvider theme={darkTheme}>
        <HeaderNav downloadProgress={downloadProgress} />
      </ThemeProvider>,
    );
  });
}

describe('HeaderNav download indicator', () => {
  it('names each downloading model and its progress in the shared tooltip', async () => {
    container = document.createElement('div');
    document.body.append(container);
    root = createRoot(container);

    await renderHeader({
      count: 2,
      percentage: 40,
      items: [
        { modelId: 'org/first-model', percentage: 70, status: 'downloading' },
        { modelId: 'org/second-model', percentage: 10, status: 'failed' },
      ],
    });

    const trigger = container.querySelector<HTMLElement>('[aria-label="Model downloads in progress"]');
    expect(trigger).not.toBeNull();
    await act(async () => trigger?.focus());

    const tooltip = document.querySelector<HTMLElement>('[role="tooltip"]');
    expect(tooltip?.textContent).toContain('Downloading 2 models (40% overall)');
    expect(tooltip?.textContent).toContain('org/first-model');
    expect(tooltip?.textContent).toContain('70%');
    expect(tooltip?.textContent).toContain('org/second-model');
    expect(tooltip?.textContent).toContain('Failed');

    // A later store poll updates the open tooltip.
    await renderHeader({
      count: 2,
      percentage: 55,
      items: [
        { modelId: 'org/first-model', percentage: 100, status: 'downloading' },
        { modelId: 'org/second-model', percentage: 10, status: 'failed' },
      ],
    });
    expect(document.querySelector('[role="tooltip"]')?.textContent).toContain('100%');
  });

  it('shows no indicator when nothing is downloading', async () => {
    container = document.createElement('div');
    document.body.append(container);
    root = createRoot(container);

    await renderHeader(null);

    expect(container.querySelector('[aria-label="Model downloads in progress"]')).toBeNull();
  });
});
