// Copyright 2026 Foxlight Foundation

import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { Provider } from 'react-redux';
import { ThemeProvider } from 'styled-components';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { store } from '../../store';
import { chatActions } from '../../store/slices/chatSlice';
import { darkTheme } from '../../theme/theme';
import type { InstanceCardData } from '../layout/InstancePanel';
import { ChatView } from './ChatView';

Object.defineProperty(globalThis, 'IS_REACT_ACT_ENVIRONMENT', { value: true, configurable: true });

vi.mock('../../i18n/tolgee', () => {
  const translate = (_key: string, fallback: string, values?: Record<string, unknown>) =>
    fallback.replace(/\{(\w+)\}/g, (_match, name: string) => String(values?.[name] ?? ''));
  return {
    tolgee: { getLanguage: () => 'en' },
    useSkulkTranslation: () => ({ t: translate }),
  };
});

const MODEL_ID = 'org/long-context-model';
/** The card's maximum: 1,048,576 tokens, shown as "1024K ctx". */
const CARD_CONTEXT = 1024 * 1024;

let root: Root | null = null;
let container: HTMLDivElement | null = null;

function instance(instanceId: string, contextTokenLimit?: number | null, status: InstanceCardData['status'] = 'ready'): InstanceCardData {
  return {
    instanceId, modelId: MODEL_ID, sharding: 'Pipeline', instanceType: 'MlxRing', engine: 'mlx',
    nodeStatuses: [], status, contextTokenLimit,
  };
}

async function renderChat(readyInstances: InstanceCardData[]): Promise<void> {
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === '/models') {
      return new Response(JSON.stringify({
        data: [{ id: MODEL_ID, tasks: ['TextGeneration'], context_length: CARD_CONTEXT, resolved_capabilities: {} }],
      }), { status: 200 });
    }
    throw new Error(`unexpected request: ${url}`);
  }));
  store.dispatch(chatActions.selectModel(MODEL_ID));
  container = document.createElement('div');
  document.body.append(container);
  root = createRoot(container);
  await act(async () => {
    root?.render(
      <Provider store={store}>
        <ThemeProvider theme={darkTheme}>
          <ChatView readyInstances={readyInstances} />
        </ThemeProvider>
      </Provider>,
    );
  });
}

/** The context stat in the chat header, once the model catalog has loaded. */
async function contextStat(): Promise<string> {
  const read = (): string | undefined => container?.textContent?.match(/\d+K ctx/)?.[0];
  const deadline = performance.now() + 5000;
  while (performance.now() < deadline) {
    const stat = read();
    if (stat) return stat;
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 10));
    });
  }
  throw new Error('context stat was not shown');
}

afterEach(async () => {
  await act(async () => root?.unmount());
  for (const conversationId of Object.keys(store.getState().chat.conversations)) {
    store.dispatch(chatActions.deleteConversation(conversationId));
  }
  container?.remove();
  root = null;
  container = null;
  vi.unstubAllGlobals();
});

describe('ChatView context window', () => {
  it('shows the window the loaded instance serves, not the card maximum', async () => {
    await renderChat([instance('served', 32768)]);
    expect(await contextStat()).toBe('32K ctx');
  });

  it('shows the smallest window when several instances serve the model', async () => {
    await renderChat([instance('wide', 131072), instance('narrow', 32768), instance('loading', 8192, 'loading')]);
    expect(await contextStat()).toBe('32K ctx');
  });

  it('falls back to the card maximum when the instance carries no window', async () => {
    await renderChat([instance('unstamped', null)]);
    expect(await contextStat()).toBe('1024K ctx');
  });
});
