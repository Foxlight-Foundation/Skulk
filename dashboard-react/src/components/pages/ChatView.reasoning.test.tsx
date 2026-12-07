// Copyright 2026 Foxlight Foundation

import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { Provider } from 'react-redux';
import { ThemeProvider } from 'styled-components';
import { userEvent } from 'vitest/browser';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { store } from '../../store';
import { chatActions } from '../../store/slices/chatSlice';
import { darkTheme } from '../../theme/theme';
import { ChatView } from './ChatView';

Object.defineProperty(globalThis, 'IS_REACT_ACT_ENVIRONMENT', { value: true, configurable: true });

vi.mock('../../i18n/tolgee', () => {
  const translate = (_key: string, fallback: string) => fallback;
  return {
    tolgee: { getLanguage: () => 'en' },
    useSkulkTranslation: () => ({ t: translate }),
  };
});

const MODEL_ID = 'org/reasoning-model';

let root: Root | null = null;
let container: HTMLDivElement | null = null;

/** Serve one model's capability profile and record every chat request body. */
function stubChat(capabilities: Record<string, unknown>): Array<Record<string, unknown>> {
  const bodies: Array<Record<string, unknown>> = [];
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === '/models') {
      return new Response(JSON.stringify({
        data: [{ id: MODEL_ID, tasks: ['TextGeneration'], resolved_capabilities: capabilities }],
      }), { status: 200 });
    }
    if (url === '/v1/chat/completions') {
      bodies.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
      const turn = bodies.length;
      return new Response(
        `data: {"choices":[{"delta":{"reasoning_content":"thought ${turn}"}}]}\n\n`
        + `data: {"choices":[{"delta":{"content":"answer ${turn}"}}]}\n\ndata: [DONE]\n\n`,
        { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
      );
    }
    throw new Error(`unexpected request: ${url}`);
  }));
  return bodies;
}

async function renderChat(): Promise<void> {
  store.dispatch(chatActions.selectModel(MODEL_ID));
  container = document.createElement('div');
  document.body.append(container);
  root = createRoot(container);
  await act(async () => {
    root?.render(
      <Provider store={store}>
        <ThemeProvider theme={darkTheme}>
          <ChatView readyInstances={[{
            instanceId: 'instance-1',
            modelId: MODEL_ID,
            sharding: 'Pipeline',
            instanceType: 'MlxRing',
            engine: 'mlx',
            nodeStatuses: [],
            status: 'ready',
          }]} />
        </ThemeProvider>
      </Provider>,
    );
  });
}

async function waitForReact(predicate: () => boolean, message: string): Promise<void> {
  const deadline = performance.now() + 5000;
  while (performance.now() < deadline) {
    if (predicate()) return;
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 10));
    });
  }
  throw new Error(message);
}

function button(label: string): HTMLButtonElement | undefined {
  return Array.from(container?.querySelectorAll<HTMLButtonElement>('button') ?? [])
    .find((candidate) => candidate.textContent?.trim() === label);
}

function effortButtons(): HTMLButtonElement[] {
  return Array.from(container?.querySelectorAll<HTMLButtonElement>('[role="group"][aria-label="Reasoning effort"] button') ?? []);
}

async function click(label: string): Promise<void> {
  await waitForReact(() => button(label) !== undefined, `${label} button was not rendered`);
  await act(async () => {
    await userEvent.click(button(label) as HTMLButtonElement);
  });
}

async function send(text: string, bodies: Array<Record<string, unknown>>): Promise<Record<string, unknown>> {
  const expected = bodies.length + 1;
  const messageInput = (): HTMLTextAreaElement | null | undefined =>
    container?.querySelector<HTMLTextAreaElement>('[aria-label="Chat message"]');
  const sendControl = (): HTMLButtonElement | null | undefined =>
    container?.querySelector<HTMLButtonElement>('[aria-label="Send message"]');
  // The form swaps its send control while a turn is in flight, so wait for it
  // rather than reading it once: a slow machine is still settling here.
  await waitForReact(() => Boolean(messageInput()) && Boolean(sendControl()), 'chat form was not rendered');
  const input = messageInput() as HTMLTextAreaElement;
  const sendButton = sendControl() as HTMLButtonElement;
  await act(async () => {
    await userEvent.fill(input, text);
    await userEvent.click(sendButton);
  });
  await waitForReact(() => bodies.length === expected, `request ${expected} was not sent`);
  await waitForReact(
    () => container?.textContent?.includes(`answer ${expected}`) ?? false,
    `answer ${expected} was not shown`,
  );
  return bodies[expected - 1];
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

describe('ChatView reasoning controls', () => {
  it('offers the model\'s own effort levels and sends earlier reasoning back', async () => {
    const bodies = stubChat({
      supports_thinking: true,
      supports_thinking_toggle: true,
      default_reasoning_effort: 'high',
      reasoning_effort_levels: ['low', 'high', 'xhigh'],
      preserve_reasoning_history: true,
    });
    await renderChat();

    // Thinking is off until asked for, and a level means nothing while it is off.
    await waitForReact(() => button('Thinking') !== undefined, 'thinking toggle was not rendered');
    expect(effortButtons()).toHaveLength(0);

    await click('Thinking');
    await waitForReact(() => effortButtons().length === 3, 'effort picker was not rendered');
    expect(effortButtons().map((candidate) => candidate.textContent?.trim())).toEqual(['Low', 'High', 'Max']);
    expect(effortButtons().map((candidate) => candidate.getAttribute('aria-pressed'))).toEqual(['false', 'true', 'false']);

    const first = await send('first', bodies);
    expect(first.enable_thinking).toBe(true);
    expect(first.reasoning_effort).toBe('high');
    expect(first.messages).toEqual([{ role: 'user', content: 'first' }]);

    await click('Low');
    const second = await send('second', bodies);
    expect(second.reasoning_effort).toBe('low');
    expect(second.messages).toEqual([
      { role: 'user', content: 'first' },
      { role: 'assistant', content: 'answer 1', reasoning_content: 'thought 1' },
      { role: 'user', content: 'second' },
    ]);

    await click('Thinking');
    await waitForReact(() => effortButtons().length === 0, 'effort picker stayed after thinking was turned off');
    const third = await send('third', bodies);
    expect(third.enable_thinking).toBe(false);
    expect(third).not.toHaveProperty('reasoning_effort');
  });

  it('keeps the plain toggle and drops earlier reasoning for a model without either trait', async () => {
    const bodies = stubChat({ supports_thinking: true, supports_thinking_toggle: true, default_reasoning_effort: 'medium' });
    await renderChat();

    await click('Thinking');
    const first = await send('first', bodies);
    expect(effortButtons()).toHaveLength(0);
    expect(first.enable_thinking).toBe(true);
    expect(first).not.toHaveProperty('reasoning_effort');

    const second = await send('second', bodies);
    expect(second.messages).toEqual([
      { role: 'user', content: 'first' },
      { role: 'assistant', content: 'answer 1' },
      { role: 'user', content: 'second' },
    ]);
  });
});
