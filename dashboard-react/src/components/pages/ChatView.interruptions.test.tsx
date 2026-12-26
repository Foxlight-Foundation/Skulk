import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { Provider } from 'react-redux';
import { ThemeProvider } from 'styled-components';
import { userEvent } from 'vitest/browser';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { store } from '../../store';
import { flushChatStorage, readChatStorage, readCommittedChatStorage } from '../../store/chatCoordination';
import { chatActions, chatSliceReducer } from '../../store/slices/chatSlice';
import { darkTheme } from '../../theme/theme';
import type { ChatMessage, Conversation } from '../../types/chat';
import type { ResolvedModelCapabilities } from '../../types/models';
import { ChatView } from './ChatView';

Object.defineProperty(globalThis, 'IS_REACT_ACT_ENVIRONMENT', { value: true, configurable: true });
vi.mock('../../i18n/tolgee', () => {
  const t = (_key: string, fallback: string, parameters?: Record<string, unknown>) => fallback.replace(/\{(\w+)\}/g, (match, key: string) => parameters?.[key] === undefined ? match : String(parameters[key]));
  return { tolgee: { getLanguage: () => 'en' }, useSkulkTranslation: () => ({ t }) };
});
vi.mock('../../store/endpoints/steward', () => ({ useGetStewardStatusQuery: () => ({ data: { enabled: false } }) }));

const model = 'org/interrupted-model';
const image = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB';
type Stream = ReadableStreamDefaultController<Uint8Array>;
/** Each entry answers one chat request; the last one also answers any later request. */
let replies: Array<(stream: Stream) => void> = [];
let refusal: Response | null = null;
let runTool: () => Promise<Response> = async () => new Response('{}');
let requests: Array<{ messages: Array<Record<string, unknown>> }> = [];
let stream: Stream | null = null;
let root: Root | null = null, container: HTMLDivElement | null = null;

const emit = (target: Stream, delta: Record<string, unknown>) => target.enqueue(new TextEncoder().encode(`data: ${JSON.stringify({ choices: [{ delta }] })}\n\n`));
const finish = (target: Stream) => { target.enqueue(new TextEncoder().encode('data: [DONE]\n\n')); target.close(); };
const open = (...deltas: Array<Record<string, unknown>>) => (target: Stream) => deltas.forEach(delta => emit(target, delta));
const complete = (content: string) => (target: Stream) => { emit(target, { content }); finish(target); };

const conversation = (): Conversation => store.getState().chat.conversations[store.getState().chat.activeConversationId!];
const turns = () => conversation().messages.map(message => [message.role, message.content]);
const text = () => container!.textContent!;
const notice = () => container!.querySelector('[data-testid="reply-error"]')?.textContent;

async function settle(check: () => boolean, message: string): Promise<void> {
  for (let index = 0; index < 500; index++) {
    if (check()) return;
    await act(async () => { await new Promise(resolve => setTimeout(resolve, 10)); });
  }
  throw new Error(message);
}

async function render(tools: string[] = []): Promise<void> {
  container = document.createElement('div'); document.body.append(container); root = createRoot(container);
  await act(async () => { root!.render(<Provider store={store}><ThemeProvider theme={darkTheme}><ChatView
    readyInstances={[{ instanceId: 'one', modelId: model, sharding: 'Pipeline', instanceType: 'MlxRing', engine: 'mlx', nodeStatuses: [], status: 'ready' }]}
    catalog={{ loaded: true, models: { [model]: { id: model, name: 'Interrupted', resolved_capabilities: { supports_image_input: true, builtin_tools: tools } as ResolvedModelCapabilities } } }}
  /></ThemeProvider></Provider>); });
}

async function press(label: string): Promise<void> {
  const find = () => [...container!.querySelectorAll('button')].find(button => button.getAttribute('aria-label') === label || button.textContent === label);
  await settle(() => find()?.disabled === false, `Missing control: ${label}`);
  await act(async () => { await userEvent.click(find()!); });
}

async function send(prompt: string): Promise<void> {
  await act(async () => { await userEvent.fill(container!.querySelector<HTMLTextAreaElement>('[aria-label="Chat message"]')!, prompt); });
  await press('Send message');
}

/** The turn is over once the composer offers Send again and its history is saved. */
async function idle(): Promise<void> {
  await settle(() => !!container!.querySelector('[aria-label="Send message"]'), 'The turn did not finish.');
  await act(async () => { await flushChatStorage(); });
}

function seed(messages: ChatMessage[]): void {
  for (const message of messages) store.dispatch(chatActions.addMessage(message));
}

beforeEach(() => {
  replies = [complete('Finished')]; refusal = null; requests = []; stream = null; runTool = async () => new Response('{}');
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === '/v1/tools/web_search') return runTool();
    if (String(input) !== '/v1/chat/completions') return new Response(JSON.stringify({ enabled: false }));
    requests.push(JSON.parse(String(init?.body)));
    if (refusal) { const response = refusal; refusal = null; return response; }
    const reply = replies.length > 1 ? replies.shift()! : replies[0];
    return new Response(new ReadableStream<Uint8Array>({ start(target) {
      stream = target;
      init?.signal?.addEventListener('abort', () => { try { target.error(new DOMException('Stopped', 'AbortError')); } catch { /* Already closed. */ } });
      reply(target);
    } }), { headers: { 'Content-Type': 'text/event-stream' } });
  }));
  store.dispatch(chatActions.setAutoSpeakAssistant(false));
  store.dispatch(chatActions.newConversation(model));
});

afterEach(async () => {
  await act(async () => { root?.unmount(); }); root = null;
  container?.remove(); container = null;
  for (const id of Object.keys(store.getState().chat.conversations)) store.dispatch(chatActions.deleteConversation(id));
  await act(async () => { await flushChatStorage().catch(() => {}); });
  vi.useRealTimers(); vi.unstubAllGlobals(); vi.restoreAllMocks();
});

describe('Stop', () => {
  it('keeps the text and thinking received so far, also after a reload', async () => {
    replies = [open({ reasoning_content: 'Considering it' }, { content: 'Partial answer' }), complete('Finished')];
    await render(); await send('Question');
    await settle(() => text().includes('Partial answer'), 'The reply did not start.');
    await press('Cancel generation'); await idle();
    expect(turns()).toEqual([['user', 'Question'], ['assistant', 'Partial answer']]);
    expect(conversation().messages[1].thinkingContent).toBe('Considering it');
    expect(notice()).toBeUndefined();
    const saved = (await readCommittedChatStorage()).conversations as Record<string, Conversation>;
    const reloaded = chatSliceReducer(undefined, chatActions.refreshDurable({ conversations: saved }));
    expect(reloaded.conversations[conversation().id].messages[1]).toMatchObject({ role: 'assistant', content: 'Partial answer', thinkingContent: 'Considering it' });
    expect(JSON.stringify(readChatStorage())).toContain('Partial answer');
    await send('Next'); await settle(() => requests.length === 2, 'The next message was not sent.');
    expect(requests[1].messages).toEqual([{ role: 'user', content: 'Question' }, { role: 'assistant', content: 'Partial answer' }, { role: 'user', content: 'Next' }]);
  });

  it('adds nothing when no text or thinking was received', async () => {
    replies = [open()];
    await render(); await send('Question');
    await settle(() => stream !== null, 'The request was not sent.');
    await press('Cancel generation'); await idle();
    expect(turns()).toEqual([['user', 'Question']]);
  });

  it.each(['while the tool request streams', 'while the tool runs'])('saves no tool request %s', async moment => {
    let started = false, release!: (response: Response) => void;
    runTool = () => { started = true; return new Promise(resolve => { release = resolve; }); };
    const call = { index: 0, id: 'call-1', type: 'function', function: { name: 'web_search', arguments: '{"query":"fox' } };
    const during = moment === 'while the tool runs';
    replies = [target => {
      emit(target, { content: 'Let me look.' }); emit(target, { tool_calls: [call] });
      if (during) { emit(target, { tool_calls: [{ index: 0, function: { arguments: '"}' } }] }); finish(target); }
    }, complete('Finished')];
    await render(['web_search']); await send('Question');
    await settle(() => during ? started : text().includes('Let me look.'), 'The tool round did not start.');
    await press('Cancel generation');
    if (during) release(new Response(JSON.stringify({ query: 'fox', results: [] })));
    await idle();
    expect(started).toBe(during);
    expect(requests).toHaveLength(1);
    expect(turns()).toEqual([['user', 'Question'], ['assistant', 'Let me look.']]);
    expect(JSON.stringify(conversation().messages)).not.toMatch(/tool_calls|web_search|call-1/);
    await send('Next'); await settle(() => requests.length === 2, 'The next message was not sent.');
    expect(requests[1].messages).toEqual([{ role: 'user', content: 'Question' }, { role: 'assistant', content: 'Let me look.' }, { role: 'user', content: 'Next' }]);
  });
});

describe('A failed reply', () => {
  it('keeps the partial answer beside the error, saves both and never sends the error', async () => {
    replies = [open({ content: 'Partial answer' }), complete('Finished')];
    await render(); await send('Question');
    await settle(() => text().includes('Partial answer'), 'The reply did not start.');
    await act(async () => { stream!.error(new TypeError('network error')); }); await idle();
    expect(turns()).toEqual([['user', 'Question'], ['assistant', 'Partial answer']]);
    expect(notice()).toBe('Error: network error');
    const saved = (await readCommittedChatStorage()).conversations as Record<string, Conversation>;
    expect(saved[conversation().id].messages[1]).toMatchObject({ content: 'Partial answer', errorMessage: 'Error: network error' });
    await send('Next'); await settle(() => requests.length === 2, 'The next message was not sent.');
    expect(requests[1].messages).toEqual([{ role: 'user', content: 'Question' }, { role: 'assistant', content: 'Partial answer' }, { role: 'user', content: 'Next' }]);
  });

  it('keeps the partial answer when the reply stalls', async () => {
    const schedule = window.setTimeout.bind(window);
    // Only the 60-second limit of a reply that has started is shortened.
    vi.spyOn(window, 'setTimeout').mockImplementation(((work: TimerHandler, delay?: number) => schedule(work, delay === 60_000 ? 300 : delay)) as typeof window.setTimeout);
    replies = [target => { emit(target, { content: 'Partial ' }); setTimeout(() => emit(target, { content: 'answer' }), 20); }];
    await render(); await send('Question');
    await settle(() => notice() !== undefined, 'The stall was not reported.'); await idle();
    expect(turns()).toEqual([['user', 'Question'], ['assistant', 'Partial answer']]);
    expect(notice()).toBe('Error: generation stalled for more than 60 seconds.');
  });

  it('keeps the last text when web search reaches its limit', async () => {
    const call = { index: 0, id: 'call-1', type: 'function', function: { name: 'web_search', arguments: '{"query":"foxes"}' } };
    replies = [target => { emit(target, { content: 'Found so far' }); emit(target, { tool_calls: [call] }); finish(target); }];
    await render(['web_search']); await send('Question');
    await settle(() => notice() !== undefined, 'The limit was not reported.'); await idle();
    expect(requests).toHaveLength(4);
    expect(turns()).toEqual([['user', 'Question'], ['assistant', 'Found so far']]);
    expect(notice()).toBe('Error: web search tool loop exceeded the safety limit.');
  });

  it('shows the reason the server gave and leaves the failed turn out of the next request', async () => {
    refusal = new Response(JSON.stringify({ error: { message: 'The model is still loading.', type: 'x', code: 503 } }), { status: 503 });
    await render(); await send('Question');
    await settle(() => notice() !== undefined, 'The error was not shown.'); await idle();
    expect(notice()).toBe('Error: The model is still loading.');
    expect(turns()).toEqual([['user', 'Question'], ['assistant', '']]);
    await send('Again'); await settle(() => requests.length === 2, 'The next message was not sent.');
    // One question, because many chat templates refuse two user turns in a row.
    expect(requests[1].messages).toEqual([{ role: 'user', content: 'Question\n\nAgain' }]);
  });

  it('does not show a proxy error page as the reason', async () => {
    refusal = new Response('<html>Bad gateway</html>', { status: 502, headers: { 'Content-Type': 'text/html' } });
    await render(); await send('Question');
    await settle(() => notice() !== undefined, 'The error was not shown.'); await idle();
    expect(notice()).toBe('Error: HTTP 502');
  });
});

describe('Regenerate', () => {
  it('answers the same question again with its image and adds no second question', async () => {
    seed([{ id: 'q', role: 'user', content: 'What is this?', timestamp: 1, attachments: [{ id: 'i', name: 'fox.png', type: 'image/png', size: 9, preview: image }] },
      { id: 'a', role: 'assistant', content: 'Old answer', timestamp: 2 }]);
    replies = [complete('New answer')];
    await render(); await press('Regenerate');
    await settle(() => text().includes('New answer'), 'The question was not answered again.'); await idle();
    expect(requests).toHaveLength(1);
    expect(requests[0].messages).toEqual([{ role: 'user', content: [{ type: 'image_url', image_url: { url: image } }, { type: 'text', text: 'What is this?' }] }]);
    expect(turns()).toEqual([['user', 'What is this?'], ['assistant', 'New answer']]);
    expect(conversation().messages[0]).toMatchObject({ id: 'q', attachments: [{ preview: image }] });
  });

  it.each([
    ['image', { id: 'i', name: 'fox.png', type: 'image/png' }],
    ['document', { id: 'd', name: 'notes.txt', type: 'text/plain' }],
  ])('refuses without changing the conversation when the %s is gone', async (_kind, attachment) => {
    seed([{ id: 'q', role: 'user', content: 'What is this?', timestamp: 1, attachments: [attachment] },
      { id: 'a', role: 'assistant', content: 'Old answer', timestamp: 2 }]);
    const before = conversation().messages;
    await render(); await press('Regenerate');
    await settle(() => text().includes('no longer available'), 'The refusal was not shown.'); await idle();
    expect(requests).toHaveLength(0);
    expect(conversation().messages).toEqual(before);
  });

  it('retries a failed question', async () => {
    refusal = new Response(JSON.stringify({ error: { message: 'Busy.' } }), { status: 503 });
    await render(); await send('Question');
    await settle(() => notice() !== undefined, 'The error was not shown.'); await idle();
    await press('Regenerate'); await settle(() => text().includes('Finished'), 'The question was not retried.'); await idle();
    expect(requests[1].messages).toEqual([{ role: 'user', content: 'Question' }]);
    expect(turns()).toEqual([['user', 'Question'], ['assistant', 'Finished']]);
  });
});
