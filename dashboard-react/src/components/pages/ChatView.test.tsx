import { capabilityChatChoices, useChatModelCatalog } from '../../hooks/useChatModelCatalog';
import { ReadyModelSelect } from '../chat/ReadyModelSelect';
// Copyright 2026 Foxlight Foundation

import { act, useState } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { Provider } from 'react-redux';
import { ThemeProvider } from 'styled-components';
import { userEvent } from 'vitest/browser';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { store } from '../../store';
import { chatActions } from '../../store/slices/chatSlice';
import {
  batchSpeechMaxTokens,
  DASHBOARD_SPEECH_SEED,
} from '../../audio/speechSynthesisRequest';
import { StreamingSpeechPlayback } from '../../audio/streamingSpeechPlayback';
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

let root: Root | null = null;
let container: HTMLDivElement | null = null;

async function renderVisionChat(): Promise<void> {
  store.dispatch(chatActions.selectModel('org/vision-model'));
  container = document.createElement('div');
  document.body.append(container);
  root = createRoot(container);
  await act(async () => {
    root?.render(
      <Provider store={store}>
        <ThemeProvider theme={darkTheme}>
          <ChatView readyInstances={[{
            instanceId: 'instance-1',
            modelId: 'org/vision-model',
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

async function waitFor(
  predicate: () => boolean,
  message: string,
): Promise<void> {
  const deadline = performance.now() + 5000;
  while (performance.now() < deadline) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  throw new Error(message);
}

async function waitForReact(
  predicate: () => boolean,
  message: string,
): Promise<void> {
  const deadline = performance.now() + 5000;
  while (performance.now() < deadline) {
    if (predicate()) return;
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 10));
    });
  }
  throw new Error(message);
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
  vi.useRealTimers();
});

describe('ChatView multimodal requests', () => {
  it('sends the uploaded image data URL and retains it in the user message', async () => {
    let capturedBody: Record<string, unknown> | null = null;
    vi.stubGlobal('fetch', vi.fn(async (
      input: RequestInfo | URL,
      init?: RequestInit,
    ) => {
      const url = String(input);
      if (url === '/models') {
        return new Response(JSON.stringify({
          data: [{
            id: 'org/vision-model',
            tasks: ['TextGeneration'],
            resolved_capabilities: {
              supports_image_input: true,
              supports_thinking_toggle: false,
            },
          }],
        }), { status: 200 });
      }
      if (url === '/v1/chat/completions') {
        capturedBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
        return new Response(
          'data: {"choices":[{"delta":{"content":"seen"}}]}\n\ndata: [DONE]\n\n',
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        );
      }
      throw new Error(`unexpected request: ${url}`);
    }));

    await renderVisionChat();
    const fileInput = container?.querySelector<HTMLInputElement>(
      '[aria-label="Image attachment file"]',
    );
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    await waitFor(
      () => !container?.querySelector<HTMLButtonElement>(
        '[aria-label="Attach file"]',
      )?.disabled,
      'vision attachment button did not become enabled',
    );
    const fixture = new File(
      [new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])],
      'qualification.png',
      { type: 'image/png' },
    );
    const messageInput = container?.querySelector<HTMLTextAreaElement>(
      '[aria-label="Chat message"]',
    );
    const sendButton = container?.querySelector<HTMLButtonElement>(
      '[aria-label="Send message"]',
    );
    if (fileInput === null || fileInput === undefined) {
      throw new Error('image attachment input was not rendered');
    }
    if (messageInput === null || messageInput === undefined) {
      throw new Error('chat message input was not rendered');
    }
    if (sendButton === null || sendButton === undefined) {
      throw new Error('chat send button was not rendered');
    }
    await act(async () => {
      await userEvent.upload(fileInput, fixture);
      await userEvent.fill(messageInput, 'Read the card.');
      await userEvent.click(sendButton);
    });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    await waitFor(() => capturedBody !== null, 'chat request was not sent');

    const messages = (capturedBody as Record<string, unknown> | null)?.messages as Array<Record<string, unknown>>;
    const content = messages.at(-1)?.content as Array<Record<string, unknown>>;
    expect(content[0]).toMatchObject({
      type: 'image_url',
      image_url: {
        url: expect.stringMatching(/^data:image\/png;base64,/),
      },
    });
    expect(content[1]).toEqual({ type: 'text', text: 'Read the card.' });
    expect(
      container?.querySelector('[aria-label="User message"] img[alt="qualification.png"]'),
    ).not.toBeNull();
  });
});

describe('native vision input bounds', () => {
  it.each([false, true])('preserves native image requests beyond the capability media limit; no Web Locks = %s', async noLocks => {
    const originalLocks = Object.getOwnPropertyDescriptor(navigator, 'locks');
    if (noLocks) Object.defineProperty(navigator, 'locks', { configurable: true, value: undefined });
    try {
    let encodedBytes = 0;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input) === '/models') return new Response(JSON.stringify({ data: [{
        id: 'org/vision-model', resolved_capabilities: { supports_image_input: true },
      }] }));
      if (String(input) === '/v1/chat/completions') {
        encodedBytes = new TextEncoder().encode(String(init?.body)).byteLength;
        return new Response('data: {"choices":[{"delta":{"content":"Native request accepted"}}]}\n\ndata: [DONE]\n\n', { headers: { 'Content-Type': 'text/event-stream' } });
      }
      return new Response(JSON.stringify({ enabled: false }));
    }));
    await renderVisionChat();
    await waitFor(() => !container?.querySelector<HTMLButtonElement>('[aria-label="Attach file"]')?.disabled, 'native vision did not become ready');
    const raw = new Uint8Array(7 * 1024 * 1024);
    raw.set([137, 80, 78, 71, 13, 10, 26, 10]);
    await act(async () => { await userEvent.upload(container!.querySelector<HTMLInputElement>('[aria-label="Image attachment file"]')!, [
      new File([raw], 'first.png', { type: 'image/png' }), new File([raw], 'second.png', { type: 'image/png' }),
    ]); });
    await act(async () => { await userEvent.fill(container!.querySelector<HTMLTextAreaElement>('[aria-label="Chat message"]')!, 'Compare both images.'); });
    await act(async () => { await userEvent.click(container!.querySelector<HTMLButtonElement>('[aria-label="Send message"]')!); });
    await waitFor(() => encodedBytes > 16 * 1024 * 1024, 'native image request was capped by the capability contract');
    await waitForReact(() => !!container?.querySelector('[aria-label="Send message"]'), 'native response did not complete');
    } finally {
      if (originalLocks) Object.defineProperty(navigator, 'locks', originalLocks);
      else Reflect.deleteProperty(navigator, 'locks');
    }
  }, 15000);
});

describe('ChatView completed-message speech', () => {
  it('replays a completed assistant turn as serial sentence requests', async () => {
    const requestedInputs: string[] = [];
    const requestedSeeds: number[] = [];
    vi.stubGlobal('AudioContext', class FakeAudioContext {});
    vi.spyOn(StreamingSpeechPlayback.prototype, 'append').mockResolvedValue();
    const finishPlayback = vi
      .spyOn(StreamingSpeechPlayback.prototype, 'finish')
      .mockResolvedValue();
    vi.spyOn(StreamingSpeechPlayback.prototype, 'stop').mockImplementation(() => undefined);
    vi.stubGlobal('fetch', vi.fn(async (
      input: RequestInfo | URL,
      init?: RequestInit,
    ) => {
      const url = String(input);
      if (url === '/models') {
        return new Response(JSON.stringify({
          data: [{
            id: 'org/speech-model',
            tasks: ['TextGeneration'],
            audio: {
              default_response_format: 'pcm',
              response_formats: ['pcm'],
              supports_streaming: true,
            },
            resolved_capabilities: {
              supports_speech_synthesis: true,
              default_audio_response_format: 'pcm',
              audio_response_formats: ['pcm'],
            },
          }],
        }), { status: 200 });
      }
      if (url === '/v1/audio/speech') {
        const body = JSON.parse(String(init?.body)) as { input: string; seed: number };
        requestedInputs.push(body.input);
        requestedSeeds.push(body.seed);
        return new Response(new Uint8Array([0, 0]), { status: 200 });
      }
      throw new Error(`unexpected request: ${url}`);
    }));

    store.dispatch(chatActions.selectModel('org/speech-model'));
    store.dispatch(chatActions.selectSpeechModel('org/speech-model'));
    store.dispatch(chatActions.addMessage({
      id: 'assistant-message',
      role: 'assistant',
      content: 'First sentence. Second sentence! Final tail',
      timestamp: Date.now(),
    }));
    container = document.createElement('div');
    document.body.append(container);
    root = createRoot(container);
    await act(async () => {
      root?.render(
        <Provider store={store}>
          <ThemeProvider theme={darkTheme}>
            <ChatView readyInstances={[{
              instanceId: 'speech-instance',
              modelId: 'org/speech-model',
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

    await waitForReact(
      () => container?.querySelector<HTMLButtonElement>(
        '[aria-label="Speak message"]',
      ) !== null,
      'assistant replay button did not become ready',
    );
    const replay = container?.querySelector<HTMLButtonElement>(
      '[aria-label="Speak message"]',
    );
    if (!replay) throw new Error('assistant replay button was not rendered');
    await act(async () => {
      await userEvent.click(replay);
    });

    await waitForReact(
      () => requestedInputs.length === 3,
      'completed message was not synthesized sentence by sentence',
    );
    await waitForReact(
      () => finishPlayback.mock.calls.length === 1,
      'completed message playback did not drain its shared timeline',
    );
    expect(requestedInputs).toEqual([
      'First sentence.',
      'Second sentence!',
      'Final tail.',
    ]);
    expect(requestedSeeds).toEqual([
      DASHBOARD_SPEECH_SEED,
      DASHBOARD_SPEECH_SEED,
      DASHBOARD_SPEECH_SEED,
    ]);
  });

  it('replays a completed turn in one request for a batch-only speech model', async () => {
    const requestedInputs: string[] = [];
    const requestedSeeds: number[] = [];
    const requestedMaxTokens: number[] = [];
    class FakeAudio {
      onended: (() => void) | null = null;
      onerror: (() => void) | null = null;

      constructor() {}

      play(): Promise<void> {
        window.setTimeout(() => this.onended?.(), 0);
        return Promise.resolve();
      }

      pause(): void {}
    }
    vi.stubGlobal('Audio', FakeAudio);
    vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:batch-speech');
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => undefined);
    vi.stubGlobal('fetch', vi.fn(async (
      input: RequestInfo | URL,
      init?: RequestInit,
    ) => {
      const url = String(input);
      if (url === '/models') {
        return new Response(JSON.stringify({
          data: [{
            id: 'org/batch-speech-model',
            tasks: ['TextGeneration'],
            audio: {
              default_response_format: 'mp3',
              response_formats: ['mp3'],
              supports_streaming: false,
            },
            resolved_capabilities: {
              supports_speech_synthesis: true,
              default_audio_response_format: 'mp3',
              audio_response_formats: ['mp3'],
            },
          }],
        }), { status: 200 });
      }
      if (url === '/v1/audio/speech') {
        const body = JSON.parse(String(init?.body)) as {
          input: string;
          max_tokens: number;
          seed: number;
        };
        requestedInputs.push(body.input);
        requestedSeeds.push(body.seed);
        requestedMaxTokens.push(body.max_tokens);
        return new Response(new Uint8Array([73, 68, 51]), {
          status: 200,
          headers: { 'Content-Type': 'audio/mpeg' },
        });
      }
      throw new Error(`unexpected request: ${url}`);
    }));

    store.dispatch(chatActions.selectModel('org/batch-speech-model'));
    store.dispatch(chatActions.selectSpeechModel('org/batch-speech-model'));
    const completeTurn = `First sentence. ${'Carefully paced words continue. '.repeat(20)}Final tail`;
    store.dispatch(chatActions.addMessage({
      id: 'batch-assistant-message',
      role: 'assistant',
      content: completeTurn,
      timestamp: Date.now(),
    }));
    container = document.createElement('div');
    document.body.append(container);
    root = createRoot(container);
    await act(async () => {
      root?.render(
        <Provider store={store}>
          <ThemeProvider theme={darkTheme}>
            <ChatView readyInstances={[{
              instanceId: 'batch-speech-instance',
              modelId: 'org/batch-speech-model',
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

    await waitForReact(
      () => container?.querySelector<HTMLButtonElement>(
        '[aria-label="Speak message"]',
      ) !== null,
      'batch-only assistant replay button did not become ready',
    );
    const replay = container?.querySelector<HTMLButtonElement>(
      '[aria-label="Speak message"]',
    );
    if (!replay) throw new Error('batch-only assistant replay button was not rendered');
    await act(async () => {
      await userEvent.click(replay);
    });

    await waitForReact(
      () => requestedInputs.length === 1,
      'batch-only completed message was not synthesized once',
    );
    // Speech text preparation appends terminal punctuation to the
    // unpunctuated final block before synthesis.
    const spokenTurn = `${completeTurn}.`;
    expect(requestedInputs).toEqual([spokenTurn]);
    expect(requestedSeeds).toEqual([DASHBOARD_SPEECH_SEED]);
    expect(requestedMaxTokens).toEqual([batchSpeechMaxTokens(spokenTurn)]);
    expect(requestedMaxTokens[0]).toBeGreaterThan(4096);
  });
});

it('keeps an ordinary streamed reply in its originating history after switching to Steward', async () => {
  let finishStream: () => void = () => { throw new Error('Stream was not opened'); };
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === '/models') return new Response(JSON.stringify({ data: [{ id: 'org/vision-model', resolved_capabilities: { supports_text_chat: true } }] }));
    if (url === '/v1/chat/completions') return new Response(new ReadableStream<Uint8Array>({ start(controller) {
      controller.enqueue(new TextEncoder().encode('data: {"choices":[{"delta":{"content":"Original reply"}}]}\n\n'));
      finishStream = () => { controller.enqueue(new TextEncoder().encode('data: [DONE]\n\n')); controller.close(); };
    } }), { headers: { 'Content-Type': 'text/event-stream' } });
    return new Response(JSON.stringify({ enabled: false }));
  }));
  store.dispatch(chatActions.setAutoSpeakAssistant(false));
  await renderVisionChat();
  const origin = store.getState().chat.activeConversationId!;
  await userEvent.fill(container!.querySelector('textarea')!, 'Keep this reply here');
  await userEvent.click(container!.querySelector('button[aria-label="Send message"]')!);
  await waitForReact(() => container!.textContent!.includes('Original reply'), 'stream did not start');
  await act(async () => {
    store.dispatch(chatActions.selectModel('skulk/steward'));
    root!.render(<div>Steward presentation</div>);
  });
  const steward = store.getState().chat.activeConversationId!;
  await act(async () => finishStream());
  await waitForReact(() => Object.values(store.getState().chat.conversations).some(conversation => conversation.messages.some(message => message.role === 'assistant')), 'reply did not finish');
  expect(store.getState().chat.conversations[origin].messages.at(-1)?.content).toBe('Original reply');
  expect(store.getState().chat.conversations[steward].messages).toEqual([]);
});

describe('ChatView native images', () => {
  it('routes an image model to image generation and displays its output', async () => {
    let captured: Record<string, unknown> | null = null;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === '/models') return new Response(JSON.stringify({ data: [{
        id: 'org/vision-model', tasks: ['TextToImage'], image: {
          family: 'qwen_image_21_turbo', defaultWidth: 2048, defaultHeight: 2048,
          dimensionMultiple: 32, maxPixels: 4400000, maxReferenceImages: 10,
          supportsAlpha: true, defaultSteps: 8, defaultGuidance: 1,
          fixedSigmas: [1, 0],
        },
      }] }), { status: 200 });
      if (url === '/v1/images/generations') {
        captured = JSON.parse(String(init?.body)) as Record<string, unknown>;
        return new Response('data: {"type":"final","image_index":0,"data":{"b64_json":"aW1hZ2U="}}\n\ndata: [DONE]\n\n', { headers: { 'Content-Type': 'text/event-stream' } });
      }
      throw new Error(`unexpected request: ${url}`);
    }));
    await renderVisionChat();
    const message = container?.querySelector<HTMLTextAreaElement>('[aria-label="Chat message"]');
    const send = container?.querySelector<HTMLButtonElement>('[aria-label="Send message"]');
    if (!message || !send) throw new Error('Image composer did not render');
    await act(async () => {
      await userEvent.fill(message, 'A fox beside a blue cup');
      await userEvent.click(send);
    });
    await waitFor(() => Object.values(store.getState().chat.conversations).some(conversation => conversation.messages.some(item => item.generatedImages?.length === 1)), 'generated image was not retained');
    expect(captured).toMatchObject({ prompt: 'A fox beside a blue cup', n: 1, size: 'auto', advanced_params: {}, stream: true });
    expect(container?.querySelector<HTMLImageElement>('img[alt="Generated {index}"]')?.src).toBe('data:image/png;base64,aW1hZ2U=');
  });
});

describe('ChatView delegated inference capabilities', () => {
  it.each([
    { error: { message: 'Provider refused the request' } },
    { choices: [{ delta: { tool_calls: [{ index: 32 }] } }] },
  ])('aborts an open response when a provider event is rejected: %j', async event => {
    let requestSignal: AbortSignal | null = null;
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input) === '/models') return new Response(JSON.stringify({ data: [{ id: 'org/vision-model' }] }));
      if (String(input) === '/v1/chat/completions') {
        requestSignal = init?.signal ?? null;
        return new Response(new ReadableStream({
          start(stream) {
            stream.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`));
            // Keep output open: only cancellation can retire a live provider.
            init?.signal?.addEventListener('abort', () => stream.close(), { once: true });
          },
        }), { headers: { 'Content-Type': 'text/event-stream' } });
      }
      return new Response(JSON.stringify({ enabled: false }));
    }));
    await renderVisionChat();
    const composer = container!.querySelector<HTMLTextAreaElement>('[aria-label="Chat message"]')!;
    const send = container!.querySelector<HTMLButtonElement>('[aria-label="Send message"]')!;
    await act(async () => { await userEvent.fill(composer, 'Hello'); await userEvent.click(send); });
    await waitForReact(() => Object.values(store.getState().chat.conversations).some(conversation =>
      conversation.messages.some(message => message.role === 'assistant' && message.errorMessage?.startsWith('Error:'))), 'rejected event did not finish the turn');
    expect(requestSignal).not.toBeNull();
    expect((requestSignal as AbortSignal | null)?.aborted).toBe(true);
  });

  it.each(['capability/fixture.chat/code', 'native/managed.example/native.chat@0.2.0/code'])('renders code from %s and speaks through mounted TTS', async modelId => {
    const spoken: Array<{ model: string; input: string }> = [];
    let requestedModel: string | null = null;
    vi.stubGlobal('AudioContext', class FakeAudioContext {});
    vi.spyOn(StreamingSpeechPlayback.prototype, 'append').mockResolvedValue();
    vi.spyOn(StreamingSpeechPlayback.prototype, 'finish').mockResolvedValue();
    vi.spyOn(StreamingSpeechPlayback.prototype, 'stop').mockImplementation(() => undefined);
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === '/models') return new Response(JSON.stringify({ data: [
        { id: modelId, name: 'Fixture Code', tasks: ['TextGeneration'], inference_capability: {
          contract: 'chat.completions@0.1.0', processing_domain: 'external', usage: 'unknown',
          usage_label: 'Using ChatGPT plan', usage_url: 'https://chatgpt.com/settings/usage', expires_at: Date.now() / 1000 + 60,
        } },
        { id: 'org/local-speech', tasks: ['TextToSpeech'], audio: { default_response_format: 'pcm', response_formats: ['pcm'], supports_streaming: true }, resolved_capabilities: { supports_speech_synthesis: true, default_audio_response_format: 'pcm', audio_response_formats: ['pcm'] } },
      ] }));
      if (url === '/v1/chat/completions') {
        requestedModel = (JSON.parse(String(init?.body)) as { model: string }).model;
        const content = "Hello from the fabric.\n\n```python\nprint('hello')\n```";
        return new Response(`data: ${JSON.stringify({ choices: [{ delta: { content } }] })}\n\ndata: [DONE]\n\n`, { headers: { 'Content-Type': 'text/event-stream' } });
      }
      if (url === '/v1/audio/speech') {
        spoken.push(JSON.parse(String(init?.body)) as { model: string; input: string });
        return new Response(new Uint8Array([0, 0]));
      }
      return new Response(JSON.stringify({ enabled: false }));
    }));
    store.dispatch(chatActions.selectModel(modelId));
    store.dispatch(chatActions.selectSpeechModel('org/local-speech'));
    store.dispatch(chatActions.setAutoSpeakAssistant(true));
    store.dispatch(chatActions.setNarrateCodeBlocks(false));
    container = document.createElement('div'); document.body.append(container); root = createRoot(container);
    await act(async () => { root?.render(<Provider store={store}><ThemeProvider theme={darkTheme}><ChatView readyInstances={[{
      instanceId: 'speech-instance', modelId: 'org/local-speech', sharding: 'Pipeline', instanceType: 'MlxRing', engine: 'mlx', nodeStatuses: [], status: 'ready',
    }]} /></ThemeProvider></Provider>); });
    await waitForReact(() => container?.textContent?.includes('Using ChatGPT plan') ?? false, 'capability model did not enter the catalog');
    const composer = container.querySelector<HTMLTextAreaElement>('[aria-label="Chat message"]');
    const send = container.querySelector<HTMLButtonElement>('[aria-label="Send message"]');
    if (!composer || !send) throw new Error('capability composer did not render');
    await act(async () => { await userEvent.fill(composer, 'Write a little code'); await userEvent.click(send); });
    await waitForReact(() => [...(container?.querySelectorAll('code') ?? [])].some(code => code.textContent?.includes("print('hello')")), 'code was not rendered');
    await waitForReact(() => spoken.some(request => request.input.includes('Hello from the fabric.')), 'text did not reach mounted TTS');
    expect(requestedModel).toBe(modelId);
    expect(spoken.every(request => request.model === 'org/local-speech')).toBe(true);
    expect(spoken.some(request => request.input.includes("print('hello')"))).toBe(false);
    store.dispatch(chatActions.setAutoSpeakAssistant(false));
  });
});

it('withdraws expired provider choices while catalog polling fails', async () => {
  const started = Date.now();
  let requests = 0;
  vi.useFakeTimers({ toFake: ['Date', 'setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] });
  vi.setSystemTime(started);
  vi.stubGlobal('fetch', vi.fn(async () => {
    requests += 1;
    if (requests > 1) throw new Error('catalog unavailable');
    return new Response(JSON.stringify({ data: [
      { id: 'org/native', name: 'Native model' },
      { id: 'capability/fixture.chat/short', name: 'Short provider', inference_capability: { expires_at: started / 1000 + 20 } },
      { id: 'capability/fixture.chat/long', name: 'Long provider', inference_capability: { expires_at: started / 1000 + 40 } },
    ] }));
  }));
  function Choices() {
    const catalog = useChatModelCatalog();
    return <output>{Object.values(catalog.models).map(model => model.name).join(', ')}</output>;
  }
  container = document.createElement('div'); document.body.append(container); root = createRoot(container);
  await act(async () => { root?.render(<Choices />); });
  await act(async () => { await vi.advanceTimersByTimeAsync(0); });
  expect(container.textContent).toBe('Native model, Short provider, Long provider');
  await act(async () => { await vi.advanceTimersByTimeAsync(21000); });
  expect(requests).toBeGreaterThan(1);
  expect(container.textContent).toBe('Native model, Long provider');
  await act(async () => { await vi.advanceTimersByTimeAsync(20000); });
  expect(container.textContent).toBe('Native model');
});

it.each(['capability/fixture.chat/saved', 'native/managed.example/native.chat@0.2.0/saved'])('preserves saved %s while mounted models are ready', async modelId => {
  let resolveCatalog: (response: Response) => void = () => { throw new Error('catalog not requested'); };
  const catalog = new Promise<Response>(resolve => { resolveCatalog = resolve; });
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
    if (String(input) === '/models') return catalog;
    return new Response(JSON.stringify({ enabled: false }));
  }));
  store.dispatch(chatActions.selectModel('org/native-model'));
  store.dispatch(chatActions.selectModel(modelId));
  const savedConversation = store.getState().chat.activeConversationId;
  container = document.createElement('div'); document.body.append(container); root = createRoot(container);
  await act(async () => { root?.render(<Provider store={store}><ThemeProvider theme={darkTheme}><ChatView readyInstances={[{
    instanceId: 'native-instance', modelId: 'org/native-model', sharding: 'Pipeline', instanceType: 'MlxRing', engine: 'mlx', nodeStatuses: [], status: 'ready',
  }]} /></ThemeProvider></Provider>); });
  expect(store.getState().chat.selectedModelId).toBe(modelId);
  expect(store.getState().chat.activeConversationId).toBe(savedConversation);
  await act(async () => { resolveCatalog(new Response(JSON.stringify({ data: [
    { id: 'org/native-model', tasks: ['TextGeneration'] },
    { id: modelId, name: 'Saved provider model', tasks: ['TextGeneration'], inference_capability: {
      contract: 'chat.completions@0.1.0', processing_domain: 'external', usage: 'unknown',
      usage_label: 'Using ChatGPT plan', expires_at: Date.now() / 1000 + 60,
    } },
  ] }))); });
  await waitForReact(() => container?.textContent?.includes('Using ChatGPT plan') ?? false, 'saved capability did not load');
  expect(store.getState().chat.selectedModelId).toBe(modelId);
  expect(store.getState().chat.activeConversationId).toBe(savedConversation);
});


it('keeps provider choices when switching to Skulk with no native chat models', async () => {
  const modelId = 'capability/fixture.chat/shared';
  let catalogRequests = 0;
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
    if (String(input) === '/models') {
      catalogRequests += 1;
      return new Response(JSON.stringify({ data: [{
        id: modelId, name: 'Shared provider', tasks: ['TextGeneration'], inference_capability: {
          contract: 'chat.completions@0.1.0', processing_domain: 'external', usage: 'unknown',
          usage_label: 'Using ChatGPT plan', expires_at: Date.now() / 1000 + 60,
        },
      }] }));
    }
    return new Response(JSON.stringify({ enabled: false }));
  }));
  function SharedChat() {
    const catalog = useChatModelCatalog();
    const [selected, setSelected] = useState('skulk/steward');
    const select = (value: string) => { setSelected(value); store.dispatch(chatActions.selectModel(value)); };
    return selected === 'skulk/steward'
      ? <ReadyModelSelect value={selected} onChange={select} fabricEnabled models={capabilityChatChoices(catalog.models)} />
      : <><ChatView readyInstances={[]} catalog={catalog} /><button onClick={() => select('skulk/steward')}>Back to Skulk</button></>;
  }
  container = document.createElement('div'); document.body.append(container); root = createRoot(container);
  await act(async () => { root?.render(<Provider store={store}><ThemeProvider theme={darkTheme}><SharedChat /></ThemeProvider></Provider>); });
  await waitForReact(() => catalogRequests === 1, 'shared catalog was not requested');
  const openChooser = async () => {
    const trigger = container?.querySelector<HTMLButtonElement>('[aria-label="Select chat model"]');
    if (!trigger) throw new Error('chat selector missing');
    await act(async () => { await userEvent.click(trigger); });
    await waitForReact(() => [...document.querySelectorAll('[role="option"]')].some(option => option.textContent?.includes('Shared provider')), 'provider choice missing');
  };
  await openChooser();
  const option = [...document.querySelectorAll<HTMLButtonElement>('[role="option"]')].find(item => item.textContent?.includes('Shared provider'))!;
  await act(async () => { await userEvent.click(option); });
  await waitForReact(() => container?.textContent?.includes('Using ChatGPT plan') ?? false, 'capability chat did not open');
  const back = [...container.querySelectorAll('button')].find(button => button.textContent === 'Back to Skulk')!;
  await act(async () => { await userEvent.click(back); });
  await openChooser();
  expect(catalogRequests).toBe(1);
});

it('omits non-HTTP(S) capability usage URLs while keeping valid HTTPS links', async () => {
  const unsafeModelId = 'capability/fixture.chat/unsafe-url';
  const safeModelId = 'capability/fixture.chat/safe-url';
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
    if (String(input) === '/models') {
      return new Response(JSON.stringify({
        data: [
          {
            id: unsafeModelId,
            name: 'Unsafe Link Model',
            tasks: ['TextGeneration'],
            inference_capability: {
              contract: 'chat.completions@0.1.0',
              processing_domain: 'external',
              usage: 'unknown',
              usage_label: 'Unsafe usage link',
              usage_url: 'javascript:alert(1)',
              expires_at: Date.now() / 1000 + 60,
            },
          },
          {
            id: safeModelId,
            name: 'Safe Link Model',
            tasks: ['TextGeneration'],
            inference_capability: {
              contract: 'chat.completions@0.1.0',
              processing_domain: 'external',
              usage: 'unknown',
              usage_label: 'Safe usage link',
              usage_url: 'https://chatgpt.com/settings/usage',
              expires_at: Date.now() / 1000 + 60,
            },
          },
        ],
      }));
    }
    return new Response(JSON.stringify({ enabled: false }));
  }));

  store.dispatch(chatActions.selectModel(unsafeModelId));
  container = document.createElement('div');
  document.body.append(container);
  root = createRoot(container);
  await act(async () => {
    root?.render(
      <Provider store={store}>
        <ThemeProvider theme={darkTheme}>
          <ChatView readyInstances={[]} />
        </ThemeProvider>
      </Provider>,
    );
  });
  await waitForReact(
    () => container?.textContent?.includes('Unsafe usage link') ?? false,
    'unsafe capability metadata did not render',
  );
  expect(container.querySelector('a')).toBeNull();

  await act(async () => {
    store.dispatch(chatActions.selectModel(safeModelId));
  });
  await waitForReact(
    () => container?.textContent?.includes('Safe usage link') ?? false,
    'safe capability metadata did not render',
  );
  const usageLink = container.querySelector<HTMLAnchorElement>('a');
  expect(usageLink?.getAttribute('href')).toBe('https://chatgpt.com/settings/usage');
});

it('keeps a withdrawn native destination until the user explicitly selects another model', async () => {
  const native = 'native/managed.example/native.chat@0.2.0/saved';
  store.dispatch(chatActions.selectModel(native));
  const original = store.getState().chat.activeConversationId;
  container = document.createElement('div'); document.body.append(container); root = createRoot(container);
  await act(async () => { root?.render(<Provider store={store}><ThemeProvider theme={darkTheme}><ChatView readyInstances={[{
    instanceId: 'local-instance', modelId: 'org/local', sharding: 'Pipeline', instanceType: 'MlxRing', engine: 'mlx', nodeStatuses: [], status: 'ready',
  }]} catalog={{ loaded: true, models: { 'org/local': { id: 'org/local', name: 'Mounted local' } } }} /></ThemeProvider></Provider>); });
  expect(store.getState().chat.selectedModelId).toBe(native);
  expect(store.getState().chat.activeConversationId).toBe(original);
  expect(container.querySelector<HTMLButtonElement>('[aria-label="Send message"]')?.disabled).toBe(true);
  const selector = container.querySelector<HTMLButtonElement>('[aria-label="Select chat model"]');
  expect(selector).not.toBeNull();
  await act(async () => { await userEvent.click(selector!); });
  const option = [...document.querySelectorAll<HTMLButtonElement>('[role="option"]')].find(item => item.textContent?.includes('org/local'));
  expect(option).not.toBeUndefined();
  await act(async () => { await userEvent.click(option!); });
  expect(store.getState().chat.selectedModelId).toBe('org/local');
  expect(store.getState().chat.conversations[original!].modelId).toBe(native);
});
