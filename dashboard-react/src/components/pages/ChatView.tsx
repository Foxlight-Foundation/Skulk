import { capabilityChatChoices, useChatModelCatalog, type ChatModelCatalog } from '../../hooks/useChatModelCatalog';
import { hydrateChatDocuments, MAX_CHAT_REQUEST_BYTES } from '../../store/chatDocuments';
import { mergeToolCallDeltas, type StreamToolCall } from './chatToolCalls';
import { ImageParamsPanel, DEFAULT_IMAGE_PARAMS, type ImageGenerationParams } from '../display/ImageParamsPanel';
import { requestDashboardImages } from './chatImageRequest';
import { ReadyModelSelect } from '../chat/ReadyModelSelect';
import { operatorSession } from '../../auth/operatorSession';
import { useGetStewardStatusQuery } from '../../store/endpoints/steward';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { v4 as uuidv4 } from 'uuid';
import styled from 'styled-components';
import { ChatMessages } from '../chat/ChatMessages';
import { ChatForm } from '../chat/ChatForm';
import { Button } from '../common/Button';
import type {
  AudioResponseFormat,
  ChatMessage,
  ChatSpeechModelOption,
  ChatUploadedFile,
  ChatVoiceOption,
} from '../../types/chat';
import { modelSupportsTextChat } from '../../types/models';
import type { InstanceCardData } from '../layout/InstancePanel';
import { useAppDispatch, useAppSelector } from '../../store/hooks';
import { uiActions } from '../../store/slices/uiSlice';
import { chatActions, persistDocumentMessage } from '../../store/slices/chatSlice';
import { persistChatContinuation, synchronizeChatPersistence } from '../../store/slices/chatSlice';
import { acquireChatConversation, flushChatStorage, observeChatConversation } from '../../store/chatCoordination';
import { prepareContinuationRequest, publicHistoryFingerprint, readContinuationReceipt, verifyContinuationHistory } from '../../store/chatContinuation';
import { ChatContinuationControls } from '../chat/ChatContinuationControls';
import { ChatRetainedEdits } from '../chat/ChatRetainedEdits';
import { useStore } from 'react-redux';
import type { RootState } from '../../store';
import { tolgee, useSkulkTranslation } from '../../i18n/tolgee';
import {
  canUseStreamingSpeechPlayback,
  resyncVisibleSpeech,
  SPEECH_PAUSE_MARKER,
  SPEECH_PAUSE_SECONDS,
  SpeechSentenceQueue,
  speechTextFromMarkdown,
  splitCompleteSpeechSentences,
  StreamingSpeechPlayback,
} from '../../audio/streamingSpeechPlayback';
import { CodeNarrator, FenceProbe } from '../../audio/codeNarration';
import {
  createPinnedSpeechVoiceSelector,
  fetchSpeechVoiceCatalog,
} from '../../audio/speechVoiceSelection';
import {
  batchSpeechMaxTokens,
  buildSpeechSynthesisRequest,
  DASHBOARD_SPEECH_SEED,
  speechLanguageForDashboardLocale,
} from '../../audio/speechSynthesisRequest';
import { speechModelOption } from '../../audio/speechModelOption';
import { buildApiMessages, type ApiMessagePayload } from './chatApiPayload';
import { effectiveReasoningEffort } from './chatReasoning';
import { safeExternalHttpUrl } from '../../utils/safeUrl';

/* ── Types ────────────────────────────────────────────── */

export interface ChatViewProps {
  /** App-owned catalog survives switching to the Skulk conversation. */
  catalog?: ChatModelCatalog;
  /** Ready instances the user can chat with. */
  readyInstances: InstanceCardData[];
  /** Whether this API node currently advertises the realtime STT provider. */
  realtimeTranscriptionAvailable?: boolean;
  className?: string;
}

/* ── AI Summary ───────────────────────────────────────── */

/* ── Styles ───────────────────────────────────────────── */

const Container = styled.div`
  display: flex;
  flex-direction: column;
  flex: 1;
  min-height: 0;
  overflow: hidden;
`;

const MessagesScroll = styled.div`
  flex: 1;
  overflow-y: auto;
  min-height: 0;
`;

const InputArea = styled.div`
  flex-shrink: 0;
  padding: 12px 24px 16px;
`;

const NoModels = styled.div`
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  height: 100%;
  gap: 12px;
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.subtleText};
  font-size: ${({ theme }) => theme.fontSizes.sm};
`;

const EMPTY_MESSAGES: ChatMessage[] = [];
const INITIAL_STREAM_STALL_TIMEOUT_MS = 10 * 60_000;
const ACTIVE_STREAM_STALL_TIMEOUT_MS = 60_000;
const STREAM_UI_FLUSH_INTERVAL_MS = 50;
const THINK_TAG_START = '<think>';
const THINK_TAG_END = '</think>';
const GEMMA_THINK_START = '<|channel>thought\n';
const GEMMA_THINK_END = '<channel|>';
// gpt-oss "harmony" channel markers (distinct from Gemma's `<|channel>thought`).
const HARMONY_CHANNEL_MARK = '<|channel|>';
const HARMONY_CONTROL_TOKENS = [
  '<|start|>',
  '<|end|>',
  '<|return|>',
  '<|message|>',
  '<|channel|>',
  '<|call|>',
  '<|constrain|>',
];
const MAX_TOOL_ROUNDS = 4;
type StreamingSpeechResponseSession = {
  playback: StreamingSpeechPlayback;
  useEncodedFallback: boolean;
};
const GPT_OSS_BROWSER_TOOLS = {
  web_search: {
    type: 'function',
    function: {
      name: 'web_search',
      description: 'Search the public web and return structured results with titles, URLs, and snippets.',
      parameters: {
        type: 'object',
        properties: {
          query: {
            type: 'string',
            description: 'Natural-language search query.',
          },
          top_k: {
            type: 'integer',
            description: 'Maximum number of results to return.',
            minimum: 1,
            maximum: 10,
          },
        },
        required: ['query'],
        additionalProperties: false,
      },
    },
  },
  open_url: {
    type: 'function',
    function: {
      name: 'open_url',
      description: 'Open one HTTP or HTTPS URL, follow redirects, and inspect page metadata such as title and content type.',
      parameters: {
        type: 'object',
        properties: {
          url: {
            type: 'string',
            description: 'HTTP or HTTPS URL to inspect.',
          },
        },
        required: ['url'],
        additionalProperties: false,
      },
    },
  },
  extract_page: {
    type: 'function',
    function: {
      name: 'extract_page',
      description: 'Fetch one HTTP or HTTPS URL and return bounded readable text extracted from the page body.',
      parameters: {
        type: 'object',
        properties: {
          url: {
            type: 'string',
            description: 'HTTP or HTTPS URL to extract readable text from.',
          },
          max_chars: {
            type: 'integer',
            description: 'Maximum number of characters of extracted text to return.',
            minimum: 500,
            maximum: 50000,
          },
        },
        required: ['url'],
        additionalProperties: false,
      },
    },
  },
} as const;

type BuiltinBrowserToolName = keyof typeof GPT_OSS_BROWSER_TOOLS;

async function responseErrorMessage(response: Response): Promise<string> {
  const body = await response.text().catch(() => '');
  // A proxy's HTML error page is not a reason anyone can read.
  if (!body || response.headers.get('Content-Type')?.includes('text/html')) return `HTTP ${response.status}`;
  try {
    const parsed = JSON.parse(body) as { detail?: unknown; error?: { message?: unknown } };
    if (typeof parsed.detail === 'string') return parsed.detail;
    if (typeof parsed.error?.message === 'string') return parsed.error.message;
  } catch {
    // Fall through to the raw response body.
  }
  return body;
}


interface WebSearchToolResponse {
  query: string;
  provider: string;
  results: Array<{
    title: string;
    url: string;
    snippet: string;
  }>;
}

interface OpenUrlToolResponse {
  url: string;
  final_url: string;
  title?: string | null;
  status_code: number;
  content_type?: string | null;
  provider: string;
}

interface ExtractPageToolResponse {
  url: string;
  final_url: string;
  title?: string | null;
  text: string;
  truncated: boolean;
  provider: string;
}

// Split a gpt-oss harmony stream/string into final content vs analysis thinking,
// stripping every control marker. Mirrors the server-side parser so already-stored
// conversations (captured before output channel-parsing) render cleanly, and the
// raw scaffolding never leaks into a message bubble.
function splitHarmonyChannels(raw: string): { content: string; thinking: string } {
  let content = '';
  let thinking = '';
  let inBody = true; // start in content passthrough (text before any channel marker)
  let channel: string | null = null;
  let header = '';
  let i = 0;

  while (i < raw.length) {
    let matched: string | null = null;
    for (const token of HARMONY_CONTROL_TOKENS) {
      if (raw.startsWith(token, i)) {
        matched = token;
        break;
      }
    }
    if (matched) {
      if (matched === '<|channel|>') {
        inBody = false;
        header = '';
      } else if (matched === '<|message|>') {
        const name = header.trim().split(/\s+/)[0];
        channel = name && name.length > 0 ? name : null;
        header = '';
        inBody = true;
      } else if (matched !== '<|constrain|>') {
        // <|end|> / <|start|> / <|return|> / <|call|>: end of body.
        inBody = false;
        channel = null;
        header = '';
      }
      i += matched.length;
      continue;
    }
    const char = raw[i];
    if (inBody) {
      if (channel === 'analysis') thinking += char;
      else content += char;
    } else {
      header += char;
    }
    i += 1;
  }

  return { content, thinking };
}

function splitReasoningDecoratedContent(raw: string): { content: string; thinking: string } {
  if (raw.includes(HARMONY_CHANNEL_MARK)) {
    return splitHarmonyChannels(raw);
  }
  if (
    !raw.includes(THINK_TAG_START)
    && !raw.includes(THINK_TAG_END)
    && !raw.includes(GEMMA_THINK_START)
    && !raw.includes(GEMMA_THINK_END)
  ) {
    return { content: raw, thinking: '' };
  }
  let content = '';
  let thinking = '';
  let i = 0;
  let activeEndTag: string | null = null;

  while (i < raw.length) {
    if (activeEndTag === null) {
      if (raw.startsWith(THINK_TAG_START, i)) {
        activeEndTag = THINK_TAG_END;
        i += THINK_TAG_START.length;
        continue;
      }
      if (raw.startsWith(GEMMA_THINK_START, i)) {
        activeEndTag = GEMMA_THINK_END;
        i += GEMMA_THINK_START.length;
        continue;
      }
      if (raw.startsWith(THINK_TAG_END, i)) {
        i += THINK_TAG_END.length;
        continue;
      }
      if (raw.startsWith(GEMMA_THINK_END, i)) {
        i += GEMMA_THINK_END.length;
        continue;
      }
      content += raw[i];
      i++;
      continue;
    }

    if (raw.startsWith(activeEndTag, i)) {
      i += activeEndTag.length;
      activeEndTag = null;
      continue;
    }

    thinking += raw[i];
    i++;
  }

  return { content, thinking };
}

function mergeThinkingContent(existing: string, incoming: string): string {
  if (!incoming) return existing;
  if (!existing) return incoming;
  if (incoming.startsWith(existing)) {
    return existing + incoming.slice(existing.length);
  }
  if (existing.includes(incoming)) {
    return existing;
  }
  return existing + incoming;
}

function normalizeToolArguments(rawArguments: string | undefined): { query: string; top_k?: number } {
  if (!rawArguments) {
    throw new Error('Tool call arguments were empty.');
  }
  const parsed = JSON.parse(rawArguments) as { query?: unknown; top_k?: unknown };
  if (typeof parsed.query !== 'string' || parsed.query.trim() === '') {
    throw new Error('Tool call did not provide a valid search query.');
  }
  const topK = typeof parsed.top_k === 'number' && Number.isFinite(parsed.top_k)
    ? Math.max(1, Math.min(10, Math.trunc(parsed.top_k)))
    : undefined;
  return {
    query: parsed.query,
    ...(topK !== undefined ? { top_k: topK } : {}),
  };
}

function normalizeUrlToolArguments(
  rawArguments: string | undefined,
): { url: string } {
  if (!rawArguments) {
    throw new Error('Tool call arguments were empty.');
  }
  const parsed = JSON.parse(rawArguments) as { url?: unknown };
  if (typeof parsed.url !== 'string' || parsed.url.trim() === '') {
    throw new Error('Tool call did not provide a valid URL.');
  }
  return { url: parsed.url.trim() };
}

function normalizeExtractPageArguments(
  rawArguments: string | undefined,
): { url: string; max_chars?: number } {
  if (!rawArguments) {
    throw new Error('Tool call arguments were empty.');
  }
  const parsed = JSON.parse(rawArguments) as { url?: unknown; max_chars?: unknown };
  if (typeof parsed.url !== 'string' || parsed.url.trim() === '') {
    throw new Error('Tool call did not provide a valid URL.');
  }
  const maxChars = typeof parsed.max_chars === 'number' && Number.isFinite(parsed.max_chars)
    ? Math.max(500, Math.min(50000, Math.trunc(parsed.max_chars)))
    : undefined;
  return {
    url: parsed.url.trim(),
    ...(maxChars !== undefined ? { max_chars: maxChars } : {}),
  };
}

function builtinToolDefinitions(toolNames: string[]): ReadonlyArray<(typeof GPT_OSS_BROWSER_TOOLS)[BuiltinBrowserToolName]> {
  return toolNames
    .filter((toolName): toolName is BuiltinBrowserToolName => toolName in GPT_OSS_BROWSER_TOOLS)
    .map((toolName) => GPT_OSS_BROWSER_TOOLS[toolName]);
}

async function executeBuiltinToolCall(toolCall: StreamToolCall): Promise<string> {
  const functionCall = toolCall.function;
  if (!functionCall?.name) {
    throw new Error('Tool call did not include a function name.');
  }

  if (functionCall.name === 'web_search') {
    const payload = normalizeToolArguments(functionCall.arguments);
    const res = await fetch('/v1/tools/web_search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const body = await res.json().catch(() => ({})) as WebSearchToolResponse | { detail?: string };
    if (!res.ok) {
      const detail = 'detail' in body && typeof body.detail === 'string'
        ? body.detail
        : `HTTP ${res.status}`;
      throw new Error(detail);
    }
    return JSON.stringify(body);
  }

  if (functionCall.name === 'open_url') {
    const payload = normalizeUrlToolArguments(functionCall.arguments);
    const res = await fetch('/v1/tools/open_url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const body = await res.json().catch(() => ({})) as OpenUrlToolResponse | { detail?: string };
    if (!res.ok) {
      const detail = 'detail' in body && typeof body.detail === 'string'
        ? body.detail
        : `HTTP ${res.status}`;
      throw new Error(detail);
    }
    return JSON.stringify(body);
  }

  if (functionCall.name === 'extract_page') {
    const payload = normalizeExtractPageArguments(functionCall.arguments);
    const res = await fetch('/v1/tools/extract_page', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const body = await res.json().catch(() => ({})) as ExtractPageToolResponse | { detail?: string };
    if (!res.ok) {
      const detail = 'detail' in body && typeof body.detail === 'string'
        ? body.detail
        : `HTTP ${res.status}`;
      throw new Error(detail);
    }
    return JSON.stringify(body);
  }

  {
    throw new Error(`Unsupported tool call: ${functionCall?.name ?? 'unknown'}`);
  }
}

async function readUploadedImageAsDataUrl(file: ChatUploadedFile): Promise<string> {
  return await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      if (typeof reader.result === 'string') {
        resolve(reader.result);
        return;
      }
      reject(new Error(`Failed to read attachment ${file.name} as a data URL.`));
    };
    reader.onerror = () => {
      reject(new Error(`Failed to read attachment ${file.name}.`));
    };

    if (file.file) {
      reader.readAsDataURL(file.file);
      return;
    }

    if (!file.preview) {
      reject(new Error(`Attachment ${file.name} has no file contents.`));
      return;
    }

    // Fallback for any older in-memory attachment shape that only has an object URL.
    fetch(file.preview)
      .then((resp) => {
        if (!resp.ok) {
          throw new Error(`Failed to read attachment preview for ${file.name} (HTTP ${resp.status}).`);
        }
        return resp.blob();
      })
      .then((blob) => reader.readAsDataURL(blob))
      .catch((error: unknown) => {
        reject(error instanceof Error ? error : new Error(`Failed to read attachment ${file.name}.`));
      });
  });
}

/* ── Component ────────────────────────────────────────── */

export function ChatView({
  readyInstances,
  catalog,
  realtimeTranscriptionAvailable = false,
  className,
}: ChatViewProps) {
  const store = useStore<RootState>();
  const { t } = useSkulkTranslation();
  const speechLanguage = speechLanguageForDashboardLocale(tolgee.getLanguage());
  // Store state
  const { data: stewardStatus } = useGetStewardStatusQuery(undefined, { pollingInterval: 15000 });
  const selectedModelId = useAppSelector((s) => s.chat.selectedModelId);
  const selectedTranscriptionModelId = useAppSelector((s) => s.chat.selectedTranscriptionModelId);
  const selectedSpeechModelId = useAppSelector((s) => s.chat.selectedSpeechModelId);
  const selectedVoice = useAppSelector((s) => s.chat.selectedVoice);
  const autoSpeakAssistant = useAppSelector((s) => s.chat.autoSpeakAssistant);
  const realtimeVoiceEnabled = useAppSelector((s) => s.chat.realtimeVoiceEnabled);
  const autoSubmitVoice = useAppSelector((s) => s.chat.autoSubmitVoice);
  const activeConversationId = useAppSelector((s) => s.chat.activeConversationId);
  const persistenceError = useAppSelector((s) => s.chat.persistenceError);
  const selectionNeedsReview = useAppSelector(s => s.chat.selectionNeedsReview);
  const activeContinuation = useAppSelector(s => s.chat.activeConversationId ? s.chat.conversations[s.chat.activeConversationId]?.continuation : undefined);
  const [conversationBusyElsewhere, setConversationBusyElsewhere] = useState(false);
  useEffect(() => {
    setConversationBusyElsewhere(false);
    if (activeConversationId) return observeChatConversation(activeConversationId, setConversationBusyElsewhere);
  }, [activeConversationId]);
  const messages = useAppSelector((s) =>
    s.chat.activeConversationId
      ? s.chat.conversations[s.chat.activeConversationId]?.messages ?? EMPTY_MESSAGES
      : EMPTY_MESSAGES,
  );
  const [imageParams, setImageParams] = useState<ImageGenerationParams>({ ...DEFAULT_IMAGE_PARAMS });
  const selectModel = (modelId: string) => {
    setImageParams({ ...DEFAULT_IMAGE_PARAMS });
    dispatch(chatActions.selectModel(modelId));
  };
  const selectTranscriptionModel = (modelId: string | null) =>
    dispatch(chatActions.selectTranscriptionModel(modelId));
  const selectSpeechModel = (modelId: string | null) =>
    dispatch(chatActions.selectSpeechModel(modelId));
  const setSelectedVoice = (voice: string | null) =>
    dispatch(chatActions.setSelectedVoice(voice));
  const setAutoSpeakAssistant = (enabled: boolean) =>
    dispatch(chatActions.setAutoSpeakAssistant(enabled));
  const narrateCodeBlocks = useAppSelector((s) => s.chat.narrateCodeBlocks);
  const setNarrateCodeBlocks = (enabled: boolean) =>
    dispatch(chatActions.setNarrateCodeBlocks(enabled));
  const setRealtimeVoiceEnabled = (enabled: boolean) =>
    dispatch(chatActions.setRealtimeVoiceEnabled(enabled));
  const setAutoSubmitVoice = (enabled: boolean) =>
    dispatch(chatActions.setAutoSubmitVoice(enabled));

  // Local transient state
  const [streamingContent, setStreamingContent] = useState<string | null>(null);
  const [streamingThinking, setStreamingThinking] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [thinkingEnabled, setThinkingEnabled] = useState(false);
  const [chosenReasoningEffort, setChosenReasoningEffort] = useState<string | null>(null);
  const [ttftMs, setTtftMs] = useState<number | null>(null);
  const [tps, setTps] = useState<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const activeCommandIdRef = useRef<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const [modelThinkingToggleSupport, setModelThinkingToggleSupport] = useState<Record<string, boolean>>({});
  const [modelImageInputSupport, setModelImageInputSupport] = useState<Record<string, boolean>>({});
  const [modelBuiltinTools, setModelBuiltinTools] = useState<Record<string, string[]>>({});
  const [modelContextLengths, setModelContextLengths] = useState<Record<string, number>>({});
  const { models: modelCatalogById, loaded: modelCatalogLoaded } = useChatModelCatalog(catalog);
  const [speechError, setSpeechError] = useState<string | null>(null);
  const [voiceCatalogError, setVoiceCatalogError] = useState<string | null>(null);
  const [voiceOptions, setVoiceOptions] = useState<ChatVoiceOption[]>([]);
  const [isVoiceCatalogLoading, setIsVoiceCatalogLoading] = useState(false);
  const [referenceAudioFile, setReferenceAudioFile] = useState<File | null>(null);
  const [referenceAudioText, setReferenceAudioText] = useState('');
  const [speakingMessageId, setSpeakingMessageId] = useState<string | null>(null);
  const [isAutoSpeaking, setIsAutoSpeaking] = useState(false);
  const audioPlaybackRef = useRef<HTMLAudioElement | null>(null);
  const audioObjectUrlRef = useRef<string | null>(null);
  const streamingPlaybackRef = useRef<StreamingSpeechPlayback | null>(null);
  const speechSentenceQueueRef = useRef<SpeechSentenceQueue | null>(null);

  // Restore scroll position after store hydration + DOM render
  const dispatch = useAppDispatch();
  // Stable across renders: the message list is memoized on its handlers, and
  // a handler rebuilt on every streamed redraw would re-render all history.
  const deleteMessageAction = useCallback((id: string) => dispatch(chatActions.deleteMessage(id)), [dispatch]);
  const editMessageAction = useCallback((messageId: string, content: string) =>
    dispatch(chatActions.editMessage({ messageId, content })), [dispatch]);
  const chatScrollTop = useAppSelector((s) => s.ui.chatScrollTop);
  const setChatScrollTop = (pos: number) => dispatch(uiActions.setChatScrollTop(pos));
  const scrollRestored = useRef(false);
  useEffect(() => {
    if (scrollRestored.current) return;
    if (chatScrollTop <= 0) {
      // Nothing to restore, but latch anyway: the store hydrates synchronously,
      // so a non-positive value on first run is final. Leaving the guard
      // unlatched lets later chatScrollTop updates (echoes of the user's own
      // scrolling, saved by handleScroll) re-enter this effect and assign a
      // stale scrollTop — which cancels in-flight smooth scrolling and made
      // the scroll-to-bottom button a no-op in fresh sessions.
      scrollRestored.current = true;
      return;
    }

    // Wait for store to hydrate and DOM to render messages
    const tryRestore = () => {
      const el = scrollRef.current;
      if (!el) return;
      // Only restore once the scroll container has enough content
      if (el.scrollHeight > el.clientHeight) {
        scrollRestored.current = true;
        el.scrollTop = chatScrollTop;
      }
    };

    // Poll briefly — store hydration + DOM render may take a few frames
    const attempts = [0, 50, 100, 200, 500];
    const timers = attempts.map((ms) => setTimeout(tryRestore, ms));
    return () => timers.forEach(clearTimeout);
  }, [messages.length, chatScrollTop]);

  // Save scroll position on scroll (throttled to avoid jank)
  const scrollRaf = useRef<number>(0);
  const handleScroll = useCallback(() => {
    cancelAnimationFrame(scrollRaf.current);
    scrollRaf.current = requestAnimationFrame(() => {
      if (scrollRef.current) {
        setChatScrollTop(scrollRef.current.scrollTop);
      }
    });
  }, [setChatScrollTop]);

  // Derive model controls from the same catalog used by every chat selector.
  useEffect(() => {
    const toggleSupport: Record<string, boolean> = {};
    const imageSupport: Record<string, boolean> = {};
    const builtinTools: Record<string, string[]> = {};
    const contextLengths: Record<string, number> = {};
    for (const model of Object.values(modelCatalogById)) {
      toggleSupport[model.id] = model.inference_capability?.features?.includes('reasoning_toggle') ?? model.resolved_capabilities?.supports_thinking_toggle ?? false;
      imageSupport[model.id] = model.inference_capability?.features?.includes('image_input') ?? model.resolved_capabilities?.supports_image_input ?? false;
      builtinTools[model.id] = model.inference_capability?.features?.includes('function_tools') ? ['web_search'] : model.tooling?.builtin_tools ?? model.resolved_capabilities?.builtin_tools ?? [];
      if (model.context_length) contextLengths[model.id] = model.context_length;
    }
    setModelThinkingToggleSupport(toggleSupport);
    setModelImageInputSupport(imageSupport);
    setModelBuiltinTools(builtinTools);
    setModelContextLengths(contextLengths);
  }, [modelCatalogById]);

  // The window the loaded model serves, not the most its card allows: a
  // served engine loads with a fixed window (32K by default) however large
  // the card's maximum is. With several instances of the model a request can
  // land on any of them, so the smallest window is the one to count on.
  const servedContextLength = useMemo(() => {
    if (!selectedModelId) return 0;
    const windows = readyInstances
      .filter((instance) => instance.modelId === selectedModelId
        && (instance.status === 'ready' || instance.status === 'running'))
      .map((instance) => instance.contextTokenLimit)
      .filter((limit): limit is number => typeof limit === 'number' && limit > 0);
    return windows.length > 0 ? Math.min(...windows) : 0;
  }, [readyInstances, selectedModelId]);
  const contextLength = servedContextLength
    || (selectedModelId ? modelContextLengths[selectedModelId] ?? 0 : 0);

  const supportsThinking = selectedModelId
    ? (modelThinkingToggleSupport[selectedModelId] ?? false)
    : false;
  const supportsImageAttachments = selectedModelId
    ? (modelImageInputSupport[selectedModelId] ?? false)
    : false;
  const selectedBuiltinTools = selectedModelId
    ? (modelBuiltinTools[selectedModelId] ?? [])
    : [];

  useEffect(() => {
    if (!supportsThinking && thinkingEnabled) {
      setThinkingEnabled(false);
    }
  }, [supportsThinking, thinkingEnabled]);

  // Model truth from the capability profile: the efforts this model accepts
  // while thinking, and whether it expects its earlier reasoning sent back.
  const selectedCapabilities = selectedModelId
    ? modelCatalogById[selectedModelId]?.resolved_capabilities
    : undefined;
  const reasoningEffortLevels = useMemo(
    () => selectedCapabilities?.reasoning_effort_levels ?? [],
    [selectedCapabilities],
  );
  const reasoningEffort = effectiveReasoningEffort(
    reasoningEffortLevels, chosenReasoningEffort, selectedCapabilities?.default_reasoning_effort,
  );
  // A model with no off switch thinks on every request.
  const thinkingActive = supportsThinking
    ? thinkingEnabled
    : (selectedCapabilities?.supports_thinking ?? false);
  const preservesReasoning = selectedCapabilities?.preserve_reasoning_history ?? false;

  // A level picked for one model says nothing about the next one.
  useEffect(() => {
    setChosenReasoningEffort(null);
  }, [selectedModelId]);

  const readyRunnableInstances = useMemo(
    () => readyInstances.filter((i) => i.status === 'ready' || i.status === 'running'),
    [readyInstances],
  );

  // Ready models
  const readyModels = useMemo(
    () => [
      ...readyRunnableInstances.filter((i) => !i.isEmbedding && modelSupportsTextChat(modelCatalogById[i.modelId])),
      ...capabilityChatChoices(modelCatalogById),
    ],
    [modelCatalogById, readyRunnableInstances],
  );

  const readyTranscriptionModels = useMemo(() => {
    const seen = new Set<string>();
    const options: ChatSpeechModelOption[] = [];
    for (const instance of readyRunnableInstances) {
      const model = modelCatalogById[instance.modelId];
      if (
        !model?.resolved_capabilities?.supports_transcription
        && !model?.resolved_capabilities?.supports_speech_translation
      ) {
        continue;
      }
      if (seen.has(instance.modelId)) continue;
      seen.add(instance.modelId);
      options.push(speechModelOption(instance.modelId, model));
    }
    return options;
  }, [modelCatalogById, readyRunnableInstances]);

  const readySpeechModels = useMemo(() => {
    const seen = new Set<string>();
    const options: ChatSpeechModelOption[] = [];
    for (const instance of readyRunnableInstances) {
      const model = modelCatalogById[instance.modelId];
      if (!model?.resolved_capabilities?.supports_speech_synthesis) {
        continue;
      }
      if (seen.has(instance.modelId)) continue;
      seen.add(instance.modelId);
      options.push(speechModelOption(instance.modelId, model));
    }
    return options;
  }, [modelCatalogById, readyRunnableInstances]);

  // A native destination stays explicit if discovery or caller authority is
  // withdrawn. Changing provider requires a new user selection.
  useEffect(() => {
    if (selectionNeedsReview || activeContinuation || selectedModelId?.startsWith('native/') || (selectedModelId?.startsWith('capability/') && !modelCatalogLoaded)) return;
    if (
      readyModels.length > 0
      && (!selectedModelId || !readyModels.some((model) => model.modelId === selectedModelId))
    ) {
      selectModel(readyModels[0].modelId);
    }
  }, [selectedModelId, readyModels, selectModel, modelCatalogLoaded, activeContinuation, selectionNeedsReview]);

  useEffect(() => {
    if (readyTranscriptionModels.length === 0) {
      if (selectedTranscriptionModelId) selectTranscriptionModel(null);
      return;
    }
    if (
      !selectedTranscriptionModelId
      || !readyTranscriptionModels.some((model) => model.modelId === selectedTranscriptionModelId)
    ) {
      selectTranscriptionModel(readyTranscriptionModels[0].modelId);
    }
  }, [readyTranscriptionModels, selectedTranscriptionModelId, selectTranscriptionModel]);

  useEffect(() => {
    if (readySpeechModels.length === 0) {
      if (selectedSpeechModelId) selectSpeechModel(null);
      return;
    }
    if (
      !selectedSpeechModelId
      || !readySpeechModels.some((model) => model.modelId === selectedSpeechModelId)
    ) {
      selectSpeechModel(readySpeechModels[0].modelId);
    }
  }, [readySpeechModels, selectedSpeechModelId, selectSpeechModel]);

  const selectedLabel = useMemo(() => {
    if (!selectedModelId) return undefined;
    const parts = selectedModelId.split('/');
    return parts[parts.length - 1];
  }, [selectedModelId]);

  const selectedSpeechOption = useMemo(
    () => readySpeechModels.find((model) => model.modelId === selectedSpeechModelId) ?? null,
    [readySpeechModels, selectedSpeechModelId],
  );

  useEffect(() => {
    setReferenceAudioFile(null);
    setReferenceAudioText('');
  }, [selectedSpeechModelId, selectedSpeechOption?.supportsReferenceAudio]);

  useEffect(() => {
    setVoiceOptions([]);
    setVoiceCatalogError(null);
    if (!selectedSpeechModelId || !selectedSpeechOption?.supportsVoiceListing) {
      setIsVoiceCatalogLoading(false);
      return;
    }

    const controller = new AbortController();
    setIsVoiceCatalogLoading(true);
    void fetchSpeechVoiceCatalog(selectedSpeechModelId, controller.signal)
      .then((voices) => {
        if (!controller.signal.aborted) setVoiceOptions(voices);
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setVoiceCatalogError(error instanceof Error
          ? error.message
          : t('chat.view.errors.voiceDiscoveryFailed', 'Voice discovery failed.'));
      })
      .finally(() => {
        if (!controller.signal.aborted) setIsVoiceCatalogLoading(false);
      });
    return () => controller.abort();
  }, [selectedSpeechModelId, selectedSpeechOption?.supportsVoiceListing, t]);

  const effectiveSelectedVoice = selectedSpeechOption?.supportsVoiceListing
    && selectedVoice
    && voiceOptions.some((voice) => voice.id === selectedVoice)
    ? selectedVoice
    : null;
  const voiceCatalogReady = !selectedSpeechOption?.supportsVoiceListing
    || voiceOptions.length > 0;

  const selectedImageProfile = selectedModelId ? modelCatalogById[selectedModelId]?.image : null;
  const nativeImageSelected = readyRunnableInstances.some((instance) => instance.modelId === selectedModelId && instance.engine === 'stable_diffusion_cpp');
  const canSendMessages = Boolean(
    !selectionNeedsReview && selectedModelId && readyModels.some((model) => model.modelId === selectedModelId) && (!nativeImageSelected || selectedImageProfile),
  );

  const stopSpeechPlayback = useCallback(() => {
    speechSentenceQueueRef.current?.stop();
    speechSentenceQueueRef.current = null;
    streamingPlaybackRef.current?.stop();
    streamingPlaybackRef.current = null;
    audioPlaybackRef.current?.pause();
    audioPlaybackRef.current = null;
    if (audioObjectUrlRef.current) {
      URL.revokeObjectURL(audioObjectUrlRef.current);
      audioObjectUrlRef.current = null;
    }
    setSpeakingMessageId(null);
    setIsAutoSpeaking(false);
  }, []);

  useEffect(() => {
    if (!autoSpeakAssistant) stopSpeechPlayback();
  }, [autoSpeakAssistant, stopSpeechPlayback]);

  const playSpeechSegment = useCallback(async (
    text: string,
    messageId: string | null,
    signal: AbortSignal,
    voice: string | null,
    responseSession: StreamingSpeechResponseSession | null = null,
  ) => {
    const input = text.trim();
    if (!input || !selectedSpeechModelId) return;
    if (input === SPEECH_PAUSE_MARKER) {
      // Structural break (a horizontal rule): schedule silence on the shared
      // streaming timeline instead of synthesizing text. Encoded-fallback
      // playback has no shared timeline, so the pause is skipped there and
      // the surrounding sentence boundaries still provide separation.
      if (responseSession && !responseSession.useEncodedFallback) {
        await responseSession.playback.appendSilence(SPEECH_PAUSE_SECONDS, signal);
      }
      return;
    }
    if (selectedSpeechOption?.supportsVoiceListing && !voice) {
      throw new Error(t(
        'chat.view.errors.noDiscoveredVoice',
        'No discovered voice is available for this speech model.',
      ));
    }
    const responseFormat = selectedSpeechOption?.defaultResponseFormat ?? 'mp3';
    const useStreamingPcm = Boolean(
      selectedSpeechOption?.supportsStreaming
      && selectedSpeechOption.responseFormats.includes('pcm')
      && canUseStreamingSpeechPlayback()
      && !responseSession?.useEncodedFallback
    );
    const encodedFallbackFormat = responseFormat !== 'pcm'
      ? responseFormat
      : (
          selectedSpeechOption?.responseFormats.includes('mp3')
            ? 'mp3'
            : selectedSpeechOption?.responseFormats.find((format) => format !== 'pcm')
        );
    if (!useStreamingPcm && !encodedFallbackFormat) {
      throw new Error(t(
        'chat.view.errors.pcmStreamingRequired',
        'This speech model requires Web Audio streaming playback in this browser.',
      ));
    }
    const speechRequest = (format: AudioResponseFormat, stream: boolean) => fetch(
      '/v1/audio/speech',
      buildSpeechSynthesisRequest({
        model: selectedSpeechModelId,
        input,
        language: speechLanguage,
        responseFormat: format,
        stream,
        maxTokens: stream ? null : batchSpeechMaxTokens(input),
        seed: DASHBOARD_SPEECH_SEED,
        voice,
        referenceAudio: referenceAudioFile,
        referenceText: referenceAudioText,
        signal,
      }),
    );
    const initialFormat: AudioResponseFormat = useStreamingPcm
      ? 'pcm'
      : encodedFallbackFormat!;
    let response = await speechRequest(initialFormat, useStreamingPcm);
    let streamingResponse = useStreamingPcm;
    if (response.status === 503 && useStreamingPcm && encodedFallbackFormat) {
      if (responseSession) {
        // Once a response-scoped timeline has PCM queued, drain it before
        // changing playback mechanisms so encoded audio cannot overlap it.
        await responseSession.playback.finish();
        responseSession.useEncodedFallback = true;
      }
      response = await speechRequest(encodedFallbackFormat, false);
      streamingResponse = false;
    }
    if (!response.ok) throw new Error(await responseErrorMessage(response));

    setSpeakingMessageId(messageId);
    setIsAutoSpeaking(messageId === null);
    if (streamingResponse) {
      const playback = responseSession?.playback ?? new StreamingSpeechPlayback();
      streamingPlaybackRef.current = playback;
      try {
        if (responseSession) {
          await playback.append(response, signal);
        } else {
          await playback.play(response, signal);
        }
      } finally {
        if (!responseSession && streamingPlaybackRef.current === playback) {
          streamingPlaybackRef.current = null;
        }
      }
      return;
    }

    const audioBlob = await response.blob();
    const objectUrl = URL.createObjectURL(audioBlob);
    const audio = new Audio(objectUrl);
    audioPlaybackRef.current = audio;
    audioObjectUrlRef.current = objectUrl;
    try {
      await new Promise<void>((resolve, reject) => {
        const cleanup = () => signal.removeEventListener('abort', onAbort);
        const onAbort = () => {
          cleanup();
          reject(new DOMException('cancelled', 'AbortError'));
        };
        audio.onended = () => {
          cleanup();
          resolve();
        };
        audio.onerror = () => {
          cleanup();
          reject(new Error(
            t('chat.view.errors.speechPlaybackFailed', 'Speech playback failed.'),
          ));
        };
        signal.addEventListener('abort', onAbort, { once: true });
        void audio.play().catch((error: unknown) => {
          cleanup();
          reject(error);
        });
      });
    } finally {
      audio.pause();
      if (audioPlaybackRef.current === audio) audioPlaybackRef.current = null;
      if (audioObjectUrlRef.current === objectUrl) audioObjectUrlRef.current = null;
      URL.revokeObjectURL(objectUrl);
    }
  }, [
    referenceAudioFile,
    referenceAudioText,
    selectedSpeechModelId,
    selectedSpeechOption,
    speechLanguage,
    t,
  ]);

  const createSpeechSentenceQueue = useCallback((
    messageId: string | null,
    selectVoice: (text: string) => string | null,
  ): SpeechSentenceQueue => {
    const useContinuousStreaming = Boolean(
      selectedSpeechOption?.supportsStreaming
      && selectedSpeechOption.responseFormats.includes('pcm')
      && canUseStreamingSpeechPlayback()
    );
    const responseSession: StreamingSpeechResponseSession | null = useContinuousStreaming
      ? {
          playback: new StreamingSpeechPlayback(),
          useEncodedFallback: false,
        }
      : null;
    if (responseSession) streamingPlaybackRef.current = responseSession.playback;

    const queue = new SpeechSentenceQueue(
      (sentence, signal) => playSpeechSegment(
        sentence,
        messageId,
        signal,
        // The pause sentinel is not prose: keep it away from response-scoped
        // automatic voice selection so its Latin token cannot pin a voice.
        sentence === SPEECH_PAUSE_MARKER ? null : selectVoice(sentence),
        responseSession,
      ),
      (error) => {
        const message = error instanceof Error
          ? error.message
          : t('chat.view.errors.speechSynthesisFailed', 'Speech synthesis failed.');
        setSpeechError(message);
      },
      () => {
        const isCurrentQueue = speechSentenceQueueRef.current === queue;
        if (isCurrentQueue) {
          speechSentenceQueueRef.current = null;
          setSpeakingMessageId(null);
          setIsAutoSpeaking(false);
        }
        if (
          responseSession
          && streamingPlaybackRef.current === responseSession.playback
        ) {
          streamingPlaybackRef.current = null;
        }
      },
      responseSession ? () => responseSession.playback.finish() : undefined,
      responseSession ? () => responseSession.playback.stop() : undefined,
    );
    speechSentenceQueueRef.current = queue;
    setSpeakingMessageId(messageId);
    setIsAutoSpeaking(messageId === null);
    return queue;
  }, [playSpeechSegment, selectedSpeechOption, t]);

  const speakText = useCallback((text: string, messageId: string | null = 'draft') => {
    const input = text.trim();
    if (!input || !selectedSpeechModelId) return;
    setSpeechError(null);
    stopSpeechPlayback();
    const selectVoice = createPinnedSpeechVoiceSelector(
      voiceOptions,
      effectiveSelectedVoice,
      selectedSpeechOption?.defaultVoice ?? null,
    );
    const useSentenceStreaming = Boolean(
      selectedSpeechOption?.supportsStreaming
      && selectedSpeechOption.responseFormats.includes('pcm')
      && canUseStreamingSpeechPlayback()
    );
    let segments = [input];
    if (useSentenceStreaming) {
      const split = splitCompleteSpeechSentences(input);
      segments = [...split.sentences];
      if (split.remainder.trim()) segments.push(split.remainder.trim());
    }
    const queue = createSpeechSentenceQueue(messageId, selectVoice);
    queue.enqueue(segments);
    queue.finish();
  }, [
    createSpeechSentenceQueue,
    effectiveSelectedVoice,
    selectedSpeechModelId,
    selectedSpeechOption?.defaultVoice,
    selectedSpeechOption?.responseFormats,
    selectedSpeechOption?.supportsStreaming,
    stopSpeechPlayback,
    voiceOptions,
  ]);
  // Stable across streamed UI commits, so the memoized message history is not
  // re-rendered every time the live reply grows.
  const speakMessage = useCallback((messageId: string, content: string) => {
    void speakText(content, messageId);
  }, [speakText]);

  const transcribeAudio = useCallback(async (audio: Blob): Promise<string> => {
    if (!selectedTranscriptionModelId) {
      throw new Error(t('chat.view.errors.noTranscriptionModel', 'No transcription model is ready.'));
    }

    setSpeechError(null);
    const formData = new FormData();
    const extension = audio.type.includes('mp4')
      ? 'mp4'
      : audio.type.includes('ogg')
        ? 'ogg'
        : 'webm';
    formData.append('file', audio, `recording.${extension}`);
    formData.append('model', selectedTranscriptionModelId);
    formData.append('response_format', 'json');

    const response = await fetch('/v1/audio/transcriptions', {
      method: 'POST',
      body: formData,
    });
    if (!response.ok) {
      throw new Error(await responseErrorMessage(response));
    }
    const body = await response.json() as { text?: unknown };
    return typeof body.text === 'string' ? body.text : '';
  }, [selectedTranscriptionModelId, t]);

  useEffect(() => stopSpeechPlayback, [stopSpeechPlayback]);

  // `regenerating` answers an existing question again: it is reused with its
  // attachments, and nothing changes until the whole request can be rebuilt.
  const handleSend = useCallback(async (text: string, files: ChatUploadedFile[], regenerating?: ChatMessage) => {
    if (!selectedModelId || !canSendMessages || isLoading) throw new Error('The conversation is not ready to send. Your draft was retained.');
    setSpeechError(null);
    stopSpeechPlayback();
    // Async conversion and streaming may outlive the selected model or this view.
    // Pin both messages to their origin; deleted conversations stay deleted.
    const conversationId = store.getState().chat.activeConversationId;
    if (!conversationId) throw new Error('Choose or start a conversation before sending. Your draft was retained.');

    // Convert image files to base64 data URLs for the API and message history
    const imageAttachments: { dataUrl: string; file: ChatUploadedFile }[] = [];
    for (const f of files) {
      if (f.type.startsWith('image/') && (f.file || f.preview)) {
        const dataUrl = await readUploadedImageAsDataUrl(f);
        imageAttachments.push({ dataUrl, file: f });
      }
    }

    const documentAttachments = files.filter(file => !file.type.startsWith('image/')).map(file => ({
      id: file.id, name: file.name, type: file.type, size: file.size, documentId: file.documentId,
    }));
    const attachments = [...imageAttachments.map(({ dataUrl, file: f }) => ({
      id: f.id, name: f.name, type: f.type, size: f.size, preview: dataUrl,
    })), ...documentAttachments];
    const imageUrls = regenerating
      ? (regenerating.attachments ?? []).flatMap(({ type, preview }) => type.startsWith('image/') && preview ? [preview] : [])
      : imageAttachments.map(({ dataUrl }) => dataUrl);
    const requestMessages = async (history: ChatMessage[], ordinaryHistory: boolean) => buildApiMessages(await hydrateChatDocuments(history), {
      text: modelCatalogById[selectedModelId]?.inference_capability?.features?.includes('text_file_input') ?? false,
      pdf: modelCatalogById[selectedModelId]?.inference_capability?.features?.includes('pdf_input') ?? false,
    }, { preserveReasoning: preservesReasoning, ordinaryHistory });
    const userMsg: ChatMessage = {
      id: uuidv4(),
      role: 'user',
      content: text,
      timestamp: Date.now(),
      attachments: attachments.length ? attachments : undefined,
    };

    const releaseConversation = await acquireChatConversation(conversationId);
    try {
    await synchronizeChatPersistence();
    const currentChat = store.getState().chat;
    if (currentChat.selectionNeedsReview || currentChat.activeConversationId !== conversationId || currentChat.selectedModelId !== selectedModelId || currentChat.conversations[conversationId]?.modelId !== selectedModelId) {
      throw new Error('The conversation changed while preparing attachments. Your draft was retained.');
    }
    const retainedContinuation = currentChat.conversations[conversationId]?.continuation;
    if (retainedContinuation && !navigator.locks) throw new Error('Protected continuation requires HTTPS or localhost. Use full history instead to continue ordinary chat. Your draft was retained.');
    if (retainedContinuation && retainedContinuation.phase !== 'ready') throw new Error('Recover this conversation’s receipt or explicitly use full history before sending. Your draft was retained.');
    if (retainedContinuation && !modelCatalogById[selectedModelId]?.inference_capability?.continuation) throw new Error('This destination no longer advertises continuation. Use the continuity controls to recover or start a new context. Your draft was retained.');
    if (regenerating) {
      const history = currentChat.conversations[conversationId].messages;
      const questionIndex = history.findLastIndex(message => message.role === 'user');
      const question = history[questionIndex];
      const changed = () => new Error(t('chat.view.errors.regenerateChanged', 'The conversation changed. Review it, then regenerate again.'));
      if (question !== regenerating) throw changed();
      if (question.attachments?.some(attachment => attachment.type.startsWith('image/') ? !attachment.preview?.startsWith('data:') : !attachment.documentId)) {
        throw new Error(t('chat.view.errors.regenerateAttachments', 'The files sent with this question are no longer available, so it cannot be answered again. Send it again with the files attached.'));
      }
      const kept = await requestMessages(history.slice(0, questionIndex + 1), !retainedContinuation);
      if (retainedContinuation) {
        // Removing a reply its receipt covers would make the history unverifiable.
        await verifyContinuationHistory(retainedContinuation, kept).catch(() => {
          throw new Error(t('chat.view.errors.regenerateProtected', 'This reply is protected by conversation continuity. To regenerate it, first choose “Use full history instead”.'));
        });
      }
      const latest = store.getState().chat;
      if (latest.activeConversationId !== conversationId || latest.conversations[conversationId]?.messages !== history) throw changed();
      dispatch(chatActions.removeLastAssistantMessages());
    } else {
      if (documentAttachments.length || retainedContinuation) await persistDocumentMessage(currentChat, conversationId, userMsg);
      dispatch(chatActions.appendConversationMessage({ conversationId, message: userMsg }));
    }
    } catch (error) { await releaseConversation(); throw error; }
    setIsLoading(true);
    setStreamingContent('');
    setStreamingThinking(null);
    setTtftMs(null);
    setTps(null);

    // Acknowledge submission after durable preparation, independently of the
    // long-running inference, so the composer can safely clear this draft.
    void (async () => {
    try {
    if (selectedImageProfile) {
      const controller = new AbortController();
      abortRef.current = controller;
      try {
        const generatedImages = await requestDashboardImages(
          selectedModelId, text, imageParams, selectedImageProfile,
          imageUrls, controller.signal,
        );
        if (controller.signal.aborted) return;
        dispatch(chatActions.appendConversationMessage({ conversationId, message: {
          id: uuidv4(), role: 'assistant', content: '', generatedImages, timestamp: Date.now(),
        } }));
      } catch (error: unknown) {
        if (!controller.signal.aborted) {
          dispatch(chatActions.appendConversationMessage({ conversationId, message: {
            id: uuidv4(), role: 'assistant', content: '', timestamp: Date.now(),
            errorMessage: error instanceof Error ? error.message : t('chat.view.errors.imageFailed', 'Image generation failed.'),
          } }));
        }
      } finally {
        if (abortRef.current === controller) {
          setStreamingContent(null);
          abortRef.current = null;
        }
      }
      return;
    }

    // Read messages from store (includes the user message we just added)
    const chatState = store.getState().chat;
    const activeConvo = chatState.conversations[conversationId];
    if (!activeConvo) {
      setIsLoading(false);
      setStreamingContent(null);
      return;
    }
    const allMessages = activeConvo.messages;
    let continuation = activeConvo.continuation;
    const continuationDestination = modelCatalogById[selectedModelId]?.inference_capability?.continuation?.target;
    const continuationMessages: ApiMessagePayload[] = [];
    const continuationAssistantId = uuidv4();
    let continuationRound: { content: string; summary: string; tools: StreamToolCall[] } | undefined;

    const controller = new AbortController();
    abortRef.current = controller;
    activeCommandIdRef.current = null;
    let stallTimer: number | null = null;
    let requestTimedOut = false;
    let lastStallTimeoutMs = INITIAL_STREAM_STALL_TIMEOUT_MS;

    const resetStallTimer = () => {
      if (stallTimer !== null) {
        window.clearTimeout(stallTimer);
      }
      lastStallTimeoutMs = firstTokenTime === null
        ? INITIAL_STREAM_STALL_TIMEOUT_MS
        : ACTIVE_STREAM_STALL_TIMEOUT_MS;
      stallTimer = window.setTimeout(() => {
        requestTimedOut = true;
        controller.abort();
      }, lastStallTimeoutMs);
    };

    const startTime = performance.now();
    let firstTokenTime: number | null = null;
    let tokenCount = 0;
    let finalRawContent = '';
    let fullThinking = '';
    // The current round's output outlives the loop, so an interruption keeps it.
    let iterationRawContent = '';
    let iterationThinking = '';
    let turnError: string | undefined;
    let interrupted = false;
    let lastTps: number | undefined;
    let finalFinishReason: string | null = null;
    let toolLoopLimitHit = false;
    let speechTail = '';
    let speechVisibleContent = '';
    const selectResponseVoice = createPinnedSpeechVoiceSelector(
      voiceOptions,
      effectiveSelectedVoice,
      selectedSpeechOption?.defaultVoice ?? null,
    );
    const sentenceQueue = (
      autoSpeakAssistant
      && selectedSpeechModelId
      && voiceCatalogReady
      && selectedSpeechOption?.supportsStreaming
      && selectedSpeechOption.responseFormats.includes('pcm')
      && canUseStreamingSpeechPlayback()
    )
      ? (() => {
          return createSpeechSentenceQueue(null, selectResponseVoice);
        })()
      : null;
    speechSentenceQueueRef.current = sentenceQueue;
    // Code narration (#769): short spoken interjections while a fenced code
    // block streams. Live generation only (replays never build a narrator),
    // and fillers fire only when the voice has run out of things to say.
    const codeNarrator = sentenceQueue && narrateCodeBlocks
      ? new CodeNarrator({
          openers: [
            t('chat.narration.opener1', "Let's write this out."),
            t('chat.narration.opener2', 'Time for some code.'),
            t('chat.narration.opener3', 'Writing it up now.'),
          ],
          fillers: [
            t('chat.narration.filler1', 'Okay, next part.'),
            t('chat.narration.filler2', 'Very good, now this.'),
            t('chat.narration.filler3', 'Still writing.'),
            t('chat.narration.filler4', 'Almost there.'),
            t('chat.narration.filler5', 'And a little more.'),
          ],
          closers: [
            t('chat.narration.closer1', 'Done!'),
            t('chat.narration.closer2', 'And that does it.'),
          ],
        })
      : null;
    const fenceProbe = codeNarrator ? new FenceProbe() : null;
    // Two-phase narration around each delta's enqueue: a finished block's
    // closer settles BEFORE the prose that follows it, while an opener for
    // a fence the delta introduces plays AFTER the introductory sentence.
    // Only sentences that will actually be spoken count as prose (completed
    // fences and rules produce no speech and must not defeat the debounce).
    const narrateAround = (sentences: readonly string[]) => {
      if (!codeNarrator || !sentenceQueue || !fenceProbe) {
        sentenceQueue?.enqueue(sentences);
        return;
      }
      const proseFollowing = sentences.some(
        (sentence) => speechTextFromMarkdown(sentence).length > 0,
      );
      const closer = codeNarrator.settlePendingClose({
        fenceNowOpen: fenceProbe.isOpen(),
        proseFollowing,
      });
      if (closer) sentenceQueue.enqueue([closer]);
      sentenceQueue.enqueue(sentences);
      const utterance = codeNarrator.observe({
        fenceOpen: fenceProbe.isOpen(),
        queueStarved: sentenceQueue.isStarved(),
        bufferedSeconds: streamingPlaybackRef.current?.bufferedSeconds() ?? 0,
      });
      if (utterance) sentenceQueue.enqueue([utterance]);
    };

    try {
      if (continuation && !continuationDestination) throw new Error('The selected destination no longer advertises continuation. Explicitly choose a new context; no request was sent.');
      const apiMessages = await requestMessages(allMessages, !continuation);
      const requestTools = selectedBuiltinTools.length > 0
        ? builtinToolDefinitions(selectedBuiltinTools)
        : undefined;

      for (let toolRound = 0; toolRound < MAX_TOOL_ROUNDS; toolRound++) {
        // Cancellation during a client tool leaves the previous committed
        // receipt recoverable; never publish a nonce for an aborted dispatch.
        controller.signal.throwIfAborted();
        resetStallTimer();
        speechVisibleContent = '';
        speechTail = '';
        const roundSpeechSentences: string[] = [];

        iterationRawContent = '';
        iterationThinking = '';
        let publicSummary = '';
        const iterationToolCalls: StreamToolCall[] = [];
        continuationRound = continuation ? { content: '', summary: '', tools: iterationToolCalls } : undefined;
        let receivedReceipt: unknown;
        let receivedDone = false;
        let receivedFinish: string | null = null;

        const requestBody = JSON.stringify({
          model: selectedModelId, messages: apiMessages, stream: true,
          ...(requestTools ? { tools: requestTools } : {}),
          ...(supportsThinking ? { enable_thinking: thinkingEnabled } : {}),
          // Only a model with its own effort scale gets an explicit level, and
          // only while it thinks: a level sent with thinking off is refused by
          // such a model's template.
          ...(thinkingActive && reasoningEffort ? { reasoning_effort: reasoningEffort } : {}),
        });
        if ((selectedModelId.startsWith('capability/') || selectedModelId.startsWith('native/')) && new TextEncoder().encode(requestBody).byteLength > MAX_CHAT_REQUEST_BYTES) {
          throw new Error('The conversation exceeds the 16 MiB chat transport limit. Remove older attachments or start a new conversation.');
        }
        let continuationHeader: string | undefined;
        if (continuation && continuationDestination) {
          const submittedContinuation = continuation;
          await verifyContinuationHistory(continuation, apiMessages);
          controller.signal.throwIfAborted();
          const prepared = await prepareContinuationRequest(continuation, continuationDestination, requestBody);
          controller.signal.throwIfAborted();
          const priorAssistant = store.getState().chat.conversations[conversationId]?.messages.find(message => message.id === continuationAssistantId);
          if (continuationMessages.length && !priorAssistant) throw new Error('The committed assistant history is no longer available.');
          const pendingMessage = priorAssistant ? { ...priorAssistant, continuationMessages: [...continuationMessages] } : undefined;
          // Client tool results must survive reload before their following model
          // request can begin. They join the same durable pending-attempt write.
          await persistChatContinuation(store.getState().chat, conversationId, prepared.pending, pendingMessage);
          if (pendingMessage) dispatch(chatActions.saveContinuationMessage({ conversationId, continuation: prepared.pending, message: pendingMessage }));
          else dispatch(chatActions.setConversationContinuation({ conversationId, continuation: prepared.pending }));
          continuation = prepared.pending;
          continuationHeader = prepared.header;
          if (controller.signal.aborted) {
            // No HTTP invocation has begun. Restore the preceding submitted
            // attempt rather than strand recovery on a nonce the provider
            // cannot know. Failed restoration keeps the durable pending fence.
            await persistChatContinuation(store.getState().chat, conversationId, submittedContinuation, pendingMessage);
            if (pendingMessage) dispatch(chatActions.saveContinuationMessage({ conversationId, continuation: submittedContinuation, message: pendingMessage }));
            else dispatch(chatActions.setConversationContinuation({ conversationId, continuation: submittedContinuation }));
            continuation = submittedContinuation;
          }
        }
        controller.signal.throwIfAborted();
        const res = await operatorSession.fetch('/v1/chat/completions', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Skulk-Dashboard': 'pairing-v1', ...(continuationHeader ? { 'Skulk-Continuation-Proof': continuationHeader } : {}) },
          body: requestBody,
          signal: controller.signal,
        });

        if (!res.ok) throw new Error(await responseErrorMessage(res));

        const reader = res.body?.getReader();
        const decoder = new TextDecoder();

        if (!reader) throw new Error('No response body');

        let buffer = '';
        let uiFlushTimer: number | null = null;
        let lastUiFlushAt = 0;
        let uiContentDirty = false;
        let uiThinkingDirty = false;
        let uiTpsDirty = false;

        const flushStreamingUi = () => {
          if (uiFlushTimer !== null) {
            window.clearTimeout(uiFlushTimer);
            uiFlushTimer = null;
          }
          lastUiFlushAt = performance.now();
          if (uiContentDirty) {
            uiContentDirty = false;
            const separated = splitReasoningDecoratedContent(iterationRawContent);
            if (separated.thinking) {
              iterationThinking = mergeThinkingContent(iterationThinking, separated.thinking);
              uiThinkingDirty = true;
            }
            setStreamingContent(separated.content || null);
          }
          if (uiThinkingDirty) {
            uiThinkingDirty = false;
            const combinedThinking = mergeThinkingContent(fullThinking, iterationThinking);
            setStreamingThinking(combinedThinking || null);
          }
          if (uiTpsDirty) {
            uiTpsDirty = false;
            if (lastTps !== undefined) {
              setTps(lastTps);
            }
          }
        };

        const scheduleStreamingUiFlush = (immediate = false) => {
          const elapsedSinceFlush = performance.now() - lastUiFlushAt;
          if (immediate || lastUiFlushAt === 0 || elapsedSinceFlush >= STREAM_UI_FLUSH_INTERVAL_MS) {
            flushStreamingUi();
            return;
          }
          if (uiFlushTimer === null) {
            uiFlushTimer = window.setTimeout(
              flushStreamingUi,
              Math.max(1, STREAM_UI_FLUSH_INTERVAL_MS - elapsedSinceFlush),
            );
          }
        };

        try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          resetStallTimer();
          buffer += decoder.decode(value, { stream: true });

          const lines = buffer.split('\n');
          buffer = lines.pop() ?? '';
          let sawFirstTokenThisRead = false;

          for (const line of lines) {
            const trimmed = line.trim();
            if (trimmed.startsWith(': command_id ')) {
              activeCommandIdRef.current = trimmed.slice(': command_id '.length).trim();
              continue;
            }
            if (!trimmed || trimmed.startsWith(':')) continue;
            if (!trimmed.startsWith('data: ')) continue;
            const data = trimmed.slice(6);
            if (data === '[DONE]') { receivedDone = true; continue; }

            try {
              const parsed = JSON.parse(data) as {
                id?: string;
                error?: { message?: string; code?: string };
                skulk_continuation?: unknown;
                choices?: Array<{
                  finish_reason?: string | null;
                  delta?: {
                    content?: string;
                    reasoning_content?: string;
                    tool_calls?: StreamToolCall[];
                  };
                }>;
              };
              if (parsed.error) throw new Error(parsed.error.message ?? 'Capability inference failed.');
              if (parsed.skulk_continuation !== undefined) {
                if (receivedReceipt !== undefined) throw new Error('Duplicate continuation receipt.');
                receivedReceipt = parsed.skulk_continuation;
              }
              const finish = parsed.choices?.[0]?.finish_reason;
              if (finish) receivedFinish = finish;
              if (parsed.id) {
                activeCommandIdRef.current = parsed.id;
              }
              const delta = parsed.choices?.[0]?.delta;
              const hasToken = delta?.content || delta?.reasoning_content;

              if (hasToken && firstTokenTime === null) {
                firstTokenTime = performance.now();
                setTtftMs(firstTokenTime - startTime);
                sawFirstTokenThisRead = true;
              }

              if (delta?.reasoning_content) {
                publicSummary += delta.reasoning_content;
                iterationThinking += delta.reasoning_content;
                uiThinkingDirty = true;
              }

              if (delta?.content) {
                iterationRawContent += delta.content;
                uiContentDirty = true;
                if (sentenceQueue) {
                  const separated = splitReasoningDecoratedContent(iterationRawContent);
                  if (separated.content.startsWith(speechVisibleContent)) {
                    const visibleDelta = separated.content.slice(speechVisibleContent.length);
                    speechVisibleContent = separated.content;
                    const split = splitCompleteSpeechSentences(speechTail + visibleDelta);
                    speechTail = split.remainder;
                    if (requestTools) {
                      roundSpeechSentences.push(...split.sentences);
                    } else {
                      fenceProbe?.feed(visibleDelta);
                      narrateAround(split.sentences);
                    }
                  } else {
                    const split = resyncVisibleSpeech(
                      speechVisibleContent,
                      speechTail,
                      separated.content,
                    );
                    speechVisibleContent = separated.content;
                    speechTail = split.remainder;
                    if (requestTools) {
                      roundSpeechSentences.push(...split.sentences);
                    } else {
                      fenceProbe?.reset();
                      fenceProbe?.feed(separated.content);
                      narrateAround(split.sentences);
                    }
                  }
                }
              }

              if (delta?.tool_calls?.length) {
                mergeToolCallDeltas(iterationToolCalls, delta.tool_calls);
              }
              if (continuationRound) {
                continuationRound.content = iterationRawContent;
                continuationRound.summary = publicSummary;
              }

              if (hasToken) {
                tokenCount++;
                if (firstTokenTime !== null && tokenCount > 1) {
                  const elapsed = (performance.now() - firstTokenTime) / 1000;
                  if (elapsed > 0) {
                    lastTps = tokenCount / elapsed;
                    uiTpsDirty = true;
                  }
                }
              }
            } catch (error) {
              if (!(error instanceof SyntaxError)) throw error;
            }
          }

          if (uiContentDirty || uiThinkingDirty || uiTpsDirty) {
            scheduleStreamingUiFlush(sawFirstTokenThisRead);
          }
        }
        } finally {
          flushStreamingUi();
        }

        let publicAssistant: ApiMessagePayload | undefined;
        if (continuation) {
          iterationToolCalls.sort((left, right) => (left.index ?? 0) - (right.index ?? 0));
          if (!receivedDone || !['stop', 'tool_calls'].includes(receivedFinish ?? '') || receivedReceipt === undefined) throw new Error('Continuation delivery did not complete. Recover the receipt before continuing; no request will be replayed.');
          const tools = iterationToolCalls.map(call => {
            if (!call.id || !call.function?.name || call.type !== 'function') throw new Error('Invalid committed function call.');
            return { id: call.id, type: 'function', function: { name: call.function.name, arguments: call.function.arguments ?? '' } };
          });
          publicAssistant = { role: 'assistant', content: iterationRawContent || null,
            ...(publicSummary ? { reasoning_content: publicSummary } : {}), ...(tools.length ? { tool_calls: tools } : {}),
          };
          const receipt = readContinuationReceipt(receivedReceipt, continuation);
          const history = await publicHistoryFingerprint([...apiMessages, publicAssistant]);
          if (history.count !== receipt.history.count || history.sha256 !== receipt.history.sha256) throw new Error('The committed public response does not match its receipt. Continuation is uncertain.');
          const committed = { ...continuation, phase: 'ready' as const, receipt };
          const committedMessage: ChatMessage = { id: continuationAssistantId, role: 'assistant',
            content: splitReasoningDecoratedContent(iterationRawContent).content.trim(),
            thinkingContent: mergeThinkingContent(fullThinking, iterationThinking) || undefined,
            timestamp: Date.now(), continuationMessages: [...continuationMessages, publicAssistant],
          };
          // Never acknowledge a receipt independently of its public history.
          // The next tool round may outlive this page or fail local storage.
          await persistChatContinuation(store.getState().chat, conversationId, committed, committedMessage);
          continuation = committed;
          dispatch(chatActions.saveContinuationMessage({ conversationId, continuation, message: committedMessage }));
          continuationMessages.push(publicAssistant);
          continuationRound = undefined;
          setStreamingContent(null);
          setStreamingThinking(null);
        }

        const separatedContent = splitReasoningDecoratedContent(iterationRawContent);
        if (separatedContent.thinking) {
          iterationThinking = mergeThinkingContent(iterationThinking, separatedContent.thinking);
        }

        if (iterationToolCalls.length === 0) {
          if (sentenceQueue && requestTools) {
            sentenceQueue.enqueue(roundSpeechSentences);
          }
          fullThinking = mergeThinkingContent(fullThinking, iterationThinking);
          finalRawContent = separatedContent.content;
          finalFinishReason = receivedFinish;
          break;
        }

        fullThinking = mergeThinkingContent(fullThinking, iterationThinking);

        if (publicAssistant) apiMessages.push(publicAssistant);
        // A model that keeps its reasoning must see what it thought before it
        // called the tools, on the first assistant message of this round.
        let roundReasoning = preservesReasoning ? iterationThinking : '';
        for (const toolCall of iterationToolCalls) {
          const toolName = toolCall.function?.name ?? 'unknown';
          const toolCallId = toolCall.id || uuidv4();
          let toolOutput: string;

          try {
            toolOutput = await executeBuiltinToolCall(toolCall);
          } catch (error) {
            const message = error instanceof Error
              ? error.message
              : t('chat.view.errors.toolExecutionFailed', 'Tool execution failed.');
            toolOutput = JSON.stringify({ error: message });
          }

          if (!publicAssistant) apiMessages.push({
            role: 'assistant',
            content: '',
            ...(roundReasoning ? { reasoning_content: roundReasoning } : {}),
            tool_calls: [{
              id: toolCallId,
              type: toolCall.type ?? 'function',
              function: {
                name: toolName,
                arguments: toolCall.function?.arguments ?? '{}',
              },
            }],
          });
          roundReasoning = '';
          const toolResult: ApiMessagePayload = {
            role: 'tool',
            tool_call_id: toolCallId,
            content: toolOutput,
          };
          apiMessages.push(toolResult);
          if (continuation) continuationMessages.push(toolResult);
        }

        setStreamingContent(null);
        if (toolRound === MAX_TOOL_ROUNDS - 1) {
          toolLoopLimitHit = true;
          // Protected conversations already saved this round with its receipt.
          if (!continuation) finalRawContent = separatedContent.content;
        }
      }

      if (toolLoopLimitHit) {
        controller.signal.throwIfAborted();
        turnError = t(
          'chat.view.errors.toolLoopLimit',
          'Error: web search tool loop exceeded the safety limit.',
        );
      }
    } catch (err) {
      let retainedContinuationOutput = false;
      if (continuation?.phase === 'pending') {
        if (continuationRound && (continuationRound.content || continuationRound.summary || continuationRound.tools.length)) {
          // Received output is evidence, even when its terminal was lost. Keep
          // partial tool data without executing it; recovery must match the
          // provider's committed fingerprint before another request is allowed.
          const tools = [...continuationRound.tools]
            .sort((left, right) => (left.index ?? 0) - (right.index ?? 0))
            .map(({ index: _index, ...call }) => call);
          continuationMessages.push({ role: 'assistant', content: continuationRound.content || null,
            ...(continuationRound.summary ? { reasoning_content: continuationRound.summary } : {}),
            ...(tools.length ? { tool_calls: tools } : {}),
          });
          finalRawContent = continuationRound.content;
          fullThinking = mergeThinkingContent(fullThinking, continuationRound.summary);
          retainedContinuationOutput = true;
        }
        continuation = { ...continuation, phase: 'uncertain' };
        // The pending attempt was acknowledged before dispatch. If this update
        // cannot be persisted, the older pending state also refuses replay.
        try { await persistChatContinuation(store.getState().chat, conversationId, continuation); } catch { /* Pending remains durable. */ }
        dispatch(chatActions.setConversationContinuation({ conversationId, continuation }));
      }
      // A rejected provider event or tool delta ends our ownership of the
      // response even when the server is still producing output.
      controller.abort();
      sentenceQueue?.stop();
      if (speechSentenceQueueRef.current === sentenceQueue) {
        speechSentenceQueueRef.current = null;
      }
      setIsAutoSpeaking(false);
      interrupted = !retainedContinuationOutput;
      if (!continuation) {
        // Text and thinking only: a tool call that never finished is not output.
        finalRawContent = iterationRawContent;
        fullThinking = mergeThinkingContent(fullThinking, iterationThinking);
      }
      if (!retainedContinuationOutput && (err as Error).name === 'AbortError') {
        // User cancelled
        if (requestTimedOut) {
          turnError = t(
            'chat.view.errors.generationStalled',
            'Error: generation stalled for more than {seconds} seconds.',
            { seconds: Math.round(lastStallTimeoutMs / 1000) },
          );
        }
      } else if (!retainedContinuationOutput) {
        turnError = t(
          'chat.view.errors.generic',
          'Error: {message}',
          { message: (err as Error).message },
        );
      }
    } finally {
      if (stallTimer !== null) {
        window.clearTimeout(stallTimer);
      }
    }

    // Finalize assistant message
    const separatedContent = splitReasoningDecoratedContent(finalRawContent);
    if (separatedContent.thinking) {
      fullThinking = mergeThinkingContent(fullThinking, separatedContent.thinking);
    }
    const finalAssistantContent = separatedContent.content.trim();

    if (finalAssistantContent || fullThinking || continuationMessages.length || turnError) {
      const assistantMsg: ChatMessage = {
        id: continuation ? continuationAssistantId : uuidv4(),
        role: 'assistant',
        content: finalAssistantContent,
        timestamp: Date.now(),
        ttftMs: firstTokenTime ? firstTokenTime - startTime : undefined,
        tps: lastTps,
        ...(finalFinishReason === 'length' ? { finishReason: 'length' } : {}),
        thinkingContent: fullThinking || undefined,
        ...(turnError ? { errorMessage: turnError } : {}),
        ...(continuationMessages.length ? { continuationMessages } : {}),
      };

      if (continuation) {
        // Verified rounds are already durable. Also retain interrupted output
        // when space permits; a failed write keeps the earlier recovery fence.
        try { await persistChatContinuation(store.getState().chat, conversationId, continuation, assistantMsg); } catch { /* Earlier acknowledged state remains durable. */ }
        dispatch(chatActions.saveContinuationMessage({ conversationId, continuation, message: assistantMsg }));
      } else dispatch(chatActions.appendConversationMessage({ conversationId, message: assistantMsg }));
      if (sentenceQueue) {
        // Settle any pending code closer ahead of the trailing prose so the
        // acknowledgement precedes the final explanation.
        if (codeNarrator && speechTail.trim()) {
          const closer = codeNarrator.settlePendingClose({
            fenceNowOpen: fenceProbe?.isOpen() ?? false,
            proseFollowing: speechTextFromMarkdown(speechTail).length > 0,
          });
          if (closer) sentenceQueue.enqueue([closer]);
        }
        if (speechTail.trim()) sentenceQueue.enqueue([speechTail.trim()]);
        speechTail = '';
      } else if (autoSpeakAssistant && selectedSpeechModelId && finalAssistantContent && !interrupted) {
        void speakText(finalAssistantContent, assistantMsg.id);
      }
    }
    if (codeNarrator && sentenceQueue) {
      const closer = codeNarrator.finish();
      if (closer) sentenceQueue.enqueue([closer]);
    }
    sentenceQueue?.finish();
    setStreamingContent(null);
    setStreamingThinking(null);
    abortRef.current = null;
    activeCommandIdRef.current = null;
    } finally {
      await flushChatStorage().catch(() => {});
      await releaseConversation();
      setIsLoading(false);
    }
    })().catch(error => {
      setIsLoading(false); setStreamingContent(null);
      setSpeechError(error instanceof Error ? error.message : 'Conversation storage is unavailable.');
    });
  }, [
    dispatch,
    imageParams,
    selectedImageProfile,
    modelCatalogById,
    autoSpeakAssistant,
    canSendMessages,
    createSpeechSentenceQueue,
    effectiveSelectedVoice,
    isLoading,
    selectedBuiltinTools,
    selectedModelId,
    selectedSpeechModelId,
    selectedSpeechOption,
    speakText,
    stopSpeechPlayback,
    supportsThinking,
    thinkingEnabled,
    thinkingActive,
    reasoningEffort,
    preservesReasoning,
    t,
    voiceCatalogReady,
    voiceOptions,
  ]);

  const handleCancel = useCallback(async () => {
    const commandId = activeCommandIdRef.current;
    activeCommandIdRef.current = null;

    abortRef.current?.abort();
    stopSpeechPlayback();

    if (!commandId) return;

    try {
      await fetch(`/v1/cancel/${encodeURIComponent(commandId)}`, {
        method: 'POST',
      });
    } catch {
      // The UI should still stop immediately even if the cancel request races with teardown.
    }
  }, [stopSpeechPlayback]);

  const handleDelete = useCallback((id: string) => {
    deleteMessageAction(id);
  }, [deleteMessageAction]);

  const handleEdit = useCallback((id: string, content: string) => {
    editMessageAction(id, content);
  }, [editMessageAction]);

  // Regenerate and Continue read the latest send through a ref, so they stay
  // stable (and the memoized history with them) while sending state changes.
  const handleSendRef = useRef(handleSend);
  useLayoutEffect(() => { handleSendRef.current = handleSend; }, [handleSend]);
  const handleRegenerate = useCallback(() => {
    const { activeConversationId: id, conversations } = store.getState().chat;
    const question = id ? conversations[id]?.messages.findLast((message) => message.role === 'user') : undefined;
    if (!question) return;
    void handleSendRef.current(question.content, [], question).catch(error => setSpeechError(error instanceof Error ? error.message : 'Conversation submission was refused.'));
  }, [store]);

  // Thinking expansion state — persisted per conversation in session store
  const expandedThinkingMap = useAppSelector((s) => s.ui.expandedThinking);
  const setExpandedThinking = useCallback((conversationId: string, messageIds: string[]) =>
    dispatch(uiActions.setExpandedThinking({ conversationId, messageIds })), [dispatch]);
  const expandedThinkingIds = useMemo(
    () => new Set(activeConversationId ? expandedThinkingMap[activeConversationId] ?? [] : []),
    [expandedThinkingMap, activeConversationId],
  );
  const handleToggleThinking = useCallback((messageId: string) => {
    if (!activeConversationId) return;
    const current = expandedThinkingMap[activeConversationId] ?? [];
    const next = current.includes(messageId)
      ? current.filter((id) => id !== messageId)
      : [...current, messageId];
    setExpandedThinking(activeConversationId, next);
  }, [activeConversationId, expandedThinkingMap, setExpandedThinking]);

  const handleContinue = useCallback(() => {
    void handleSendRef.current('Continue from where you left off.', []).catch((error) => {
      setSpeechError(error instanceof Error ? error.message : 'Conversation submission was refused.');
    });
  }, []);

  const handleRealtimeTranscript = useCallback((text: string, final: boolean) => {
    if (!final || !autoSubmitVoice || !canSendMessages || !text.trim()) return;
    void handleSend(text.trim(), []).catch(error => setSpeechError(error instanceof Error ? error.message : 'Conversation submission was refused.'));
  }, [autoSubmitVoice, canSendMessages, handleSend]);

  if (!selectionNeedsReview && !activeContinuation && messages.length === 0 && !stewardStatus?.enabled && readyModels.length === 0 && readyTranscriptionModels.length === 0 && readySpeechModels.length === 0) {
    return (
      <NoModels>
        <span>
          {t(
            'chat.view.noReadyModels',
            'No models are ready. Launch a model from the Model Store to start chatting.',
          )}
        </span>
        <ChatRetainedEdits disabled={false} />
      </NoModels>
    );
  }

  const modelSelector = (readyModels.length > 1 || stewardStatus?.enabled || selectedModelId?.startsWith('native/') || modelCatalogById[selectedModelId ?? '']?.inference_capability) ? (
    <ReadyModelSelect value={selectedModelId} onChange={selectModel} fabricEnabled={stewardStatus?.enabled === true} models={readyModels} />
  ) : undefined;

  return (
    <Container className={className}>
      <MessagesScroll ref={scrollRef} onScroll={handleScroll}>
        <ChatMessages
          messages={messages}
          streamingContent={streamingContent}
          streamingThinking={streamingThinking}
          isLoading={isLoading}
          onDelete={handleDelete}
          onEdit={handleEdit}
          onRegenerate={handleRegenerate}
          onContinue={handleContinue}
          isSpeechPlaybackAvailable={readySpeechModels.length > 0}
          speakingMessageId={speakingMessageId}
          onSpeakMessage={speakMessage}
          onStopSpeaking={stopSpeechPlayback}
          expandedThinkingIds={expandedThinkingIds}
          onToggleThinking={handleToggleThinking}
        />
      </MessagesScroll>
      <InputArea>
        {persistenceError && <p role="alert">{persistenceError}</p>}
        <ChatRetainedEdits disabled={isLoading} />
        {selectionNeedsReview && <>
          <p role="alert">{t('chat.selection.changedElsewhere', 'This conversation was removed or changed to another model in another tab. Choose a conversation or explicitly start a new one. Your draft was retained.')}</p>
          <Button size="sm" disabled={!selectedModelId || !readyModels.some(model => model.modelId === selectedModelId)} onClick={() => { if (selectedModelId) dispatch(chatActions.newConversation(selectedModelId)); }}>{t('chat.selection.newConversation', 'Start a new conversation')}</Button>
        </>}
        {conversationBusyElsewhere && <p role="status">{t('chat.continuation.otherTab', 'This conversation is active in another tab. Its saved history will refresh when that turn finishes.')}</p>}
        {activeConversationId && (modelCatalogById[selectedModelId ?? '']?.inference_capability?.continuation || activeContinuation) && <ChatContinuationControls
          key={activeConversationId}
          conversationId={activeConversationId}
          target={modelCatalogById[selectedModelId ?? '']?.inference_capability?.continuation?.target}
          disabled={isLoading || conversationBusyElsewhere}
        />}
        {modelCatalogById[selectedModelId ?? '']?.inference_capability && (() => {
          const capability = modelCatalogById[selectedModelId ?? ''].inference_capability;
          const safeUsageUrl = safeExternalHttpUrl(capability?.usage_url);
          return (
            <p role="status">
              {capability?.usage_label}
              {' · '}{capability?.processing_domain} processing
              {safeUsageUrl && <>{' · '}<a href={safeUsageUrl} target="_blank" rel="noopener noreferrer">Manage usage</a></>}
            </p>
          );
        })()}
        {selectedImageProfile && <ImageParamsPanel params={imageParams} onChange={setImageParams} imageProfile={selectedImageProfile} streamingAvailable={false} />}
        <ChatForm
          acknowledgesSubmission
          onSend={handleSend}
          onCancel={handleCancel}
          isLoading={isLoading}
          modelLabel={canSendMessages ? selectedLabel : undefined}
          modelSelector={modelSelector}
          ttftMs={ttftMs}
          tps={tps}
          contextLength={canSendMessages ? contextLength : 0}
          showThinkingToggle={canSendMessages && !selectedImageProfile && supportsThinking}
          thinkingEnabled={thinkingEnabled}
          onToggleThinking={() => setThinkingEnabled((v) => !v)}
          reasoningEffortLevels={canSendMessages && !selectedImageProfile && thinkingActive ? reasoningEffortLevels : []}
          reasoningEffort={reasoningEffort}
          onSelectReasoningEffort={setChosenReasoningEffort}
          supportsImageAttachments={canSendMessages && (selectedImageProfile ? selectedImageProfile.maxReferenceImages > 0 : supportsImageAttachments)}
          supportsTextAttachments={canSendMessages && (modelCatalogById[selectedModelId ?? '']?.inference_capability?.features?.includes('text_file_input') ?? false)}
          supportsPdfAttachments={canSendMessages && (modelCatalogById[selectedModelId ?? '']?.inference_capability?.features?.includes('pdf_input') ?? false)}
          attachmentContext={`${activeConversationId}:${selectedModelId}`}
          canSendMessages={canSendMessages && !conversationBusyElsewhere}
          transcriptionModels={readyTranscriptionModels}
          realtimeTranscriptionAvailable={realtimeTranscriptionAvailable}
          speechModels={readySpeechModels}
          selectedTranscriptionModelId={selectedTranscriptionModelId}
          selectedSpeechModelId={selectedSpeechModelId}
          selectedVoice={selectedVoice}
          voiceOptions={voiceOptions}
          isVoiceCatalogLoading={isVoiceCatalogLoading}
          referenceAudioFile={referenceAudioFile}
          referenceAudioText={referenceAudioText}
          autoSpeakAssistant={autoSpeakAssistant}
          realtimeVoiceEnabled={realtimeVoiceEnabled}
          autoSubmitVoice={autoSubmitVoice}
          isSpeaking={speakingMessageId !== null || isAutoSpeaking}
          voiceError={voiceCatalogError ?? speechError}
          onSelectTranscriptionModel={selectTranscriptionModel}
          onSelectSpeechModel={selectSpeechModel}
          onSelectedVoiceChange={setSelectedVoice}
          onReferenceAudioChange={setReferenceAudioFile}
          onReferenceAudioTextChange={setReferenceAudioText}
          onAutoSpeakAssistantChange={setAutoSpeakAssistant}
          narrateCodeBlocks={narrateCodeBlocks}
          onNarrateCodeBlocksChange={setNarrateCodeBlocks}
          onRealtimeVoiceEnabledChange={setRealtimeVoiceEnabled}
          onAutoSubmitVoiceChange={setAutoSubmitVoice}
          onRealtimeTranscript={handleRealtimeTranscript}
          onTranscribeAudio={transcribeAudio}
          onSpeakText={(text) => { void speakText(text, 'draft'); }}
          onStopSpeaking={stopSpeechPlayback}
          placeholder={canSendMessages && selectedModelId
            ? t('chat.view.messagePlaceholder', 'Message {model}...', {
                model: selectedLabel ?? t('chat.view.selectedModel', 'selected model'),
              })
            : t('chat.view.voiceDraftPlaceholder', 'Type text for speech or transcription')}
        />
      </InputArea>
    </Container>
  );
}
