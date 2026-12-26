import { StewardPrompt } from '../steward/StewardPrompt';
import { operatorSession } from '../../auth/operatorSession';
import { StewardProposalCard } from '../steward/StewardProposalCard';
import {
  decisionErrorDetail,
  loadDismissedProposalIds,
  saveDismissedProposalIds,
  visibleStewardProposals,
} from '../steward/proposalVisibility';
import { createContext, useContext, useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import styled from 'styled-components';
import { useStore } from 'react-redux';
import type { RootState } from '../../store';
import { MdAutoAwesome } from 'react-icons/md';
import { ChatMessages } from '../chat/ChatMessages';
import { ChatForm } from '../chat/ChatForm';
import type { InstanceCardData } from '../layout/InstancePanel';
import { useSkulkTranslation } from '../../i18n/tolgee';
import { tolgee } from '../../i18n/tolgee';
import { addToast } from '../../hooks/useToast';
import {
  type StewardActionProposal,
  useDecideStewardProposalMutation,
  useGetStewardProposalsQuery,
  useGetStewardStatusQuery,
} from '../../store/endpoints/steward';
import { useAppDispatch, useAppSelector } from '../../store/hooks';
import { chatActions } from '../../store/slices/chatSlice';
import type { ChatMessage, ChatSpeechModelOption, ChatVoiceOption } from '../../types/chat';
import type { ModelInfo } from '../../types/models';
import {
  canUseStreamingSpeechPlayback,
  SPEECH_PAUSE_MARKER,
  SPEECH_PAUSE_SECONDS,
  SpeechSentenceQueue,
  splitCompleteSpeechSentences,
  StreamingSpeechPlayback,
} from '../../audio/streamingSpeechPlayback';
import { fetchSpeechVoiceCatalog } from '../../audio/speechVoiceSelection';
import {
  speechLanguageForDashboardLocale,
} from '../../audio/speechSynthesisRequest';
import { buildSkulkSpeechSynthesisRequest } from '../../audio/fabricSpeechRequest';
import { discoverSkulkSpeechSelection } from '../../audio/fabricSpeechDiscovery';

/**
 * Skulk's fabric chat surface: talk to the intelligent fabric itself.
 *
 * Conversation rides the standard streaming chat-completions endpoint with
 * the reserved virtual model id: tool steps arrive live as
 * `reasoning_content` deltas while the steward investigates (rendered
 * through the shared thinking affordances), and the answer follows as
 * `content`. The page holds its placing state until the steward is actually
 * ready to serve, not merely placed.
 */

/** First wait before looking for a voice again after a failure; it doubles up to the limit. */
const SPEECH_DISCOVERY_RETRY_MS = 5_000;
const SPEECH_DISCOVERY_RETRY_MAX_MS = 60_000;

/** Reserved chat-completions model id selecting model-plus-harness. */
export const STEWARD_MODEL_ID = 'skulk/steward';
/** Inputs from current runtime truth needed to expose fabric speech safely. */
export interface StewardChatViewProps {
  readyInstances?: InstanceCardData[];
  /** Drawer chrome already carries the serving-model identity. */
  presentation?: 'page' | 'drawer';
  /** Chat's model chooser belongs in the composer, sharing its current controller. */
  modelSelector?: ReactNode;
}

/** One shared empty list, so callbacks that depend on proposals keep their identity. */
const NO_PROPOSALS: readonly StewardActionProposal[] = [];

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

const InputArea = styled.div<{ $drawer: boolean }>`
  flex-shrink: 0;
  padding: ${({ $drawer }) => $drawer ? '12px 18px 14px' : '12px 24px 16px'};
  border-top: 1px solid ${({ theme, $drawer }) => $drawer ? theme.colors.borderLight : 'transparent'};
`;

const ApprovalNote = styled.p`
  margin: 8px 0 0;
  font-size: 11px;
  line-height: 1.4;
  text-align: center;
  color: ${({ theme }) => theme.colors.metadataText};
`;

const CenterState = styled.div`
  flex: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 12px;
  color: ${({ theme }) => theme.colors.textSecondary};
  padding: 24px;
  text-align: center;
`;

const CenterTitle = styled.div`
  font-family: ${({ theme }) => theme.fonts.mono};
  font-size: ${({ theme }) => theme.fontSizes.sm};
  text-transform: uppercase;
  letter-spacing: 1.5px;
  color: ${({ theme }) => theme.colors.subtleText};
  display: flex;
  align-items: center;
  gap: 8px;
`;

const CenterBody = styled.div`
  max-width: 460px;
  font-size: ${({ theme }) => theme.fontSizes.sm};
  line-height: 1.5;
`;

const ModelTag = styled.div`
  font-family: ${({ theme }) => theme.fonts.mono};
  font-size: ${({ theme }) => theme.fontSizes.xs};
  color: ${({ theme }) => theme.colors.subtleText};
  padding: 16px 24px 0;
  text-align: center;
`;

const ProposalTray = styled.section`
  flex-shrink: 0;
  display: grid;
  gap: 8px;
  max-height: 38vh;
  overflow-y: auto;
  padding: 10px 24px;
  border-bottom: 1px solid ${({ theme }) => theme.colors.borderLight};
  background: ${({ theme }) => theme.colors.surfaceSunken};
`;

interface StreamDelta {
  content?: string;
  reasoning_content?: string;
}

/** Extract a mid-stream error envelope's message, if this payload is one. */
function parseStreamError(payload: string): string | null {
  try {
    const parsed: unknown = JSON.parse(payload);
    if (typeof parsed !== 'object' || parsed === null) return null;
    const error = (parsed as { error?: unknown }).error;
    if (typeof error === 'string') return error;
    if (typeof error === 'object' && error !== null) {
      const message = (error as { message?: unknown }).message;
      if (typeof message === 'string') return message;
    }
    return null;
  } catch {
    return null;
  }
}

/** Parse one SSE `data:` payload into its delta, ignoring non-JSON lines. */
function parseDelta(payload: string): StreamDelta | null {
  try {
    const parsed: unknown = JSON.parse(payload);
    if (typeof parsed !== 'object' || parsed === null) return null;
    const choices = (parsed as { choices?: unknown }).choices;
    if (!Array.isArray(choices) || choices.length === 0) return null;
    const delta = (choices[0] as { delta?: unknown }).delta;
    if (typeof delta !== 'object' || delta === null) return null;
    return delta as StreamDelta;
  } catch {
    return null;
  }
}

const EMPTY_INSTANCES: InstanceCardData[] = [];
const EMPTY_MESSAGES: ChatMessage[] = [];

function useStewardController({ readyInstances = EMPTY_INSTANCES }: StewardChatViewProps) {
  const dispatch = useAppDispatch();
  const store = useStore<RootState>();
  const conversationId = useAppSelector(state => state.chat.modelToConversationId[STEWARD_MODEL_ID] ?? null);
  const messages = useAppSelector(state => conversationId ? state.chat.conversations[conversationId]?.messages ?? EMPTY_MESSAGES : EMPTY_MESSAGES);
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const previousConversationRef = useRef(conversationId);
  const draft = drafts[conversationId ?? 'new'] ?? '';
  const setDraft = useCallback((value: string) => setDrafts(previous => ({ ...previous, [conversationId ?? 'new']: value })), [conversationId]);
  const { t } = useSkulkTranslation();
  const autoSpeakAssistant = useAppSelector((state) => state.chat.autoSpeakAssistant);
  const speechLanguage = speechLanguageForDashboardLocale(tolgee.getLanguage());
  const [isLoading, setIsLoading] = useState(false);
  const [streamingContent, setStreamingContent] = useState<string | null>(null);
  const [streamingThinking, setStreamingThinking] = useState<string | null>(null);
  const [speechModel, setSpeechModel] = useState<ChatSpeechModelOption | null>(null);
  const [speechVoice, setSpeechVoice] = useState<ChatVoiceOption | null>(null);
  const [speechError, setSpeechError] = useState<string | null>(null);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const requestConversationRef = useRef<string | null>(null);
  const speechQueueRef = useRef<SpeechSentenceQueue | null>(null);
  const speechPlaybackRef = useRef<StreamingSpeechPlayback | null>(null);
  const { data: status, refetch } = useGetStewardStatusQuery(undefined, {
    pollingInterval: 15000,
  });
  const { data: proposalsSnapshot, fulfilledTimeStamp: proposalsFetchedAt } = useGetStewardProposalsQuery(undefined, {
    pollingInterval: 3000,
    skip: status?.enabled !== true,
  });
  const proposals = proposalsSnapshot?.proposals ?? NO_PROPOSALS;
  const [decideProposal, { isLoading: isDecidingProposal }] =
    useDecideStewardProposalMutation();
  // Dismissals persist in this browser so a dismissed card stays gone after a reload.
  const [dismissedProposalIds, setDismissedProposalIds] = useState<ReadonlySet<string>>(loadDismissedProposalIds);
  // The last poll's time keeps render pure, and polling every few seconds
  // ages settled cards out of the window without a timer of their own. The
  // server's clock is preferred, since `decided_at` is server time; the
  // browser's arrival time is the fallback when no Date header came back.
  const visibleProposals = visibleStewardProposals(
    proposals,
    proposalsSnapshot?.serverTimeMs ?? proposalsFetchedAt ?? 0,
    dismissedProposalIds,
  );
  const dismissProposal = useCallback((proposalId: string) => {
    setDismissedProposalIds(saveDismissedProposalIds(
      new Set(dismissedProposalIds).add(proposalId),
      new Set(proposals.map((proposal) => proposal.proposal_id)),
    ));
  }, [dismissedProposalIds, proposals]);

  const handleProposalDecision = useCallback(async (proposalId: string, approved: boolean) => {
    try {
      await decideProposal({ proposalId, approved }).unwrap();
      addToast({
        type: approved ? 'success' : 'info',
        message: approved
          ? t('stewardChat.proposals.approvalSent', 'Approval sent. The card shows what happened.')
          : t('stewardChat.proposals.rejectionSubmitted', 'Action rejected'),
      });
    } catch (error: unknown) {
      // A proposal that went out of date or expired before the click is
      // refused with its reason; show that rather than a generic failure.
      const detail = decisionErrorDetail(error);
      addToast({
        type: 'error',
        message: detail
          ? t('stewardChat.proposals.decisionRefused', 'Not submitted: {reason}', { reason: detail })
          : t('stewardChat.proposals.decisionFailed', 'Could not submit the action decision'),
      });
    }
  }, [decideProposal, t]);

  const stopSpeechPlayback = useCallback(() => {
    speechQueueRef.current?.stop();
    speechQueueRef.current = null;
    speechPlaybackRef.current?.stop();
    speechPlaybackRef.current = null;
    setIsSpeaking(false);
  }, []);

  const handleCancel = useCallback(() => {
    abortRef.current?.abort();
    stopSpeechPlayback();
  }, [stopSpeechPlayback]);

  useEffect(() => {
    // Presentation changes keep this model's conversation. Explicit history
    // navigation or deletion cancels work owned by the previous conversation.
    const previousId = previousConversationRef.current;
    previousConversationRef.current = conversationId;
    if (previousId === null && conversationId) {
      // Selecting the virtual model can allocate its first empty conversation.
      // Transfer an unsent drawer draft rather than losing it at that boundary.
      setDrafts(previous => {
        if (!previous.new) return previous;
        const next = { ...previous, [conversationId]: previous[conversationId] ?? previous.new };
        delete next.new;
        return next;
      });
    }
    if (previousId !== null && previousId !== conversationId) stopSpeechPlayback();
    if (requestConversationRef.current && requestConversationRef.current !== conversationId) handleCancel();
  }, [conversationId, handleCancel, stopSpeechPlayback]);

  // The app rebuilds its instance list on every cluster poll. Follow the ready
  // models themselves, so an unchanged cluster never downloads the catalog again.
  const readyModelKey = JSON.stringify([...new Set(
    readyInstances
      .filter((instance) => instance.status === 'ready' || instance.status === 'running')
      .map((instance) => instance.modelId),
  )].sort());

  useEffect(() => {
    const controller = new AbortController();
    const readyModelIds = new Set(JSON.parse(readyModelKey) as string[]);
    let retry: ReturnType<typeof setTimeout> | undefined;
    let retryDelay = SPEECH_DISCOVERY_RETRY_MS;
    const retryLater = () => {
      retry = setTimeout(discover, retryDelay);
      retryDelay = Math.min(retryDelay * 2, SPEECH_DISCOVERY_RETRY_MAX_MS);
    };
    // Success is final until the ready models change; only a failure, which can
    // pass while they stay the same, is tried again.
    function discover() {
      let voicesFailed = false;
      void fetch('/models', { signal: controller.signal })
        .then(async (response) => {
          if (!response.ok) throw new Error(`Model discovery failed with HTTP ${response.status}.`);
          return await response.json() as { data?: ModelInfo[] };
        })
        .then(async ({ data = [] }) => {
          const selection = await discoverSkulkSpeechSelection(
            data,
            readyModelIds,
            async (modelId) => {
              try {
                return await fetchSpeechVoiceCatalog(modelId, controller.signal);
              } catch (error) {
                voicesFailed = true;
                throw error;
              }
            },
            canUseStreamingSpeechPlayback(),
          );
          if (controller.signal.aborted) return;
          setSpeechError(null);
          setSpeechModel(selection?.model ?? null);
          setSpeechVoice(selection?.voice ?? null);
          if (!selection && voicesFailed) retryLater();
        })
        .catch((error: unknown) => {
          if (controller.signal.aborted) return;
          setSpeechModel(null);
          setSpeechVoice(null);
          setSpeechError(
            error instanceof Error
              ? error.message
              : t('stewardChat.errors.voiceDiscoveryFailed', 'Skulk voice discovery failed.'),
          );
          retryLater();
        });
    }
    setSpeechError(null);
    discover();
    return () => {
      controller.abort();
      clearTimeout(retry);
    };
  }, [readyModelKey, t]);

  const createSpeechQueue = useCallback((): SpeechSentenceQueue | null => {
    if (!speechModel || !speechVoice) return null;
    stopSpeechPlayback();
    setSpeechError(null);
    setIsSpeaking(true);
    const playback = new StreamingSpeechPlayback();
    speechPlaybackRef.current = playback;
    const queue = new SpeechSentenceQueue(
      async (text, signal) => {
        if (text === SPEECH_PAUSE_MARKER) {
          await playback.appendSilence(SPEECH_PAUSE_SECONDS, signal);
          return;
        }
        const response = await fetch(
          '/v1/audio/speech',
          buildSkulkSpeechSynthesisRequest(
            speechModel.modelId,
            text,
            speechLanguage,
            signal,
          ),
        );
        if (!response.ok) {
          const detail = await response.text().catch(() => '');
          throw new Error(detail || `Speech synthesis failed with HTTP ${response.status}.`);
        }
        await playback.append(response, signal);
      },
      (error) => {
        setSpeechError(
          error instanceof Error
            ? error.message
            : t('stewardChat.errors.speechFailed', 'Skulk speech playback failed.'),
        );
      },
      () => {
        if (speechQueueRef.current !== queue) return;
        speechQueueRef.current = null;
        if (speechPlaybackRef.current === playback) speechPlaybackRef.current = null;
        setIsSpeaking(false);
      },
      () => playback.finish(),
      () => playback.stop(),
    );
    speechQueueRef.current = queue;
    return queue;
  }, [speechLanguage, speechModel, speechVoice, stopSpeechPlayback, t]);

  // The app-level owner survives presentation changes. Disposing it also
  // cancels active work, independently of explicit conversation navigation.
  useEffect(() => () => {
    abortRef.current?.abort();
    stopSpeechPlayback();
  }, [stopSpeechPlayback]);

  useEffect(() => {
    if (!autoSpeakAssistant) stopSpeechPlayback();
  }, [autoSpeakAssistant, stopSpeechPlayback]);

  const handleSend = useCallback(
    async (content: string) => {
      const trimmed = content.trim();
      if (!trimmed || abortRef.current) return;
      const userMessage: ChatMessage = {
        id: `steward-u-${Date.now()}`,
        role: 'user',
        content: trimmed,
        timestamp: Date.now(),
      };
      const history = [...messages, userMessage];
      const current = store.getState().chat;
      const savedId = current.modelToConversationId[STEWARD_MODEL_ID];
      const targetId = savedId && current.conversations[savedId]
        ? savedId
        : dispatch(chatActions.createBackgroundConversation(STEWARD_MODEL_ID)).payload.id;
      requestConversationRef.current = targetId;
      dispatch(chatActions.appendConversationMessage({ conversationId: targetId, message: userMessage }));
      setIsLoading(true);
      setStreamingContent(null);
      setStreamingThinking(null);
      const controller = new AbortController();
      abortRef.current = controller;
      let reply = '';
      let thinking = '';
      let speechTail = '';
      const speechQueue = autoSpeakAssistant ? createSpeechQueue() : null;
      try {
        const res = await operatorSession.fetch('/v1/chat/completions', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Skulk-Dashboard': 'pairing-v1' },
          signal: controller.signal,
          body: JSON.stringify({
            model: STEWARD_MODEL_ID,
            stream: true,
            messages: history.map(({ role, content: text }) => ({ role, content: text })),
          }),
        });
        if (!res.ok || !res.body) {
          let detail = t('stewardChat.errors.requestFailed', 'Skulk could not answer');
          try {
            const body: unknown = await res.json();
            const parsed = (body as { detail?: unknown }).detail;
            if (typeof parsed === 'string') {
              detail = parsed;
            } else if (typeof parsed === 'object' && parsed !== null) {
              // The not-ready 503 answers with the steward status object
              // plus a human message; surface the message rather than
              // falling back to the generic failure text.
              const message = (parsed as { message?: unknown }).message;
              if (typeof message === 'string') detail = message;
            }
          } catch {
            /* keep fallback */
          }
          throw new Error(detail);
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        for (;;) {
          const { done, value } = await reader.read();
          controller.signal.throwIfAborted();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n');
          buffer = lines.pop() ?? '';
          for (const line of lines) {
            if (!line.startsWith('data: ')) continue;
            const payload = line.slice(6).trim();
            if (payload === '[DONE]') continue;
            const streamError = parseStreamError(payload);
            if (streamError) throw new Error(streamError);
            const delta = parseDelta(payload);
            if (!delta) continue;
            if (delta.reasoning_content) {
              thinking += delta.reasoning_content;
              setStreamingThinking(thinking);
            }
            if (delta.content) {
              reply += delta.content;
              setStreamingContent(reply);
              if (speechQueue) {
                const split = splitCompleteSpeechSentences(speechTail + delta.content);
                speechQueue.enqueue(split.sentences);
                speechTail = split.remainder;
              }
            }
          }
        }
        if (reply && !controller.signal.aborted) {
          dispatch(chatActions.appendConversationMessage({ conversationId: targetId, message: {
              id: `steward-a-${Date.now()}`,
              role: 'assistant',
              content: reply,
              timestamp: Date.now(),
              thinkingContent: thinking || undefined,
            } }));
        }
        if (speechQueue) {
          if (speechTail.trim()) speechQueue.enqueue([speechTail.trim()]);
          speechQueue.finish();
        }
      } catch (error: unknown) {
        stopSpeechPlayback();
        if (!(error instanceof DOMException && error.name === 'AbortError')) {
          const message =
            error instanceof Error
              ? error.message
              : t('stewardChat.errors.requestFailed', 'Skulk could not answer');
          addToast({ type: 'error', message });
          void refetch();
        }
      } finally {
        setIsLoading(false);
        setStreamingContent(null);
        setStreamingThinking(null);
        abortRef.current = null;
        requestConversationRef.current = null;
      }
    },
    [
      autoSpeakAssistant,
      createSpeechQueue,
      messages,
      dispatch,
      store,
      refetch,
      stopSpeechPlayback,
      t,
    ],
  );

  const speakDraft = useCallback((text: string) => {
    const queue = createSpeechQueue();
    if (!queue) return;
    const split = splitCompleteSpeechSentences(text);
    queue.enqueue([...split.sentences, ...(split.remainder.trim() ? [split.remainder.trim()] : [])]);
    queue.finish();
  }, [createSpeechQueue]);

  const submitDraft = () => {
    if (!draft.trim() || !status?.enabled || !status.present || !status.ready || abortRef.current) return false;
    void handleSend(draft);
    setDraft('');
    return true;
  };

  return { draft, setDraft, submitDraft, status, messages, isLoading,
    streamingContent: requestConversationRef.current === conversationId ? streamingContent : null,
    streamingThinking: requestConversationRef.current === conversationId ? streamingThinking : null,
    visibleProposals, dismissProposal, isDecidingProposal, handleProposalDecision, handleSend, handleCancel,
    speechModel, speechVoice, autoSpeakAssistant, stopSpeechPlayback, speakDraft, isSpeaking, speechError };
}

const StewardContext = createContext<ReturnType<typeof useStewardController> | null>(null);

/** Own a conversation and its active requests independently of its presentation. */
export function StewardControllerProvider({ children, readyInstances }: StewardChatViewProps & { children: ReactNode }) {
  const controller = useStewardController({ readyInstances });
  return <StewardContext.Provider value={controller}>{children}</StewardContext.Provider>;
}

/** Send the cluster prompt through the existing conversation owner before opening its drawer. */
export function StewardClusterPrompt({ onOpen }: { onOpen: () => void }) {
  const controller = useContext(StewardContext);
  if (!controller) return null;
  const { draft, setDraft, submitDraft, status, isLoading } = controller;
  return <StewardPrompt draft={draft} onDraftChange={setDraft}
    disabled={!status?.enabled || !status.present || !status.ready || isLoading}
    onSubmit={() => { if (submitDraft()) onOpen(); }} />;
}

/** Use the app controller, or an isolated owner for standalone embeds and stories. */
export function StewardChatView(props: StewardChatViewProps) {
  const controller = useContext(StewardContext);
  return controller ? <StewardPresentation controller={controller} presentation={props.presentation} modelSelector={props.modelSelector} /> : <StandaloneSteward {...props} />;
}
function StandaloneSteward(props: StewardChatViewProps) {
  const controller = useStewardController(props);
  return <StewardPresentation controller={controller} presentation={props.presentation} modelSelector={props.modelSelector} />;
}
function StewardPresentation({ controller, presentation = 'page', modelSelector }: { controller: ReturnType<typeof useStewardController>; presentation?: 'page' | 'drawer'; modelSelector?: ReactNode }) {
  const { t } = useSkulkTranslation();
  const dispatch = useAppDispatch();
  const { draft, setDraft, status, messages, isLoading, streamingContent, streamingThinking,
    visibleProposals, dismissProposal, isDecidingProposal, handleProposalDecision, handleSend, handleCancel,
    speechModel, speechVoice, autoSpeakAssistant, stopSpeechPlayback, speakDraft, isSpeaking, speechError } = controller;
  if (!status) {
    // Gate on the first status response so the chat surface cannot render
    // (or accept input) before the page knows the steward's state.
    return (
      <CenterState>
        {modelSelector}
        <CenterTitle>
          <MdAutoAwesome size={16} />
          {t('stewardChat.loading.title', 'Connecting to Skulk')}
        </CenterTitle>
      </CenterState>
    );
  }

  if (!status.enabled) {
    return (
      <CenterState>
        {modelSelector}
        <CenterTitle>
          <MdAutoAwesome size={16} />
          {t('stewardChat.disabled.title', 'Intelligent Fabric is off')}
        </CenterTitle>
        <CenterBody>
          {t(
            'stewardChat.disabled.body',
            'Enable Intelligent Fabric in Settings to make Skulk available here. You can then ask the fabric about its health, models, and diagnostics.',
          )}
        </CenterBody>
      </CenterState>
    );
  }

  if (!status.present || !status.ready) {
    return (
      <CenterState>
        {modelSelector}
        <CenterTitle>
          <MdAutoAwesome size={16} />
          {t('stewardChat.placing.title', 'Skulk is getting ready')}
        </CenterTitle>
        <CenterBody>
          {t(
            'stewardChat.placing.body',
            'The fabric is preparing its resident intelligence. This page will become available automatically; the first start may take a few minutes while the model downloads.',
          )}
        </CenterBody>
        <CenterBody>
          {t('stewardChat.placing.state', 'Status: {state}', { state: status.state })}
        </CenterBody>
      </CenterState>
    );
  }

  return (
    <Container>
      {status.steward_model && presentation !== 'drawer' && (
        <ModelTag>
          {t('stewardChat.servedBy', 'fabric cognition: {model}', {
            model: status.steward_model,
          })}
        </ModelTag>
      )}
      {status.transition !== 'idle' && (
        <ModelTag>
          {t('stewardChat.transition', 'fabric transition: {transition}{progress}', {
            transition: status.transition,
            progress:
              status.progress === null
                ? ''
                : ` ${Math.round(status.progress * 100)}%`,
          })}
        </ModelTag>
      )}
      {visibleProposals.length > 0 && (
        <ProposalTray aria-label={t('stewardChat.proposals.trayLabel', 'Steward actions')}>
          {visibleProposals.map((proposal) => (
            <StewardProposalCard
              key={proposal.proposal_id}
              proposal={proposal}
              busy={isDecidingProposal}
              onDecision={approved => void handleProposalDecision(proposal.proposal_id, approved)}
              onDismiss={proposal.status === 'pending' ? undefined : () => dismissProposal(proposal.proposal_id)}
            />
          ))}
        </ProposalTray>
      )}
      <MessagesScroll>
        {messages.length === 0 && !isLoading ? (
          <CenterState>
            <CenterTitle>
              <MdAutoAwesome size={16} />
              {t('stewardChat.empty.title', 'Ask the cluster')}
            </CenterTitle>
            <CenterBody>
              {t(
                'stewardChat.empty.body',
                'Ask Skulk about its health, models, or diagnostics. I investigate first and can prepare basic actions for your explicit approval.',
              )}
            </CenterBody>
          </CenterState>
        ) : (
          <ChatMessages
            messages={messages}
            isLoading={isLoading && !streamingContent && !streamingThinking}
            streamingContent={streamingContent}
            streamingThinking={streamingThinking}
          />
        )}
      </MessagesScroll>
      <InputArea $drawer={presentation === 'drawer'}>
        {/* The drawer owns initial focus so it can capture and restore the opener. */}
        <ChatForm
          autoFocus={presentation !== 'drawer'}
          compact={presentation === 'drawer'}
          modelSelector={modelSelector}
          steward
          draft={draft}
          onDraftChange={setDraft}
          onSend={handleSend}
          onCancel={handleCancel}
          isLoading={isLoading}
          canSendMessages
          speechModels={speechModel ? [speechModel] : []}
          selectedSpeechModelId={speechModel?.modelId ?? null}
          selectedVoice={speechVoice?.id ?? null}
          voiceOptions={speechVoice ? [speechVoice] : []}
          fixedSpeechVoiceLabel="Skulk"
          autoSpeakAssistant={autoSpeakAssistant}
          onAutoSpeakAssistantChange={(enabled) => {
            dispatch(chatActions.setAutoSpeakAssistant(enabled));
            if (!enabled) stopSpeechPlayback();
          }}
          onSpeakText={speakDraft}
          onStopSpeaking={stopSpeechPlayback}
          isSpeaking={isSpeaking}
          voiceError={speechError}
          placeholder={t('stewardChat.placeholder', 'Ask about the cluster...')}
        />
        {presentation === 'drawer' && <ApprovalNote>{t('stewardChat.approvalNote', 'Review proposed actions before approving them.')}</ApprovalNote>}
      </InputArea>
    </Container>
  );
}
