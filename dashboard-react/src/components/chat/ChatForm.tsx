import { Select as DesignedSelect } from '../common/Select';
import { useCallback, useEffect, useRef, useState } from 'react';
import { MOBILE_BREAKPOINT_PX } from '../../hooks/useMediaQuery';
import styled, { css } from 'styled-components';
import { FiMic, FiPaperclip, FiSend, FiSquare, FiVolume2, FiVolumeX, FiX } from 'react-icons/fi';
import type { ChatSpeechModelOption, ChatUploadedFile, ChatVoiceOption } from '../../types/chat';
import { ChatAttachments } from './ChatAttachments';
import { Button } from '../common/Button';
import { useSkulkTranslation, type SkulkTranslate } from '../../i18n/tolgee';
import {
  finalizeRealtimeCaptureStartup,
  RealtimeConversationSocket,
  RealtimePcmCapture,
  RealtimeTranscriptionSocket,
  selectTranscriptionCaptureMode,
} from '../../audio/realtimeTranscription';
import { MAX_REFERENCE_AUDIO_BYTES } from '../../audio/speechSynthesisRequest';
import { chatDocumentKind, MAX_CHAT_DOCUMENTS, removeChatDocuments, storeChatDocuments, validateChatDocument } from '../../store/chatDocuments';

export interface ChatFormProps {
  /** Fabric conversation uses the reference amber composer treatment. */
  steward?: boolean;
  /** Compact drawer composer omits decorative chrome and unavailable attachments. */
  compact?: boolean;
  /** Optional owner-controlled draft, preserved across presentation changes. */
  draft?: string;
  /** Updates the owner-controlled draft. */
  onDraftChange?: (value: string) => void;

  /** Sending resolves after durable preparation, allowing safe draft clearing for text too. */
  acknowledgesSubmission?: boolean;
  onSend: (message: string, files: ChatUploadedFile[]) => void | Promise<void>;
  onCancel?: () => void;
  isLoading?: boolean;
  placeholder?: string;
  autoFocus?: boolean;
  /** Current model label shown in header. */
  modelLabel?: string;
  onOpenModelPicker?: () => void;
  /** Optional inline model selector element (replaces modelLabel click). */
  modelSelector?: React.ReactNode;
  /** TTFT in ms. */
  ttftMs?: number | null;
  /** Tokens per second. */
  tps?: number | null;
  /** Context window size in tokens (0 = unknown). */
  contextLength?: number;
  /** Enable thinking toggle. */
  showThinkingToggle?: boolean;
  thinkingEnabled?: boolean;
  onToggleThinking?: () => void;
  /**
   * Reasoning efforts the selected model accepts while it thinks, lowest
   * first. Two or more show a picker; pass an empty list to hide it.
   */
  reasoningEffortLevels?: string[];
  /** The effort the next message asks for. */
  reasoningEffort?: string | null;
  /** Called with the level the user picked. */
  onSelectReasoningEffort?: (level: string) => void;
  /** Whether the selected model accepts image attachments. */
  supportsImageAttachments?: boolean;
  /** Whether the selected serving path accepts inline UTF-8 text documents. */
  supportsTextAttachments?: boolean;
  /** Whether the selected serving path accepts inline PDF documents. */
  supportsPdfAttachments?: boolean;
  /** Conversation/model identity used to abandon preparation when the user switches. */
  attachmentContext?: string;
  /** Whether the text chat send action is currently available. */
  canSendMessages?: boolean;
  /** Mounted STT models available for browser microphone transcription. */
  transcriptionModels?: ChatSpeechModelOption[];
  /** Whether the local API node currently advertises realtime STT service. */
  realtimeTranscriptionAvailable?: boolean;
  /** Mounted TTS models available for browser playback. */
  speechModels?: ChatSpeechModelOption[];
  /** Selected STT model id, persisted by the chat slice. */
  selectedTranscriptionModelId?: string | null;
  /** Selected TTS model id, persisted by the chat slice. */
  selectedSpeechModelId?: string | null;
  /** Optional model-specific TTS voice or preset. */
  selectedVoice?: string | null;
  /** Discovered model-native or bundled-reference voices for the TTS model. */
  voiceOptions?: ChatVoiceOption[];
  /** Fixed product voice label when this conversation must not expose a voice picker. */
  fixedSpeechVoiceLabel?: string;
  /** Whether the selected model's voice catalog is still loading. */
  isVoiceCatalogLoading?: boolean;
  /** Request-scoped reference clip used to condition dashboard TTS playback. */
  referenceAudioFile?: File | null;
  /** Optional transcript paired with the request-scoped reference clip. */
  referenceAudioText?: string;
  /** Whether final assistant messages should be spoken automatically. */
  autoSpeakAssistant?: boolean;
  /** Speak short interjections while a code block streams. */
  narrateCodeBlocks?: boolean;
  /** Enable a persistent server-VAD conversation instead of push-to-transcribe. */
  realtimeVoiceEnabled?: boolean;
  /** Submit final realtime transcripts through the dashboard chat flow. */
  autoSubmitVoice?: boolean;
  /** Whether a dashboard-managed audio playback is active. */
  isSpeaking?: boolean;
  /** Speech-related API error surfaced from the page container. */
  voiceError?: string | null;
  /** Persist the selected STT model. */
  onSelectTranscriptionModel?: (modelId: string | null) => void;
  /** Persist the selected TTS model. */
  onSelectSpeechModel?: (modelId: string | null) => void;
  /** Persist the optional model-specific voice or preset. */
  onSelectedVoiceChange?: (voice: string | null) => void;
  /** Select or clear the request-scoped reference clip. */
  onReferenceAudioChange?: (file: File | null) => void;
  /** Update the optional transcript for the request-scoped reference clip. */
  onReferenceAudioTextChange?: (text: string) => void;
  /** Toggle automatic TTS playback for final assistant messages. */
  onAutoSpeakAssistantChange?: (enabled: boolean) => void;
  /** Toggle spoken interjections while a code block streams. */
  onNarrateCodeBlocksChange?: (enabled: boolean) => void;
  onRealtimeVoiceEnabledChange?: (enabled: boolean) => void;
  onAutoSubmitVoiceChange?: (enabled: boolean) => void;
  onRealtimeTranscript?: (text: string, final: boolean) => void;
  /** Transcribe a browser-recorded audio blob and return transcript text. */
  onTranscribeAudio?: (audio: Blob) => Promise<string>;
  /** Speak the current draft text with the selected TTS model. */
  onSpeakText?: (text: string) => void | Promise<void>;
  /** Stop dashboard-managed audio playback. */
  onStopSpeaking?: () => void;
  className?: string;
}

/* ---- styles ---- */

const Form = styled.form<{ $dragOver: boolean; $steward: boolean }>`
  ${({ $steward, theme }) => $steward && css`border-color: ${theme.colors.borderLive} !important; box-shadow: 0 0 0 3px ${theme.colors.liveBg};`}
  position: relative;
  background: ${({ theme }) => theme.colors.surfaceElevated};
  border: 1px solid ${({ theme }) => theme.colors.borderControl};
  border-radius: ${({ theme }) => theme.radii.lg};
  overflow: hidden;
  transition: border-color 0.15s;

  &:focus-within {
    border-color: ${({ theme }) => theme.colors.goldDim};
  }

  ${({ $dragOver }) =>
    $dragOver &&
    css`
      border-color: ${({ theme }) => theme.colors.accentText};
      box-shadow: 0 0 12px ${({ theme }) => theme.colors.goldDim};
    `}
`;

const HeaderRow = styled.div`
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 12px 14px 0;
  font-size: 13px;
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.subtleText};

  @media (max-width: ${MOBILE_BREAKPOINT_PX}px) {
    flex-wrap: wrap;
    row-gap: 4px;
  }
`;

const VoiceRow = styled.div`
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  padding: 10px 14px 0;
  font-size: ${({ theme }) => theme.fontSizes.xs};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.subtleText};
`;

const VoiceGroup = styled.div`
  display: inline-flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
`;

const ReferenceAudioGroup = styled(VoiceGroup)`
  flex-wrap: wrap;
`;

const VoiceLabel = styled.span`
  color: ${({ theme }) => theme.colors.subtleText};
  font-size: ${({ theme }) => theme.fontSizes.xs};
`;

const VoiceSelect = styled(DesignedSelect)`
  appearance: none;
  min-width: 96px;
  max-width: 180px;
  height: 28px;
  border: 1px solid ${({ theme }) => theme.colors.border};
  border-radius: ${({ theme }) => theme.radii.sm};
  background: transparent;
  color: ${({ theme }) => theme.colors.textSecondary};
  font-family: ${({ theme }) => theme.fonts.body};
  font-size: ${({ theme }) => theme.fontSizes.xs};
  outline: none;
  padding: 0 8px;

  &:focus {
    outline: none;
    border-color: ${({ theme }) => theme.colors.goldDim};
  }

  &:disabled {
    color: ${({ theme }) => theme.colors.subtleText};
  }

  option {
    background: ${({ theme }) => theme.colors.surface};
    color: ${({ theme }) => theme.colors.text};
  }
`;

const VoiceInput = styled.input`
  all: unset;
  box-sizing: border-box;
  width: 92px;
  height: 28px;
  border: 1px solid ${({ theme }) => theme.colors.border};
  border-radius: ${({ theme }) => theme.radii.sm};
  color: ${({ theme }) => theme.colors.textSecondary};
  font-family: ${({ theme }) => theme.fonts.body};
  font-size: ${({ theme }) => theme.fontSizes.xs};
  padding: 0 8px;

  &:focus {
    outline: none;
    border-color: ${({ theme }) => theme.colors.goldDim};
  }

  &::placeholder {
    color: ${({ theme }) => theme.colors.subtleText};
  }
`;

const ReferenceTextInput = styled(VoiceInput)`
  width: 156px;
`;

const ReferenceAudioName = styled.span`
  max-width: 140px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: ${({ theme }) => theme.colors.textSecondary};
`;

const VoiceToggle = styled.button<{ $active: boolean }>`
  all: unset;
  cursor: pointer;
  font: inherit;
  height: 28px;
  padding: 0 8px;
  border-radius: ${({ theme }) => theme.radii.sm};
  border: 1px solid;
  transition: all 0.15s;

  ${({ $active }) =>
    $active
      ? css`border-color: ${({ theme }) => theme.colors.accentText}; color: ${({ theme }) => theme.colors.accentText}; background: ${({ theme }) => theme.colors.goldBg};`
      : css`border-color: ${({ theme }) => theme.colors.border}; color: ${({ theme }) => theme.colors.subtleText}; &:hover { border-color: ${({ theme }) => theme.colors.accentText}; color: ${({ theme }) => theme.colors.accentText}; }`}

  &:disabled {
    opacity: 0.88;
    cursor: not-allowed;
  }

  &:focus-visible {
    outline: none;
    box-shadow: 0 0 0 2px ${({ theme }) => theme.colors.goldDim};
  }
`;

const VoiceIconBtn = styled(Button)<{ $active?: boolean }>`
  ${({ $active }) =>
    $active &&
    css`
      color: ${({ theme }) => theme.colors.accentText};
      border-color: ${({ theme }) => theme.colors.goldDim};
      background: ${({ theme }) => theme.colors.goldBg};
    `}
`;

const VoiceStatus = styled.span<{ $error?: boolean }>`
  color: ${({ $error, theme }) => ($error ? theme.colors.error : theme.colors.accentText)};
  font-variant-numeric: tabular-nums;
`;

/*
 * Groups the model label + name so that, at phone width, the model gets its
 * own full line and the stats (ctx / thinking / TTFT / TPS) flow onto the
 * next line, instead of the long model id wrapping mid-name in a narrow
 * column. On desktop the wrapper is display: contents (layout unchanged).
 */
const ModelLine = styled.div`
  display: contents;

  @media (max-width: ${MOBILE_BREAKPOINT_PX}px) {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-basis: 100%;
    min-width: 0;
  }
`;

const ModelBtn = styled.button`
  all: unset;
  cursor: pointer;
  color: ${({ theme }) => theme.colors.accentText};
  font: inherit;
  transition: opacity 0.15s;
  &:hover { opacity: 0.8; }
`;

const ThinkingBtn = styled.button<{ $active: boolean }>`
  all: unset;
  cursor: pointer;
  font: inherit;
  padding: 2px 8px;
  border-radius: ${({ theme }) => theme.radii.sm};
  border: 1px solid;
  transition: all 0.15s;

  ${({ $active }) =>
    $active
      ? css`border-color: ${({ theme }) => theme.colors.accentText}; color: ${({ theme }) => theme.colors.accentText}; background: ${({ theme }) => theme.colors.goldBg};`
      : css`border-color: ${({ theme }) => theme.colors.border}; color: ${({ theme }) => theme.colors.subtleText}; &:hover { border-color: ${({ theme }) => theme.colors.accentText}; color: ${({ theme }) => theme.colors.accentText}; }`}
`;

const EffortGroup = styled.span`
  display: inline-flex;
  /* The header row does not wrap on desktop widths and the form clips what
     overflows, so in a narrow chat column the levels stack inside the group
     instead of running past the form's edge. Each label stays on one line. */
  flex-wrap: wrap;
  gap: 4px;
  white-space: nowrap;
`;

/** Display name for one reasoning effort; an unknown level shows as sent. */
function reasoningEffortLabel(level: string, t: SkulkTranslate): string {
  switch (level) {
    case 'minimal': return t('chat.form.reasoningEffort.minimal', 'Minimal');
    case 'low': return t('chat.form.reasoningEffort.low', 'Low');
    case 'medium': return t('chat.form.reasoningEffort.medium', 'Medium');
    case 'high': return t('chat.form.reasoningEffort.high', 'High');
    case 'xhigh': return t('chat.form.reasoningEffort.xhigh', 'Max');
    default: return level;
  }
}

const Stat = styled.span`
  color: ${({ theme }) => theme.colors.subtleText};
  font-variant-numeric: tabular-nums;
`;

const StatValue = styled.span`
  color: ${({ theme }) => theme.colors.accentText};
`;

const Spacer = styled.span`
  flex: 1;
`;

const InputRow = styled.div`
  display: flex;
  align-items: flex-end;
  gap: 12px;
  padding: 10px 14px;

  @media (max-width: ${MOBILE_BREAKPOINT_PX}px) {
    gap: 6px;
  }
`;

const AttachBtn = styled(Button)`
  flex-shrink: 0;
`;

const TextArea = styled.textarea<{ $steward: boolean }>`
  all: unset;
  flex: 1;
  min-width: 0;
  font-size: ${({ $steward }) => $steward ? '18px' : '16px'};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.text};
  min-height: 30px;
  max-height: 150px;
  resize: none;
  line-height: 1.5;

  /* The composer frame supplies the focus indication around the whole control. */
  &:focus-visible { outline: none; }

  &::placeholder { color: ${({ theme }) => theme.colors.subtleText}; }
`;

const SendBtn = styled(Button)`
  flex-shrink: 0;
`;

const DragOverlay = styled.div`
  position: absolute;
  inset: 0;
  z-index: 10;
  display: flex;
  align-items: center;
  justify-content: center;
  background: ${({ theme }) => theme.colors.overlay};
  border: 2px dashed ${({ theme }) => theme.colors.gold};
  border-radius: ${({ theme }) => theme.radii.lg};
  font-size: ${({ theme }) => theme.fontSizes.md};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.accentText};
`;

const HelperText = styled.div`
  margin: 0 14px;
  padding: 8px 0 10px;
  border-top: 1px solid ${({ theme }) => theme.colors.borderLight};
  font-size: ${({ theme }) => theme.fontSizes.xs};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.metadataText};
  text-align: center;

  /* Keyboard hints (Enter / Shift+Enter / drag & drop) mean nothing on a
   * phone; they and their rule hide below the breakpoint. */
  @media (max-width: ${MOBILE_BREAKPOINT_PX}px) {
    display: none;
  }
`;

function isLocalBrowserHostname(hostname: string): boolean {
  return hostname === 'localhost' || hostname === '127.0.0.1' || hostname === '::1';
}

/* ---- component ---- */

export function ChatForm({
  steward = false,
  compact = false,
  draft,
  onDraftChange,
  onSend,
  acknowledgesSubmission = false,
  onCancel,
  isLoading = false,
  placeholder,
  autoFocus = true,
  modelLabel,
  onOpenModelPicker,
  modelSelector,
  ttftMs,
  tps,
  contextLength = 0,
  showThinkingToggle = false,
  thinkingEnabled = false,
  onToggleThinking,
  reasoningEffortLevels = [],
  reasoningEffort = null,
  onSelectReasoningEffort,
  supportsImageAttachments = false,
  supportsTextAttachments = false,
  supportsPdfAttachments = false,
  attachmentContext,
  canSendMessages = true,
  transcriptionModels = [],
  realtimeTranscriptionAvailable = false,
  speechModels = [],
  selectedTranscriptionModelId = null,
  selectedSpeechModelId = null,
  selectedVoice = null,
  voiceOptions = [],
  fixedSpeechVoiceLabel,
  isVoiceCatalogLoading = false,
  referenceAudioFile = null,
  referenceAudioText = '',
  autoSpeakAssistant = false,
  narrateCodeBlocks = true,
  realtimeVoiceEnabled = true,
  autoSubmitVoice = false,
  isSpeaking = false,
  voiceError = null,
  onSelectTranscriptionModel,
  onSelectSpeechModel,
  onSelectedVoiceChange,
  onReferenceAudioChange,
  onReferenceAudioTextChange,
  onAutoSpeakAssistantChange,
  onNarrateCodeBlocksChange,
  onRealtimeVoiceEnabledChange,
  onAutoSubmitVoiceChange,
  onRealtimeTranscript,
  onTranscribeAudio,
  onSpeakText,
  onStopSpeaking,
  className,
}: ChatFormProps) {
  const { t } = useSkulkTranslation();
  const [localMessage, setLocalMessage] = useState('');
  const message = draft ?? localMessage;
  const messageRef = useRef(message);
  messageRef.current = message;
  const setMessage = useCallback((next: string | ((previous: string) => string)) => {
    const value = typeof next === 'function' ? next(messageRef.current) : next;
    messageRef.current = value;
    if (onDraftChange) onDraftChange(value);
    else setLocalMessage(value);
  }, [onDraftChange]);
  const [files, setFiles] = useState<ChatUploadedFile[]>([]);
  const [isDragOver, setIsDragOver] = useState(false);
  const [attachmentError, setAttachmentError] = useState<string | null>(null);
  const [isPreparingAttachments, setIsPreparingAttachments] = useState(false);
  const preparingAttachments = useRef(false);
  const attachmentContextRef = useRef(attachmentContext);
  attachmentContextRef.current = attachmentContext;
  const mounted = useRef(true);
  const [isStartingRecording, setIsStartingRecording] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [mediaError, setMediaError] = useState<string | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const referenceAudioInputRef = useRef<HTMLInputElement>(null);
  const filesRef = useRef<ChatUploadedFile[]>([]);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const realtimeSocketRef = useRef<RealtimeTranscriptionSocket | null>(null);
  const realtimeConversationRef = useRef<RealtimeConversationSocket | null>(null);
  const realtimeCommitSocketRef = useRef<RealtimeTranscriptionSocket | null>(null);
  const realtimeCaptureRef = useRef<RealtimePcmCapture | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const recordingCancelledRef = useRef(false);
  const recordingStartingRef = useRef(false);
  const conversationStoppingRef = useRef(false);
  const componentMountedRef = useRef(true);
  const onRealtimeTranscriptRef = useRef(onRealtimeTranscript);
  const submitRealtimeTranscriptRef = useRef(false);
  const recordingStartedAtRef = useRef(0);
  const recordingTimerRef = useRef<number | null>(null);

  const supportsAttachments = supportsImageAttachments || supportsTextAttachments || supportsPdfAttachments;
  const unsupportedAttachments = files.some(file => file.type.startsWith('image/')
    ? !supportsImageAttachments : chatDocumentKind(file.name) === 'text' ? !supportsTextAttachments : !supportsPdfAttachments);
  const canSend = canSendMessages && !isPreparingAttachments && !unsupportedAttachments && (message.trim().length > 0 || files.length > 0);
  const submissionAvailable = useRef(false);
  submissionAvailable.current = canSendMessages && !isLoading && !unsupportedAttachments;
  const inputPlaceholder = placeholder ?? t('chat.form.placeholder', 'Type a message...');
  const selectedTranscriptionId = selectedTranscriptionModelId ?? transcriptionModels[0]?.modelId ?? null;
  const selectedTranscriptionModel = transcriptionModels.find(
    (model) => model.modelId === selectedTranscriptionId,
  );
  const selectedSpeechId = selectedSpeechModelId ?? speechModels[0]?.modelId ?? null;
  const selectedSpeechModel = speechModels.find(
    (model) => model.modelId === selectedSpeechId,
  );
  const secureRecordingContext = typeof window === 'undefined'
    || window.isSecureContext
    || isLocalBrowserHostname(window.location.hostname);
  const microphoneAvailable = secureRecordingContext
    && typeof navigator !== 'undefined'
    && Boolean(navigator.mediaDevices?.getUserMedia);
  const useRealtimeTranscription = Boolean(
    realtimeTranscriptionAvailable && selectedTranscriptionModel?.supportsRealtime,
  );
  const realtimeCaptureAvailable = microphoneAvailable
    && typeof AudioContext !== 'undefined'
    && typeof AudioWorkletNode !== 'undefined';
  const batchCaptureAvailable = microphoneAvailable
    && typeof MediaRecorder !== 'undefined'
    && Boolean(onTranscribeAudio);
  const captureMode = selectTranscriptionCaptureMode(
    useRealtimeTranscription,
    realtimeCaptureAvailable,
    batchCaptureAvailable,
  );
  const browserRecordingAvailable = captureMode !== null;
  const useRealtimeCapture = captureMode === 'realtime';
  const useRealtimeConversation = useRealtimeCapture && realtimeVoiceEnabled;
  const submitRealtimeTranscript = autoSubmitVoice && canSendMessages && !isLoading;
  useEffect(() => {
    submitRealtimeTranscriptRef.current = submitRealtimeTranscript;
  }, [submitRealtimeTranscript]);
  useEffect(() => {
    onRealtimeTranscriptRef.current = onRealtimeTranscript;
  }, [onRealtimeTranscript]);
  const recordingUnavailableReason = !secureRecordingContext
    ? t('chat.form.voiceErrors.secureContextRequired', 'Microphone requires HTTPS or localhost.')
    : !browserRecordingAvailable
      ? t('chat.form.voiceErrors.unsupportedRecording', 'Browser audio recording is unavailable.')
      : null;
  const speechReady = Boolean(
    selectedSpeechId
    && onSpeakText
    && (
      !selectedSpeechModel?.supportsVoiceListing
      || (!isVoiceCatalogLoading && voiceOptions.length > 0)
    ),
  );
  // The button stays usable when the browser refuses recording, so pressing it
  // says why. A plain HTTP address, the usual way in, is one such case.
  const transcriptionReady = Boolean(selectedTranscriptionId);
  const canSpeakDraft = speechReady && message.trim().length > 0
    && !isStartingRecording && !isRecording && !isTranscribing;
  const displayVoiceError = mediaError ?? voiceError;
  const showVoiceControls = transcriptionModels.length > 0 || speechModels.length > 0 || Boolean(displayVoiceError);
  const startRecordingLabel = useRealtimeCapture
    ? t('chat.form.startRealtimeTranscription', 'Start realtime transcription')
    : t('chat.form.startRecording', 'Start recording');
  const recordingButtonLabel = transcriptionReady && recordingUnavailableReason
    ? `${startRecordingLabel}. ${recordingUnavailableReason}`
    : startRecordingLabel;

  const selectReferenceAudio = useCallback((file: File | null) => {
    if (file && file.size > MAX_REFERENCE_AUDIO_BYTES) {
      setMediaError(t(
        'chat.form.voiceErrors.referenceAudioTooLarge',
        'Reference audio must be 25 MiB or smaller.',
      ));
      return;
    }
    setMediaError(null);
    onReferenceAudioChange?.(file);
    onReferenceAudioTextChange?.('');
  }, [onReferenceAudioChange, onReferenceAudioTextChange, t]);

  // Auto-resize textarea
  const resize = useCallback(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 150)}px`;
  }, []);

  useEffect(() => {
    resize();
  }, [message, resize]);

  const stopRecordingTimer = useCallback(() => {
    if (recordingTimerRef.current !== null) {
      window.clearInterval(recordingTimerRef.current);
      recordingTimerRef.current = null;
    }
  }, []);

  const cleanupRecordingResources = useCallback(() => {
    stopRecordingTimer();
    mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
    mediaStreamRef.current = null;
    mediaRecorderRef.current = null;
    if (componentMountedRef.current) {
      setIsRecording(false);
      setRecordingSeconds(0);
    }
  }, [stopRecordingTimer]);

  const appendTranscript = useCallback((transcript: string) => {
    const trimmed = transcript.trim();
    if (!trimmed) return;
    setMessage((prev) => {
      const current = prev.trimEnd();
      if (!current) return trimmed;
      return `${current}\n${trimmed}`;
    });
  }, [setMessage]);

  const startRecording = useCallback(async () => {
    if (
      !transcriptionReady
      || isLoading
      || isTranscribing
      || recordingStartingRef.current
    ) return;
    if (!secureRecordingContext) {
      setMediaError(t('chat.form.voiceErrors.secureContextRequired', 'Microphone requires HTTPS or localhost.'));
      return;
    }
    if (
      typeof navigator === 'undefined'
      || !navigator.mediaDevices?.getUserMedia
      || captureMode === null
    ) {
      setMediaError(t('chat.form.voiceErrors.unsupportedRecording', 'Browser audio recording is unavailable.'));
      return;
    }

    recordingStartingRef.current = true;
    setIsStartingRecording(true);
    try {
      setMediaError(null);
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!componentMountedRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      mediaStreamRef.current = stream;
      if (useRealtimeConversation && selectedTranscriptionId) {
        let capture: RealtimePcmCapture | null = null;
        const socket = new RealtimeConversationSocket({
          transcriptionModelId: selectedTranscriptionId,
          onSpeechStarted: onStopSpeaking,
          onTranscript: (text, final) => {
            if (realtimeConversationRef.current !== socket) return;
            const shouldSubmit = submitRealtimeTranscriptRef.current;
            if (!text.trim()) {
              if (final && conversationStoppingRef.current) {
                finishConversation();
              }
              return;
            }
            if (final && shouldSubmit) {
              socket.setInputPaused(true);
              capture?.setEnabled(false);
            }
            setMessage(final && shouldSubmit ? '' : text);
            onRealtimeTranscriptRef.current?.(text, final);
            if (final && conversationStoppingRef.current) {
              finishConversation();
            }
          },
          onError: (error) => {
            if (realtimeConversationRef.current !== socket) return;
            setMediaError(error.message);
            finishConversation();
            stream.getTracks().forEach((track) => track.stop());
            void capture?.stop();
          },
        });
        const finishConversation = () => {
          if (realtimeConversationRef.current !== socket) return;
          realtimeConversationRef.current = null;
          mediaStreamRef.current = null;
          conversationStoppingRef.current = false;
          socket.close();
          stopRecordingTimer();
          setIsRecording(false);
          setIsTranscribing(false);
          setRecordingSeconds(0);
        };
        realtimeConversationRef.current = socket;
        conversationStoppingRef.current = false;
        try {
          await socket.connect();
          capture = await RealtimePcmCapture.start(stream, (samples, sampleRate) => {
            try {
              socket.append(samples, sampleRate);
            } catch (error) {
              if (realtimeConversationRef.current !== socket) return;
              const messageText = error instanceof Error
                ? error.message
                : t('chat.form.voiceErrors.recordingFailed', 'Recording failed.');
              setMediaError(messageText);
              finishConversation();
              void capture?.stop();
            }
          });
          if (!await finalizeRealtimeCaptureStartup(
            capture,
            componentMountedRef.current,
            realtimeConversationRef.current === socket,
          )) return;
        } catch (error) {
          realtimeConversationRef.current = null;
          mediaStreamRef.current = null;
          socket.close();
          stream.getTracks().forEach((track) => track.stop());
          throw error;
        }
        realtimeCaptureRef.current = capture;
        recordingStartedAtRef.current = Date.now();
        setIsRecording(true);
        setRecordingSeconds(0);
        stopRecordingTimer();
        recordingTimerRef.current = window.setInterval(() => {
          setRecordingSeconds(Math.floor((Date.now() - recordingStartedAtRef.current) / 1000));
        }, 250);
        return;
      }
      if (useRealtimeCapture && selectedTranscriptionId) {
        let capture: RealtimePcmCapture | null = null;
        const socket = new RealtimeTranscriptionSocket({
          modelId: selectedTranscriptionId,
          onError: (error) => {
            if (realtimeSocketRef.current !== socket) return;
            realtimeSocketRef.current = null;
            realtimeCaptureRef.current = null;
            mediaStreamRef.current = null;
            stopRecordingTimer();
            setIsRecording(false);
            setRecordingSeconds(0);
            setMediaError(error.message);
            stream.getTracks().forEach((track) => track.stop());
            void capture?.stop();
          },
        });
        realtimeSocketRef.current = socket;
        try {
          await socket.connect();
          capture = await RealtimePcmCapture.start(stream, (samples, sampleRate) => {
            try {
              socket.append(samples, sampleRate);
            } catch (error) {
              const messageText = error instanceof Error
                ? error.message
                : t('chat.form.voiceErrors.recordingFailed', 'Recording failed.');
              if (
                componentMountedRef.current
                && realtimeSocketRef.current === socket
              ) {
                realtimeSocketRef.current = null;
                realtimeCaptureRef.current = null;
                mediaStreamRef.current = null;
                stopRecordingTimer();
                setIsRecording(false);
                setRecordingSeconds(0);
                stream.getTracks().forEach((track) => track.stop());
                void capture?.stop();
                setMediaError(messageText);
              }
              socket.cancel();
            }
          });
          if (!await finalizeRealtimeCaptureStartup(
            capture,
            componentMountedRef.current,
            realtimeSocketRef.current === socket,
          )) {
            return;
          }
        } catch (error) {
          realtimeSocketRef.current = null;
          mediaStreamRef.current = null;
          socket.cancel();
          stream.getTracks().forEach((track) => track.stop());
          throw error;
        }
        realtimeCaptureRef.current = capture;
        recordingStartedAtRef.current = Date.now();
        setIsRecording(true);
        setRecordingSeconds(0);
        stopRecordingTimer();
        recordingTimerRef.current = window.setInterval(() => {
          setRecordingSeconds(Math.floor((Date.now() - recordingStartedAtRef.current) / 1000));
        }, 250);
        return;
      }

      const recorder = new MediaRecorder(stream);
      mediaStreamRef.current = stream;
      mediaRecorderRef.current = recorder;
      audioChunksRef.current = [];
      recordingCancelledRef.current = false;
      recordingStartedAtRef.current = Date.now();

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      recorder.onerror = () => {
        recordingCancelledRef.current = true;
        setMediaError(t('chat.form.voiceErrors.recordingFailed', 'Recording failed.'));
        if (recorder.state === 'inactive') {
          cleanupRecordingResources();
          return;
        }

        try {
          recorder.stop();
        } catch {
          cleanupRecordingResources();
        }
      };

      recorder.onstop = () => {
        const chunks = [...audioChunksRef.current];
        const cancelled = recordingCancelledRef.current;
        const mimeType = recorder.mimeType || chunks[0]?.type || 'audio/webm';
        cleanupRecordingResources();
        audioChunksRef.current = [];

        if (cancelled || chunks.length === 0 || !onTranscribeAudio) return;

        const audio = new Blob(chunks, { type: mimeType });
        setIsTranscribing(true);
        void onTranscribeAudio(audio)
          .then(appendTranscript)
          .catch((error: unknown) => {
            const messageText = error instanceof Error
              ? error.message
              : t('chat.form.voiceErrors.transcriptionFailed', 'Transcription failed.');
            setMediaError(messageText);
          })
          .finally(() => setIsTranscribing(false));
      };

      recorder.start();
      setIsRecording(true);
      setRecordingSeconds(0);
      stopRecordingTimer();
      recordingTimerRef.current = window.setInterval(() => {
        setRecordingSeconds(Math.floor((Date.now() - recordingStartedAtRef.current) / 1000));
      }, 250);
    } catch (error) {
      cleanupRecordingResources();
      if (!componentMountedRef.current) return;
      const messageText = error instanceof DOMException && error.name === 'NotAllowedError'
        ? t('chat.form.voiceErrors.microphoneDenied', 'Microphone permission denied.')
        : error instanceof Error
          ? error.message
          : t('chat.form.voiceErrors.microphoneUnavailable', 'Microphone unavailable.');
      setMediaError(messageText);
    } finally {
      recordingStartingRef.current = false;
      if (componentMountedRef.current) setIsStartingRecording(false);
    }
  }, [
    setMessage,
    appendTranscript,
    cleanupRecordingResources,
    isLoading,
    isTranscribing,
    onTranscribeAudio,
    secureRecordingContext,
    selectedTranscriptionId,
    stopRecordingTimer,
    t,
    transcriptionReady,
    captureMode,
    onStopSpeaking,
    useRealtimeConversation,
    useRealtimeCapture,
  ]);

  const stopRecording = useCallback((cancelled: boolean) => {
    const conversationSocket = realtimeConversationRef.current;
    if (conversationSocket) {
      const realtimeCapture = realtimeCaptureRef.current;
      realtimeCaptureRef.current = null;
      mediaStreamRef.current = null;
      stopRecordingTimer();
      setIsRecording(false);
      setRecordingSeconds(0);
      void realtimeCapture?.stop();
      if (cancelled) {
        realtimeConversationRef.current = null;
        conversationStoppingRef.current = false;
        conversationSocket.close();
        return;
      }
      conversationStoppingRef.current = true;
      setIsTranscribing(true);
      const committed = conversationSocket.commitTurn();
      if (!committed && !conversationSocket.hasActiveResponse()) {
        realtimeConversationRef.current = null;
        conversationStoppingRef.current = false;
        conversationSocket.close();
        setIsTranscribing(false);
      }
      return;
    }
    const realtimeSocket = realtimeSocketRef.current;
    if (realtimeSocket) {
      const realtimeCapture = realtimeCaptureRef.current;
      realtimeSocketRef.current = null;
      realtimeCaptureRef.current = null;
      mediaStreamRef.current = null;
      stopRecordingTimer();
      setIsRecording(false);
      setRecordingSeconds(0);
      if (!cancelled) realtimeCommitSocketRef.current = realtimeSocket;
      void (async () => {
        await realtimeCapture?.stop();
        if (cancelled) {
          realtimeSocket.cancel();
          return;
        }
        if (!componentMountedRef.current) {
          realtimeCommitSocketRef.current = null;
          realtimeSocket.cancel();
          return;
        }
        setIsTranscribing(true);
        try {
          const transcript = await realtimeSocket.commit();
          if (componentMountedRef.current) appendTranscript(transcript);
        } catch (error) {
          const messageText = error instanceof Error
            ? error.message
            : t('chat.form.voiceErrors.transcriptionFailed', 'Transcription failed.');
          if (componentMountedRef.current) setMediaError(messageText);
        } finally {
          if (realtimeCommitSocketRef.current === realtimeSocket) {
            realtimeCommitSocketRef.current = null;
          }
          if (componentMountedRef.current) setIsTranscribing(false);
        }
      })();
      return;
    }

    const recorder = mediaRecorderRef.current;
    if (!recorder) return;
    recordingCancelledRef.current = cancelled;
    if (recorder.state === 'inactive') {
      cleanupRecordingResources();
      return;
    }
    recorder.stop();
  }, [appendTranscript, cleanupRecordingResources, stopRecordingTimer, t]);

  useEffect(() => {
    componentMountedRef.current = true;
    return () => {
      componentMountedRef.current = false;
      stopRecordingTimer();
      recordingStartingRef.current = false;
      const mediaStream = mediaStreamRef.current;
      const realtimeSocket = realtimeSocketRef.current;
      const realtimeCommitSocket = realtimeCommitSocketRef.current;
      const realtimeConversation = realtimeConversationRef.current;
      const realtimeCapture = realtimeCaptureRef.current;
      mediaStreamRef.current = null;
      realtimeSocketRef.current = null;
      realtimeCommitSocketRef.current = null;
      realtimeConversationRef.current = null;
      realtimeCaptureRef.current = null;
      mediaStream?.getTracks().forEach((track) => track.stop());
      realtimeSocket?.cancel();
      realtimeCommitSocket?.cancel();
      realtimeConversation?.close();
      void realtimeCapture?.stop();
    };
  }, [stopRecordingTimer]);

  // Refocus after loading completes
  const prevLoading = useRef(isLoading);
  useEffect(() => {
    if (prevLoading.current && !isLoading) {
      setTimeout(() => textareaRef.current?.focus(), 10);
    }
    prevLoading.current = isLoading;
  }, [isLoading]);

  useEffect(() => {
    filesRef.current = files;
  }, [files]);

  const clearFiles = useCallback(() => {
    setFiles((prev) => {
      prev.forEach((file) => {
        if (file.preview) URL.revokeObjectURL(file.preview);
      });
      return [];
    });
  }, []);

  useEffect(() => {
    if (!supportsAttachments) {
      setIsDragOver(false);
    }
  }, [supportsAttachments]);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      filesRef.current.forEach((file) => {
        if (file.preview) URL.revokeObjectURL(file.preview);
      });
    };
  }, []);

  const handleSubmit = useCallback(
    (e?: React.FormEvent) => {
      e?.preventDefault();
      if (isLoading || !canSend || preparingAttachments.current) return;
      const context = attachmentContext;
      const draft = message;
      preparingAttachments.current = true;
      setIsPreparingAttachments(true);
      setAttachmentError(null);
      void (async () => {
        let prepared: ChatUploadedFile[] = [];
        let submitted = false;
        let cleanupFailed = false;
        const discardPrepared = async () => {
          try { await removeChatDocuments(prepared.flatMap(file => file.documentId ? [file.documentId] : [])); }
          catch {
            cleanupFailed = true;
            console.warn('Prepared chat document cleanup is unavailable.');
          }
        };
        try {
          prepared = await storeChatDocuments(files);
          if (!mounted.current || context !== attachmentContextRef.current) {
            await discardPrepared();
            if (cleanupFailed && mounted.current) setAttachmentError('Prepared documents could not be removed from local browser storage.');
            return;
          }
          if (!submissionAvailable.current) {
            throw new Error('The conversation is no longer ready to send. Your draft and selected files were retained.');
          }
          realtimeConversationRef.current?.setInputPaused(true);
          realtimeCaptureRef.current?.setEnabled(false);
          const acceptance = onSend(draft.trim(), prepared);
          // Explicit preparation acknowledgments retain text drafts on lock or
          // custody refusal. Legacy handlers may return the entire generation.
          if (acknowledgesSubmission || prepared.some(file => file.documentId)) await acceptance;
          submitted = true;
          if (messageRef.current === draft) setMessage('');
          clearFiles();
          if (textareaRef.current) textareaRef.current.style.height = 'auto';
        } catch (error) {
          if (!submitted) await discardPrepared();
          if (mounted.current) setAttachmentError((error instanceof Error ? error.message : 'Could not prepare attachments.')
            + (cleanupFailed ? ' Prepared documents could not be removed from local browser storage.' : ''));
        } finally {
          preparingAttachments.current = false;
          if (mounted.current) setIsPreparingAttachments(false);
        }
      })();
    },
    [isLoading, canSend, message, files, onSend, acknowledgesSubmission, clearFiles, setMessage, attachmentContext],
  );

  useEffect(() => {
    const microphonePaused = isLoading || isSpeaking;
    realtimeConversationRef.current?.setInputPaused(microphonePaused);
    realtimeCaptureRef.current?.setEnabled(!microphonePaused);
  }, [isLoading, isSpeaking]);

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
      if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
        e.preventDefault();
        handleSubmit();
      }
    },
    [handleSubmit],
  );

  const addFiles = useCallback((fileList: File[]) => {
    if (preparingAttachments.current) return;
    try {
      for (const file of fileList) {
        if (file.type.startsWith('image/') && supportsImageAttachments) continue;
        const kind = chatDocumentKind(file.name);
        if (!kind || !(kind === 'text' ? supportsTextAttachments : supportsPdfAttachments)) {
          throw new Error('The selected model does not support this attachment type.');
        }
        validateChatDocument(file);
      }
      if ([...files, ...fileList].filter(file => !file.type.startsWith('image/')).length > MAX_CHAT_DOCUMENTS) {
        throw new Error('Attach at most eight documents per message.');
      }
    } catch (error) {
      setAttachmentError(error instanceof Error ? error.message : 'Invalid attachment.');
      return;
    }
    setAttachmentError(null);
    const newFiles: ChatUploadedFile[] = fileList.map((f) => ({
      id: `file-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: f.name,
      type: f.type,
      size: f.size,
      file: f,
      preview: f.type.startsWith('image/') ? URL.createObjectURL(f) : undefined,
    }));
    setFiles((prev) => [...prev, ...newFiles]);
  }, [files, supportsImageAttachments, supportsTextAttachments, supportsPdfAttachments]);

  // Drag and drop
  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    if (!supportsAttachments) return;
    setIsDragOver(true);
  }, [supportsAttachments]);

  const handleDragLeave = useCallback(() => setIsDragOver(false), []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    if (!supportsAttachments) return;
    const dropped = Array.from(e.dataTransfer.files);
    addFiles(dropped);
  }, [addFiles, supportsAttachments]);

  const removeFile = useCallback((id: string) => {
    if (preparingAttachments.current) return;
    setAttachmentError(null);
    setFiles((prev) => {
      const file = prev.find((f) => f.id === id);
      if (file?.preview) URL.revokeObjectURL(file.preview);
      return prev.filter((f) => f.id !== id);
    });
  }, []);

  const formatRecordingSeconds = (seconds: number) => {
    const minutes = Math.floor(seconds / 60).toString().padStart(2, '0');
    const remaining = (seconds % 60).toString().padStart(2, '0');
    return `${minutes}:${remaining}`;
  };

  // One accepted level leaves nothing to choose.
  const showReasoningEffort = reasoningEffortLevels.length > 1;
  const showHeader = modelLabel || modelSelector || showThinkingToggle || showReasoningEffort || ttftMs != null || tps != null || contextLength > 0;

  return (
    <Form
      className={className}
      $dragOver={isDragOver}
      $steward={steward}
      onSubmit={handleSubmit}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >

      {isDragOver && <DragOverlay>{t('chat.form.dropFilesHere', 'Drop files here')}</DragOverlay>}

      {/* Header: model + thinking + stats */}
      {showHeader && (
        <HeaderRow>
          {(modelLabel || modelSelector) && (
            <ModelLine>
              <span>{t('chat.form.modelLabel', 'Model:')}</span>
              {modelSelector ?? <ModelBtn type="button" onClick={onOpenModelPicker}>{modelLabel}</ModelBtn>}
            </ModelLine>
          )}
          {contextLength > 0 && (
            <Stat>
              {t('chat.form.contextShort', '{count}K ctx', { count: (contextLength / 1024).toFixed(0) })}
            </Stat>
          )}
          {showThinkingToggle && (
            <ThinkingBtn type="button" $active={thinkingEnabled} onClick={onToggleThinking}>
              {t('chat.form.thinking', 'Thinking')}
            </ThinkingBtn>
          )}
          {showReasoningEffort && (
            // A group of toggle buttons, not a radio group: each level is its
            // own Tab stop activated with Enter or Space, which is what the
            // pressed state promises. A radio role would promise arrow keys.
            <EffortGroup role="group" aria-label={t('chat.form.reasoningEffort.label', 'Reasoning effort')}>
              {reasoningEffortLevels.map((level) => (
                <ThinkingBtn
                  key={level}
                  type="button"
                  aria-pressed={level === reasoningEffort}
                  $active={level === reasoningEffort}
                  onClick={() => onSelectReasoningEffort?.(level)}
                >
                  {reasoningEffortLabel(level, t)}
                </ThinkingBtn>
              ))}
            </EffortGroup>
          )}
          <Spacer />
          {ttftMs != null && (
            <Stat>
              {t('chat.form.ttftLabel', 'TTFT')} <StatValue>{ttftMs.toFixed(1)}{t('chat.form.milliseconds', 'ms')}</StatValue>
            </Stat>
          )}
          {tps != null && (
            <Stat>
              {t('chat.form.tpsLabel', 'TPS')} <StatValue>{tps.toFixed(1)} {t('chat.form.tokensPerSecond', 'tok/s')}</StatValue>{' '}
              ({(1000 / tps).toFixed(1)} {t('chat.form.millisecondsPerToken', 'ms/tok')})
            </Stat>
          )}
        </HeaderRow>
      )}

      {showVoiceControls && (
        <VoiceRow>
          <VoiceGroup>
            <VoiceLabel>{t('chat.form.sttLabel', 'STT')}</VoiceLabel>
            <VoiceSelect
              value={selectedTranscriptionId ?? ''}
              disabled={transcriptionModels.length === 0 || isStartingRecording || isRecording || isTranscribing}
              onValueChange={(selectedValue) => onSelectTranscriptionModel?.(selectedValue || null)}
              aria-label={t('chat.form.selectTranscriptionModel', 'Select transcription model')}
            >
              {transcriptionModels.length === 0 ? (
                <option value="">{t('chat.form.noTranscriptionModels', 'No STT')}</option>
              ) : (
                transcriptionModels.map((model) => (
                  <option key={model.modelId} value={model.modelId}>
                    {model.label}
                  </option>
                ))
              )}
            </VoiceSelect>
            {isRecording ? (
              <>
                <VoiceIconBtn
                  variant="danger"
                  size="sm"
                  icon
                  type="button"
                  onClick={() => stopRecording(false)}
                  aria-label={t('chat.form.stopRecording', 'Stop recording')}
                  title={t('chat.form.stopRecording', 'Stop recording')}
                  $active
                >
                  <FiSquare size={14} />
                </VoiceIconBtn>
                <VoiceIconBtn
                  variant="ghost"
                  size="sm"
                  icon
                  type="button"
                  onClick={() => stopRecording(true)}
                  aria-label={t('chat.form.cancelRecording', 'Cancel recording')}
                  title={t('chat.form.cancelRecording', 'Cancel recording')}
                >
                  <FiX size={15} />
                </VoiceIconBtn>
                <VoiceStatus>{formatRecordingSeconds(recordingSeconds)}</VoiceStatus>
              </>
            ) : (
              <VoiceIconBtn
                variant="ghost"
                size="sm"
                icon
                type="button"
                loading={isStartingRecording || isTranscribing}
                disabled={!transcriptionReady || isLoading || isStartingRecording}
                onClick={startRecording}
                aria-label={recordingButtonLabel}
                title={recordingButtonLabel}
              >
                <FiMic size={16} />
              </VoiceIconBtn>
            )}
            {selectedTranscriptionModel?.supportsRealtime && realtimeTranscriptionAvailable && (
              <VoiceToggle
                type="button"
                disabled={isStartingRecording || isRecording || isTranscribing}
                $active={realtimeVoiceEnabled}
                aria-pressed={realtimeVoiceEnabled}
                onClick={() => onRealtimeVoiceEnabledChange?.(!realtimeVoiceEnabled)}
              >
                {t('chat.form.realtime', 'Realtime')}
              </VoiceToggle>
            )}
            {useRealtimeConversation && canSendMessages && (
              <VoiceToggle
                type="button"
                disabled={isStartingRecording || isRecording || isTranscribing}
                $active={autoSubmitVoice}
                aria-pressed={autoSubmitVoice}
                onClick={() => onAutoSubmitVoiceChange?.(!autoSubmitVoice)}
              >
                {t('chat.form.autoSubmit', 'Auto-send')}
              </VoiceToggle>
            )}
          </VoiceGroup>

          <VoiceGroup>
            <VoiceLabel>{t('chat.form.ttsLabel', 'TTS')}</VoiceLabel>
            {fixedSpeechVoiceLabel ? (
              <VoiceStatus>{fixedSpeechVoiceLabel}</VoiceStatus>
            ) : (
              <VoiceSelect
                value={selectedSpeechId ?? ''}
                disabled={speechModels.length === 0}
                onValueChange={(selectedValue) => onSelectSpeechModel?.(selectedValue || null)}
                aria-label={t('chat.form.selectSpeechModel', 'Select speech model')}
              >
                {speechModels.length === 0 ? (
                  <option value="">{t('chat.form.noSpeechModels', 'No TTS')}</option>
                ) : (
                  speechModels.map((model) => (
                    <option key={model.modelId} value={model.modelId}>
                      {model.label}
                    </option>
                  ))
                )}
              </VoiceSelect>
            )}
            {!fixedSpeechVoiceLabel
              && speechModels.length > 0
              && selectedSpeechModel?.supportsVoiceListing && (
                <VoiceSelect
                  value={voiceOptions.some((voice) => voice.id === selectedVoice) ? selectedVoice ?? '' : ''}
                  disabled={isVoiceCatalogLoading}
                  onValueChange={(selectedValue) => onSelectedVoiceChange?.(selectedValue || null)}
                  aria-label={t('chat.form.voiceName', 'Voice')}
                >
                  <option value="">
                    {isVoiceCatalogLoading
                      ? t('chat.form.loadingVoices', 'Loading voices...')
                      : t('chat.form.autoVoice', 'Auto (match language)')}
                  </option>
                  {voiceOptions.map((voice) => (
                    <option key={voice.id} value={voice.id}>
                      {voice.preferredLanguages.length > 0
                        ? `${voice.name} (${voice.preferredLanguages.join(', ')})`
                        : voice.name}
                    </option>
                  ))}
                </VoiceSelect>
              )}
            <VoiceToggle
              type="button"
              disabled={!speechReady}
              $active={autoSpeakAssistant}
              aria-pressed={autoSpeakAssistant}
              onClick={() => onAutoSpeakAssistantChange?.(!autoSpeakAssistant)}
            >
              {t('chat.form.autoSpeak', 'Auto')}
            </VoiceToggle>
            {autoSpeakAssistant && (
              <VoiceToggle
                type="button"
                disabled={!speechReady}
                $active={narrateCodeBlocks}
                aria-pressed={narrateCodeBlocks}
                onClick={() => onNarrateCodeBlocksChange?.(!narrateCodeBlocks)}
                title={t(
                  'chat.form.narrateCodeTitle',
                  'Speak short interjections while a code block streams instead of staying silent',
                )}
              >
                {t('chat.form.narrateCode', 'Narrate code')}
              </VoiceToggle>
            )}
            {isSpeaking ? (
              <VoiceIconBtn
                variant="ghost"
                size="sm"
                icon
                type="button"
                onClick={onStopSpeaking}
                aria-label={t('chat.form.stopSpeech', 'Stop speech')}
                title={t('chat.form.stopSpeech', 'Stop speech')}
                $active
              >
                <FiVolumeX size={16} />
              </VoiceIconBtn>
            ) : (
              <VoiceIconBtn
                variant="ghost"
                size="sm"
                icon
                type="button"
                disabled={!canSpeakDraft}
                onClick={() => { void onSpeakText?.(message.trim()); }}
                aria-label={t('chat.form.speakDraft', 'Speak draft')}
                title={t('chat.form.speakDraft', 'Speak draft')}
              >
                <FiVolume2 size={16} />
              </VoiceIconBtn>
            )}
          </VoiceGroup>

          {selectedSpeechModel?.supportsReferenceAudio && (
            <ReferenceAudioGroup>
              <VoiceLabel>{t('chat.form.referenceLabel', 'Reference')}</VoiceLabel>
              <VoiceIconBtn
                variant="ghost"
                size="sm"
                icon
                type="button"
                disabled={isLoading || isSpeaking}
                onClick={() => referenceAudioInputRef.current?.click()}
                aria-label={t('chat.form.chooseReferenceAudio', 'Choose reference audio')}
                title={t('chat.form.chooseReferenceAudio', 'Choose reference audio')}
                $active={Boolean(referenceAudioFile)}
              >
                <FiPaperclip size={15} />
              </VoiceIconBtn>
              <input
                ref={referenceAudioInputRef}
                type="file"
                accept="audio/*"
                style={{ display: 'none' }}
                aria-label={t('chat.form.referenceAudioFile', 'Reference audio file')}
                onChange={(event) => {
                  selectReferenceAudio(event.target.files?.[0] ?? null);
                  event.target.value = '';
                }}
              />
              {referenceAudioFile && (
                <>
                  <ReferenceAudioName title={referenceAudioFile.name}>
                    {referenceAudioFile.name}
                  </ReferenceAudioName>
                  <VoiceIconBtn
                    variant="ghost"
                    size="sm"
                    icon
                    type="button"
                    disabled={isLoading || isSpeaking}
                    onClick={() => selectReferenceAudio(null)}
                    aria-label={t('chat.form.removeReferenceAudio', 'Remove reference audio')}
                    title={t('chat.form.removeReferenceAudio', 'Remove reference audio')}
                  >
                    <FiX size={14} />
                  </VoiceIconBtn>
                  <ReferenceTextInput
                    value={referenceAudioText}
                    disabled={isLoading || isSpeaking}
                    onChange={(event) => onReferenceAudioTextChange?.(event.target.value)}
                    placeholder={t('chat.form.referenceTranscriptPlaceholder', 'reference transcript')}
                    aria-label={t('chat.form.referenceTranscript', 'Reference transcript')}
                  />
                </>
              )}
            </ReferenceAudioGroup>
          )}

          {displayVoiceError && <VoiceStatus $error>{displayVoiceError}</VoiceStatus>}
        </VoiceRow>
      )}

      {/* Attachments */}
      {isPreparingAttachments && <VoiceStatus role="status">{t('chat.form.preparingAttachments', 'Preparing attachments…')}</VoiceStatus>}
      {(attachmentError || unsupportedAttachments) && <VoiceStatus role="alert" $error>
        {unsupportedAttachments ? t('chat.form.unsupportedAttachment', 'The selected model does not support these attachments. Choose a compatible model or remove them.') : attachmentError}
      </VoiceStatus>}
      {files.length > 0 && (
        <div style={{ padding: '0 12px' }}>
          <ChatAttachments files={files} onRemove={removeFile} />
        </div>
      )}

      {/* Input row */}
      <InputRow>
        {(!compact || supportsAttachments) && <AttachBtn
          variant="ghost"
          size="sm"
          icon
          type="button"
          onClick={() => fileInputRef.current?.click()}
          disabled={!supportsAttachments || isPreparingAttachments}
          aria-label={t('chat.form.attachFile', 'Attach file')}
        >
          <FiPaperclip size={17} />
        </AttachBtn>}
        <TextArea
          $steward={steward}
          ref={textareaRef}
          value={message}
          onChange={(e) => {
            setMessage(e.target.value);
            resize();
          }}
          onKeyDown={handleKeyDown}
          placeholder={inputPlaceholder}
          rows={1}
          autoFocus={autoFocus}
          aria-label={t('chat.form.message', 'Chat message')}
        />
        {isLoading ? (
          <SendBtn
            variant="danger"
            size="sm"
            icon
            type="button"
            onClick={onCancel}
            aria-label={t('chat.form.cancelGeneration', 'Cancel generation')}
          >
            <FiSquare size={15} />
          </SendBtn>
        ) : (
          <SendBtn
            variant={steward ? "approve" : "solid"}
            size="sm"
            icon
            type="submit"
            disabled={!canSend}
            aria-label={t('chat.form.sendMessage', 'Send message')}
          >
            <FiSend size={15} />
          </SendBtn>
        )}
      </InputRow>

      {!compact && <HelperText>
        {supportsTextAttachments || supportsPdfAttachments
          ? t('chat.form.helperWithDocuments', 'Enter to send - Shift+Enter for new line - Attach supported images, .txt or PDF files')
          : supportsImageAttachments
          ? t(
              'chat.form.helperWithImages',
              'Enter to send - Shift+Enter for new line - Drag & drop images',
            )
          : t('chat.form.helper', 'Enter to send - Shift+Enter for new line')}
      </HelperText>}

      {/* Hidden file input */}
      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept={[...(supportsImageAttachments ? ['image/*'] : []), ...(supportsTextAttachments ? ['.txt', 'text/plain'] : []), ...(supportsPdfAttachments ? ['.pdf', 'application/pdf'] : [])].join(',')}
        style={{ display: 'none' }}
        aria-label={supportsTextAttachments || supportsPdfAttachments ? t('chat.form.documentAttachmentFile', 'Chat attachment file') : t('chat.form.imageAttachmentFile', 'Image attachment file')}
        onChange={(e) => {
          if (e.target.files) addFiles(Array.from(e.target.files));
          e.target.value = '';
        }}
      />
    </Form>
  );
}
