import type { SkulkTranslate } from '../i18n/tolgee';
import type { ChatContinuation } from '../store/chatContinuation';

/** Persisted sentinel used until the first user message can name the thread. */
export const DEFAULT_CONVERSATION_NAME = 'New conversation';

/** User-selected file staged for chat upload before sending. */
export interface ChatUploadedFile {
  id: string;
  name: string;
  type: string;
  size: number;
  /** Browser `File` preserved for local preprocessing before the message is sent. */
  file?: File;
  textContent?: string;
  preview?: string;
  /** Browser-owned IndexedDB document handle, created when the user sends. */
  documentId?: string;
}

/** Audio container formats the dashboard can request from Skulk TTS models. */
export type AudioResponseFormat = 'mp3' | 'wav' | 'flac' | 'ogg' | 'opus' | 'pcm';

/** Mounted speech model option shown by the chat voice controls. */
export interface ChatSpeechModelOption {
  modelId: string;
  label: string;
  defaultResponseFormat?: AudioResponseFormat | null;
  responseFormats: AudioResponseFormat[];
  supportsVoiceListing?: boolean;
  /** Validated card default used when automatic language matching has no match. */
  defaultVoice?: string | null;
  /** Whether the mounted model supports progressive audio generation. */
  supportsStreaming?: boolean;
  /** Whether the model truthfully supports progressive realtime transcription. */
  supportsRealtime?: boolean;
  /** Whether the model accepts request-scoped reference audio for voice conditioning. */
  supportsReferenceAudio?: boolean;
}

/** One stable voice returned by the mounted model's discovery endpoint. */
export interface ChatVoiceOption {
  id: string;
  name: string;
  /** Ordered BCP 47 language tags for which the model recommends this voice. */
  preferredLanguages: string[];
}

/** Attachment persisted on an individual chat message. */
export interface MessageAttachment {
  id: string;
  name: string;
  type: string;
  size?: number;
  preview?: string;
  textContent?: string;
  /** Stable browser-local document handle; bytes stay out of localStorage. */
  documentId?: string;
  /** Request-scoped inline data, hydrated from IndexedDB before submission. */
  fileData?: string;
}

/** One chat message in a conversation, including optional reasoning and token metadata. */
export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: number;
  attachments?: MessageAttachment[];
  thinkingContent?: string;
  /** Exact public assistant/tool turns for explicit continuation, separate from display text. */
  continuationMessages?: Array<Record<string, unknown>>;
  generatedImages?: string[];
  ttftMs?: number;
  tps?: number;
  finishReason?: string;
  /** Why this turn failed. Shown to the person and never sent to a model; `content` keeps only real output. */
  errorMessage?: string;
  tokens?: Array<{
    token: string;
    probability: number;
    logprob: number;
    topLogprobs?: Array<{ token: string; logprob: number }>;
  }>;
}

/** Conversation thread persisted in the dashboard chat store. */
export interface Conversation {
  id: string;
  name: string;
  modelId: string;
  createdAt: number;
  updatedAt: number;
  messages: ChatMessage[];
  summary?: string;
  originNodeId?: string;
  /** Public client scope/receipts only; the signing key stays in IndexedDB. */
  continuation?: ChatContinuation;
}

/** Model metadata needed by the chat UI. */
export interface ChatModelInfo {
  id: string;
  name: string;
  base_model: string;
  storage_size_megabytes: number;
  capabilities: string[];
  family: string;
  quantization: string;
}

/** Classify an uploaded file into the coarse categories used by the chat UI. */
export function getFileCategory(type: string, name: string): 'image' | 'text' | 'pdf' | 'audio' | 'other' {
  if (type.startsWith('image/')) return 'image';
  if (type.startsWith('text/') || name.endsWith('.txt') || name.endsWith('.md') || name.endsWith('.json') || name.endsWith('.csv')) return 'text';
  if (type === 'application/pdf' || name.endsWith('.pdf')) return 'pdf';
  if (type.startsWith('audio/')) return 'audio';
  return 'other';
}

/** Return a small emoji icon used by the chat attachments UI. */
export function getFileIcon(type: string, name: string): string {
  switch (getFileCategory(type, name)) {
    case 'image': return '🖼';
    case 'text': return '📄';
    case 'pdf': return '📑';
    case 'audio': return '🎵';
    default: return '📎';
  }
}

/** Format a byte count into a compact human-readable file-size string. */
export function formatFileSize(bytes: number, t: SkulkTranslate): string {
  if (bytes === 0) return t('fileSize.zeroBytes', '0 B');
  const k = 1024;
  const sizes = [
    t('fileSize.bytesUnit', 'B'),
    t('fileSize.kilobytesUnit', 'KB'),
    t('fileSize.megabytesUnit', 'MB'),
    t('fileSize.gigabytesUnit', 'GB'),
  ];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return t('fileSize.valueWithUnit', '{value} {unit}', {
    value: parseFloat((bytes / Math.pow(k, i)).toFixed(1)),
    unit: sizes[i],
  });
}

/** Shorten long file names while preserving the extension when possible. */
export function truncateFileName(name: string, maxLen = 20): string {
  if (name.length <= maxLen) return name;
  const dotIdx = name.lastIndexOf('.');
  const ext = dotIdx > 0 ? name.slice(dotIdx) : '';
  const available = maxLen - ext.length - 3;
  return name.slice(0, Math.max(1, available)) + '...' + ext;
}
