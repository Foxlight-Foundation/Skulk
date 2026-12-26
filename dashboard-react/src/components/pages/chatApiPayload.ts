// Copyright 2026 Foxlight Foundation

import type { ChatMessage } from '../../types/chat';
import { MAX_CHAT_DOCUMENTS, chatDocumentKind } from '../../store/chatDocuments';

/** One OpenAI-compatible chat message sent by the dashboard. */
export type ApiMessagePayload = Record<string, unknown>;

/** Exact failure texts that earlier releases saved as if the model had written them. */
const SAVED_ERROR = /^Error: (?:generation stalled for more than \d+ seconds\.|web search tool loop exceeded the safety limit\.)$/;
/** The same, but short enough to be a real reply, so these also need proof that no token ever arrived. */
const SAVED_REQUEST_ERROR = /^Error: (?:HTTP \d{3}|Failed to fetch|Load failed)$/;

function isSavedError(message: ChatMessage): boolean {
  return SAVED_ERROR.test(message.content) || (message.ttftMs === undefined && SAVED_REQUEST_ERROR.test(message.content));
}

/** Combine two questions in a row: many chat templates refuse a history whose roles do not alternate. */
function joinQuestions(first: unknown, second: unknown): unknown {
  if (typeof first === 'string' && typeof second === 'string') return `${first}\n\n${second}`;
  const parts = (content: unknown): unknown[] => Array.isArray(content) ? content : [{ type: 'text', text: content }];
  return [...parts(first), ...parts(second)];
}

/**
 * Convert persisted dashboard messages into OpenAI-compatible API messages.
 *
 * Image attachments are emitted as `image_url` content parts before the text
 * part. The data URLs are retained verbatim so the API receives the exact
 * bytes selected by the user.
 *
 * With `options.preserveReasoning`, an assistant message carries its saved
 * reasoning as `reasoning_content`. Send it only for a model whose capability
 * profile reports `preserve_reasoning_history`: such a model is trained to see
 * its earlier reasoning, while for every other model it would only spend
 * context.
 *
 * A failed turn's `errorMessage` is never sent, and a turn that holds nothing
 * else is left out. `options.ordinaryHistory` also leaves out empty replies and
 * errors saved as replies by older releases, then joins questions that end up
 * next to each other. Never set it for a conversation with continuation: its
 * receipts fingerprint the exact messages already sent.
 */
export function buildApiMessages(
  messages: ChatMessage[], documents: { text: boolean; pdf: boolean } = { text: false, pdf: false },
  options: { preserveReasoning?: boolean; ordinaryHistory?: boolean } = {},
): ApiMessagePayload[] {
  let documentCount = 0;
  const payload = messages.flatMap((message): ApiMessagePayload[] => {
    if (message.role === 'assistant' && message.continuationMessages) return message.continuationMessages;
    if (message.role === 'assistant') {
      const empty = !message.content && !(options.preserveReasoning && message.thinkingContent);
      if (empty && (message.errorMessage || options.ordinaryHistory)) return [];
      if (options.ordinaryHistory && isSavedError(message)) return [];
    }
    if (message.attachments?.length) {
      const parts: Array<Record<string, unknown>> = [];
      for (const attachment of message.attachments) {
        if (attachment.type.startsWith('image/') && attachment.preview) {
          parts.push({ type: 'image_url', image_url: { url: attachment.preview } });
        } else {
          const kind = chatDocumentKind(attachment.name);
          if (!kind || !documents[kind]) throw new Error('The selected model does not support a document in this conversation. Choose a compatible model or remove its message.');
          if (!attachment.fileData) throw new Error(`Document ${attachment.name} is unavailable. Reattach it before sending.`);
          if (++documentCount > MAX_CHAT_DOCUMENTS) throw new Error('A chat request accepts at most eight documents, including history.');
          parts.push({ type: 'file', file: { filename: attachment.name, file_data: attachment.fileData } });
        }
      }
      if (message.content) {
        parts.push({ type: 'text', text: message.content });
      }
      return [{ role: message.role, content: parts }];
    }
    if (options.preserveReasoning && message.role === 'assistant' && message.thinkingContent) {
      return [{ role: message.role, content: message.content, reasoning_content: message.thinkingContent }];
    }
    return [{ role: message.role, content: message.content }];
  });
  if (!options.ordinaryHistory) return payload;
  const joined: ApiMessagePayload[] = [];
  for (const message of payload) {
    const previous = joined.at(-1);
    if (previous?.role === 'user' && message.role === 'user') {
      joined[joined.length - 1] = { role: 'user', content: joinQuestions(previous.content, message.content) };
    } else {
      joined.push(message);
    }
  }
  return joined;
}
