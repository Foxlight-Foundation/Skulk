// Copyright 2026 Foxlight Foundation

import { describe, expect, it } from 'vitest';

import type { ChatMessage } from '../../types/chat';
import { buildApiMessages } from './chatApiPayload';

describe('buildApiMessages', () => {
  it('refuses unsupported or unavailable documents rather than dropping them', () => {
    const messages: ChatMessage[] = [{ id: 'doc', role: 'user', content: 'Summarize.', timestamp: 1,
      attachments: [{ id: 'a', name: 'notes.txt', type: 'text/plain', documentId: 'saved' }] }];
    expect(() => buildApiMessages(messages)).toThrow('selected model');
    expect(() => buildApiMessages(messages, { text: true, pdf: false })).toThrow('unavailable');
  });
  it('preserves uploaded image bytes as an image_url part before prompt text', () => {
    const imageDataUrl = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB';
    const messages: ChatMessage[] = [{
      id: 'user-1',
      role: 'user',
      content: 'Read the hidden code.',
      timestamp: 1,
      attachments: [{
        id: 'fixture-1',
        name: 'qualification.png',
        type: 'image/png',
        size: 24,
        preview: imageDataUrl,
      }],
    }];

    expect(buildApiMessages(messages)).toEqual([{
      role: 'user',
      content: [
        { type: 'image_url', image_url: { url: imageDataUrl } },
        { type: 'text', text: 'Read the hidden code.' },
      ],
    }]);
  });

  it('sends saved reasoning back only when the model keeps it', () => {
    const messages: ChatMessage[] = [
      { id: 'u1', role: 'user', content: 'Pick a number.', timestamp: 1, thinkingContent: 'not an assistant turn' },
      { id: 'a1', role: 'assistant', content: '53', timestamp: 2, thinkingContent: 'A prime between 50 and 60.' },
      { id: 'a2', role: 'assistant', content: 'No reasoning here.', timestamp: 3 },
    ];
    expect(buildApiMessages(messages)).toEqual([
      { role: 'user', content: 'Pick a number.' },
      { role: 'assistant', content: '53' },
      { role: 'assistant', content: 'No reasoning here.' },
    ]);
    expect(buildApiMessages(messages, undefined, { preserveReasoning: true })).toEqual([
      { role: 'user', content: 'Pick a number.' },
      { role: 'assistant', content: '53', reasoning_content: 'A prime between 50 and 60.' },
      { role: 'assistant', content: 'No reasoning here.' },
    ]);
  });

  it('keeps text-only history in the scalar content form', () => {
    const messages: ChatMessage[] = [{
      id: 'assistant-1',
      role: 'assistant',
      content: 'Ready.',
      timestamp: 2,
    }];

    expect(buildApiMessages(messages)).toEqual([{
      role: 'assistant',
      content: 'Ready.',
    }]);
  });

  it('never sends a failed turn and recognises only certain errors saved by older releases', () => {
    const turn = (role: ChatMessage['role'], content: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({ id: content, role, content, timestamp: 1, ...extra });
    const failed = [turn('user', 'One'), turn('assistant', '', { errorMessage: 'Error: Busy.' }), turn('user', 'Two')];
    expect(buildApiMessages(failed)).toEqual([{ role: 'user', content: 'One' }, { role: 'user', content: 'Two' }]);
    expect(buildApiMessages(failed, undefined, { ordinaryHistory: true })).toEqual([{ role: 'user', content: 'One\n\nTwo' }]);
    const old = [turn('user', 'One'), turn('assistant', 'Error: HTTP 503'), turn('user', 'Two'),
      turn('assistant', 'Error: generation stalled for more than 60 seconds.', { ttftMs: 5 }), turn('user', 'Three')];
    expect(buildApiMessages(old, undefined, { ordinaryHistory: true })).toEqual([{ role: 'user', content: 'One\n\nTwo\n\nThree' }]);
    // Receipts fingerprint what was sent, so continuation history stays exact.
    expect(buildApiMessages(old)).toHaveLength(5);
    const genuine = [turn('user', 'What does it print?'), turn('assistant', 'Error: HTTP 404', { ttftMs: 5 }), turn('user', 'Why?'), turn('assistant', 'Error: network error', { ttftMs: 5 })];
    expect(buildApiMessages(genuine, undefined, { ordinaryHistory: true })).toHaveLength(4);
  });

  it('joins questions in a row without losing an attached image', () => {
    const url = 'data:image/png;base64,iVBORw0KGgo=';
    const messages: ChatMessage[] = [
      { id: 'u1', role: 'user', content: 'Look.', timestamp: 1, attachments: [{ id: 'i', name: 'a.png', type: 'image/png', preview: url }] },
      { id: 'u2', role: 'user', content: 'And?', timestamp: 2 },
    ];
    expect(buildApiMessages(messages, undefined, { ordinaryHistory: true })).toEqual([{ role: 'user', content: [
      { type: 'image_url', image_url: { url } }, { type: 'text', text: 'Look.' }, { type: 'text', text: 'And?' },
    ] }]);
  });
});
