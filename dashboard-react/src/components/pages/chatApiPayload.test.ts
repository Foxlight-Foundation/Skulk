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
});
