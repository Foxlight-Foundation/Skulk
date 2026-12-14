// Copyright 2026 Foxlight Foundation

import { describe, expect, it } from 'vitest';

import { defaultReasoningEffort, effectiveReasoningEffort } from './chatReasoning';

describe('defaultReasoningEffort', () => {
  it('has no level for a model without an effort scale', () => {
    expect(defaultReasoningEffort([], 'medium')).toBeNull();
  });
  it('uses the model default when the model accepts it', () => {
    expect(defaultReasoningEffort(['low', 'high', 'xhigh'], 'high')).toBe('high');
  });
  it('moves an unaccepted default up to the next accepted level', () => {
    expect(defaultReasoningEffort(['low', 'high', 'xhigh'], 'medium')).toBe('high');
    expect(defaultReasoningEffort(['low', 'high'], 'minimal')).toBe('low');
  });
  it('falls back to the highest level above the scale or without a default', () => {
    expect(defaultReasoningEffort(['low', 'medium'], 'xhigh')).toBe('medium');
    expect(defaultReasoningEffort(['low', 'medium'], undefined)).toBe('medium');
  });
});

describe('effectiveReasoningEffort', () => {
  it('keeps a chosen level the model accepts', () => {
    expect(effectiveReasoningEffort(['low', 'high', 'xhigh'], 'xhigh', 'high')).toBe('xhigh');
  });
  it('ignores a level the model does not accept', () => {
    expect(effectiveReasoningEffort(['low', 'high', 'xhigh'], 'medium', 'high')).toBe('high');
    expect(effectiveReasoningEffort([], 'low', 'medium')).toBeNull();
  });
});
