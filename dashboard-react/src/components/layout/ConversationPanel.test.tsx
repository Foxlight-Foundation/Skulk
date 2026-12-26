import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { ThemeProvider } from 'styled-components';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { darkTheme } from '../../theme/theme';
import { ConversationPanel, type ConversationPanelProps } from './ConversationPanel';

vi.mock('../../i18n/tolgee', () => ({
  useSkulkTranslation: () => ({ t: (_key: string, fallback: string) => fallback }),
}));

Object.defineProperty(globalThis, 'IS_REACT_ACT_ENVIRONMENT', { value: true, configurable: true });
const conversations = [
  { id: 'one', name: 'Holiday plans', modelId: 'org/model', messages: [], createdAt: 1, updatedAt: 1 },
] as unknown as ConversationPanelProps['conversations'];
let root: Root;
let host: HTMLDivElement;
const onDelete = vi.fn();
const onSelect = vi.fn();

beforeEach(async () => {
  onDelete.mockClear();
  onSelect.mockClear();
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  await act(async () =>
    root.render(
      <ThemeProvider theme={darkTheme}>
        <ConversationPanel
          conversations={conversations}
          activeConversationId={null}
          onSelect={onSelect}
          onDelete={onDelete}
          onRename={() => undefined}
          onNewChat={() => undefined}
        />
      </ThemeProvider>,
    ),
  );
});
afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
});

const click = async (name: string) => {
  const button = [...host.querySelectorAll('button')].find(
    (entry) => (entry.getAttribute('aria-label') ?? entry.textContent) === name,
  );
  expect(button, name).toBeDefined();
  await act(async () => button?.click());
};

it('asks before deleting a conversation', async () => {
  await click('Delete conversation');
  expect(onDelete).not.toHaveBeenCalled();
  expect(host.textContent).toContain('Delete this conversation?');
  await click('Delete');
  expect(onDelete).toHaveBeenCalledExactlyOnceWith('one');
  expect(onSelect).not.toHaveBeenCalled();
});

it('keeps the conversation when the question is canceled', async () => {
  await click('Delete conversation');
  await click('Cancel');
  expect(onDelete).not.toHaveBeenCalled();
  expect(host.textContent).not.toContain('Delete this conversation?');
  expect(document.activeElement?.getAttribute('aria-label')).toBe('Delete conversation');
});

it('cancels with Escape and returns the keyboard focus', async () => {
  await click('Delete conversation');
  expect(document.activeElement?.textContent).toBe('Cancel');
  await act(async () =>
    document.activeElement?.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true })),
  );
  expect(onDelete).not.toHaveBeenCalled();
  expect(host.textContent).not.toContain('Delete this conversation?');
  expect(document.activeElement?.getAttribute('aria-label')).toBe('Delete conversation');
});
