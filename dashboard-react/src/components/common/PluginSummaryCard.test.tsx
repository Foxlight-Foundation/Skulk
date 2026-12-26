import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { ThemeProvider } from 'styled-components';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';
import { darkTheme } from '../../theme/theme';
import { PluginSummaryCard } from './PluginSummaryCard';

Object.defineProperty(globalThis, 'IS_REACT_ACT_ENVIRONMENT', { value: true, configurable: true });
vi.mock('../../i18n/tolgee', () => ({
  useSkulkTranslation: () => ({ t: (_key: string, fallback: string) => fallback }),
}));

let root: Root;
let host: HTMLDivElement;
let chosen: string[];

beforeEach(async () => {
  chosen = [];
  host = document.createElement('div');
  document.body.appendChild(host);
  root = createRoot(host);
  const action = (id: string, label: string) => ({ id, label, onSelect: () => { chosen.push(id); } });
  await act(async () => {
    root.render(<ThemeProvider theme={darkTheme}><PluginSummaryCard name="Example Plugin" health="Healthy" tone="healthy" release="1.0.0" nodes={[]} onOpen={() => { chosen.push('open'); }}
      actions={[action('configure', 'Configure settings'), action('uninstall', 'Uninstall plugin…')]} /></ThemeProvider>);
  });
});
afterEach(async () => {
  await act(async () => { root.unmount(); });
  host.remove();
});

function menu(): HTMLDetailsElement { return host.querySelector('details')!; }
function item(label: string): HTMLButtonElement {
  return [...host.querySelectorAll<HTMLButtonElement>('details button')].find((button) => button.textContent === label)!;
}

// Real pointer input, not element.click(): WebKit (Safari and every iPhone
// browser) does not focus a pressed button, and a blur-based close once shut
// the menu before the press reached the item.
it('runs a menu item chosen with a real press, and closes the menu', async () => {
  await userEvent.click(host.querySelector('summary')!);
  expect(menu().open).toBe(true);
  await userEvent.click(item('Configure settings'));
  expect(chosen).toEqual(['configure']);
  expect(menu().open).toBe(false);
});

it('runs a second item after the first one was used', async () => {
  await userEvent.click(host.querySelector('summary')!);
  await userEvent.click(item('Configure settings'));
  await userEvent.click(host.querySelector('summary')!);
  await userEvent.click(item('Uninstall plugin…'));
  expect(chosen).toEqual(['configure', 'uninstall']);
});

it('closes the menu on a press outside it without choosing anything', async () => {
  await userEvent.click(host.querySelector('summary')!);
  expect(menu().open).toBe(true);
  await userEvent.click(document.body, { position: { x: 1, y: 1 } });
  await vi.waitFor(() => expect(menu().open).toBe(false));
  expect(chosen).toEqual([]);
});
