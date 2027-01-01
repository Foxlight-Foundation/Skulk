import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { ThemeProvider } from 'styled-components';
import { expect, it, vi } from 'vitest';
import { darkTheme } from '../../theme/theme';
import { PlacementFailures } from './PlacementFailures';
import { ToastContainer } from './ToastContainer';
import { reportPlacementFailure } from '../../utils/placementFailure';
import type { SkulkTranslate } from '../../i18n/tolgee';

Object.defineProperty(globalThis, 'IS_REACT_ACT_ENVIRONMENT', { value: true, configurable: true });
const translate = vi.hoisted(() => (
  (_key: string, fallback: string, params?: Record<string, unknown>) =>
    fallback.replace(/\{(\w+)\}/g, (match, name: string) =>
      params && name in params ? String(params[name]) : match)
) as SkulkTranslate);
vi.mock('../../i18n/tolgee', () => ({
  useSkulkTranslation: () => ({ t: translate }),
}));

it('retains explanations after teardown, without replaying history or a dismissed Store notice', async () => {
  const container = document.createElement('div');
  document.body.appendChild(container);
  const root = createRoot(container);
  const entry = (id: string) => ({
    instanceId: id, modelId: 'org/' + id, recordedAt: '2026-12-31T22:00:00Z',
    errorCode: 'runner_crashed', errorMessage: '/private/model.gguF',
    systemRole: id === 'system' ? 'steward' : null,
  });
  const details = { current: { instance_id: 'receipt', reason: 'unsupported_projector' } };
  const render = async (ids?: string[], showHistory = true) => {
    await act(async () => root.render(<ThemeProvider theme={darkTheme}>
      <PlacementFailures failures={ids?.map(entry)} details={details} showHistory={showHistory} />
      <ToastContainer />
    </ThemeProvider>));
  };
  const log = () => container.querySelector('[role="log"]');
  try {
    await render();
    await render(['old', 'system']);
    expect(log()).toBeNull();
    expect(container.textContent).toContain('org/old');
    expect(container.textContent).not.toContain('org/system');
    expect(container.textContent).not.toContain('/private/');
    await render(['current', 'old', 'system'], false);
    expect(log()?.textContent).toContain('org/current');
    expect(log()?.textContent).toContain('vision projector');
    await render(['current', 'old']);
    expect(container.querySelector('details')?.textContent).toContain('vision projector');
    expect(log()?.children.length).toBe(1);
    await act(async () => log()?.querySelector('button')?.click());
    expect(log()).toBeNull();
    await render(['current', 'old']);
    await act(async () => reportPlacementFailure(translate, 'org/current', 'unsupported_projector', 'receipt'));
    expect(log()).toBeNull();
  } finally {
    await act(async () => root.unmount());
    container.remove();
  }
});
