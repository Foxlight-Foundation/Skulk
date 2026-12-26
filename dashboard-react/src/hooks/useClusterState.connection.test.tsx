import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { useClusterState } from './useClusterState';

const query = vi.hoisted(() => ({
  current: { isError: false, isSuccess: false, isFetching: true, data: undefined as unknown },
}));
vi.mock('../store/endpoints/cluster', () => ({
  useGetRawStateQuery: () => query.current,
  useGetLocalNodeIdQuery: () => ({}),
  useGetLocalNodeIdentityQuery: () => ({}),
}));

Object.defineProperty(globalThis, 'IS_REACT_ACT_ENVIRONMENT', { value: true, configurable: true });
let root: Root;
let host: HTMLDivElement;

/** Print the two flags the shell reads. */
function Probe() {
  const { connected, connectionLost } = useClusterState();
  return <>{`${connected ? 'connected' : 'waiting'} ${connectionLost ? 'lost' : 'fine'}`}</>;
}
const poll = async (state: 'pending' | 'failed' | 'ok') => {
  query.current = {
    isError: state === 'failed',
    isSuccess: state === 'ok',
    isFetching: state === 'pending',
    data: undefined,
  };
  await act(async () => root.render(<Probe key="probe" />));
  return host.textContent;
};

beforeEach(() => {
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});
afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
});

it('does not call a page that is still loading a lost connection', async () => {
  expect(await poll('pending')).toBe('waiting fine');
  expect(await poll('ok')).toBe('connected fine');
});

it('reports a lost connection after repeated failures, then clears it', async () => {
  for (let attempt = 0; attempt < 2; attempt += 1) {
    await poll('pending');
    expect(await poll('failed')).toBe('waiting fine');
  }
  await poll('pending');
  expect(await poll('failed')).toBe('waiting lost');
  expect(await poll('ok')).toBe('connected fine');
});
