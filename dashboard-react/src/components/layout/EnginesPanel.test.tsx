import { configureStore } from '@reduxjs/toolkit';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { Provider } from 'react-redux';
import { ThemeProvider } from 'styled-components';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiSlice } from '../../store/api';
import {
  applyEngineChange,
  applyEngineOperation,
  applyEnginePin,
  engineChangeErrorDetail,
} from '../../store/endpoints/engines';
import { darkTheme } from '../../theme/theme';
import type { EnginePackage, EnginePackageOperation, EnginesReport } from '../../types/engines';
import { EnginesPanel } from './EnginesPanel';
import {
  engineBuildRows,
  engineProblemSentence,
  laneLabel,
  operationProgressPercent,
} from './enginesView';

Object.defineProperty(globalThis, 'IS_REACT_ACT_ENVIRONMENT', { value: true, configurable: true });
const translate = (_key: string, fallback: string, params?: Record<string, unknown>) =>
  fallback.replace(/\{(\w+)\}/g, (_match, name: string) => String(params?.[name] ?? ''));
vi.mock('../../i18n/tolgee', () => ({ useSkulkTranslation: () => ({ t: translate }) }));

const FIRST = 'a'.repeat(64);
const SECOND = 'b'.repeat(64);
const THIRD = 'c'.repeat(64);
const ENGINE = 'foxlight.tensorfold';

function held(overrides: Partial<EnginePackage> = {}): EnginePackage {
  return {
    engineId: ENGINE, lane: 'rocm', backendTag: 'tensorfold-rocm', status: 'active', build: SECOND,
    engineVersion: '1.3.2', generation: 2, publisher: 'foxlight', channel: null,
    installedBuilds: [FIRST, SECOND, THIRD], rollbackBuild: FIRST, problem: null,
    downloadBytes: null, overheadBytes: 2 * 1024 ** 3, loadResults: [], ...overrides,
  };
}
function reportOf(...nodes: { nodeId: string; package: EnginePackage }[]): EnginesReport {
  return { packagesEnabled: true, engines: nodes.length ? [{ engineId: ENGINE, name: 'tensorfold', nodes }] : [] };
}

describe('the builds a machine holds', () => {
  it('lists the build in use first, the earlier one next, then the rest', () => {
    expect(engineBuildRows(held({ installedBuilds: [THIRD, FIRST, SECOND] }))).toEqual([
      { build: SECOND, role: 'inUse' },
      { build: FIRST, role: 'earlier' },
      { build: THIRD, role: 'other' },
    ]);
  });

  it('marks the reported build of an unusable engine as the one that cannot be used', () => {
    expect(engineBuildRows(held({ status: 'unusable', problem: 'installation_damaged', rollbackBuild: null, installedBuilds: [FIRST, SECOND] }))).toEqual([
      { build: SECOND, role: 'unusable' },
      { build: FIRST, role: 'other' },
    ]);
  });

  it('lists the build in use even when the machine did not list its disk', () => {
    expect(engineBuildRows(held({ installedBuilds: undefined, rollbackBuild: null }))).toEqual([{ build: SECOND, role: 'inUse' }]);
  });

  it('has nothing to list for an engine that is only offered', () => {
    expect(engineBuildRows(held({ status: 'offered', installedBuilds: [], rollbackBuild: null }))).toEqual([]);
  });

  it('marks builds of a staged-only lane as staged and calculates download percent', () => {
    expect(engineBuildRows(held({ status: 'staged', build: null, installedBuilds: [THIRD], rollbackBuild: null }))).toEqual([
      { build: THIRD, role: 'staged' },
    ]);
    expect(operationProgressPercent({
      operationId: 'op-1', nodeId: 'node-a', kind: 'stage', phase: 'downloading', bytesDownloaded: 25, bytesTotal: 100,
    })).toBe(25);
    expect(operationProgressPercent({
      operationId: 'op-1', nodeId: 'node-a', kind: 'stage', phase: 'queued', bytesDownloaded: 0, bytesTotal: null,
    })).toBeNull();
  });
});

describe('words for hardware and problems', () => {
  it('names each kind of hardware and passes an unknown one through', () => {
    expect(['metal', 'cuda', 'rocm', 'vulkan', 'cpu', 'npu'].map(lane => laneLabel(lane, translate)))
      .toEqual(['Apple GPU', 'NVIDIA GPU', 'AMD GPU (ROCm)', 'GPU (Vulkan)', 'Processor only', 'npu']);
  });

  it('explains a known problem and shows the code of an unknown one', () => {
    expect(engineProblemSentence('installation_damaged', translate)).toContain('not intact');
    expect(engineProblemSentence('protocol_unsupported', translate)).toBe('This version of Skulk cannot run it.');
    expect(engineProblemSentence('signature_invalid', translate)).toBe('The machine cannot use it (signature_invalid).');
    expect(engineProblemSentence(null, translate)).toContain('did not say why');
  });
});

describe('a machine\'s answer to a change', () => {
  it('replaces that machine\'s entry and leaves the others', () => {
    const before = reportOf({ nodeId: 'node-a', package: held() }, { nodeId: 'node-b', package: held({ lane: 'cuda' }) });
    const after = applyEngineChange(before, { nodeId: 'node-a', engineId: ENGINE, lane: 'rocm', action: 'activate', package: held({ build: FIRST, rollbackBuild: SECOND }) });
    expect(after.engines[0]!.nodes.map(entry => [entry.nodeId, entry.package.build])).toEqual([['node-a', FIRST], ['node-b', SECOND]]);
    expect(before.engines[0]!.nodes[0]!.package.build).toBe(SECOND);
  });

  it('drops the machine, and then the engine, when nothing is held or offered', () => {
    const before = reportOf({ nodeId: 'node-a', package: held() });
    expect(applyEngineChange(before, { nodeId: 'node-a', engineId: ENGINE, lane: 'rocm', action: 'remove', package: null }).engines).toEqual([]);
  });

  it('reads the sentence a node sends with a refusal in either shape', () => {
    expect(engineChangeErrorDetail({ status: 409, data: { error: { message: 'Stop it first.' } } })).toBe('Stop it first.');
    expect(engineChangeErrorDetail({ status: 409, data: { detail: 'Not there.' } })).toBe('Not there.');
    expect(engineChangeErrorDetail({ status: 'FETCH_ERROR', error: 'offline' })).toBeNull();
  });

  it('overlays pins and operations onto the cached report', () => {
    const before = reportOf({ nodeId: 'node-a', package: held() });
    const pinned = applyEnginePin(before, {
      nodeId: 'node-a', engineId: ENGINE, lane: 'rocm', revision: 2, pinnedBuild: SECOND,
    });
    expect(pinned.engines[0]!.nodes[0]!.package.pinnedBuild).toBe(SECOND);
    expect(pinned.engines[0]!.nodes[0]!.package.pinRevision).toBe(2);

    const op: EnginePackageOperation = {
      operationId: 'op-stage-1', nodeId: 'node-a', engineId: ENGINE, lane: 'rocm', kind: 'stage', phase: 'queued',
    };
    const withOp = applyEngineOperation(pinned, op);
    expect(withOp.operations).toEqual([op]);
  });
});

describe('the engines panel', () => {
  let root: Root;
  let host: HTMLDivElement;
  let store: ReturnType<typeof makeStore>;
  let report: EnginesReport;
  let changes: { method: string; path: string; body: Record<string, unknown> | null }[];
  let answer: (path: string, body: Record<string, unknown>, method?: string) => Response;

  function makeStore() {
    return configureStore({ reducer: { [apiSlice.reducerPath]: apiSlice.reducer }, middleware: defaults => defaults().concat(apiSlice.middleware) });
  }
  const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
  const control = (label: string) => host.querySelector<HTMLButtonElement>(`button[aria-label="${label}"]`);
  const button = (text: string) => [...host.querySelectorAll('button')].find(candidate => candidate.textContent === text);
  async function click(target: HTMLButtonElement | null | undefined) {
    if (!target) throw new Error('Missing button');
    await act(async () => { target.click(); });
  }
  async function shows(text: string) {
    await act(async () => { await vi.waitFor(() => expect(host.textContent).toContain(text)); });
  }
  async function render() {
    await act(async () => { root.render(<Provider store={store}><ThemeProvider theme={darkTheme}><EnginesPanel /></ThemeProvider></Provider>); });
  }

  beforeEach(() => {
    report = reportOf({ nodeId: 'node-a', package: held() });
    changes = [];
    answer = () => json({ error: { message: 'unexpected' } }, 500);
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      const request = new Request(input, init);
      const url = new URL(request.url);
      const path = `${url.pathname}${url.search}`;
      if (url.pathname === '/state') return json({ nodeIdentities: { 'node-a': { friendlyName: 'Workshop PC' } } });
      if (url.pathname === '/v1/engines' && request.method === 'GET') return json(report);
      const rawText = await request.text();
      const body = rawText ? JSON.parse(rawText) as Record<string, unknown> : null;
      changes.push({ method: request.method, path, body });
      return answer(path, body ?? {}, request.method);
    });
    store = makeStore();
    host = document.createElement('div');
    document.body.appendChild(host);
    root = createRoot(host);
  });
  afterEach(async () => {
    await act(async () => { root.unmount(); store.dispatch(apiSlice.util.resetApiState()); });
    host.remove();
    vi.unstubAllGlobals();
  });

  it('says so when no machine has or is offered an engine', async () => {
    report = reportOf();
    await render();
    await shows('No machine has an add-on engine');
    expect(host.querySelectorAll('article')).toHaveLength(0);
  });

  it('says add-on engines are turned off instead of that there are none', async () => {
    report = { packagesEnabled: false, engines: [] };
    await render();
    await shows('Add-on engines are turned off');
    expect(host.textContent).not.toContain('No machine has an add-on engine');
  });

  it('says which models the build in use cannot load', async () => {
    const refused = (build: string, modelId: string) => ({ build, outcome: 'refused' as const, code: 'unsupported_model', modelId, atUnixMs: 1_800_000_000_000 });
    report = reportOf({ nodeId: 'node-a', package: held({ unsupportedModels: [refused(SECOND, 'org/small'), refused(SECOND, 'org/tiny'), refused(FIRST, 'org/old')] }) });
    await render();
    await shows('This engine cannot load org/small, org/tiny. Skulk runs them on another engine.');
    // An earlier build's answer does not decide where a model goes now.
    expect(host.textContent).not.toContain('org/old');
  });

  it('names the machine, the hardware and each build with what it is', async () => {
    report = reportOf({ nodeId: 'node-a', package: held({ loadResults: [{ build: SECOND, outcome: 'refused', code: 'load_refused', modelId: 'org/model', atUnixMs: 1_800_000_000_000 }] }) });
    await render();
    await shows('Workshop PC');
    const text = host.textContent ?? '';
    expect(text).toContain('Installed');
    expect(text).toContain('AMD GPU (ROCm) · version 1.3.2 · sets aside 2GB of memory beside each model');
    expect(text).toContain('the engine refused org/model (load_refused');
    const builds = [...host.querySelectorAll('li')].map(item => item.textContent ?? '');
    expect(builds[0]).toContain('build bbbbbbbbbbbb');
    expect(builds[0]).toContain('Used for new launches');
    expect(builds[1]).toContain('build aaaaaaaaaaaa');
    expect(builds[1]).toContain('Earlier build');
    // The build in use is switched away from, never removed on its own.
    expect(control('Use build bbbbbbbbbbbb on Workshop PC')).toBeNull();
    expect(control('Remove build bbbbbbbbbbbb from Workshop PC')).toBeNull();
    expect(control('Use build aaaaaaaaaaaa on Workshop PC')).not.toBeNull();
    expect(control('Remove build cccccccccccc from Workshop PC')).not.toBeNull();
  });

  it('switches a machine to another build and shows the machine\'s answer', async () => {
    answer = (_path, body) => json({ nodeId: 'node-a', engineId: ENGINE, lane: 'rocm', action: 'activate', package: held({ build: String(body.build), rollbackBuild: SECOND }) });
    await render();
    await shows('Workshop PC');
    await click(control('Use build aaaaaaaaaaaa on Workshop PC'));
    await act(async () => { await vi.waitFor(() => expect(control('Use build bbbbbbbbbbbb on Workshop PC')).not.toBeNull()); });
    expect(changes).toEqual([{ method: 'POST', path: `/v1/engines/${ENGINE}/activate`, body: { nodeId: 'node-a', lane: 'rocm', build: FIRST } }]);
    expect(control('Use build aaaaaaaaaaaa on Workshop PC')).toBeNull();
    expect([...host.querySelectorAll('li')][0]!.textContent).toContain('build aaaaaaaaaaaa');
  });

  it('removes one build only after a second click, and may be cancelled', async () => {
    answer = () => json({ nodeId: 'node-a', engineId: ENGINE, lane: 'rocm', action: 'remove', package: held({ installedBuilds: [FIRST, SECOND] }) });
    await render();
    await shows('Workshop PC');
    await click(control('Remove build cccccccccccc from Workshop PC'));
    expect(changes).toEqual([]);
    await click(button('Cancel'));
    expect(button('Delete this build')).toBeUndefined();
    await click(control('Remove build cccccccccccc from Workshop PC'));
    await click(button('Delete this build'));
    await act(async () => { await vi.waitFor(() => expect(host.textContent).not.toContain('build cccccccccccc')); });
    expect(changes).toEqual([{ method: 'POST', path: `/v1/engines/${ENGINE}/remove`, body: { nodeId: 'node-a', lane: 'rocm', build: THIRD } }]);
  });

  it('removes the whole engine from a machine after saying what that means', async () => {
    answer = () => json({ nodeId: 'node-a', engineId: ENGINE, lane: 'rocm', action: 'remove', package: null });
    await render();
    await shows('Workshop PC');
    await click(control('Remove tensorfold from Workshop PC'));
    expect(host.textContent).toContain('Every build of tensorfold is deleted from Workshop PC. Model files are not touched');
    expect(changes).toEqual([]);
    await click(button('Remove the engine'));
    await shows('No machine has an add-on engine');
    expect(changes).toEqual([{ method: 'POST', path: `/v1/engines/${ENGINE}/remove`, body: { nodeId: 'node-a', lane: 'rocm' } }]);
  });

  it('shows the machine\'s own sentence when it refuses, and changes nothing', async () => {
    answer = () => json({ error: { message: 'A model on the node is running on a build this would delete. Stop it first.' } }, 409);
    await render();
    await shows('Workshop PC');
    await click(control('Remove tensorfold from Workshop PC'));
    await click(button('Remove the engine'));
    await shows('A model on the node is running on a build this would delete. Stop it first.');
    expect(host.querySelector('[role=alert]')?.textContent).toContain('Stop it first.');
    expect(host.textContent).toContain('build bbbbbbbbbbbb');
  });

  it('offers Stage for an engine a machine does not hold yet, without remove or activate', async () => {
    report = reportOf({ nodeId: 'node-a', package: held({ status: 'offered', channel: 'candidate', installedBuilds: [], rollbackBuild: null, downloadBytes: 10 * 1024 ** 2, publisher: null }) });
    answer = () => json({ operationId: 'op-stage-offered', nodeId: 'node-a', engineId: ENGINE, lane: 'rocm', kind: 'stage', targetBuild: SECOND, phase: 'queued' }, 202);
    await render();
    await shows('Not installed yet');
    expect(host.textContent).toContain('Test build');
    expect(host.textContent).toContain('installs it the first time a model placed here needs it (about 10MB to download)');
    expect(control('Remove tensorfold from Workshop PC')).toBeNull();
    await click(control('Stage tensorfold on Workshop PC'));
    await act(async () => { await vi.waitFor(() => expect(changes).toHaveLength(1)); });
    expect(changes[0]).toEqual({ method: 'POST', path: `/v1/engines/${ENGINE}/install`, body: { nodeId: 'node-a', lane: 'rocm', build: SECOND } });
  });

  it('checks for updates, stages or updates available builds, pins/unpins, and cancels in-flight operations', async () => {
    const FOURTH = 'd'.repeat(64);
    const updatedReport = reportOf({
      nodeId: 'node-a',
      package: held({
        availableBuild: FOURTH,
        availableEngineVersion: '1.4.0',
        availableGeneration: 5,
        availableChannel: 'stable',
        availableDownloadBytes: 50 * 1024 ** 2,
        updateAvailable: true,
        pinnedBuild: SECOND,
        pinRevision: 2,
      }),
    });
    report = updatedReport;
    answer = (path, body, method) => {
      if (path === '/v1/engines/refresh') {
        return json({ operations: [], engines: updatedReport }, 202);
      }
      if (path.endsWith('/update')) {
        return json({
          operationId: 'op-upd-1',
          nodeId: 'node-a',
          engineId: ENGINE,
          lane: 'rocm',
          kind: 'update',
          targetBuild: String(body.build),
          phase: 'downloading',
          bytesDownloaded: 25 * 1024 ** 2,
          bytesTotal: 50 * 1024 ** 2,
        }, 202);
      }
      if (path === '/v1/engines/operations/op-upd-1' && method === 'DELETE') {
        return json({
          operationId: 'op-upd-1',
          nodeId: 'node-a',
          engineId: ENGINE,
          lane: 'rocm',
          kind: 'update',
          targetBuild: FOURTH,
          phase: 'cancelled',
        });
      }
      if (path.startsWith(`/v1/engines/${ENGINE}/pin`) && method === 'DELETE') {
        return json({ nodeId: 'node-a', engineId: ENGINE, lane: 'rocm', revision: 3, pinnedBuild: null });
      }
      if (path === `/v1/engines/${ENGINE}/pin` && method === 'PUT') {
        return json({ nodeId: 'node-a', engineId: ENGINE, lane: 'rocm', revision: 4, pinnedBuild: String(body.build) });
      }
      return json({ error: { message: 'unexpected' } }, 500);
    };

    await render();
    await shows('Update 1.4.0');
    expect(host.textContent).toContain('Pinned bbbbbbbbbbbb · rev 2');

    // Check for updates
    await click(button('Check for updates'));
    await act(async () => { await vi.waitFor(() => expect(changes.some(c => c.path === '/v1/engines/refresh')).toBe(true)); });

    // Unpin active build
    await click(control('Unpin build bbbbbbbbbbbb on Workshop PC'));
    await act(async () => { await vi.waitFor(() => expect(control('Pin build bbbbbbbbbbbb on Workshop PC')).not.toBeNull()); });
    expect(changes.some(c => c.method === 'DELETE' && c.path === `/v1/engines/${ENGINE}/pin?nodeId=node-a&lane=rocm&expectedRevision=2`)).toBe(true);

    // Pin build again with advanced revision 3
    await click(control('Pin build bbbbbbbbbbbb on Workshop PC'));
    await act(async () => { await vi.waitFor(() => expect(host.textContent).toContain('Pinned bbbbbbbbbbbb · rev 4')); });
    expect(changes.some(c => c.method === 'PUT' && c.path === `/v1/engines/${ENGINE}/pin` && c.body?.expectedRevision === 3)).toBe(true);

    // Trigger guarded update with pin_target and verify live progress bar + cancel button
    await click(control('Update and pin dddddddddddd on Workshop PC'));
    await shows('Downloading');
    expect(host.querySelector('[role="progressbar"]')?.getAttribute('aria-valuenow')).toBe('50');
    const updateCall = changes.find(c => c.path === `/v1/engines/${ENGINE}/update`);
    expect(updateCall?.body).toEqual({
      nodeId: 'node-a',
      lane: 'rocm',
      build: FOURTH,
      expectedActiveBuild: SECOND,
      pinAction: 'pin_target',
      expectedPinRevision: 4,
    });

    // Cancel in-flight operation
    await click(control('Cancel operation on Workshop PC'));
    await act(async () => { await vi.waitFor(() => expect(changes.some(c => c.method === 'DELETE' && c.path === '/v1/engines/operations/op-upd-1')).toBe(true)); });
  });

  it('explains an engine a machine cannot use and still lets it be switched or removed', async () => {
    report = reportOf({ nodeId: 'node-a', package: held({ status: 'unusable', problem: 'installation_damaged', rollbackBuild: null, installedBuilds: [FIRST, SECOND] }) });
    await render();
    await shows('Cannot be used');
    expect(host.querySelector('article [role=alert]')?.textContent).toContain('not intact');
    expect(control('Use build bbbbbbbbbbbb on Workshop PC')).toBeNull();
    expect(control('Use build aaaaaaaaaaaa on Workshop PC')).not.toBeNull();
    expect(control('Remove tensorfold from Workshop PC')).not.toBeNull();
  });
});
