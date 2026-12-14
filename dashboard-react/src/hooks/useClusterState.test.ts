import { describe, expect, it } from 'vitest';

import {
  engineInstallBytesByInstance,
  ensureCapabilityHostsPresent,
  normalizeCapabilityNodes,
  transformTopology,
} from './useClusterState';

const GIB = 1024 ** 3;

/**
 * Memory-pool selection for the node card (#669): discrete-GPU nodes show
 * their VRAM pool (the pool models serve from), Strix-style carve-out nodes
 * show the reassembled unified pool, and unified-memory nodes show system
 * RAM unchanged.
 */
describe('transformTopology memory pool selection', () => {
  function transformOne(
    memory: Parameters<typeof transformTopology>[2][string],
    system: Parameters<typeof transformTopology>[3][string],
  ) {
    const topology = transformTopology(
      { nodes: ['node-a'] },
      {},
      { 'node-a': memory },
      { 'node-a': system },
      {},
      {},
      {},
      {},
    );
    return topology.nodes['node-a'];
  }

  it('shows the VRAM pool for a discrete NVIDIA node', () => {
    // The #669 shape: a GPU-cloud host with far more system RAM than VRAM.
    const node = transformOne(
      {
        ramTotal: { inBytes: 503 * GIB },
        ramAvailable: { inBytes: 400 * GIB },
      },
      {
        accelerator: {
          vendor: 'nvidia',
          name: 'NVIDIA A40',
          vramTotalBytes: 45 * GIB,
          vramUsedBytes: 30 * GIB,
        },
      },
    );
    expect(node.mactop_info?.memory).toEqual({
      ram_usage: 30 * GIB,
      ram_total: 45 * GIB,
      is_vram: true,
    });
    expect(node.system_info?.memory).toBe(45 * GIB);
  });

  it('reassembles the unified pool for an AMD carve-out node', () => {
    // Strix Halo: the BIOS VRAM carve-out is not counted as system RAM, so
    // the full unified pool is their sum. The UMA signature is the GTT
    // aperture spanning the whole system (mirrors placement's
    // usable_vram_by_node rule).
    const node = transformOne(
      {
        ramTotal: { inBytes: 96 * GIB },
        ramAvailable: { inBytes: 90 * GIB },
      },
      {
        accelerator: {
          vendor: 'amd',
          name: 'AMD Radeon Graphics',
          vramTotalBytes: 32 * GIB,
          vramUsedBytes: 2 * GIB,
          gttTotalBytes: 120 * GIB,
        },
      },
    );
    expect(node.mactop_info?.memory).toEqual({
      ram_usage: 6 * GIB + 2 * GIB,
      ram_total: 128 * GIB,
      is_vram: undefined,
    });
  });

  it('shows the VRAM pool for a discrete AMD card', () => {
    // A discrete AMD GPU also reports a GTT total, but it is ~= its VRAM
    // and far short of system RAM, so it must take the discrete path, not
    // the carve-out sum.
    const node = transformOne(
      {
        ramTotal: { inBytes: 256 * GIB },
        ramAvailable: { inBytes: 200 * GIB },
      },
      {
        accelerator: {
          vendor: 'amd',
          name: 'AMD Radeon PRO W7800',
          vramTotalBytes: 32 * GIB,
          vramUsedBytes: 4 * GIB,
          gttTotalBytes: 32 * GIB,
        },
      },
    );
    expect(node.mactop_info?.memory).toEqual({
      ram_usage: 4 * GIB,
      ram_total: 32 * GIB,
      is_vram: true,
    });
  });

  it('keeps plain system RAM for a unified-memory node without reported VRAM', () => {
    const node = transformOne(
      {
        ramTotal: { inBytes: 16 * GIB },
        ramAvailable: { inBytes: 8 * GIB },
      },
      { accelerator: { vendor: 'apple', name: 'Apple GPU' } },
    );
    expect(node.mactop_info?.memory).toEqual({
      ram_usage: 8 * GIB,
      ram_total: 16 * GIB,
      is_vram: undefined,
    });
  });

  it('omits placeholder temperature and power when an accelerator reports neither sensor', () => {
    const node = transformOne(
      {
        ramTotal: { inBytes: 16 * GIB },
        ramAvailable: { inBytes: 6 * GIB },
      },
      {
        temp: 0,
        sysPower: 0,
        accelerator: {
          vendor: 'intel',
          name: 'Intel(R) Graphics',
          temperatureCelsius: null,
          powerWatts: null,
        },
      },
    );
    expect(node.mactop_info?.temp).toBeUndefined();
    expect(node.mactop_info?.sys_power).toBeUndefined();
  });

  it('keeps measured system power without clamping unmeasured temperature to 30C', () => {
    const node = transformOne(
      {
        ramTotal: { inBytes: 16 * GIB },
        ramAvailable: { inBytes: 6 * GIB },
      },
      {
        gpuUsage: 42.5,
        temp: 0,
        sysPower: 3.7,
        accelerator: {
          vendor: 'intel',
          name: 'Intel(R) Graphics',
          utilizationRatio: 0.425,
          temperatureCelsius: null,
          powerWatts: null,
        },
      },
    );
    expect(node.mactop_info?.temp).toBeUndefined();
    expect(node.mactop_info?.sys_power).toBe(3.7);
    expect(node.mactop_info?.gpu_usage).toEqual([0, 0.425]);
  });

  it('keeps measured temperature while omitting unmeasured power', () => {
    const node = transformOne(
      {
        ramTotal: { inBytes: 16 * GIB },
        ramAvailable: { inBytes: 6 * GIB },
      },
      {
        temp: 54,
        sysPower: 0,
        accelerator: {
          vendor: 'intel',
          name: 'Intel(R) Arc(TM) A770 Graphics',
          temperatureCelsius: 54,
          powerWatts: null,
        },
      },
    );
    expect(node.mactop_info?.temp).toEqual({ gpu_temp_avg: 54 });
    expect(node.mactop_info?.sys_power).toBeUndefined();
  });
});

describe('normalizeCapabilityNodes', () => {
  it('types well-formed summaries and drops malformed entries', () => {
    const result = normalizeCapabilityNodes({
      'node-a': [
        {
          pluginId: 'foxlight.video-studio',
          nodeId: 'studio',
          bundleId: 'foxlight.video-studio',
          version: '1.0.0',
          status: 'ready',
          ownerAvailable: true,
          surfaces: [
            { surfaceId: 'studio', title: 'Studio', kind: 'link', url: 'http://127.0.0.1:8188/', ready: true },
            { surfaceId: 'weird', title: 'Weird', kind: 'proxied', url: 'http://127.0.0.1:1/' },
          ],
          actions: [
            { actionId: 'open', title: 'Open', kind: 'surface', surfaceId: 'studio' },
            { actionId: 'bad', title: 'Bad', kind: 'teleport' },
          ],
          observedAt: '2026-09-10T12:00:00+00:00',
        },
        { pluginId: 'no-status', nodeId: 'x', bundleId: 'b', version: '1', observedAt: 'now' },
        { pluginId: 'bad-status', nodeId: 'x', bundleId: 'b', version: '1', status: 'exploded', observedAt: 'now' },
      ],
      'node-b': [],
    });
    expect(Object.keys(result)).toEqual(['node-a']);
    const studio = result['node-a']?.[0];
    expect(studio?.surfaces.map((surface) => surface.surfaceId)).toEqual(['studio']);
    expect(studio?.actions.map((action) => action.actionId)).toEqual(['open']);
    expect(studio?.operationsActive).toBe(0);
    expect(studio?.title).toBeNull();
  });

  it('returns an empty map without the projection', () => {
    expect(normalizeCapabilityNodes(undefined)).toEqual({});
  });
});

describe('ensureCapabilityHostsPresent', () => {
  it('adds a management-only capability host missing from the replicated topology', () => {
    const topology = transformTopology({ nodes: ['worker-a'] }, {}, {}, {}, {}, {}, {}, {});
    const result = ensureCapabilityHostsPresent(
      topology,
      ['mgmt-host', 'worker-a'],
      { 'mgmt-host': { friendlyName: 'r720', modelId: 'PowerEdge R720', skulkVersion: '1.5.2' } },
      { 'mgmt-host': { level: 'ok', reasons: [] } },
    );
    expect(Object.keys(result.nodes).sort()).toEqual(['mgmt-host', 'worker-a']);
    const host = result.nodes['mgmt-host'];
    expect(host?.friendly_name).toBe('r720');
    expect(host?.system_info?.model_id).toBe('PowerEdge R720');
    expect(host?.node_health?.level).toBe('ok');
    expect(host?.syncing).toBeUndefined();
    expect(host?.mactop_info?.memory?.ram_total).toBe(0);
  });

  it('leaves the topology untouched when every capability host is already present', () => {
    const topology = transformTopology({ nodes: ['worker-a'] }, {}, {}, {}, {}, {}, {}, {});
    expect(ensureCapabilityHostsPresent(topology, ['worker-a'], {}, {})).toBe(topology);
    expect(ensureCapabilityHostsPresent(topology, [], {}, {})).toBe(topology);
  });
});

describe('engineInstallBytesByInstance', () => {
  it('includes instances with a pending or running engine install only, with sizes', () => {
    const tasks = {
      't-running': {
        InstallEngine: {
          taskStatus: 'Running',
          instanceId: 'inst-a',
          engine: 'comfy',
          approximateDownloadBytes: 7 * 1024 ** 3,
        },
      },
      't-pending': { InstallEngine: { taskStatus: 'Pending', instanceId: 'inst-b', engine: 'comfy' } },
      't-done': { InstallEngine: { taskStatus: 'Complete', instanceId: 'inst-c', engine: 'comfy' } },
      't-failed': { InstallEngine: { taskStatus: 'Failed', instanceId: 'inst-d', engine: 'comfy' } },
      't-download': { DownloadModel: { taskStatus: 'Running', instanceId: 'inst-e' } },
    };

    const installs = engineInstallBytesByInstance(tasks);
    expect([...installs.keys()].sort()).toEqual(['inst-a', 'inst-b']);
    expect(installs.get('inst-a')).toBe(7 * 1024 ** 3);
    // A task without a size still counts as installing; its size is unknown.
    expect(installs.get('inst-b')).toBe(0);
  });

  it('returns an empty map without tasks', () => {
    expect(engineInstallBytesByInstance(undefined).size).toBe(0);
  });
});

