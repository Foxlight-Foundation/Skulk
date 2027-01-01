import { useEffect, useMemo, useRef, useState } from 'react';
import type { TopologyData, NodeInfo, NodeHealth, TopologyEdge } from '../types/topology';
import { CAPABILITY_SATELLITES_ENABLED } from '../featureFlags';
import {
  useGetLocalNodeIdQuery,
  useGetLocalNodeIdentityQuery,
  useGetRawStateQuery,
  type RawStateResponse,
  type RawLocalNodeIdentityResponse,
  type RawNetworkInterfaceInfo,
  type RawNodeIdentity,
  type RawNodeNetworkInfo,
  type RawMemoryUsage,
  type RawSystemPerformanceProfile,
  type RawTopology,
  type RawThunderboltBridge,
  type RawThunderboltInfo,
  type RawRdmaCtl,
  type RawNodeHealth,
  type RawNodeResources,
  type RawConnectionEdge,
  type RawCapabilityNodeSummary,
} from '../store/endpoints/cluster';
import type {
  CapabilityNodeAction,
  CapabilityNodeActionKind,
  CapabilityNodeStatus,
  CapabilityNodeSummary,
  CapabilityNodeSurface,
} from '../types/capabilityNodes';

/* ── Transforms ──────────────────────────────────────────── */

function extractAddresses(iface: RawNetworkInterfaceInfo): string[] {
  const addrs: string[] = [];
  if (iface.ipAddress) addrs.push(iface.ipAddress);
  if (iface.addresses) {
    for (const a of iface.addresses) {
      if (typeof a === 'string') addrs.push(a);
      else if (a?.address) addrs.push(a.address);
    }
  }
  if (iface.ipAddresses) addrs.push(...iface.ipAddresses);
  if (iface.ips) addrs.push(...iface.ips);
  return [...new Set(addrs)];
}

function extractIpFromMultiaddr(addr?: string): string | undefined {
  if (!addr) return undefined;
  const match = addr.match(/\/ip[46]\/([\d.]+|[a-fA-F0-9:]+)/);
  return match?.[1];
}

// Coerce the wire health summary (#388) into the strict NodeInfo shape,
// dropping malformed entries so a bad reading never throws in render. An
// `ok`-with-no-reasons node is treated as no indicator at the render layer.
function normalizeNodeHealth(raw: RawNodeHealth | undefined): NodeHealth | undefined {
  if (!raw || (raw.level !== 'warn' && raw.level !== 'error' && raw.level !== 'ok')) {
    return undefined;
  }
  const reasons = (raw.reasons ?? [])
    .filter((r) => r && typeof r.message === 'string')
    .map((r) => ({
      code: typeof r.code === 'string' ? r.code : 'unknown',
      message: r.message,
      remediation: typeof r.remediation === 'string' ? r.remediation : '',
    }));
  return { level: raw.level, reasons };
}

function normalizeNodeLabel(value?: string): string {
  return (value ?? '')
    .trim()
    .toLowerCase()
    .replace(/\.local$/, '')
    .replace(/[\s._-]+/g, '');
}

/**
 * Build the dashboard's per-node topology view from the raw `/state` maps.
 *
 * Joins identity, memory, system/accelerator, network, Thunderbolt, RDMA,
 * and health records by node id, selects each node's display memory pool
 * (system/unified RAM, reassembled Strix carve-out, or a discrete GPU's
 * labeled VRAM pool, #669), and converts the raw connection map into
 * renderable edges.
 *
 * Exported for unit tests of the memory-pool selection; production
 * consumers go through {@link useClusterState}.
 *
 * @returns The nodes keyed by id plus the edge list the topology view renders.
 */
export function transformTopology(
  raw: RawTopology,
  identities: Record<string, RawNodeIdentity>,
  memory: Record<string, RawMemoryUsage>,
  system: Record<string, RawSystemPerformanceProfile>,
  network: Record<string, RawNodeNetworkInfo>,
  tbBridge: Record<string, RawThunderboltBridge>,
  rdmaCtl: Record<string, RawRdmaCtl>,
  health: Record<string, RawNodeHealth>,
): TopologyData {
  const nodes: Record<string, NodeInfo> = {};
  const edges: TopologyEdge[] = [];

  for (const nodeId of raw.nodes ?? []) {
    if (!nodeId) continue;

    const identity = identities[nodeId];
    const mem = memory[nodeId];
    const sys = system[nodeId];
    const net = network[nodeId];

    const ramTotal = mem?.ramTotal?.inBytes ?? 0;
    const ramAvailable = mem?.ramAvailable?.inBytes ?? 0;
    const ramUsage = Math.max(ramTotal - ramAvailable, 0);

    // Memory pool for display. On unified-memory machines the serving pool IS
    // system RAM, so we show the machine's total unified RAM (not the
    // GPU-available or placement-admittable amount) so the fleet reads
    // consistently. On Apple Silicon all unified RAM is reported as system
    // RAM, so ramTotal is already the whole pool. An AMD APU (Strix Halo) is
    // also unified memory, but the BIOS carves a slice out as dedicated
    // "VRAM" that the OS does not count as system RAM, so ramTotal is only
    // the remaining slice; add the VRAM carve-out back to show the full
    // unified pool the machine has.
    //
    // A DISCRETE GPU is different: host RAM and VRAM are separate pools and
    // models serve out of VRAM, so the card shows the VRAM pool (labeled).
    // Adding the pools, as the carve-out branch would, showed a 512GB-host
    // GPU-cloud A40 node as "548.5GB" when 45GB governs what it can serve
    // (#669). Discrete vs unified is decided by placement's UMA signature
    // rather than vendor strings: a unified APU's GTT aperture spans the
    // whole system (gttTotal > vramTotal AND gttTotal >= ramTotal), while a
    // discrete card's GTT is ~= its VRAM and NVIDIA reports none at all
    // (see usable_vram_by_node in master/placement_utils.py). A missing RAM
    // reading falls to the discrete side, matching placement's conservative
    // fallback.
    const vramTotal = sys?.accelerator?.vramTotalBytes ?? 0;
    const vramUsed = sys?.accelerator?.vramUsedBytes ?? 0;
    const gttTotal = sys?.accelerator?.gttTotalBytes ?? 0;
    const isUnifiedCarveout =
      vramTotal > 0 && ramTotal > 0 && gttTotal > vramTotal && gttTotal >= ramTotal;
    const isDiscreteGpu = vramTotal > 0 && !isUnifiedCarveout;
    const hasCarveoutVram = isUnifiedCarveout;
    const unifiedTotal = isDiscreteGpu
      ? vramTotal
      : hasCarveoutVram
        ? ramTotal + vramTotal
        : ramTotal;
    const unifiedUsage = isDiscreteGpu
      ? vramUsed
      : hasCarveoutVram
        ? ramUsage + vramUsed
        : ramUsage;

    const rawIfaces = net?.interfaces ?? [];
    const networkInterfaces = rawIfaces.map((iface) => ({
      name: iface.name,
      addresses: extractAddresses(iface),
    }));

    const ipToInterface: Record<string, string> = {};
    for (const iface of networkInterfaces) {
      for (const addr of iface.addresses ?? []) {
        ipToInterface[addr] = iface.name ?? '';
      }
    }

    const hasUnmeasuredTemp =
      sys?.accelerator != null &&
      sys.accelerator.temperatureCelsius == null &&
      (sys.temp ?? 0) === 0;
    const hasUnmeasuredPower =
      sys?.accelerator != null &&
      sys.accelerator.powerWatts == null &&
      (sys.sysPower ?? 0) === 0;

    nodes[nodeId] = {
      system_info: {
        model_id: identity?.modelId,
        chip: identity?.chipId,
        memory: unifiedTotal,
        accelerator_vendor: sys?.accelerator?.vendor ?? undefined,
        accelerator_name: sys?.accelerator?.name ?? undefined,
      },
      network_interfaces: networkInterfaces,
      ip_to_interface: ipToInterface,
      mactop_info: {
        memory: {
          ram_usage: unifiedUsage,
          ram_total: unifiedTotal,
          is_vram: isDiscreteGpu || undefined,
        },
        temp:
          !hasUnmeasuredTemp && sys?.temp != null
            ? { gpu_temp_avg: Math.max(30, sys.temp) }
            : undefined,
        // `sys.gpuUsage` is a 0–100 percent; MactopInfo.gpu_usage[1] (and the
        // stories) carry a 0–1 fraction that ClusterNode re-multiplies by 100.
        // Divide here so the GPU bar isn't rendered 100× too high.
        gpu_usage:
          sys?.gpuUsage != null && sys.gpuUsage > 0 ? [0, sys.gpuUsage / 100] : undefined,
        sys_power: hasUnmeasuredPower ? undefined : sys?.sysPower,
      },
      last_mactop_update: Date.now() / 1000,
      friendly_name: identity?.friendlyName,
      os_version: identity?.osVersion,
      os_build_version: identity?.osBuildVersion,
      skulk_version: identity?.skulkVersion,
      skulk_commit: identity?.skulkCommit,
      thunderbolt_bridge: tbBridge[nodeId]?.enabled ?? false,
      rdma_enabled: rdmaCtl[nodeId]?.enabled ?? false,
      rdma_interfaces_present: rdmaCtl[nodeId]?.interfacesPresent ?? true,
      node_health: normalizeNodeHealth(health[nodeId]),
    };
  }

  const connections = raw.connections;
  if (connections) {
    for (const [source, sinks] of Object.entries(connections)) {
      if (!sinks || typeof sinks !== 'object') continue;
      for (const [sink, edgeList] of Object.entries(sinks)) {
        if (!Array.isArray(edgeList)) continue;
        for (const edge of edgeList) {
          if (!edge || typeof edge !== 'object') continue;

          let sendBackIp: string | undefined;
          let sourceRdmaIface: string | undefined;
          let sinkRdmaIface: string | undefined;

          if ('sinkMultiaddr' in edge && edge.sinkMultiaddr) {
            const ma = edge.sinkMultiaddr as { ipAddress?: string; address?: string };
            sendBackIp = ma.ipAddress ?? extractIpFromMultiaddr(ma.address);
          } else if ('sourceRdmaIface' in edge) {
            sourceRdmaIface = (edge as RawConnectionEdge).sourceRdmaIface;
            sinkRdmaIface = (edge as RawConnectionEdge).sinkRdmaIface;
          }

          if (nodes[source] && nodes[sink] && source !== sink) {
            let sendBackInterface: string | undefined;
            if (sendBackIp) {
              sendBackInterface =
                nodes[source]?.ip_to_interface?.[sendBackIp] ??
                nodes[sink]?.ip_to_interface?.[sendBackIp];
            }
            edges.push({ source, target: sink, sendBackIp, sendBackInterface, sourceRdmaIface, sinkRdmaIface });
          }
        }
      }
    }
  }

  return { nodes, edges };
}

function ensureLocalNodePresent(
  topology: TopologyData,
  localNodeId: string | null,
  localNodeIdentity: RawLocalNodeIdentityResponse | null,
  identities: Record<string, RawNodeIdentity>,
): TopologyData {
  if (!localNodeId) return topology;
  if (topology.nodes[localNodeId]) return topology;

  const normalizedLocalHostname = normalizeNodeLabel(localNodeIdentity?.hostname);
  const localIpAddress = localNodeIdentity?.ipAddress?.trim();
  const matchedRealLocalNode = Object.values(topology.nodes).some((node) => {
    const normalizedFriendlyName = normalizeNodeLabel(node.friendly_name);
    if (
      normalizedLocalHostname.length > 0 &&
      normalizedFriendlyName.length > 0 &&
      normalizedFriendlyName === normalizedLocalHostname
    ) {
      return true;
    }
    if (!localIpAddress || localIpAddress.length === 0) return false;
    return (node.network_interfaces ?? []).some((iface) =>
      (iface.addresses ?? []).includes(localIpAddress),
    );
  });

  if (matchedRealLocalNode) return topology;

  const localIdentity = identities[localNodeId];
  return {
    nodes: {
      ...topology.nodes,
      [localNodeId]: {
        system_info: {
          model_id: localIdentity?.modelId,
          chip: localIdentity?.chipId,
          memory: 0,
        },
        network_interfaces: [],
        ip_to_interface: {},
        mactop_info: {
          memory: { ram_usage: 0, ram_total: 0 },
        },
        last_mactop_update: Date.now() / 1000,
        friendly_name: localIdentity?.friendlyName,
        os_version: localIdentity?.osVersion,
        os_build_version: localIdentity?.osBuildVersion,
        skulk_version: localIdentity?.skulkVersion,
        skulk_commit: localIdentity?.skulkCommit,
        syncing: true,
      },
    },
    edges: topology.edges,
  };
}

/**
 * Adds hosts that publish capability nodes but are absent from the
 * replicated topology. A management-only (`--no-worker`) host emits no
 * `NodeGatheredInfo`, so it never enters `/state.topology.nodes`, yet it is
 * exactly the shape a capability node lives on. Its identity and derived
 * health come from telemetry; it carries no memory or compute readings, so
 * the node renders with an empty gauge rather than a fabricated one. Only
 * hosts that appear in the projection are added, so the graph is unchanged
 * for fleets without capability nodes.
 */
export function ensureCapabilityHostsPresent(
  topology: TopologyData,
  capabilityHosts: readonly string[],
  identities: Record<string, RawNodeIdentity>,
  health: Record<string, RawNodeHealth>,
): TopologyData {
  const missing = capabilityHosts.filter((hostNodeId) => !topology.nodes[hostNodeId]);
  if (missing.length === 0) return topology;
  const nodes: Record<string, NodeInfo> = { ...topology.nodes };
  for (const hostNodeId of missing) {
    const identity = identities[hostNodeId];
    nodes[hostNodeId] = {
      system_info: {
        model_id: identity?.modelId,
        chip: identity?.chipId,
        memory: 0,
      },
      network_interfaces: [],
      ip_to_interface: {},
      mactop_info: { memory: { ram_usage: 0, ram_total: 0 } },
      last_mactop_update: Date.now() / 1000,
      friendly_name: identity?.friendlyName,
      os_version: identity?.osVersion,
      os_build_version: identity?.osBuildVersion,
      skulk_version: identity?.skulkVersion,
      skulk_commit: identity?.skulkCommit,
      node_health: normalizeNodeHealth(health[hostNodeId]),
    };
  }
  return { nodes, edges: topology.edges };
}

/* ── Public types ────────────────────────────────────────── */

export type RawDownloads = Record<string, unknown[]>;
export type NodeDiskInfo = Record<string, { total: { inBytes: number }; available: { inBytes: number } }>;

export interface RawShardAssignments {
  modelId?: string;
  nodeToRunner?: Record<string, string>;
  runnerToShard?: Record<string, Record<string, unknown>>;
}

export interface RawInstanceInner {
  instanceId?: string;
  shardAssignments?: RawShardAssignments;
  /**
   * Context window, in tokens, the placement was stamped with: the window a
   * served engine loaded with, and the most context the API admits for it.
   */
  contextTokenLimit?: number | null;
  /**
   * Fabric-maintained system placement marker ("steward" = the
   * intelligent-fabric resident). System placements are hidden from
   * ordinary instance surfaces; the steward has its own chat surface.
   */
  systemRole?: string | null;
}

export type RawInstances = Record<
  string,
  {
    MlxRingInstance?: RawInstanceInner;
    MlxJacclInstance?: RawInstanceInner;
    // Pooled multi-node GGUF (llama.cpp RPC driver+donor, #328). A third
    // instance variant; consumers that only knew MlxRing/MlxJaccl silently
    // dropped every pooled instance.
    LlamaRpcInstance?: RawInstanceInner;
  }
>;

export type RawRunners = Record<string, Record<string, unknown>>;

/**
 * Instances whose node is installing an on-demand engine (the video engine)
 * before the model can load: those with a pending or running `InstallEngine`
 * task in cluster state, each with the install's approximate download.
 *
 * @param tasks - The raw `tasks` map from `GET /state`.
 * @returns Instance id to approximate download bytes (zero when unknown).
 */
export function engineInstallBytesByInstance(
  tasks: Record<string, unknown> | undefined,
): ReadonlyMap<string, number> {
  const installing = new Map<string, number>();
  for (const tagged of Object.values(tasks ?? {})) {
    if (!tagged || typeof tagged !== 'object') continue;
    const task = (tagged as Record<string, unknown>).InstallEngine;
    if (!task || typeof task !== 'object') continue;
    const { taskStatus, instanceId, approximateDownloadBytes } = task as Record<string, unknown>;
    if ((taskStatus === 'Pending' || taskStatus === 'Running') && typeof instanceId === 'string') {
      installing.set(
        instanceId,
        typeof approximateDownloadBytes === 'number' ? approximateDownloadBytes : 0,
      );
    }
  }
  return installing;
}

export interface ClusterState {
  topology: TopologyData | null;
  localNodeId: string | null;
  connected: boolean;
  lastUpdate: number | null;
  downloads: RawDownloads;
  nodeDisk: NodeDiskInfo;
  instances: RawInstances;
  instanceFailures?: RawStateResponse['instanceFailures'];
  instanceFailureDetails?: RawStateResponse['instanceFailureDetails'];
  runners: RawRunners;
  nodeThunderbolt: Record<string, RawThunderboltInfo>;
  nodeThunderboltBridge: Record<string, RawThunderboltBridge>;
  nodeRdmaCtl: Record<string, RawRdmaCtl>;
  nodeCapabilities: Record<string, string[]>;
  /** Capability-node summaries per host, already validated and typed. */
  capabilityNodes: Record<string, CapabilityNodeSummary[]>;
  nodeResources: Record<string, RawNodeResources>;
  thunderboltBridgeCycles: string[][];
  /** Instances waiting for their node to install an on-demand engine, with
   *  each install's approximate download in bytes. */
  engineInstallBytesByInstance: ReadonlyMap<string, number>;
  /** True while a cluster that started cold is still restoring from its record. */
  restartRecoveryPending: boolean;
  /** Models the restore is bringing back, once chosen; null otherwise. */
  restartRecoveryPlacements: number | null;
}

const CAPABILITY_NODE_STATUSES: ReadonlySet<string> = new Set([
  'installed',
  'starting',
  'ready',
  'degraded',
  'disabled',
  'configuration_invalid',
  'failed',
]);
const CAPABILITY_ACTION_KINDS: ReadonlySet<string> = new Set(['surface', 'descriptor', 'link']);

/**
 * Validates the raw `capabilityNodes` projection into typed summaries.
 * Entries missing identity, status, or freshness are dropped rather than
 * rendered half-formed: a satellite the dashboard cannot name or place is
 * worse than none. Surfaces of unknown kinds and malformed actions are
 * skipped individually so one bad entry does not hide a whole node.
 */
export function normalizeCapabilityNodes(
  raw: Record<string, RawCapabilityNodeSummary[]> | undefined,
): Record<string, CapabilityNodeSummary[]> {
  const result: Record<string, CapabilityNodeSummary[]> = {};
  if (!raw) return result;
  for (const [hostNodeId, entries] of Object.entries(raw)) {
    if (!Array.isArray(entries)) continue;
    const summaries: CapabilityNodeSummary[] = [];
    for (const entry of entries) {
      if (
        !entry.pluginId ||
        !entry.nodeId ||
        !entry.bundleId ||
        !entry.version ||
        !entry.status ||
        !CAPABILITY_NODE_STATUSES.has(entry.status) ||
        typeof entry.observedAt !== 'string'
      ) {
        continue;
      }
      const surfaces: CapabilityNodeSurface[] = [];
      for (const surface of entry.surfaces ?? []) {
        if (surface.kind !== 'link' || !surface.surfaceId || !surface.url) continue;
        surfaces.push({
          surfaceId: surface.surfaceId,
          title: surface.title ?? surface.surfaceId,
          kind: 'link',
          url: surface.url,
          ready: surface.ready ?? true,
        });
      }
      const actions: CapabilityNodeAction[] = [];
      for (const action of entry.actions ?? []) {
        if (!action.actionId || !action.kind || !CAPABILITY_ACTION_KINDS.has(action.kind)) continue;
        actions.push({
          actionId: action.actionId,
          title: action.title ?? action.actionId,
          kind: action.kind as CapabilityNodeActionKind,
          surfaceId: action.surfaceId ?? null,
          capabilityId: action.capabilityId ?? null,
          payload: action.payload ?? null,
          url: action.url ?? null,
        });
      }
      summaries.push({
        pluginId: entry.pluginId,
        nodeId: entry.nodeId,
        bundleId: entry.bundleId,
        version: entry.version,
        title: entry.title ?? null,
        status: entry.status as CapabilityNodeStatus,
        ownerAvailable: entry.ownerAvailable ?? false,
        surfaces,
        actions,
        operationsActive: entry.operationsActive ?? 0,
        observedAt: entry.observedAt,
      });
    }
    if (summaries.length > 0) result[hostNodeId] = summaries;
  }
  return result;
}

const CONNECTION_LOST_THRESHOLD = 3;
const POLL_INTERVAL = 1000;

/**
 * Polls `/state` and exposes a normalized view of the cluster.
 *
 * Backed by RTK Query under the hood — components calling this share a single
 * cache entry, so opening multiple topology surfaces doesn't fan out into
 * multiple HTTP requests. Polling is driven by RTK Query's `pollingInterval`.
 *
 * `connected` flips false after `CONNECTION_LOST_THRESHOLD` consecutive
 * failures so the dashboard's connection indicator doesn't oscillate on a
 * single bad poll.
 */
export function useClusterState(): ClusterState {
  const stateQuery = useGetRawStateQuery(undefined, { pollingInterval: POLL_INTERVAL });
  const nodeIdQuery = useGetLocalNodeIdQuery();
  const nodeIdentityQuery = useGetLocalNodeIdentityQuery();

  // Failure counter rides on top of the query state so we can require a
  // sustained outage before flipping `connected` to false.
  const failuresRef = useRef(0);
  const [connected, setConnected] = useState(false);
  const [lastUpdate, setLastUpdate] = useState<number | null>(null);

  useEffect(() => {
    if (stateQuery.isError) {
      failuresRef.current += 1;
      if (failuresRef.current >= CONNECTION_LOST_THRESHOLD) {
        // eslint-disable-next-line react-hooks/set-state-in-effect -- Connection health follows the external RTK polling result and failure counter.
        setConnected(false);
      }
    } else if (stateQuery.isSuccess && !stateQuery.isFetching) {
      failuresRef.current = 0;
      setConnected(true);
      setLastUpdate(Date.now());
    }
    // We only care about the transitions of the query; the query object
    // itself is replaced each render but its boolean status fields are stable.
  }, [stateQuery.isError, stateQuery.isSuccess, stateQuery.isFetching]);

  // Resolved local node id: prefer the value from /node/identity (which
  // includes hostname + ip + node id) over /node_id alone.
  const resolvedLocalNodeId = useMemo(() => {
    if (nodeIdentityQuery.data?.nodeId) return nodeIdentityQuery.data.nodeId;
    if (nodeIdQuery.data) return nodeIdQuery.data;
    return null;
  }, [nodeIdentityQuery.data, nodeIdQuery.data]);

  const data = stateQuery.data;

  const topology = useMemo<TopologyData | null>(() => {
    if (!data?.topology) return null;
    const transformed = transformTopology(
      data.topology,
      data.nodeIdentities ?? {},
      data.nodeMemory ?? {},
      data.nodeSystem ?? {},
      data.nodeNetwork ?? {},
      data.nodeThunderboltBridge ?? {},
      data.nodeRdmaCtl ?? {},
      data.nodeHealth ?? {},
    );
    // Capability hosts first: a management-only host that publishes
    // capability nodes is placed from telemetry with its real identity and
    // health, whether it is this dashboard's own host or a remote one.
    const withCapabilityHosts = CAPABILITY_SATELLITES_ENABLED
      ? ensureCapabilityHostsPresent(
          transformed,
          Object.keys(data.capabilityNodes ?? {}),
          data.nodeIdentities ?? {},
          data.nodeHealth ?? {},
        )
      : transformed;
    return ensureLocalNodePresent(
      withCapabilityHosts,
      resolvedLocalNodeId,
      nodeIdentityQuery.data ?? null,
      data.nodeIdentities ?? {},
    );
  }, [data, resolvedLocalNodeId, nodeIdentityQuery.data]);

  const capabilityNodes = useMemo(
    () => normalizeCapabilityNodes(data?.capabilityNodes),
    [data?.capabilityNodes],
  );
  const installingEngine = useMemo(
    () => engineInstallBytesByInstance(data?.tasks),
    [data?.tasks],
  );

  return {
    topology,
    localNodeId: resolvedLocalNodeId,
    connected,
    lastUpdate,
    downloads: (data?.downloads ?? {}) as RawDownloads,
    nodeDisk: (data?.nodeDisk ?? {}) as NodeDiskInfo,
    instances: (data?.instances ?? {}) as RawInstances,
    instanceFailures: data ? data.instanceFailures ?? [] : undefined,
    instanceFailureDetails: data?.instanceFailureDetails,
    runners: (data?.runners ?? {}) as RawRunners,
    nodeThunderbolt: data?.nodeThunderbolt ?? {},
    nodeThunderboltBridge: data?.nodeThunderboltBridge ?? {},
    nodeRdmaCtl: data?.nodeRdmaCtl ?? {},
    nodeResources: data?.nodeResources ?? {},
    nodeCapabilities: data?.nodeCapabilities ?? {},
    capabilityNodes,
    thunderboltBridgeCycles: data?.thunderboltBridgeCycles ?? [],
    engineInstallBytesByInstance: installingEngine,
    restartRecoveryPending: data?.restartRecoveryPending ?? false,
    restartRecoveryPlacements: data?.restartRecoveryPlacements ?? null,
  };
}
