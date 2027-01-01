import { apiSlice } from '../api';

/* ── Raw response types (camelCase from Python CamelCaseModel) ── */

export interface RawNodeIdentity {
  modelId?: string;
  chipId?: string;
  friendlyName?: string;
  osVersion?: string;
  osBuildVersion?: string;
  skulkVersion?: string;
  skulkCommit?: string;
}

export interface RawMemoryUsage {
  ramTotal?: { inBytes: number };
  ramAvailable?: { inBytes: number };
}

export interface RawAcceleratorMetrics {
  vendor?: string;
  name?: string;
  utilizationRatio?: number | null;
  vramTotalBytes?: number | null;
  vramUsedBytes?: number | null;
  /**
   * GTT (GPU-addressable system memory) aperture size. The UMA signature:
   * an APU's GTT spans the whole system, a discrete card's is ~= its VRAM.
   */
  gttTotalBytes?: number | null;
  powerWatts?: number | null;
  temperatureCelsius?: number | null;
  clockMhz?: number | null;
}

export interface RawSystemPerformanceProfile {
  gpuUsage?: number;
  temp?: number;
  sysPower?: number;
  pcpuUsage?: number;
  ecpuUsage?: number;
  accelerator?: RawAcceleratorMetrics | null;
}

export interface RawNetworkInterfaceInfo {
  name?: string;
  ipAddress?: string;
  addresses?: Array<{ address?: string } | string>;
  ipAddresses?: string[];
  ips?: string[];
}

export interface RawNodeNetworkInfo {
  interfaces?: RawNetworkInterfaceInfo[];
}

export interface RawConnectionEdge {
  sinkMultiaddr?: { address?: string; ipAddress?: string };
  sourceRdmaIface?: string;
  sinkRdmaIface?: string;
}

export interface RawTopology {
  nodes?: string[];
  connections?: Record<string, Record<string, RawConnectionEdge[]>>;
}

export interface RawThunderboltBridge {
  enabled: boolean;
  exists: boolean;
  serviceName?: string | null;
}

export interface RawThunderboltInterface {
  rdmaInterface: string;
  domainUuid: string;
  linkSpeed: string;
}

export interface RawThunderboltInfo {
  interfaces: RawThunderboltInterface[];
}

export interface RawRdmaCtl {
  enabled: boolean;
  interfacesPresent?: boolean;
}

/** Resolved node policy and placement capability advertised over telemetry. */
export interface RawNodeResources {
  backends?: string[];
  engineBuilds?: Record<string, string>;
  /** Implemented model families bound to measured native-image build identities. */
  nativeImageFamilies?: Record<string, string[]>;
  hardwareClasses?: string[];
  participation?: 'full' | 'management' | 'ffn_only';
  dataTransport?: 'gossipsub' | 'zenoh';
}

/** One derived health problem on a node, with its remediation (#388). */
export interface RawNodeHealthReason {
  code: string;
  message: string;
  remediation: string;
}

/** Derived per-node health summary, keyed by node id in `/state` (#388). */
export interface RawNodeHealth {
  level: 'ok' | 'warn' | 'error';
  reasons?: RawNodeHealthReason[];
}

/** One capability node summary as `GET /state` projects it (camelCase). */
export interface RawCapabilityNodeSummary {
  pluginId?: string;
  nodeId?: string;
  bundleId?: string;
  version?: string;
  title?: string | null;
  status?: string;
  ownerAvailable?: boolean;
  surfaces?: Array<{
    surfaceId?: string;
    title?: string;
    kind?: string;
    url?: string;
    ready?: boolean;
  }>;
  actions?: Array<{
    actionId?: string;
    title?: string;
    kind?: string;
    surfaceId?: string | null;
    capabilityId?: string | null;
    payload?: Record<string, unknown> | null;
    url?: string | null;
  }>;
  operationsActive?: number;
  observedAt?: string;
}

export interface RawStateResponse {
  instanceFailures?: Array<{
    instanceId: string;
    modelId: string;
    recordedAt: string;
    systemRole?: string | null;
    errorCode: string;
  }>;
  instanceFailureDetails?: Record<string, { instance_id?: string; reason?: string }>;
  topology?: RawTopology;
  instances?: Record<string, unknown>;
  runners?: Record<string, unknown>;
  /** Tasks by id, each tagged by its type (e.g. `{ "InstallEngine": {...} }`). */
  tasks?: Record<string, unknown>;
  downloads?: Record<string, unknown[]>;
  nodeIdentities?: Record<string, RawNodeIdentity>;
  nodeMemory?: Record<string, RawMemoryUsage>;
  nodeSystem?: Record<string, RawSystemPerformanceProfile>;
  nodeNetwork?: Record<string, RawNodeNetworkInfo>;
  nodeDisk?: Record<string, { total: { inBytes: number }; available: { inBytes: number } }>;
  nodeThunderbolt?: Record<string, RawThunderboltInfo>;
  nodeThunderboltBridge?: Record<string, RawThunderboltBridge>;
  nodeRdmaCtl?: Record<string, RawRdmaCtl>;
  nodeResources?: Record<string, RawNodeResources>;
  nodeHealth?: Record<string, RawNodeHealth>;
  nodeCapabilities?: Record<string, string[]>;
  /** Capability-node summaries per host node id (topology satellites). */
  capabilityNodes?: Record<string, RawCapabilityNodeSummary[]>;
  thunderboltBridgeCycles?: string[][];
  /** True while a cluster that started cold is still restoring from its record. */
  restartRecoveryPending?: boolean;
  /** Models the restore is bringing back, once chosen; null outside a restore. */
  restartRecoveryPlacements?: number | null;
}

export interface RawLocalNodeIdentityResponse {
  nodeId?: string;
  hostname?: string;
  ipAddress?: string;
}

/* ── Endpoints ── */

/**
 * Cluster-state endpoints injected into the root API slice. Polling is
 * controlled by the caller (LiveTab uses { skip: !panelOpen }, topology view
 * polls always). The transform stays out of the cache so consumers can read
 * the raw shape and run their own derivations.
 */
export interface RestartNodeResponse {
  status: 'restarting' | 'restart_sent' | 'restart_already_pending';
  node_id: string;
}

export const clusterApi = apiSlice.injectEndpoints({
  endpoints: (build) => ({
    getRawState: build.query<RawStateResponse, void>({
      query: () => '/state',
      providesTags: ['ClusterState'],
    }),
    getLocalNodeId: build.query<string, void>({
      // The /node_id endpoint returns the bare node id as a JSON string. RTK
      // Query parses JSON automatically; the response type is therefore a
      // plain string.
      query: () => '/node_id',
    }),
    getLocalNodeIdentity: build.query<RawLocalNodeIdentityResponse, void>({
      query: () => '/node/identity',
    }),
    restartNode: build.mutation<RestartNodeResponse, { nodeId?: string }>({
      query: ({ nodeId }) => ({
        url: nodeId ? `/admin/restart?node_id=${encodeURIComponent(nodeId)}` : '/admin/restart',
        method: 'POST',
      }),
    }),
  }),
});

export const {
  useGetRawStateQuery,
  useGetLocalNodeIdQuery,
  useGetLocalNodeIdentityQuery,
  useRestartNodeMutation,
} = clusterApi;
