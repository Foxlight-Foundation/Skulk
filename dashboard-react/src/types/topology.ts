/** Memory sample returned by the topology polling layer. */
export interface MactopMemory {
  ram_usage: number;
  ram_total: number;
  /**
   * True when the figures describe a discrete GPU's VRAM pool rather than
   * system/unified RAM. Discrete-GPU nodes serve models out of VRAM, so the
   * node card shows that pool (labeled) instead of host RAM, which on
   * big-host GPU clouds overstates useful capacity by an order of magnitude.
   */
  is_vram?: boolean;
}

/** Temperature sample returned by the topology polling layer. */
export interface MactopTemp {
  gpu_temp_avg: number;
}

/** Node monitoring snapshot consumed by dashboard topology components. */
export interface MactopInfo {
  memory?: MactopMemory;
  temp?: MactopTemp;
  gpu_usage?: [number, number];
  sys_power?: number;
}

/** Basic hardware identity information for a node. */
export interface SystemInfo {
  model_id?: string;
  chip?: string;
  memory?: number;
  /** Accelerator vendor from telemetry (`nvidia`, `amd`, ...), when measured. */
  accelerator_vendor?: string;
  /** Accelerator marketing name (e.g. `NVIDIA A100 80GB PCIe`), when measured. */
  accelerator_name?: string;
}

/** One network interface known for a node. */
export interface NetworkInterfaceInfo {
  name?: string;
  addresses?: string[];
}

/** Severity of a node's derived health (#388). */
export type NodeHealthLevel = 'ok' | 'warn' | 'error';

/** One concrete node problem and the operator's path to fix it (#388). */
export interface NodeHealthReason {
  code: string;
  message: string;
  remediation: string;
}

/** Aggregate derived health for a node, rendered as a topology indicator. */
export interface NodeHealth {
  level: NodeHealthLevel;
  reasons: NodeHealthReason[];
}

/** Normalized node record used by the topology graph and cards. */
export interface NodeInfo {
  system_info?: SystemInfo;
  network_interfaces?: NetworkInterfaceInfo[];
  ip_to_interface?: Record<string, string>;
  mactop_info?: MactopInfo;
  last_mactop_update: number;
  friendly_name?: string;
  os_version?: string;
  os_build_version?: string;
  skulk_version?: string;
  skulk_commit?: string;
  thunderbolt_bridge?: boolean;
  rdma_enabled?: boolean;
  rdma_interfaces_present?: boolean;
  syncing?: boolean;
  /** Derived health summary for this node (#388); absent when unknown. */
  node_health?: NodeHealth;
}

/** Directed edge between two nodes in the cluster topology graph. */
export interface TopologyEdge {
  source: string;
  target: string;
  sendBackIp?: string;
  sendBackInterface?: string;
  sourceRdmaIface?: string;
  sinkRdmaIface?: string;
}

/** Complete normalized topology graph returned by the dashboard data layer. */
export interface TopologyData {
  nodes: Record<string, NodeInfo>;
  edges: TopologyEdge[];
}

export type DeviceModel =
  | 'macbook-pro'
  | 'mac-studio'
  | 'mac-mini'
  | 'windows-pc'
  | 'amd-strix'
  | 'nvidia-gpu'
  | 'unknown';

/**
 * Best-effort device-family classifier used for dashboard hardware icons.
 *
 * Macs are identified by their `modelId` ("Mac mini", "Mac Studio"). Windows
 * hosts are identified by their `osVersion` ("Windows 11 ...", "Windows 10 ...")
 * so every Windows node carries the Windows mark just as Mac nodes carry the
 * Apple mark. AMD Ryzen AI Max (Strix Halo) mini-PCs on Linux report a
 * barebones vendor string as `modelId` (e.g. "Nimo Direct Inc. MME3L"), so
 * they are matched on `chipId` instead, which carries the SoC name ("AMD Ryzen
 * AI Max+ 395 w/ Radeon 8060S").
 *
 * @param modelId machine model string (Apple's "Mac mini", or a barebones name)
 * @param chipId  SoC/chip string; the reliable signal for AMD AI Max hardware
 * @param acceleratorVendor accelerator vendor from telemetry (`nvidia`, ...);
 *   the reliable signal for discrete-GPU nodes whose modelId is a container
 *   hostname. Omitting it skips NVIDIA classification, so pass it wherever
 *   node telemetry is available.
 * @param osVersion operating system version string (`Windows 11 ...`, etc.)
 */
export function detectDeviceModel(
  modelId?: string,
  chipId?: string,
  acceleratorVendor?: string,
  osVersion?: string,
): DeviceModel {
  if (osVersion?.trim().toLowerCase().startsWith('windows')) {
    return 'windows-pc';
  }
  const chip = chipId?.toLowerCase() ?? '';
  // AMD Ryzen AI Max / Strix Halo: match on the chip, not the barebones modelId.
  if (chip.includes('ryzen ai max') || chip.includes('strix halo') || chip.includes('ai max')) {
    return 'amd-strix';
  }
  // Discrete NVIDIA nodes (rented pods, CUDA boxes) rarely carry a meaningful
  // machine modelId (containers report a runtime hostname); the accelerator
  // vendor from NVML telemetry is the reliable signal (#555).
  if (acceleratorVendor?.toLowerCase() === 'nvidia') {
    return 'nvidia-gpu';
  }
  if (!modelId) return 'unknown';
  const lower = modelId.toLowerCase();
  if (lower === 'macbook pro' || lower.includes('macbook')) return 'macbook-pro';
  if (lower === 'mac studio') return 'mac-studio';
  if (lower === 'mac mini') return 'mac-mini';
  return 'unknown';
}
