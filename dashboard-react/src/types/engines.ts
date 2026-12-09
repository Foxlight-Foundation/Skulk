/**
 * The cluster's add-on engines report (`GET /v1/engines`), update/staging
 * operations (`POST /v1/engines/{engine_id}/install|update`,
 * `GET|DELETE /v1/engines/operations/{operation_id}`), pin mutations
 * (`PUT|DELETE /v1/engines/{engine_id}/pin`), discovery refresh
 * (`POST /v1/engines/refresh`), and in-place changes
 * (`POST /v1/engines/{engine_id}/activate|rollback|remove`).
 *
 * An add-on engine is an engine package: a program that runs models and is
 * installed on a machine separately from Skulk. Field meanings are documented
 * with the routes in the API guide.
 */

/** The accelerator class one build of an engine runs on. */
export type EngineLane = 'metal' | 'cuda' | 'rocm' | 'vulkan' | 'cpu';

/** Lifecycle status of one package lane on one machine. */
export type EnginePackageStatus = 'active' | 'staged' | 'unusable' | 'offered';

/** What a person may ask a machine to do with an engine it holds. */
export type EngineAction = 'activate' | 'rollback' | 'remove';

/** How a guarded update, activation or rollback interacts with a lane pin. */
export type EnginePinAction = 'keep' | 'pin_target' | 'clear_pin' | 'clear';

/** All bounded engine package operations a node tracks. */
export type EngineOperationKind =
  | 'stage'
  | 'update'
  | 'activate'
  | 'rollback'
  | 'remove'
  | 'refresh';

/** Progress and terminal phases of one engine package operation. */
export type EngineOperationPhase =
  | 'queued'
  | 'verifying_metadata'
  | 'downloading'
  | 'unpacking'
  | 'activating'
  | 'completed'
  | 'cancelled'
  | 'failed';

/** How the last model load on one build ended on one machine. */
export interface EngineLoadResult {
  build: string;
  outcome: 'loaded' | 'refused' | 'failed';
  /** The engine's own refusal code; present only for `refused`. */
  code?: string | null;
  modelId: string;
  /** When the load ended, by the machine's own clock. */
  atUnixMs: number;
}

/** One engine on one accelerator class on one machine. */
export interface EnginePackage {
  engineId: string;
  lane: string;
  backendTag: string;
  /**
   * `active`: the machine holds a build and new launches use it.
   * `staged`: the machine holds verified build(s) on disk without an active selection yet.
   * `unusable`: it holds a build it cannot use; `problem` says why.
   * `offered`: it holds none and installs one when a model needs it.
   */
  status: EnginePackageStatus;
  /** Identity of the active or offered build. */
  build?: string | null;
  engineVersion?: string | null;
  generation?: number | null;
  publisher?: string | null;
  /** How far an offered build is released. */
  channel?: 'stable' | 'candidate' | null;
  /** Every build of this engine on the machine's disk. */
  installedBuilds?: string[];
  /** The build that was in use before the active one, when it is kept. */
  rollbackBuild?: string | null;
  /** Manifest digest pinned for this node, engine and lane, or null when unpinned. */
  pinnedBuild?: string | null;
  /** Monotonic pin policy revision (0 when never pinned). */
  pinRevision?: number;
  /** Recommended build digest for this host in the followed channel. */
  availableBuild?: string | null;
  availableEngineVersion?: string | null;
  availableGeneration?: number | null;
  availableChannel?: 'stable' | 'candidate' | null;
  availableDownloadBytes?: number | null;
  /** Whether a compatible newer or preferred build is available in the followed channel. */
  updateAvailable?: boolean;
  /** Short refusal code for an unusable build. */
  problem?: string | null;
  downloadBytes?: number | null;
  overheadBytes?: number | null;
  loadResults?: EngineLoadResult[];
  /**
   * Models a build of this engine said it cannot load. Skulk does not give
   * such a build that model again; the next engine that can run it is used.
   */
  unsupportedModels?: EngineLoadResult[];
}

/** Progress and outcome record for one bounded engine package operation. */
export interface EnginePackageOperation {
  operationId: string;
  nodeId: string;
  engineId?: string | null;
  lane?: EngineLane | null;
  kind: EngineOperationKind;
  targetBuild?: string | null;
  expectedActiveBuild?: string | null;
  requireExpectedActiveBuild?: boolean;
  phase: EngineOperationPhase;
  bytesDownloaded?: number;
  bytesTotal?: number | null;
  committedActiveBuild?: string | null;
  errorCode?: string | null;
  message?: string | null;
  startedAtUnixMs?: number;
  updatedAtUnixMs?: number;
}

/** Durable revisioned pin or unpin tombstone for one node, engine and lane. */
export interface EnginePackagePin {
  nodeId: string;
  engineId: string;
  lane: EngineLane;
  revision: number;
  pinnedBuild: string | null;
}

/** One machine's entry for an engine. */
export interface EngineNodePackage {
  nodeId: string;
  package: EnginePackage;
}

/** One engine and every machine that holds it or is offered it. */
export interface EngineEntry {
  engineId: string;
  name: string;
  nodes: EngineNodePackage[];
}

/** The whole report. */
export interface EnginesReport {
  /** Whether add-on engines are turned on for the machine that answered. */
  packagesEnabled: boolean;
  engines: EngineEntry[];
  /** Active and recent engine package operations reported across nodes. */
  operations?: EnginePackageOperation[];
}

/** A change to make to one engine on one machine. */
export interface EngineChangeRequest {
  engineId: string;
  action: EngineAction;
  nodeId: string;
  lane: string;
  /** The build to use or delete. Left out to delete the whole engine. */
  build?: string;
  expectedActiveBuild?: string | null;
  requireExpectedActiveBuild?: boolean;
  pinAction?: EnginePinAction;
  expectedPinRevision?: number;
}

/** What the machine holds for the engine straight after a change. */
export interface EngineChange {
  nodeId: string;
  engineId: string;
  lane: string;
  action: EngineAction;
  /** Null when the machine no longer holds or is offered the engine. */
  package: EnginePackage | null;
}

/** Request to refresh signed discovery metadata across nodes. */
export interface EngineRefreshRequest {
  nodeId?: string;
  offline?: boolean;
  wait?: boolean;
}

/** Response from `POST /v1/engines/refresh`. */
export interface EngineRefreshResponse {
  operations: EnginePackageOperation[];
  engines: EnginesReport;
}

/** Request to stage a build on one machine without activating it. */
export interface EngineInstallRequest {
  engineId: string;
  nodeId: string;
  lane: string;
  build?: string;
  operationId?: string;
  bundlePath?: string;
  offline?: boolean;
}

/** Request to stage and atomically activate a build on one machine. */
export interface EngineUpdateRequest extends EngineInstallRequest {
  expectedActiveBuild?: string | null;
  requireExpectedActiveBuild?: boolean;
  pinAction?: EnginePinAction;
  expectedPinRevision?: number;
}

/** Request to pin a lane on one machine to an exact build. */
export interface EnginePinSetRequest {
  engineId: string;
  nodeId: string;
  lane: string;
  build: string;
  expectedRevision: number;
}

/** Request to clear a lane pin on one machine. */
export interface EnginePinClearRequest {
  engineId: string;
  nodeId: string;
  lane: string;
  expectedRevision: number;
}
