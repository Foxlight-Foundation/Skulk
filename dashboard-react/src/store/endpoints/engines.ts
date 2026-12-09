import { current } from '@reduxjs/toolkit';
import { apiSlice } from '../api';
import type {
  EngineChange,
  EngineChangeRequest,
  EngineInstallRequest,
  EnginePackage,
  EnginePackageOperation,
  EnginePackagePin,
  EnginePinClearRequest,
  EnginePinSetRequest,
  EngineRefreshRequest,
  EngineRefreshResponse,
  EnginesReport,
  EngineUpdateRequest,
} from '../../types/engines';

/**
 * Put a machine's answer to a change into the report, so the panel shows what
 * the machine holds now without waiting for its next report.
 *
 * A null package means the machine no longer holds or is offered the engine,
 * so its entry leaves the report, and an engine no machine reports leaves too.
 */
export function applyEngineChange(report: EnginesReport, change: EngineChange): EnginesReport {
  const same = (entry: { nodeId: string; package: EnginePackage }) =>
    entry.nodeId === change.nodeId && entry.package.lane === change.lane;
  const known = report.engines.some(engine => engine.engineId === change.engineId);
  const engines = report.engines.map(engine => {
    if (engine.engineId !== change.engineId) return engine;
    const others = engine.nodes.filter(entry => !same(entry));
    const nodes = change.package ? [...others, { nodeId: change.nodeId, package: change.package }] : others;
    nodes.sort((left, right) => left.nodeId.localeCompare(right.nodeId) || left.package.lane.localeCompare(right.package.lane));
    return { ...engine, nodes };
  }).filter(engine => engine.nodes.length > 0);
  if (!known && change.package) {
    engines.push({
      engineId: change.engineId,
      name: change.engineId.split('.').slice(1).join('.') || change.engineId,
      nodes: [{ nodeId: change.nodeId, package: change.package }],
    });
    engines.sort((left, right) => left.engineId.localeCompare(right.engineId));
  }
  return { ...report, engines };
}

/**
 * Overlay a confirmed pin or unpin tombstone directly into the cached report.
 */
export function applyEnginePin(report: EnginesReport, pin: EnginePackagePin): EnginesReport {
  const engines = report.engines.map(engine => {
    if (engine.engineId !== pin.engineId) return engine;
    return {
      ...engine,
      nodes: engine.nodes.map(entry => {
        if (entry.nodeId !== pin.nodeId || entry.package.lane !== pin.lane) return entry;
        const currentRevision = entry.package.pinRevision ?? 0;
        if (pin.revision < currentRevision) return entry;
        return {
          ...entry,
          package: {
            ...entry.package,
            pinnedBuild: pin.pinnedBuild,
            pinRevision: pin.revision,
          },
        };
      }),
    };
  });
  return { ...report, engines };
}

const TERMINAL_OPERATION_PHASES = new Set(['completed', 'cancelled', 'failed']);

/**
 * Upsert one started or updated engine package operation into the cached report.
 */
export function applyEngineOperation(
  report: EnginesReport,
  operation: EnginePackageOperation,
): EnginesReport {
  const existing = report.operations ?? [];
  const prior = existing.find(item => item.operationId === operation.operationId);
  if (prior) {
    const priorTerminal = TERMINAL_OPERATION_PHASES.has(prior.phase);
    const incomingTerminal = TERMINAL_OPERATION_PHASES.has(operation.phase);
    if (priorTerminal && !incomingTerminal) {
      return report;
    }
    if (
      priorTerminal === incomingTerminal &&
      (prior.updatedAtUnixMs ?? 0) > (operation.updatedAtUnixMs ?? 0)
    ) {
      return report;
    }
  }
  const rest = existing.filter(item => item.operationId !== operation.operationId);
  return {
    ...report,
    operations: [operation, ...rest],
  };
}

/** Read the sentence a node sent with a refused or unanswered change. */
export function engineChangeErrorDetail(error: unknown): string | null {
  if (typeof error !== 'object' || error === null || !('data' in error)) return null;
  const data = (error as { data: unknown }).data;
  if (typeof data !== 'object' || data === null) return null;
  const body = data as { detail?: unknown; error?: unknown };
  if (typeof body.detail === 'string' && body.detail) return body.detail;
  if (typeof body.error === 'object' && body.error !== null) {
    const message = (body.error as { message?: unknown }).message;
    if (typeof message === 'string' && message) return message;
  }
  return null;
}

/**
 * Add-on engines: the cluster's report, discovery refresh, staged installs,
 * guarded updates, pins, cancellation, and in-place build changes.
 */
const enginesApi = apiSlice.injectEndpoints({
  endpoints: build => ({
    getEngines: build.query<EnginesReport, void>({
      query: () => '/v1/engines',
      providesTags: ['Engines'],
    }),
    refreshEngines: build.mutation<EngineRefreshResponse, EngineRefreshRequest | void>({
      query: request => ({
        url: '/v1/engines/refresh',
        method: 'POST',
        body: request ?? {},
      }),
      async onQueryStarted(_request, { dispatch, queryFulfilled }) {
        try {
          const { data } = await queryFulfilled;
          dispatch(enginesApi.util.updateQueryData('getEngines', undefined, () => data.engines));
        } catch {
          // Handled by caller; invalidate below so the panel reflects current state.
        } finally {
          dispatch(enginesApi.util.invalidateTags(['Engines']));
        }
      },
    }),
    installEngine: build.mutation<EnginePackageOperation, EngineInstallRequest>({
      query: ({ engineId, nodeId, lane, build: engineBuild, operationId, bundlePath, offline }) => ({
        url: `/v1/engines/${encodeURIComponent(engineId)}/install`,
        method: 'POST',
        body: {
          nodeId,
          lane,
          ...(engineBuild ? { build: engineBuild } : {}),
          ...(operationId ? { operationId } : {}),
          ...(bundlePath ? { bundlePath } : {}),
          ...(offline ? { offline: true } : {}),
        },
      }),
      async onQueryStarted(_request, { dispatch, queryFulfilled }) {
        try {
          const { data } = await queryFulfilled;
          dispatch(
            enginesApi.util.updateQueryData('getEngines', undefined, report =>
              applyEngineOperation(current(report), data)),
          );
        } catch {
          dispatch(enginesApi.util.invalidateTags(['Engines']));
        }
      },
    }),
    updateEngine: build.mutation<EnginePackageOperation, EngineUpdateRequest>({
      query: ({
        engineId,
        nodeId,
        lane,
        build: engineBuild,
        operationId,
        bundlePath,
        offline,
        expectedActiveBuild,
        requireExpectedActiveBuild,
        pinAction,
        expectedPinRevision,
      }) => ({
        url: `/v1/engines/${encodeURIComponent(engineId)}/update`,
        method: 'POST',
        body: {
          nodeId,
          lane,
          ...(engineBuild ? { build: engineBuild } : {}),
          ...(operationId ? { operationId } : {}),
          ...(bundlePath ? { bundlePath } : {}),
          ...(offline ? { offline: true } : {}),
          ...(expectedActiveBuild !== undefined ? { expectedActiveBuild } : {}),
          ...(requireExpectedActiveBuild ? { requireExpectedActiveBuild: true } : {}),
          ...(pinAction ? { pinAction } : {}),
          ...(expectedPinRevision !== undefined ? { expectedPinRevision } : {}),
        },
      }),
      async onQueryStarted(_request, { dispatch, queryFulfilled }) {
        try {
          const { data } = await queryFulfilled;
          dispatch(
            enginesApi.util.updateQueryData('getEngines', undefined, report =>
              applyEngineOperation(current(report), data)),
          );
        } catch {
          dispatch(enginesApi.util.invalidateTags(['Engines']));
        }
      },
    }),
    cancelEngineOperation: build.mutation<EnginePackageOperation, string>({
      query: operationId => ({
        url: `/v1/engines/operations/${encodeURIComponent(operationId)}`,
        method: 'DELETE',
      }),
      async onQueryStarted(_operationId, { dispatch, queryFulfilled }) {
        try {
          const { data } = await queryFulfilled;
          dispatch(
            enginesApi.util.updateQueryData('getEngines', undefined, report =>
              applyEngineOperation(current(report), data)),
          );
        } catch {
          // Handled by caller; invalidate below so the panel reflects current state.
        } finally {
          dispatch(enginesApi.util.invalidateTags(['Engines']));
        }
      },
    }),
    setEnginePin: build.mutation<EnginePackagePin, EnginePinSetRequest>({
      query: ({ engineId, nodeId, lane, build: engineBuild, expectedRevision }) => ({
        url: `/v1/engines/${encodeURIComponent(engineId)}/pin`,
        method: 'PUT',
        body: { nodeId, lane, build: engineBuild, expectedRevision },
      }),
      async onQueryStarted(_request, { dispatch, queryFulfilled }) {
        try {
          const { data } = await queryFulfilled;
          dispatch(
            enginesApi.util.updateQueryData('getEngines', undefined, report =>
              applyEnginePin(current(report), data)),
          );
        } catch {
          dispatch(enginesApi.util.invalidateTags(['Engines']));
        }
      },
    }),
    clearEnginePin: build.mutation<EnginePackagePin, EnginePinClearRequest>({
      query: ({ engineId, nodeId, lane, expectedRevision }) => ({
        url: `/v1/engines/${encodeURIComponent(engineId)}/pin?${new URLSearchParams({
          nodeId,
          lane,
          expectedRevision: String(expectedRevision),
        }).toString()}`,
        method: 'DELETE',
      }),
      async onQueryStarted(_request, { dispatch, queryFulfilled }) {
        try {
          const { data } = await queryFulfilled;
          dispatch(
            enginesApi.util.updateQueryData('getEngines', undefined, report =>
              applyEnginePin(current(report), data)),
          );
        } catch {
          dispatch(enginesApi.util.invalidateTags(['Engines']));
        }
      },
    }),
    changeEngine: build.mutation<EngineChange, EngineChangeRequest>({
      query: ({
        engineId,
        action,
        nodeId,
        lane,
        build: engineBuild,
        expectedActiveBuild,
        requireExpectedActiveBuild,
        pinAction,
        expectedPinRevision,
      }) => ({
        url: `/v1/engines/${encodeURIComponent(engineId)}/${action}`,
        method: 'POST',
        body: {
          nodeId,
          lane,
          ...(engineBuild ? { build: engineBuild } : {}),
          ...(expectedActiveBuild !== undefined ? { expectedActiveBuild } : {}),
          ...(requireExpectedActiveBuild ? { requireExpectedActiveBuild: true } : {}),
          ...(pinAction ? { pinAction } : {}),
          ...(expectedPinRevision !== undefined ? { expectedPinRevision } : {}),
        },
      }),
      async onQueryStarted(_request, { dispatch, queryFulfilled }) {
        try {
          const { data } = await queryFulfilled;
          dispatch(
            enginesApi.util.updateQueryData('getEngines', undefined, report =>
              applyEngineChange(current(report), data)),
          );
        } catch {
          // The caller shows the refusal; a change that was sent and not
          // confirmed may still have been made, so read the report again.
          dispatch(enginesApi.util.invalidateTags(['Engines']));
        }
      },
    }),
  }),
});

export const {
  useGetEnginesQuery,
  useRefreshEnginesMutation,
  useInstallEngineMutation,
  useUpdateEngineMutation,
  useCancelEngineOperationMutation,
  useSetEnginePinMutation,
  useClearEnginePinMutation,
  useChangeEngineMutation,
} = enginesApi;
