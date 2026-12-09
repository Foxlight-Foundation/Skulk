import { useState } from 'react';
import styled from 'styled-components';
import { FiCpu } from 'react-icons/fi';
import { useSkulkTranslation } from '../../i18n/tolgee';
import { useGetRawStateQuery } from '../../store/endpoints/cluster';
import {
  engineChangeErrorDetail,
  useCancelEngineOperationMutation,
  useChangeEngineMutation,
  useClearEnginePinMutation,
  useGetEnginesQuery,
  useInstallEngineMutation,
  useRefreshEnginesMutation,
  useSetEnginePinMutation,
  useUpdateEngineMutation,
} from '../../store/endpoints/engines';
import type {
  EngineChangeRequest,
  EngineEntry,
  EngineInstallRequest,
  EngineLoadResult,
  EngineNodePackage,
  EnginePackageOperation,
  EnginePinClearRequest,
  EnginePinSetRequest,
  EngineUpdateRequest,
} from '../../types/engines';
import { formatBytes } from '../../utils/format';
import { Button } from '../common/Button';
import { SectionLabel, StatusPill, type StatusTone } from '../common/Surfaces';
import {
  engineBuildRows,
  engineProblemSentence,
  isEngineOperationActive,
  laneEngineOperations,
  laneLabel,
  operationPhaseLabel,
  operationProgressPercent,
  shortBuild,
} from './enginesView';
import type { Translate } from './remotePairingMessages';

/** How often the open panel reads the report when idle vs while operations run. */
const REFRESH_IDLE_MS = 5000;
const REFRESH_ACTIVE_MS = 1500;

const Content = styled.div`
  overflow-y: auto; min-height: 0; flex: 1; padding: 20px;
  display: flex; flex-direction: column; gap: 16px;
`;
const TopBar = styled.div`
  display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; flex-wrap: wrap;
`;
const Meta = styled.p`
  margin: 0; font-size: 12.5px; line-height: 1.5; overflow-wrap: anywhere;
  color: ${({ theme }) => theme.colors.textSecondary};
`;
// A refusal or a problem must not read like the explanatory text around it.
const Problem = styled(Meta)`color: ${({ theme }) => theme.colors.error};`;
const Mono = styled.span`font: 11.5px ${({ theme }) => theme.fonts.mono}; color: ${({ theme }) => theme.colors.metadataText};`;
const Group = styled.section`display: flex; flex-direction: column; gap: 10px;`;
const Machines = styled.div`
  border: 1px solid ${({ theme }) => theme.colors.border}; border-radius: 12px;
  background: ${({ theme }) => theme.colors.surface}; overflow: hidden;
`;
const Machine = styled.article`
  padding: 12px 14px; display: grid; grid-template-columns: 32px minmax(0, 1fr); gap: 12px;
  & + & { border-top: 1px solid ${({ theme }) => theme.colors.borderLight}; }
  > svg { width: 32px; height: 32px; padding: 6px; border-radius: 8px; background: ${({ theme }) => theme.colors.selected}; }
`;
const Detail = styled.div`
  min-width: 0; display: flex; flex-direction: column; gap: 6px;
  strong { font-size: 14px; font-weight: 600; overflow-wrap: anywhere; }
`;
const Heading = styled.div`display: flex; align-items: center; flex-wrap: wrap; gap: 6px;`;
const Builds = styled.ul`list-style: none; margin: 2px 0 0; padding: 0; display: flex; flex-direction: column; gap: 6px;`;
const Build = styled.li`display: flex; align-items: center; flex-wrap: wrap; gap: 8px;`;
// Kept together so a narrow panel wraps both buttons to one line, not one each.
const BuildActions = styled.span`display: inline-flex; align-items: center; flex-wrap: wrap; gap: 8px;`;
// The section label is set in capitals; an engine's identity is not.
const EngineId = styled(Mono)`text-transform: none; letter-spacing: 0; margin-left: 6px;`;
const Actions = styled.div`display: flex; gap: 8px; flex-wrap: wrap; margin-top: 2px;`;
const UpdateBanner = styled.div`
  display: flex; flex-direction: column; gap: 6px;
  padding: 8px 10px; border-radius: 8px;
  border: 1px solid ${({ theme }) => theme.colors.border};
  background: ${({ theme }) => theme.colors.selected};
`;
const OperationBox = styled.div`
  display: flex; flex-direction: column; gap: 6px;
  padding: 8px 10px; border-radius: 8px;
  border: 1px solid ${({ theme }) => theme.colors.border};
`;
const ProgressTrack = styled.div`
  height: 6px; border-radius: 999px; overflow: hidden;
  background: ${({ theme }) => theme.colors.borderLight};
`;
const ProgressFill = styled.div<{ $percent: number }>`
  height: 100%; width: ${({ $percent }) => `${$percent}%`};
  background: ${({ theme }) => theme.colors.accent};
  transition: width 180ms ease;
`;

function loadSentence(result: EngineLoadResult, t: Translate): string {
  const values = { model: result.modelId, when: new Date(result.atUnixMs).toLocaleString() };
  if (result.outcome === 'loaded') return t('engines.lastLoad.loaded', 'Last load: {model} loaded ({when}).', values);
  if (result.outcome === 'refused') {
    return t('engines.lastLoad.refused', 'Last load: the engine refused {model} ({code}, {when}).', { ...values, code: result.code ?? '' });
  }
  return t('engines.lastLoad.failed', 'Last load: {model} did not load ({when}). The machine\'s log has the reason.', values);
}

/** One engine on one machine: what it holds, and the changes a person may make. */
export function EngineMachineRow({
  engine,
  entry,
  machineName,
  operations = [],
  busy,
  onChange,
  onStage,
  onUpdate,
  onPin,
  onUnpin,
  onCancelOperation,
}: {
  engine: EngineEntry;
  entry: EngineNodePackage;
  /** The machine's name as the rest of the dashboard shows it. */
  machineName: string;
  /** Active or recent operations targeting this `(nodeId, engineId, lane)`. */
  operations?: EnginePackageOperation[];
  /** A change is under way, so no second one may start. */
  busy: boolean;
  onChange: (request: EngineChangeRequest) => void;
  onStage?: (request: EngineInstallRequest) => void;
  onUpdate?: (request: EngineUpdateRequest) => void;
  onPin?: (request: EnginePinSetRequest) => void;
  onUnpin?: (request: EnginePinClearRequest) => void;
  onCancelOperation?: (operationId: string) => void;
}) {
  const { t } = useSkulkTranslation();
  // The build whose removal awaits a second click, or 'all' for the whole engine.
  const [confirming, setConfirming] = useState<string | null>(null);
  const held = entry.package;
  const builds = engineBuildRows(held);
  const target = { engineId: engine.engineId, nodeId: entry.nodeId, lane: held.lane };
  const [tone, status]: [StatusTone, string] = held.status === 'active'
    ? ['healthy', t('engines.status.active', 'Installed')]
    : held.status === 'staged'
      ? ['live', t('engines.status.staged', 'Staged')]
      : held.status === 'unusable'
        ? ['danger', t('engines.status.unusable', 'Cannot be used')]
        : ['neutral', t('engines.status.offered', 'Not installed yet')];
  const lastLoad = held.loadResults?.[0];
  // Only the build new launches would use: an earlier build's answers do not
  // decide where a model goes now.
  const unsupported = [...new Set((held.unsupportedModels ?? []).filter(item => item.build === held.build).map(item => item.modelId))];
  const change = (request: EngineChangeRequest) => { setConfirming(null); onChange(request); };
  const pinRevision = held.pinRevision ?? 0;
  const pinnedBuild = held.pinnedBuild ?? null;
  const installedSet = new Set(held.installedBuilds ?? []);
  const activeOp = operations.find(isEngineOperationActive) ?? null;
  const failedOp = !activeOp
    ? operations.find(op => op.phase === 'failed' || op.phase === 'cancelled') ?? null
    : null;
  const availableBuild = held.availableBuild ?? null;
  const availableAlreadyStaged = availableBuild !== null && installedSet.has(availableBuild);
  const pinnedElsewhere = pinnedBuild !== null && availableBuild !== null && pinnedBuild !== availableBuild;
  const progressPercent = activeOp ? operationProgressPercent(activeOp) : null;

  return <Machine>
    <FiCpu size={24} aria-hidden="true" />
    <Detail>
      <Heading>
        <strong>{machineName}</strong>
        <StatusPill tone={tone}>{status}</StatusPill>
        {held.channel === 'candidate' && <StatusPill>{t('engines.testBuild', 'Test build')}</StatusPill>}
        {pinnedBuild && <StatusPill tone="live" title={pinnedBuild}>
          {t('engines.pinnedBadge', 'Pinned {build} · rev {rev}', { build: shortBuild(pinnedBuild), rev: pinRevision })}
        </StatusPill>}
        {held.updateAvailable && availableBuild && <StatusPill tone="live" title={availableBuild}>
          {held.availableEngineVersion
            ? t('engines.updateBadgeVersion', 'Update {version}', { version: held.availableEngineVersion })
            : t('engines.updateBadge', 'Update available')}
        </StatusPill>}
      </Heading>
      <Meta>
        {laneLabel(held.lane, t)}
        {held.engineVersion ? ` · ${t('engines.version', 'version {version}', { version: held.engineVersion })}` : ''}
        {held.status !== 'offered' && held.overheadBytes ? ` · ${t('engines.overhead', 'sets aside {size} of memory beside each model', { size: formatBytes(held.overheadBytes) })}` : ''}
      </Meta>
      {held.status === 'offered' && <Meta>{held.downloadBytes
        ? t('engines.offeredSize', 'This machine installs it the first time a model placed here needs it (about {size} to download).', { size: formatBytes(held.downloadBytes) })
        : t('engines.offered', 'This machine installs it the first time a model placed here needs it.')}</Meta>}
      {held.status === 'offered' && held.build && onStage && <Actions>
        <Button
          size="sm"
          variant="outline"
          disabled={busy || Boolean(activeOp)}
          aria-label={t('engines.stageOfferedOf', 'Stage {engine} on {machine}', { engine: engine.name, machine: machineName })}
          onClick={() => onStage({ ...target, build: held.build ?? undefined })}
        >
          {t('engines.stage', 'Stage')}
        </Button>
      </Actions>}
      {held.status === 'unusable' && <Problem role="alert">{engineProblemSentence(held.problem, t)}</Problem>}
      {held.updateAvailable && availableBuild && (onStage || onUpdate) && <UpdateBanner>
        <Meta>
          {t('engines.updateSummary', 'Available build {build}', { build: shortBuild(availableBuild) })}
          {held.availableEngineVersion ? ` · ${t('engines.version', 'version {version}', { version: held.availableEngineVersion })}` : ''}
          {held.availableGeneration ? ` · ${t('engines.generation', 'gen {gen}', { gen: held.availableGeneration })}` : ''}
          {held.availableChannel === 'candidate' ? ` · ${t('engines.testBuild', 'Test build')}` : ''}
          {held.availableDownloadBytes ? ` · ${formatBytes(held.availableDownloadBytes)}` : ''}
        </Meta>
        <Actions>
          {onStage && !availableAlreadyStaged && <Button
            size="sm"
            variant="outline"
            disabled={busy || Boolean(activeOp)}
            aria-label={t('engines.stageUpdateOf', 'Stage update {build} on {machine}', { build: shortBuild(availableBuild), machine: machineName })}
            onClick={() => onStage({ ...target, build: availableBuild })}
          >
            {t('engines.stageUpdate', 'Stage')}
          </Button>}
          {onUpdate && !pinnedElsewhere && <Button
            size="sm"
            variant="primary"
            disabled={busy || Boolean(activeOp)}
            aria-label={t('engines.updateToOf', 'Update to {build} on {machine}', { build: shortBuild(availableBuild), machine: machineName })}
            onClick={() => onUpdate({
              ...target,
              build: availableBuild,
              expectedActiveBuild: held.status === 'active' ? (held.build ?? null) : null,
              requireExpectedActiveBuild: held.status !== 'active',
            })}
          >
            {t('engines.update', 'Update')}
          </Button>}
          {onUpdate && pinnedElsewhere && <>
            <Button
              size="sm"
              variant="primary"
              disabled={busy || Boolean(activeOp)}
              aria-label={t('engines.updateAndPinOf', 'Update and pin {build} on {machine}', { build: shortBuild(availableBuild), machine: machineName })}
              onClick={() => onUpdate({
                ...target,
                build: availableBuild,
                expectedActiveBuild: held.status === 'active' ? (held.build ?? null) : null,
                requireExpectedActiveBuild: held.status !== 'active',
                pinAction: 'pin_target',
                expectedPinRevision: pinRevision,
              })}
            >
              {t('engines.updateAndPin', 'Update & pin new build')}
            </Button>
            <Button
              size="sm"
              variant="outline"
              disabled={busy || Boolean(activeOp)}
              aria-label={t('engines.updateAndUnpinOf', 'Update and unpin on {machine}', { machine: machineName })}
              onClick={() => onUpdate({
                ...target,
                build: availableBuild,
                expectedActiveBuild: held.status === 'active' ? (held.build ?? null) : null,
                requireExpectedActiveBuild: held.status !== 'active',
                pinAction: 'clear_pin',
                expectedPinRevision: pinRevision,
              })}
            >
              {t('engines.updateAndUnpin', 'Update & unpin')}
            </Button>
          </>}
        </Actions>
      </UpdateBanner>}
      {activeOp && <OperationBox role="status" aria-live="polite">
        <Heading>
          <StatusPill tone="live">{operationPhaseLabel(activeOp.phase, t)}</StatusPill>
          {activeOp.targetBuild && <Mono title={activeOp.targetBuild}>{shortBuild(activeOp.targetBuild)}</Mono>}
          {activeOp.bytesTotal ? <Meta>
            {formatBytes(activeOp.bytesDownloaded ?? 0)} / {formatBytes(activeOp.bytesTotal)}
            {progressPercent !== null ? ` (${progressPercent}%)` : ''}
          </Meta> : null}
          {onCancelOperation && <Button
            size="sm"
            variant="ghost"
            disabled={busy}
            aria-label={t('engines.cancelOperationOf', 'Cancel operation on {machine}', { machine: machineName })}
            onClick={() => onCancelOperation(activeOp.operationId)}
          >
            {t('common.cancel', 'Cancel')}
          </Button>}
        </Heading>
        {progressPercent !== null && <ProgressTrack role="progressbar" aria-valuenow={progressPercent} aria-valuemin={0} aria-valuemax={100}>
          <ProgressFill $percent={progressPercent} />
        </ProgressTrack>}
      </OperationBox>}
      {failedOp && <Problem role="alert">
        {failedOp.message
          ?? t('engines.op.failedGeneric', 'Last {kind} operation {phase}.', { kind: failedOp.kind, phase: failedOp.phase })}
      </Problem>}
      {lastLoad && <Meta>{loadSentence(lastLoad, t)}</Meta>}
      {unsupported.length > 0 && <Meta>{t('engines.unsupportedModels', 'This engine cannot load {models}. Skulk runs them on another engine.', { models: unsupported.join(', ') })}</Meta>}
      {builds.length > 0 && <Builds aria-label={t('engines.builds', 'Builds on {machine}', { machine: machineName })}>
        {builds.map(row => <Build key={row.build}>
          <Mono title={row.build}>{t('engines.buildLabel', 'build {build}', { build: shortBuild(row.build) })}</Mono>
          {row.role === 'inUse' && <StatusPill tone="live">{t('engines.buildInUse', 'Used for new launches')}</StatusPill>}
          {row.role === 'staged' && <StatusPill tone="live">{t('engines.buildStaged', 'Staged')}</StatusPill>}
          {row.role === 'unusable' && <StatusPill tone="danger">{t('engines.status.unusable', 'Cannot be used')}</StatusPill>}
          {row.role === 'earlier' && <StatusPill>{t('engines.buildEarlier', 'Earlier build')}</StatusPill>}
          {pinnedBuild === row.build && <StatusPill tone="healthy">{t('engines.buildPinned', 'Pinned')}</StatusPill>}
          {confirming !== row.build && <BuildActions>
            {(row.role === 'earlier' || row.role === 'other' || row.role === 'staged') && <>
              <Button size="sm" variant="outline" disabled={busy || Boolean(activeOp)} aria-label={t('engines.useBuildOf', 'Use build {build} on {machine}', { build: shortBuild(row.build), machine: machineName })}
                onClick={() => change({ ...target, action: 'activate', build: row.build })}>{t('engines.useBuild', 'Use this build')}</Button>
              <Button size="sm" variant="ghost" disabled={busy || Boolean(activeOp)} aria-label={t('engines.removeBuildOf', 'Remove build {build} from {machine}', { build: shortBuild(row.build), machine: machineName })}
                onClick={() => setConfirming(row.build)}>{t('engines.removeBuild', 'Remove')}</Button>
            </>}
            {row.role !== 'unusable' && onPin && pinnedBuild !== row.build && <Button
              size="sm"
              variant="ghost"
              disabled={busy || Boolean(activeOp)}
              aria-label={t('engines.pinBuildOf', 'Pin build {build} on {machine}', { build: shortBuild(row.build), machine: machineName })}
              onClick={() => onPin({ ...target, build: row.build, expectedRevision: pinRevision })}
            >
              {t('engines.pinBuild', 'Pin')}
            </Button>}
            {onUnpin && pinnedBuild === row.build && <Button
              size="sm"
              variant="ghost"
              disabled={busy || Boolean(activeOp)}
              aria-label={t('engines.unpinBuildOf', 'Unpin build {build} on {machine}', { build: shortBuild(row.build), machine: machineName })}
              onClick={() => onUnpin({ ...target, expectedRevision: pinRevision })}
            >
              {t('engines.unpinBuild', 'Unpin')}
            </Button>}
          </BuildActions>}
          {confirming === row.build && <BuildActions>
            <Button size="sm" variant="danger" loading={busy} onClick={() => change({ ...target, action: 'remove', build: row.build })}>{t('engines.confirmRemoveBuild', 'Delete this build')}</Button>
            <Button size="sm" disabled={busy} onClick={() => setConfirming(null)}>{t('common.cancel', 'Cancel')}</Button>
          </BuildActions>}
        </Build>)}
      </Builds>}
      {builds.some(row => row.role === 'inUse') && builds.length > 1 && <Meta>{t('engines.runningKeep', 'A model that is already running keeps the build it started on until you stop it.')}</Meta>}
      {held.status !== 'offered' && <>
        {confirming === 'all' && <Meta>{t('engines.confirmRemoveAllHint', 'Every build of {engine} is deleted from {machine}. Model files are not touched, and a model running on it must be stopped first. The machine installs the engine again the first time a model placed here needs it; to prevent that, turn off "Use add-on engines" in Settings.', { engine: engine.name, machine: machineName })}</Meta>}
        <Actions>
          {held.rollbackBuild && confirming !== 'all' && <Button
            size="sm"
            variant="outline"
            disabled={busy || Boolean(activeOp)}
            aria-label={t('engines.rollbackOf', 'Rollback {engine} on {machine}', { engine: engine.name, machine: machineName })}
            onClick={() => change({ ...target, action: 'rollback' })}
          >
            {t('engines.rollback', 'Rollback')}
          </Button>}
          {confirming === 'all'
            ? <>
              <Button size="sm" variant="danger" loading={busy} onClick={() => change({ ...target, action: 'remove' })}>{t('engines.confirmRemoveAll', 'Remove the engine')}</Button>
              <Button size="sm" disabled={busy} onClick={() => setConfirming(null)}>{t('common.cancel', 'Cancel')}</Button>
            </>
            : <Button size="sm" variant="outline" disabled={busy || Boolean(activeOp)} aria-label={t('engines.removeAllOf', 'Remove {engine} from {machine}', { engine: engine.name, machine: machineName })}
              onClick={() => setConfirming('all')}>{t('engines.removeAll', 'Remove from this machine')}</Button>}
        </Actions>
      </>}
    </Detail>
  </Machine>;
}

/**
 * Every add-on engine the cluster's machines hold or may install, with update
 * discovery, staging, guarded updates, pins, rollback, and removal controls.
 *
 * Changes are immediate and independent of the Settings draft, like device
 * revocation: each is sent to the machine and the panel shows its answer.
 */
export function EnginesPanel() {
  const { t } = useSkulkTranslation();
  const [hasActiveOps, setHasActiveOps] = useState(false);
  const engines = useGetEnginesQuery(undefined, {
    pollingInterval: hasActiveOps ? REFRESH_ACTIVE_MS : REFRESH_IDLE_MS,
  });
  // Shares the dashboard's one cluster-state subscription; only names are read.
  const cluster = useGetRawStateQuery();
  const [changeEngine, changing] = useChangeEngineMutation();
  const [refreshEngines, refreshing] = useRefreshEnginesMutation();
  const [installEngine, installing] = useInstallEngineMutation();
  const [updateEngine, updating] = useUpdateEngineMutation();
  const [cancelOperation, cancelling] = useCancelEngineOperationMutation();
  const [setPin, pinning] = useSetEnginePinMutation();
  const [clearPin, unpinning] = useClearEnginePinMutation();
  const [failure, setFailure] = useState<string | null>(null);

  const report = engines.data;
  const activeOpsNow = Boolean(report?.operations?.some(isEngineOperationActive));
  if (activeOpsNow !== hasActiveOps) {
    setHasActiveOps(activeOpsNow);
  }
  const busy = changing.isLoading
    || refreshing.isLoading
    || installing.isLoading
    || updating.isLoading
    || cancelling.isLoading
    || pinning.isLoading
    || unpinning.isLoading;

  const machineName = (nodeId: string) => cluster.data?.nodeIdentities?.[nodeId]?.friendlyName || nodeId.slice(-8);

  const runAction = async (work: () => Promise<unknown>, fallback: string) => {
    setFailure(null);
    try {
      await work();
    } catch (error) {
      setFailure(engineChangeErrorDetail(error) ?? fallback);
    }
  };

  const onChange = (request: EngineChangeRequest) => runAction(
    () => changeEngine(request).unwrap(),
    t('engines.changeFailed', 'The machine did not confirm the change. Check what it holds below before trying again.'),
  );
  const onCheckUpdates = () => runAction(
    () => refreshEngines({}).unwrap(),
    t('engines.refreshFailed', 'Could not check for engine updates.'),
  );
  const onStage = (request: EngineInstallRequest) => runAction(
    () => installEngine(request).unwrap(),
    t('engines.stageFailed', 'Could not stage the engine build.'),
  );
  const onUpdate = (request: EngineUpdateRequest) => runAction(
    () => updateEngine(request).unwrap(),
    t('engines.updateFailed', 'Could not update the engine build.'),
  );
  const onPin = (request: EnginePinSetRequest) => runAction(
    () => setPin(request).unwrap(),
    t('engines.pinFailed', 'Could not pin the engine build.'),
  );
  const onUnpin = (request: EnginePinClearRequest) => runAction(
    () => clearPin(request).unwrap(),
    t('engines.unpinFailed', 'Could not clear the engine pin.'),
  );
  const onCancelOperation = (operationId: string) => runAction(
    () => cancelOperation(operationId).unwrap(),
    t('engines.cancelFailed', 'Could not cancel the operation.'),
  );

  const activeRefresh = report?.operations?.some(
    op => op.kind === 'refresh' && isEngineOperationActive(op),
  );

  return <Content>
    <TopBar>
      <Meta>{t('engines.intro', 'An add-on engine is installed on each machine that needs it. Here you can check for updates, stage or update builds, pin a build, switch builds, or remove one.')}</Meta>
      {report?.packagesEnabled && <Button
        size="sm"
        variant="outline"
        loading={refreshing.isLoading}
        disabled={busy}
        onClick={() => void onCheckUpdates()}
      >
        {t('engines.checkUpdates', 'Check for updates')}
      </Button>}
    </TopBar>
    {activeRefresh && <Meta role="status">{t('engines.checkingUpdates', 'Checking for engine updates…')}</Meta>}
    {engines.isLoading && <Meta role="status">{t('engines.loading', 'Loading engines…')}</Meta>}
    {engines.isError && !report && <>
      <Problem role="alert">{engineChangeErrorDetail(engines.error) ?? t('engines.unavailable', 'The list of engines is unavailable.')}</Problem>
      <Actions><Button size="sm" onClick={() => void engines.refetch()}>{t('common.retry', 'Retry')}</Button></Actions>
    </>}
    {failure && <Problem role="alert">{failure}</Problem>}
    {report && !report.packagesEnabled && <Meta>{t('engines.turnedOff', 'Add-on engines are turned off, so machines report none. Turn on "Use add-on engines" in Settings to use them.')}</Meta>}
    {report && report.packagesEnabled && report.engines.length === 0 && <Meta>{t('engines.empty', 'No machine has an add-on engine, and none is offered to one.')}</Meta>}
    {report?.engines.map(engine => <Group key={engine.engineId} aria-label={engine.name}>
      <SectionLabel>{engine.name}<EngineId>{engine.engineId}</EngineId></SectionLabel>
      <Machines>{engine.nodes.map(entry => <EngineMachineRow
        key={`${entry.nodeId}:${entry.package.lane}`}
        engine={engine}
        entry={entry}
        machineName={machineName(entry.nodeId)}
        operations={laneEngineOperations(report.operations, entry.nodeId, engine.engineId, entry.package.lane)}
        busy={busy}
        onChange={request => void onChange(request)}
        onStage={request => void onStage(request)}
        onUpdate={request => void onUpdate(request)}
        onPin={request => void onPin(request)}
        onUnpin={request => void onUnpin(request)}
        onCancelOperation={operationId => void onCancelOperation(operationId)}
      />)}</Machines>
    </Group>)}
  </Content>;
}
