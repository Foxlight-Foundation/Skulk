import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import styled from 'styled-components';
import type { TopologyData } from '../../types/topology';
import { detectDeviceModel } from '../../types/topology';
import type { RawDownloads, RawInstances, RawRunners } from '../../hooks/useClusterState';
import type { RawNodeResources } from '../../store/endpoints/cluster';
import type { FleetServingSummary } from '../models/burst';
import type { InstanceStatus } from '../../types/models';
import { StoreRegistryTable, type LibraryEntry, type StoreRegistryEntry, type StoreDownloadProgress, type ModelCardInfo, type CompanionInfo, type StoreReconciliationStatus } from '../layout/StoreRegistryTable';
import type { ClusterCardProps, ClusterCardNode } from '../cluster/ClusterCard';
import { extractErrorDetail, ModelSearchModal, readAcceptedDownload } from './ModelSearchModal';
import { FiTrash2, FiSearch } from 'react-icons/fi';
import { Button } from '../common/Button';
import { addToast } from '../../hooks/useToast';
import { engineInstallFromPlacement, engineInstallNotice } from '../../utils/engineInstall';
import { PlacementManager } from '../cluster/PlacementManager';
import { formatBytes } from '../../utils/format';
import { useSkulkTranslation } from '../../i18n/tolgee';

interface ModelStorePageProps {
  topology: TopologyData | null;
  nodeResources?: Record<string, RawNodeResources>;
  downloads: RawDownloads;
  instances: RawInstances;
  runners: RawRunners;
  /**
   * The store downloads the header indicator polls. A download that someone
   * else starts (a test, the API, another node's dashboard) appears here first;
   * a change in which models are downloading, or in their status, makes the
   * page read the store again so its list matches the header.
   */
  liveStoreDownloads?: readonly StoreDownloadProgress[];
  onChat?: (modelId: string) => void;
}

/* ── Data extraction helpers ──────────────────────────── */

function getTag(entry: unknown): [string, Record<string, unknown>] | null {
  if (!entry || typeof entry !== 'object') return null;
  const obj = entry as Record<string, unknown>;
  for (const key of ['DownloadCompleted', 'DownloadOngoing', 'DownloadPending', 'DownloadFailed']) {
    if (key in obj && obj[key] && typeof obj[key] === 'object') {
      return [key, obj[key] as Record<string, unknown>];
    }
  }
  return null;
}

const TrashIcon = () => <FiTrash2 size={14} />;
const SearchIcon = () => <FiSearch size={14} />;
// formatBytes / formatSpeed deleted along with dead CellContent.

/* ── Component ────────────────────────────────────────── */

/** Present store inventory and retain the existing download, placement and runtime controls. */
export function ModelStorePage({ topology, nodeResources = {}, downloads, instances, runners, liveStoreDownloads, onChat }: ModelStorePageProps) {
  const { t } = useSkulkTranslation();
  const [storeEntries, setStoreEntries] = useState<StoreRegistryEntry[]>([]);
  const [storeDownloads, setStoreDownloads] = useState<StoreDownloadProgress[]>([]);
  const [reconciliation, setReconciliation] = useState<StoreReconciliationStatus | null>(null);
  const [storeLoading, setStoreLoading] = useState(false);
  const [placementFromSearch, setPlacementFromSearch] = useState(false);
  const [placementModelId, setPlacementModelId] = useState<string | null>(null);
  const [apiModelCards, setApiModelCards] = useState<Record<string, ModelCardInfo>>({});
  // Companion (drafter / MTP-head sidecar) repos, keyed by the companion's own
  // model_id. Derived from each parent card's runtime references so the store
  // can mark them as non-placeable instead of offering launch/placement/optiq.
  const [companionRoles, setCompanionRoles] = useState<Record<string, CompanionInfo>>({});
  const pollRef = useRef<ReturnType<typeof setTimeout>>(undefined);
  const storePollingDisposedRef = useRef(false);
  const optimizePollRef = useRef<ReturnType<typeof setInterval>>(undefined);
  // Download failures already listed on the first fetch are shown by the
  // table badge only; `null` means no fetch has been applied yet. Failures
  // that appear after that additionally raise a toast with the store's
  // reason, once per failure.
  const knownFailedDownloadsRef = useRef<Set<string> | null>(null);
  // Read through a ref so applyDownloadEntries stays referentially stable:
  // putting `t` in its dependency list would rebuild refreshStore (and
  // re-trigger the polling effects behind it) on every render. The ref holds
  // `{ t }` so each call reads as `.t(...)`, which the Tolgee exporter sees.
  const translateRef = useRef({ t });
  translateRef.current = { t };

  const applyDownloadEntries = useCallback((entries: StoreDownloadProgress[]) => {
    const failedNow = entries.filter((d) => d.status === 'failed');
    if (knownFailedDownloadsRef.current === null) {
      knownFailedDownloadsRef.current = new Set(failedNow.map((d) => d.modelId));
    } else {
      const known = knownFailedDownloadsRef.current;
      for (const dl of failedNow) {
        if (known.has(dl.modelId)) continue;
        known.add(dl.modelId);
        addToast({
          type: 'error',
          message: dl.error
            ? translateRef.current.t('downloads.toasts.downloadFailedWithReason', 'Download of {modelId} failed: {reason}', { modelId: dl.modelId, reason: dl.error })
            : translateRef.current.t('downloads.toasts.downloadFailed', 'Download of {modelId} failed', { modelId: dl.modelId }),
        });
      }
      // A retry that goes live again clears the entry so a repeat failure
      // re-raises the toast.
      for (const id of Array.from(known)) {
        const current = entries.find((d) => d.modelId === id);
        if (current && current.status !== 'failed') known.delete(id);
      }
    }
    setStoreDownloads(entries);
  }, []);

  // Fetch authoritative model card info from /models API
  useEffect(() => {
    (async () => {
      try {
        const res = await fetch('/models');
        if (!res.ok) return;
        const data = await res.json();
        const cards: Record<string, ModelCardInfo> = {};
        // A model's runtime section names the companion repos it pulls in: an
        // MTP sidecar (prediction heads) and/or a separate draft model (MLX
        // assistant, served draft GGUF, or vLLM drafter). Those repos land in
        // the store but are not independently placeable, so map them to a role.
        // Skip self-references (same-repo co-fetch) so the parent isn't hidden.
        const companions: Record<string, CompanionInfo> = {};
        for (const m of data.data ?? []) {
          if (!m.id) continue;
          const rt = m.runtime ?? {};
          const sidecar = rt.mtp_sidecar_repo as string | undefined;
          const assistant = rt.assistant_model_repo as string | undefined;
          const draft = rt.served_spec_draft_repo as string | undefined;
          const vllmDraft = rt.vllm_spec_draft_repo as string | undefined;
          if (sidecar && sidecar !== m.id) {
            companions[sidecar] = { role: 'sidecar', parent: m.id };
          }
          for (const d of [assistant, draft, vllmDraft]) {
            if (d && d !== m.id && !companions[d]) {
              companions[d] = { role: 'drafter', parent: m.id };
            }
          }
          cards[m.id] = {
            family: m.family ?? undefined,
            quantization: m.quantization ?? undefined,
            baseModel: m.base_model ?? undefined,
            supportsTensor: m.supports_tensor ?? undefined,
            capabilities: m.capabilities ?? undefined,
            tags: m.tags ?? [],
            tasks: m.tasks ?? [],
            resolvedCapabilities: m.resolved_capabilities ? {
              supportsThinking: m.resolved_capabilities.supports_thinking ?? false,
              supportsThinkingToggle: m.resolved_capabilities.supports_thinking_toggle ?? false,
              supportsThinkingBudget: m.resolved_capabilities.supports_thinking_budget ?? false,
              supportsImageInput: m.resolved_capabilities.supports_image_input ?? false,
              supportsAudioInput: m.resolved_capabilities.supports_audio_input ?? false,
              supportsSpeechSynthesis: m.resolved_capabilities.supports_speech_synthesis ?? false,
              supportsTranscription: m.resolved_capabilities.supports_transcription ?? false,
              supportsSpeechTranslation: m.resolved_capabilities.supports_speech_translation ?? false,
              supportsAudioOutput: m.resolved_capabilities.supports_audio_output ?? false,
              supportsRealtimeAudio: m.resolved_capabilities.supports_realtime_audio ?? false,
              defaultAudioResponseFormat: m.resolved_capabilities.default_audio_response_format ?? undefined,
              audioResponseFormats: m.resolved_capabilities.audio_response_formats ?? [],
              supportsToolCalling: m.resolved_capabilities.supports_tool_calling ?? false,
              builtinTools: m.resolved_capabilities.builtin_tools ?? [],
              thinkingFormat: m.resolved_capabilities.thinking_format ?? 'none',
              promptRenderer: m.resolved_capabilities.prompt_renderer ?? 'tokenizer',
              outputParser: m.resolved_capabilities.output_parser ?? 'generic',
              supportsNativeMultimodal: m.resolved_capabilities.supports_native_multimodal ?? false,
            } : undefined,
          };
        }
        setApiModelCards(cards);
        setCompanionRoles(companions);
      } catch { /* ignore */ }
    })();
  }, []);

  // Model card metadata: /models API is the source of truth (reflects
  // current TOML cards).  Download-state card data is only used as a
  // fallback for models not yet known to the API (e.g. mid-download
  // custom models).
  const modelCards = useMemo<Record<string, ModelCardInfo>>(() => {
    // Start with authoritative API data
    const cards: Record<string, ModelCardInfo> = { ...apiModelCards };

    // Fill in any models only visible in download state (custom/in-progress)
    for (const entries of Object.values(downloads)) {
      const list = Array.isArray(entries) ? entries : Object.values(entries);
      for (const entry of list) {
        const tagged = getTag(entry);
        if (!tagged) continue;
        const [, payload] = tagged;
        const shard = (payload.shardMetadata ?? payload.shard_metadata) as Record<string, unknown> | undefined;
        if (!shard) continue;
        for (const val of Object.values(shard)) {
          if (!val || typeof val !== 'object') continue;
          const inner = val as Record<string, unknown>;
          const raw = (inner.modelCard ?? inner.model_card) as Record<string, unknown> | undefined;
          if (!raw) continue;
          const mid = (raw.modelId ?? raw.model_id) as string | undefined;
          if (!mid || cards[mid]) continue; // API data takes precedence
          // Derive tags from download metadata (mirrors server-side _model_tags logic)
          const fallbackTags: string[] = [];
          if (mid.toLowerCase().includes('optiq') || (raw.quantization as string ?? '').toLowerCase().includes('optiq')) fallbackTags.push('optiq');
          if ((raw.capabilities as string[] ?? []).includes('thinking')) fallbackTags.push('thinking');
          if ((raw.capabilities as string[] ?? []).includes('vision')) fallbackTags.push('vision');
          if ((raw.supportsTensor ?? raw.supports_tensor) as boolean) fallbackTags.push('tensor');
          if ((raw.capabilities as string[] ?? []).includes('embedding')) fallbackTags.push('embedding');
          if ((raw.capabilities as string[] ?? []).includes('tts')) fallbackTags.push('tts');
          if ((raw.capabilities as string[] ?? []).includes('stt')) fallbackTags.push('stt');
          cards[mid] = {
            family: raw.family as string | undefined,
            quantization: raw.quantization as string | undefined,
            baseModel: (raw.baseModel ?? raw.base_model) as string | undefined,
            supportsTensor: (raw.supportsTensor ?? raw.supports_tensor) as boolean | undefined,
            capabilities: raw.capabilities as string[] | undefined,
            tags: fallbackTags,
            tasks: raw.tasks as string[] | undefined,
          };
        }
      }
    }
    return cards;
  }, [downloads, apiModelCards]);

  const fetchDownloads = useCallback(async (): Promise<StoreDownloadProgress[] | null> => {
    try {
      const res = await fetch('/store/downloads');
      if (!res.ok) return null;
      const data = await res.json();
      return (data.downloads ?? []) as StoreDownloadProgress[];
    } catch { return null; }
  }, []);

  const fetchRegistry = useCallback(async (): Promise<StoreRegistryEntry[] | null> => {
    try {
      const response = await fetch('/store/registry');
      if (!response.ok) return null;
      const data = await response.json();
      return (data.entries ?? []) as StoreRegistryEntry[];
    } catch { return null; }
  }, []);

  const fetchReconciliation = useCallback(async (): Promise<StoreReconciliationStatus | null> => {
    try {
      const response = await fetch('/store/reconciliation');
      if (!response.ok) return null;
      return await response.json() as StoreReconciliationStatus;
    } catch { return null; }
  }, []);

  const refreshStore = useCallback(async (): Promise<boolean> => {
    const [registryEntries, downloadEntries, reconciliationStatus] = await Promise.all([
      fetchRegistry(),
      fetchDownloads(),
      fetchReconciliation(),
    ]);
    if (storePollingDisposedRef.current) return true;
    if (registryEntries !== null) setStoreEntries(registryEntries);
    if (downloadEntries !== null) applyDownloadEntries(downloadEntries);
    if (reconciliationStatus !== null) setReconciliation(reconciliationStatus);

    // A transient failure must keep the convergence loop alive. In particular,
    // the store can finish a download just as the dashboard reloads; stopping on
    // an empty downloads response while the registry request failed leaves a new
    // user permanently looking at "0 models in store" until a manual refresh.
    // Failed downloads stay listed (so their reason stays visible) but are
    // terminal: only live transfers should keep the 2s poll running.
    return registryEntries !== null
      && downloadEntries !== null
      && reconciliationStatus !== null
      && downloadEntries.every((d) => d.status === 'failed')
      && reconciliationStatus.state !== 'scanning'
      && reconciliationStatus.state !== 'importing';
  }, [applyDownloadEntries, fetchDownloads, fetchReconciliation, fetchRegistry]);

  const scheduleStoreRefresh = useCallback(() => {
    if (storePollingDisposedRef.current || pollRef.current) return;

    const poll = async () => {
      const converged = await refreshStore();
      if (storePollingDisposedRef.current || converged) {
        pollRef.current = undefined;
        return;
      }
      pollRef.current = setTimeout(poll, 2000);
    };

    pollRef.current = setTimeout(poll, 2000);
  }, [refreshStore]);

  const loadRegistry = useCallback(async () => {
    setStoreLoading(true);
    try {
      if (!(await refreshStore())) scheduleStoreRefresh();
    } finally {
      if (!storePollingDisposedRef.current) setStoreLoading(false);
    }
  }, [refreshStore, scheduleStoreRefresh]);

  const workerBackends = JSON.stringify(Object.values(nodeResources).map(r => [...(r.backends ?? [])].sort()).sort());
  const library = useSovereignLibrary(loadRegistry, workerBackends);

  // A retry can fail again before the next 2s poll ever shows it as live
  // (gated-repository auth failures answer in well under a second), so the
  // failed-to-failed transition would look unchanged and stay untoasted.
  // Forgetting the model's previous failure when its download is accepted
  // makes the retry's outcome toast again.
  const handleDownloadStarted = useCallback((modelId: string) => {
    knownFailedDownloadsRef.current?.delete(modelId);
    void loadRegistry();
  }, [loadRegistry]);

  // Load store registry on mount
  useEffect(() => {
    loadRegistry();
  }, [loadRegistry]);

  // The page's own poll stops once the store is idle, so a download started
  // elsewhere would otherwise reach the header indicator but never this list.
  // Progress alone does not count as a change: only which models are listed
  // and their status, so a running download does not re-read the store every
  // header poll (the page's own poll already follows its progress).
  const liveDownloadsKey = useMemo(
    () => (liveStoreDownloads ?? [])
      .map((d) => `${d.modelId}\u0000${d.status}`)
      .sort()
      .join('\u0001'),
    [liveStoreDownloads],
  );
  const seenLiveDownloadsKeyRef = useRef<string | null>(null);
  useEffect(() => {
    if (liveStoreDownloads === undefined) return;
    const previous = seenLiveDownloadsKeyRef.current;
    seenLiveDownloadsKeyRef.current = liveDownloadsKey;
    // The first reading only records what the mount-time load already read.
    if (previous === null || previous === liveDownloadsKey) return;
    void refreshStore().then((converged) => {
      if (!converged) scheduleStoreRefresh();
    });
  }, [liveDownloadsKey, liveStoreDownloads, refreshStore, scheduleStoreRefresh]);

  // Cleanup polling on unmount
  useEffect(() => {
    storePollingDisposedRef.current = false;
    return () => {
      storePollingDisposedRef.current = true;
      if (pollRef.current) clearTimeout(pollRef.current);
      if (optimizePollRef.current) clearInterval(optimizePollRef.current);
    };
  }, []);

  const [purgeConfirm, setPurgeConfirm] = useState(false);
  const [deleteConfirm, setDeleteConfirm] = useState<StoreRegistryEntry | null>(null);
  const [purging, setPurging] = useState(false);

  const handlePurge = useCallback(async () => {
    setPurging(true);
    try {
      const res = await fetch('/store/purge-staging', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ modelId: null }),
      });
      if (res.ok) {
        addToast({ type: 'success', message: t('downloads.toasts.purgeSent', 'Purge command sent to all nodes') });
      } else {
        addToast({ type: 'error', message: t('downloads.toasts.purgeFailed', 'Failed to send purge command') });
      }
    } catch {
      addToast({ type: 'error', message: t('downloads.toasts.purgeFailed', 'Failed to send purge command') });
    } finally {
      setPurging(false);
      setPurgeConfirm(false);
    }
  }, [t]);

  const [searchOpen, setSearchOpen] = useState(false);

  const storeModelIds = useMemo(
    () => new Set(storeEntries.map((e) => e.model_id)),
    [storeEntries],
  );

  // What the local fleet can serve: total memory (browse-time acquisition
  // decisions judge against capacity, not currently-free RAM) plus which
  // artifact formats some node's advertised engines can run. Drives the
  // Find Models burst partition.
  const fleet = useMemo<FleetServingSummary | null>(() => {
    if (!topology?.nodes || Object.keys(topology.nodes).length === 0) return null;
    const totalMemoryBytes = Object.values(topology.nodes).reduce(
      (sum, node) => sum + (node.mactop_info?.memory?.ram_total ?? 0),
      0,
    );
    if (totalMemoryBytes <= 0) return null;
    const backends = Object.values(nodeResources).flatMap((r) => r.backends ?? []);
    return {
      totalMemoryBytes,
      servesMlx: backends.includes('mlx'),
      servesGguf: backends.some(
        (b) => b.startsWith('llama_cpp') || b.startsWith('llama_server') || b.startsWith('vllm'),
      ),
    };
  }, [topology, nodeResources]);

  // Total cluster available (free) RAM
  const totalClusterMemoryBytes = useMemo(() => {
    if (!topology?.nodes) return 0;
    return Object.values(topology.nodes).reduce((sum, node) => {
      const mem = node.mactop_info?.memory;
      if (!mem) return sum;
      const available = mem.ram_total - mem.ram_usage;
      return sum + Math.max(available, 0);
    }, 0);
  }, [topology]);

  // Derive active model IDs and model→instanceId mapping from running instances
  const { activeModelIds, modelToInstanceId } = useMemo(() => {
    const ids: string[] = [];
    const mapping: Record<string, string> = {};
    for (const [iid, inst] of Object.entries(instances)) {
      const inner =
        inst.MlxRingInstance ?? inst.MlxJacclInstance ?? inst.LlamaRpcInstance;
      const modelId = inner?.shardAssignments?.modelId;
      if (modelId) {
        ids.push(modelId);
        mapping[modelId] = (inner as Record<string, unknown>).instanceId as string ?? iid;
      }
    }
    return { activeModelIds: ids, modelToInstanceId: mapping };
  }, [instances]);

  // Build ClusterCard data for active models
  const clusterCards = useMemo<Record<string, Omit<ClusterCardProps, 'onLaunch'>>>(() => {
    const cards: Record<string, Omit<ClusterCardProps, 'onLaunch'>> = {};
    for (const [, inst] of Object.entries(instances)) {
      const isRing = !!inst.MlxRingInstance;
      const inner =
        inst.MlxRingInstance ?? inst.MlxJacclInstance ?? inst.LlamaRpcInstance;
      if (!inner) continue;
      const sa = inner.shardAssignments;
      const modelId = sa?.modelId;
      if (!modelId) continue;

      const nodeToRunner = sa?.nodeToRunner;
      const nodeIds = nodeToRunner ? Object.keys(nodeToRunner) : [];
      const runnerIds = nodeToRunner ? Object.values(nodeToRunner) : [];

      // Derive sharding from shard metadata (tagged union: { "PipelineShardMetadata": {...} } etc.)
      const runnerToShard = sa?.runnerToShard;
      let sharding: 'Pipeline' | 'Tensor' = 'Pipeline';
      if (runnerToShard) {
        const firstShard = Object.values(runnerToShard)[0];
        if (firstShard && 'TensorShardMetadata' in firstShard) {
          sharding = 'Tensor';
        }
      }

      // Gate isReady on all runners being in RunnerReady or RunnerRunning state
      const isReady = runnerIds.length > 0 && runnerIds.every((rid) => {
        const status = runners[rid];
        if (!status) return false;
        return 'RunnerReady' in status || 'RunnerRunning' in status;
      });

      const cardNodes: ClusterCardNode[] = nodeIds.map((nid) => {
        const nodeInfo = topology?.nodes[nid];
        const mem = nodeInfo?.mactop_info?.memory;
        const pct = mem && mem.ram_total > 0
          ? Math.round((mem.ram_usage / mem.ram_total) * 100)
          : 0;
        return {
          nodeId: nid,
          name: nodeInfo?.friendly_name ?? nid.slice(0, 8),
          memoryUsedPercent: pct,
          deviceModel: detectDeviceModel(
            nodeInfo?.system_info?.model_id,
            nodeInfo?.system_info?.chip,
            nodeInfo?.system_info?.accelerator_vendor,
            nodeInfo?.os_version,
          ),
        };
      });

      const storeEntry = storeEntries.find((e) => e.model_id === modelId);

      cards[modelId] = {
        modelId,
        sizeBytes: storeEntry?.total_bytes,
        sharding,
        instanceType: isRing
          ? 'MlxRing'
          : inst.MlxJacclInstance
            ? 'MlxJaccl'
            : 'LlamaRpc',
        nodes: cardNodes,
        isReady,
      };
    }
    return cards;
  }, [instances, runners, topology, storeEntries]);

  const discoveryStatuses = useMemo(() => {
    const statuses: Record<string, InstanceStatus> = {};
    for (const instance of Object.values(instances)) {
      const assignments = (instance.MlxRingInstance ?? instance.MlxJacclInstance ?? instance.LlamaRpcInstance)?.shardAssignments;
      if (!assignments?.modelId) continue;
      const runnerIds = Object.values(assignments.nodeToRunner ?? {});
      const ready = runnerIds.length > 0 && runnerIds.every(id => runners[id] && ('RunnerReady' in runners[id] || 'RunnerRunning' in runners[id]));
      // Any ready instance qualifies; another loading replica cannot erase it.
      if (ready) statuses[assignments.modelId] = { status: 'Ready', statusClass: 'ready' };
    }
    return statuses;
  }, [instances, runners]);

  const handleLaunchWithParams = useCallback(async (params: { modelId: string; sharding: string; instanceMeta: string; minNodes: number; excludedNodes?: string[]; contextTokens?: number }) => {
    try {
      const res = await fetch('/place_instance', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model_id: params.modelId,
          sharding: params.sharding,
          instance_meta: params.instanceMeta,
          min_nodes: params.minNodes,
          excluded_nodes: params.excludedNodes ?? [],
          ...(params.contextTokens !== undefined ? { context_tokens: params.contextTokens } : {}),
        }),
      });
      if (res.ok) {
        // A quick launch skips the preview, so the response carries the same
        // engine-install notice the placement dialog would have shown.
        const install = engineInstallFromPlacement(await res.json().catch(() => null));
        addToast(install
          ? {
              type: 'success',
              message: t('downloads.toasts.launchingModelWithEngine', 'Launching {modelId}. {notice}', {
                modelId: params.modelId,
                notice: engineInstallNotice(t, install),
              }),
              duration: 10000,
            }
          : {
              type: 'success',
              message: t('downloads.toasts.launchingModel', 'Launching {modelId}', { modelId: params.modelId }),
            });
      } else {
        const err: unknown = await res.json().catch(() => ({}));
        const errorRecord =
          typeof err === 'object' && err !== null
            ? (err as Record<string, unknown>)
            : {};
        const nestedError =
          typeof errorRecord.error === 'object' && errorRecord.error !== null
            ? (errorRecord.error as Record<string, unknown>)
            : {};
        const serverMessage =
          typeof errorRecord.detail === 'string'
            ? errorRecord.detail
            : typeof nestedError.message === 'string'
              ? nestedError.message
              : null;
        addToast({
          type: 'error',
          message: serverMessage
            ?? t('downloads.toasts.launchFailedForModel', 'Failed to launch {modelId}', { modelId: params.modelId }),
        });
      }
    } catch {
      addToast({ type: 'error', message: t('downloads.toasts.launchFailed', 'Failed to launch model') });
    }
  }, [t]);

  const handleLaunch = useCallback((modelId: string) => {
    handleLaunchWithParams({ modelId, sharding: 'Pipeline', instanceMeta: 'MlxRing', minNodes: 1, excludedNodes: [] });
  }, [handleLaunchWithParams]);

  const handleStop = useCallback(async (modelId: string) => {
    const instanceId = modelToInstanceId[modelId];
    if (!instanceId) {
      addToast({
        type: 'error',
        message: t('downloads.toasts.noActiveInstance', 'No active instance found for {modelId}', { modelId }),
      });
      return;
    }
    try {
      const res = await fetch(`/instance/${encodeURIComponent(instanceId)}`, { method: 'DELETE' });
      if (res.ok) {
        addToast({ type: 'success', message: t('downloads.toasts.stoppingModel', 'Stopping {modelId}', { modelId }) });
      } else {
        addToast({ type: 'error', message: t('downloads.toasts.stopFailedForModel', 'Failed to stop {modelId}', { modelId }) });
      }
    } catch {
      addToast({ type: 'error', message: t('downloads.toasts.stopFailed', 'Failed to stop model') });
    }
  }, [modelToInstanceId, t]);

  const handleDelete = useCallback((entry: StoreRegistryEntry, isActive: boolean) => {
    if (isActive) {
      addToast({ type: 'error', message: t('downloads.toasts.stopBeforeDelete', 'Stop the model before deleting') });
      return;
    }
    setDeleteConfirm(entry);
  }, [t]);

  const deleteModel = useCallback(async (entry: StoreRegistryEntry) => {
    try {
      const res = await fetch(`/store/models/${encodeURIComponent(entry.model_id)}`, { method: 'DELETE' });
      if (res.ok) {
        addToast({
          type: 'success',
          message: t('downloads.toasts.deletedModel', 'Deleted {modelId}', { modelId: entry.model_id }),
        });
        loadRegistry();
      } else {
        addToast({
          type: 'error',
          message: t('downloads.toasts.deleteFailedForModel', 'Failed to delete {modelId}', { modelId: entry.model_id }),
        });
      }
    } catch {
      addToast({ type: 'error', message: t('downloads.toasts.deleteFailed', 'Failed to delete model') });
    }
  }, [loadRegistry, t]);

  const handleUpdate = useCallback(async (entry: { model_id: string; current_registry_identity?: string | null }) => {
    if (!entry.current_registry_identity) return;
    try {
      // The store answers "complete" at once when the signed card names the
      // bytes already installed (same bundle): the sidecar is swapped and no
      // download starts. A different bundle starts a real download.
      const res = await fetch(`/store/models/${encodeURIComponent(entry.model_id)}/download`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ registry_card_id: entry.current_registry_identity }),
      });
      // The API answers HTTP 200 even when the store host rejected the
      // request (the rejection rides in the body as status "error"), so the
      // body decides between the success and the failure toast.
      const accepted = res.ok ? await readAcceptedDownload(res) : null;
      if (accepted && !accepted.rejected) {
        addToast({
          type: 'success',
          message: t('downloads.toasts.updateRequested', 'Updating {modelId} to the signed card', { modelId: entry.model_id }),
        });
        // Same as a fresh download: forget an earlier failure for this model
        // so a retry that fails again is reported, then refresh.
        handleDownloadStarted(entry.model_id);
      } else {
        const reason = accepted?.reason ?? (res.ok ? null : await extractErrorDetail(res));
        addToast({
          type: 'error',
          message: reason
            ? t('downloads.toasts.updateFailedWithReason', 'Failed to update {modelId}: {reason}', { modelId: entry.model_id, reason })
            : t('downloads.toasts.updateFailedForModel', 'Failed to update {modelId}', { modelId: entry.model_id }),
        });
      }
    } catch {
      addToast({ type: 'error', message: t('downloads.toasts.updateFailed', 'Failed to update model') });
    }
  }, [handleDownloadStarted, t]);

  const handleOptimize = useCallback(async (modelId: string) => {
    try {
      const res = await fetch(`/store/models/${encodeURIComponent(modelId)}/optimize`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target_bpw: 4.5, candidate_bits: [4, 8] }),
      });
      if (res.ok) {
        addToast({
          type: 'success',
          message: t('downloads.toasts.optiqStarted', 'OptiQ optimization started for {modelId}', { modelId }),
        });
        // Poll for completion/failure (tracked for cleanup on unmount)
        if (optimizePollRef.current) clearInterval(optimizePollRef.current);
        const pollInterval = setInterval(async () => {
          try {
            const statusRes = await fetch(`/store/models/${encodeURIComponent(modelId)}/optimize/status`);
            if (!statusRes.ok) { clearInterval(pollInterval); return; }
            const status = await statusRes.json();
            if (status.status === 'complete') {
              clearInterval(pollInterval);
              addToast({
                type: 'success',
                message: t(
                  'downloads.toasts.optiqComplete',
                  'OptiQ optimization complete: {achievedBpw} BPW',
                  { achievedBpw: status.achievedBpw?.toFixed(2) ?? '?' },
                ),
              });
              loadRegistry();
            } else if (status.status === 'failed') {
              clearInterval(pollInterval);
              addToast({
                type: 'error',
                message: status.error ?? t('downloads.toasts.optimizationFailed', 'Optimization failed'),
              });
            }
          } catch { clearInterval(pollInterval); optimizePollRef.current = undefined; }
        }, 5000);
        optimizePollRef.current = pollInterval;
      } else {
        const err = await res.json().catch(() => ({}));
        addToast({
          type: 'error',
          message: (err as Record<string, string>).detail
            ?? t('downloads.toasts.optimizationStartFailed', 'Failed to start optimization'),
        });
      }
    } catch {
      addToast({ type: 'error', message: t('downloads.toasts.optimizationStartFailed', 'Failed to start optimization') });
    }
  }, [loadRegistry, t]);

  return (
    <Container>
      {purgeConfirm && (
        <PurgeModal>
          <ModalBackdrop onClick={() => setPurgeConfirm(false)} />
          <ModalBox>
            <ModalTitle>{t('downloads.purge.title', 'Purge all node caches')}</ModalTitle>
            <ModalText>
              {t(
                'downloads.purge.description',
                'This will remove all staged model files and partial downloads from every node in the cluster. Models will need to be re-downloaded before they can run again.',
              )}
            </ModalText>
            <ModalNote>
              {t('downloads.purge.offlineNote', 'Nodes that are currently offline will not receive this command.')}
            </ModalNote>
            <ModalActions>
              <Button variant="outline" size="md" onClick={() => setPurgeConfirm(false)}>
                {t('common.cancel', 'Cancel')}
              </Button>
              <Button variant="danger" size="md" loading={purging} onClick={handlePurge}>
                {purging ? t('downloads.purge.purging', 'Purging...') : t('downloads.purge.confirm', 'Purge All')}
              </Button>
            </ModalActions>
          </ModalBox>
        </PurgeModal>
      )}

      {deleteConfirm && (
        <DeleteModel
          entry={deleteConfirm}
          onCancel={() => setDeleteConfirm(null)}
          onDelete={() => {
            // It may have been started elsewhere while the question was open.
            if (activeModelIds.includes(deleteConfirm.model_id)) handleDelete(deleteConfirm, true);
            else void deleteModel(deleteConfirm);
            setDeleteConfirm(null);
          }}
        />
      )}

      {library.approval && (
        <LibraryApproval
          entry={library.approval}
          onCancel={() => library.setApproval(null)}
          onApprove={() => {
            if (library.approval) void library.place(library.approval);
            library.setApproval(null);
          }}
        />
      )}
      <StoreRegistryTable
          entries={storeEntries}
          sovereign={library.rows}
          activeDownloads={storeDownloads}
          loading={storeLoading}
          activeModelIds={activeModelIds}
          modelCards={modelCards}
          companions={companionRoles}
          reconciliation={reconciliation}
          actions={
            <>
              <Button variant="danger" size="sm" onClick={() => setPurgeConfirm(true)}>
                <TrashIcon /> {t('downloads.actions.purgeNodeCaches', 'Purge Node Caches')}
              </Button>
              <Button
                variant="primary"
                size="sm"
                onClick={() => setSearchOpen(true)}
                aria-label={t('downloads.actions.findModels', 'Find Models')}
              >
                <SearchIcon /> {t('downloads.actions.findModels', 'Find Models')}
              </Button>
            </>
          }
          onRefresh={() => {
            void loadRegistry();
            library.reload();
          }}
          onDelete={handleDelete}
          onLaunch={handleLaunch}
          onStop={handleStop}
          onChat={onChat}
          onPlacement={modelId => { setPlacementFromSearch(false); setPlacementModelId(modelId); }}
          clusterCards={clusterCards}
          totalClusterMemoryBytes={totalClusterMemoryBytes}
          onOptimize={handleOptimize}
          onUpdate={handleUpdate}
        />
      <ModelSearchModal
        open={searchOpen}
        preserveViewWhileClosed={placementFromSearch && placementModelId !== null}
        onClose={() => setSearchOpen(false)}
        activeDownloads={storeDownloads}
        instanceStatuses={discoveryStatuses}
        onLaunch={topology ? (modelId) => { setSearchOpen(false); setPlacementFromSearch(true); setPlacementModelId(modelId); } : undefined}
        existingModelIds={storeModelIds}
        onDownloadStarted={handleDownloadStarted}
        fleet={fleet}
      />
      {placementModelId && topology && (
        <PlacementManager
          modelId={placementModelId}
          modelSizeMb={storeEntries.find((e) => e.model_id === placementModelId)?.total_bytes
            ? Math.round(storeEntries.find((e) => e.model_id === placementModelId)!.total_bytes / 1e6)
            : undefined}
          topology={topology}
          open={!!placementModelId}
          onClose={() => { setPlacementFromSearch(false); setPlacementModelId(null); }}
          onBack={placementFromSearch ? () => { setPlacementFromSearch(false); setPlacementModelId(null); setSearchOpen(true); } : undefined}
          onLaunch={handleLaunchWithParams}
          isEmbedding={modelCards[placementModelId]?.tags?.includes('embedding')}
        />
      )}
    </Container>
  );
}

function useSovereignLibrary(refresh: () => void, workerBackends: string) {
  const { t } = useSkulkTranslation();
  const [entries, setEntries] = useState<LibraryEntry[]>([]);
  const [approval, setApproval] = useState<LibraryEntry | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  const [pending, setPending] = useState('');
  const [revision, reload] = useState(0);
  const activeStart = useRef<AbortController | null>(null);
  useEffect(() => () => activeStart.current?.abort(), []);
  useEffect(() => {
    // Refreshing inventory issues new review IDs. Keep the submitted row
    // stable until the runner is ready or the start has failed.
    if (pending) return;
    let current = true;
    async function read() {
      try {
        const response = await fetch('/store/sovereign', { cache: 'no-store' });
        if (!response.ok) throw new Error();
        const page = await response.json();
        if (current) {
          setEntries(page.models ?? []);
          setUnavailable(Boolean(page.unavailable));
        }
      } catch {
        if (current) {
          setEntries([]);
          setUnavailable(false);
        }
      }
    }
    void read();
    const onFocus = () => reload(n => n + 1);
    window.addEventListener('focus', onFocus);
    return () => {
      current = false;
      window.removeEventListener('focus', onFocus);
    };
  }, [revision, workerBackends, pending]);

  async function place(entry: LibraryEntry) {
    if (activeStart.current) return;
    const controller = new AbortController();
    activeStart.current = controller;
    const { signal } = controller;
    const selection = { review_id: entry.review_id };
    const post = (path: string, body: object) => fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: AbortSignal.any([signal, AbortSignal.timeout(90000)]),
    });
    setPending(entry.review_id);
    let missedChecks = 0;
    try {
      // A lost acknowledgement is not a refusal. Check the original review
      // instead of issuing another placement, even if the first reply is lost.
      let state = 'starting';
      try {
        const response = await post('/store/sovereign/place', {
          ...selection, ...(entry.requires_owner_approval ? { approve_owner_copy: true } : {}),
        });
        const result = await response.json();
        if (signal.aborted) return;
        const detail = result?.error?.message ?? result?.detail;
        if (!response.ok && ['needs_vllm_gpu', 'no_compatible_worker'].includes(detail)) {
          addToast({ type: 'error', message: t('downloads.sovereign.worker', 'No connected computer supports this model format.') });
          return;
        }
        if (!response.ok && detail === 'library_host_unreachable') {
          addToast({ type: 'error', message: t('downloads.sovereign.disconnected', 'Skulk can’t reach your Library. Check that its computer is online and connected to this cluster.') });
          return;
        }
        if (!response.ok && response.status < 500 && detail !== 'start_unconfirmed') state = 'failed';
        else if (response.ok && ['ready', 'failed'].includes(result?.state)) state = result.state;
      } catch {
        if (signal.aborted) return;
      }
      while (state === 'starting') {
        await new Promise<void>(resolve => {
          const stop = () => { clearTimeout(timer); resolve(); };
          const timer = setTimeout(() => { signal.removeEventListener('abort', stop); resolve(); }, missedChecks ? 5000 : 2000);
          signal.addEventListener('abort', stop, { once: true });
        });
        if (signal.aborted) return;
        try {
          const status = await post('/store/sovereign/status', selection);
          if (!status.ok) throw new Error();
          const next = (await status.json()).state;
          if (signal.aborted) return;
          if (!['ready', 'failed', 'starting'].includes(next)) throw new Error();
          state = next;
          missedChecks = 0;
        } catch {
          // Losing contact does not cancel an accepted start. Retry only the
          // status read with the original ID, never the placement itself.
          if (signal.aborted) return;
          // An undelivered request can never acquire a status. Release the
          // controls without claiming failure or repeating the placement.
          missedChecks += 1;
          if (missedChecks >= 4) {
            addToast({ type: 'info', message: t('downloads.sovereign.unconfirmed', 'Skulk couldn’t confirm whether {model} started. Check the Dashboard before trying again.', { model: entry.model_id }) });
            return;
          }
          if (missedChecks === 1) addToast({ type: 'info', message: t('downloads.sovereign.interrupted', 'Skulk is reconnecting to check whether the model is ready.') });
        }
      }
      if (state !== 'ready') throw new Error();
      addToast({ type: 'success', message: t('downloads.sovereign.ready', '{model} is ready', { model: entry.model_id }) });
    } catch {
      if (!signal.aborted) addToast({ type: 'error', message: t('downloads.sovereign.failed', 'Skulk couldn’t start this copy. Try again from the Model Store.') });
    } finally {
      activeStart.current = null;
      if (!signal.aborted) {
        setPending('');
        refresh();
      }
    }
  }

  function onUse(entry: LibraryEntry) {
    if (pending) return;
    if (entry.requires_owner_approval) setApproval(entry);
    else void place(entry);
  }

  return {
    rows: { entries, unavailable, pending, onUse },
    reload: () => reload(n => n + 1),
    approval, setApproval, place,
  };
}

/** Ask before removing a stored model, which only a new download brings back. */
function DeleteModel({ entry, onCancel, onDelete }: {
  entry: StoreRegistryEntry;
  onCancel: () => void;
  onDelete: () => void;
}) {
  const { t } = useSkulkTranslation();
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, []);

  return (
    <ApprovalDialog ref={dialog} aria-labelledby="delete-model" onCancel={onCancel}>
      <h3 id="delete-model">{t('downloads.delete.title', 'Delete {modelId}?', { modelId: entry.model_id })}</h3>
      <ModalText>
        {t(
          'downloads.delete.description',
          'This removes {size} from the Model Store. To use the model again, you will have to download it again.',
          { size: formatBytes(entry.total_bytes) },
        )}
      </ModalText>
      <ModalActions>
        <Button variant="outline" onClick={onCancel}>{t('common.cancel', 'Cancel')}</Button>
        <Button variant="danger" onClick={onDelete}>{t('downloads.delete.confirm', 'Delete model')}</Button>
      </ModalActions>
    </ApprovalDialog>
  );
}

function LibraryApproval({ entry, onCancel, onApprove }: {
  entry: LibraryEntry;
  onCancel: () => void;
  onApprove: () => void;
}) {
  const { t } = useSkulkTranslation();
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, []);

  return (
    <ApprovalDialog ref={dialog} aria-labelledby="library-model" onCancel={onCancel}>
      <h3 id="library-model">{entry.repository || entry.model_id}</h3>
      <ModalText>{[entry.quantization, formatBytes(entry.size_bytes), entry.revision.slice(0, 12)].filter(Boolean).join(' · ')}</ModalText>
      <ModalText>{t('downloads.sovereign.owner', 'Your Library signed this copy. Approving adds it to this cluster as a custom model.')}</ModalText>
      {entry.repository && entry.repository !== entry.model_id && (
        <ModalText>{t('downloads.sovereign.alias', 'Name in Skulk: {model}', { model: entry.model_id })}</ModalText>
      )}
      <ModalNote>{t('downloads.sovereign.space', 'Skulk uses your saved files. Starting a model may need space for a local copy.')}</ModalNote>
      <ModalActions>
        <Button variant="outline" onClick={onCancel}>{t('common.cancel', 'Cancel')}</Button>
        <Button variant="primary" onClick={onApprove}>{t('downloads.sovereign.approve', 'Approve and start')}</Button>
      </ModalActions>
    </ApprovalDialog>
  );
}

const ApprovalDialog = styled.dialog`
  margin: auto;
  background: ${({ theme }) => theme.colors.surface};
  color: ${({ theme }) => theme.colors.text};
  border: 1px solid ${({ theme }) => theme.colors.border};
  border-radius: ${({ theme }) => theme.radii.lg};
  padding: 24px;
  width: min(420px, 90vw);
  overflow-wrap: anywhere;
  font-family: ${({ theme }) => theme.fonts.body};
  h3 { font-size: ${({ theme }) => theme.fontSizes.tableBody}; margin: 0 0 8px; }
  &::backdrop { background: ${({ theme }) => theme.colors.overlay}; }
`;

const Container = styled.div`
  padding: 32px;
  height: 100%;
  display: flex;
  flex-direction: column;
  overflow: hidden;
`;


const PurgeModal = styled.div`
  position: fixed;
  inset: 0;
  z-index: 60;
  display: flex;
  align-items: center;
  justify-content: center;
`;

const ModalBackdrop = styled.div`
  position: absolute;
  inset: 0;
  background: ${({ theme }) => theme.colors.overlay};
`;

const ModalBox = styled.div`
  position: relative;
  background: ${({ theme }) => theme.colors.surface};
  border: 1px solid ${({ theme }) => theme.colors.border};
  border-radius: ${({ theme }) => theme.radii.lg};
  padding: 24px;
  width: 420px;
  max-width: 90vw;
`;

const ModalTitle = styled.h3`
  font-family: ${({ theme }) => theme.fonts.body};
  font-size: ${({ theme }) => theme.fontSizes.sm};
  color: ${({ theme }) => theme.colors.error};
  margin: 0 0 12px;
`;

const ModalText = styled.p`
  font-family: ${({ theme }) => theme.fonts.body};
  font-size: ${({ theme }) => theme.fontSizes.sm};
  color: ${({ theme }) => theme.colors.textSecondary};
  line-height: 1.5;
  margin: 0 0 8px;
`;

const ModalNote = styled.p`
  font-family: ${({ theme }) => theme.fonts.body};
  font-size: ${({ theme }) => theme.fontSizes.xs};
  color: ${({ theme }) => theme.colors.subtleText};
  margin: 0 0 16px;
`;

const ModalActions = styled.div`
  display: flex;
  justify-content: flex-end;
  gap: 12px;
`;












// Cell-status display styled-components removed alongside dead CellContent.
