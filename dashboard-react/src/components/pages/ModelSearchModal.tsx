import { useModalFocus } from '../../hooks/useModalFocus';
import type { StoreDownloadProgress } from '../layout/StoreRegistryTable';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import styled from 'styled-components';
import { ModelBrowser, type AddedModel, type ModelCatalogState } from '../models/ModelBrowser';
import { burstVerdict, hfWeightBytes, type BurstInfo, type FleetServingSummary } from '../models/burst';
import { deriveFormatLabel, deriveQuantLabel } from '../models/quantBadge';
import type { ModelInfo, HuggingFaceModel, DownloadAvailability, InstanceStatus } from '../../types/models';
import { addToast } from '../../hooks/useToast';
import { useSkulkTranslation } from '../../i18n/tolgee';

const FAVORITES_KEY = 'skulk-favorite-models';
const RECENTS_KEY = 'skulk-recent-models';
const MAX_RECENT_MODELS = 20;

/**
 * Read a download-start response body and report whether the store host
 * actually accepted the transfer.
 *
 * The API keeps HTTP 200 for these responses and encodes a store-host
 * rejection as `status: "error"` with an operator-readable `error` field,
 * so acceptance must be judged from the body, not the status code. A body
 * that cannot be parsed is treated as accepted to preserve the previous
 * behavior for older responses.
 */
// eslint-disable-next-line react-refresh/only-export-components -- The store and discovery workflows share this response contract parser.
export async function readAcceptedDownload(
  res: Response,
): Promise<{ rejected: boolean; reason: string | null; destination: 'store' | 'node' }> {
  try {
    const body: unknown = await res.json();
    if (body && typeof body === 'object') {
      const record = body as Record<string, unknown>;
      if (record.status === 'error') {
        return {
          rejected: true,
          reason: typeof record.error === 'string' && record.error.trim() ? record.error : null,
          destination: 'store',
        };
      }
      // A node with no model store downloads the model onto itself.
      if (record.destination === 'node') {
        return { rejected: false, reason: null, destination: 'node' };
      }
    }
  } catch {
    // Unparseable body — assume the historical accepted shape.
  }
  return { rejected: false, reason: null, destination: 'store' };
}

/**
 * Pull the human-readable failure reason out of an error response.
 *
 * The API's HTTPException handler serializes failures as
 * `{"error": {"message": ...}}` (the OpenAI-style envelope), while plain
 * FastAPI validation errors use a top-level `detail` field; both carry the
 * reason a mutation failed (for example that a Hugging Face repository is
 * gated and needs a token or accepted terms), and a generic toast that
 * drops it leaves the operator with nothing to act on. Returns `null` when
 * the body carries no usable text in either shape.
 */
// eslint-disable-next-line react-refresh/only-export-components -- The store and discovery workflows share this safe error parser.
export async function extractErrorDetail(res: Response): Promise<string | null> {
  try {
    const body: unknown = await res.json();
    if (body && typeof body === 'object') {
      const record = body as Record<string, unknown>;
      const nestedError = record.error;
      if (nestedError && typeof nestedError === 'object') {
        const message = (nestedError as Record<string, unknown>).message;
        if (typeof message === 'string' && message.trim()) return message;
      }
      const detail = record.detail;
      if (typeof detail === 'string' && detail.trim()) return detail;
    }
  } catch {
    // Non-JSON error body — fall through to the generic message.
  }
  return null;
}

/**
 * One-time migration of pre-rename (exo-*) localStorage keys so existing
 * users keep their favorites and recents across the 2026-06 exo -> skulk
 * rename. Safe to remove a few releases after launch.
 */
function migrateLegacyKey(newKey: string, legacyKey: string): void {
  if (typeof window === 'undefined') return;
  try {
    if (window.localStorage.getItem(newKey) === null) {
      const legacy = window.localStorage.getItem(legacyKey);
      if (legacy !== null) window.localStorage.setItem(newKey, legacy);
    }
    window.localStorage.removeItem(legacyKey);
  } catch {
    // localStorage unavailable — nothing to migrate.
  }
}
migrateLegacyKey(FAVORITES_KEY, 'exo-favorite-models');
migrateLegacyKey(RECENTS_KEY, 'exo-recent-models');

interface RecentEntry {
  modelId: string;
  launchedAt: number;
}

function loadFavorites(): Set<string> {
  if (typeof window === 'undefined') return new Set();
  try {
    const stored = window.localStorage.getItem(FAVORITES_KEY);
    if (!stored) return new Set();
    const parsed = JSON.parse(stored) as unknown;
    if (!Array.isArray(parsed)) return new Set();
    return new Set(parsed.filter((value): value is string => typeof value === 'string'));
  } catch {
    return new Set();
  }
}

function loadRecentIds(): string[] {
  if (typeof window === 'undefined') return [];
  try {
    const stored = window.localStorage.getItem(RECENTS_KEY);
    if (!stored) return [];
    const parsed = JSON.parse(stored) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed
      .flatMap((entry) => {
        if (typeof entry === 'string') return [entry];
        if (
          entry
          && typeof entry === 'object'
          && typeof (entry as RecentEntry).modelId === 'string'
        ) {
          return [(entry as RecentEntry).modelId];
        }
        return [];
      })
      .slice(0, MAX_RECENT_MODELS);
  } catch {
    return [];
  }
}

interface ModelSearchModalProps {
  /** Retain discovery filters while its nested placement view owns the modal. */
  preserveViewWhileClosed?: boolean;
  /** Live runner-derived readiness; storage availability is a separate fact. */
  instanceStatuses?: Record<string, InstanceStatus>;
  activeDownloads?: StoreDownloadProgress[];
  onLaunch?: (modelId: string) => void;
  open: boolean;
  onClose: () => void;
  existingModelIds: Set<string>;
  /** Called with the model id when the store host accepts a download start. */
  onDownloadStarted: (modelId: string) => void;
  /** What the local fleet can serve; enables burst partitioning when set. */
  fleet?: FleetServingSummary | null;
}

/** Own discovery requests, favourites and download actions inside the Find Models dialog. */
export function ModelSearchModal({
  open,
  preserveViewWhileClosed = false,
  onClose,
  existingModelIds,
  activeDownloads,
  instanceStatuses,
  onLaunch,
  onDownloadStarted,
  fleet = null,
}: ModelSearchModalProps) {
  const { t } = useSkulkTranslation();
  const modalRef = useRef<HTMLDivElement>(null);
  useModalFocus(open, modalRef, onClose);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [catalogState, setCatalogState] = useState<ModelCatalogState>('loading');
  // Delegated inference is selectable in chat but has no native artifact to download.
  const downloadableModels = useMemo(() => models.filter(model => !model.inference_capability), [models]);
  const [favorites, setFavorites] = useState<Set<string>>(() => loadFavorites());
  const [recentIds, setRecentIds] = useState<string[]>(() => loadRecentIds());
  const [hfResults, setHfResults] = useState<HuggingFaceModel[]>([]);
  const [hfTrending, setHfTrending] = useState<HuggingFaceModel[]>([]);
  const [hfSearching, setHfSearching] = useState(false);
  const [mlxOnly, setMlxOnly] = useState(false);
  // "Show more" paging: how many results to request, and whether the last
  // response filled the request (more may exist upstream).
  const [hfLimit, setHfLimit] = useState(50);
  const [hfHasMore, setHfHasMore] = useState(false);
  // Hugging Face task filter (pipeline tag); null browses every task.
  const [hfTask, setHfTask] = useState<string | null>(null);
  const lastQueryRef = useRef('');
  const debounceRef = useRef<ReturnType<typeof setTimeout>>(undefined);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    try {
      window.localStorage.setItem(FAVORITES_KEY, JSON.stringify([...favorites]));
    } catch {
      /* ignore */
    }
  }, [favorites]);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    try {
      const recents: RecentEntry[] = recentIds.slice(0, MAX_RECENT_MODELS).map((modelId, index) => ({
        modelId,
        launchedAt: Date.now() - index,
      }));
      window.localStorage.setItem(RECENTS_KEY, JSON.stringify(recents));
    } catch {
      /* ignore */
    }
  }, [recentIds]);

  // Fetch models on open
  useEffect(() => {
    if (!open) return;
    let closed = false;
    setCatalogState('loading');
    (async () => {
      try {
        const res = await fetch('/models');
        if (!res.ok) throw new Error(`Model list failed with HTTP ${res.status}.`);
        const data = await res.json();
        if (closed) return;
        setModels(data.data ?? []);
        setCatalogState('ready');
      } catch {
        // Models from an earlier opening stay listed; an empty list says why.
        if (!closed) setCatalogState('failed');
      }
    })();
    return () => { closed = true; };
  }, [open]);

  // Fetch trending whenever the modal opens, mlxOnly changes, or More is
  // requested while browsing trending.
  useEffect(() => {
    if (!open) return;
    // An active text search owns hfLimit and hfHasMore; refetching trending
    // here would race it and let whichever response lands last control the
    // Show more button.
    if (lastQueryRef.current.trim()) return;
    // Stale-response guard, mirroring the search path: rapid filter changes
    // overlap requests, and only the latest may write state.
    const controller = new AbortController();
    (async () => {
      try {
        const params = new URLSearchParams({ query: '', limit: String(hfLimit), mlx_only: String(mlxOnly) });
        if (hfTask) params.set('pipeline_tag', hfTask);
        const res = await fetch(`/models/search?${params}`, { signal: controller.signal });
        if (!res.ok || controller.signal.aborted) return;
        const results = (await res.json()) as HuggingFaceModel[];
        if (controller.signal.aborted) return;
        setHfTrending(results);
        setHfHasMore(results.length >= hfLimit);
      } catch { /* ignore */ }
    })();
    return () => controller.abort();
  }, [open, mlxOnly, hfLimit, hfTask]);

  const searchSeqRef = useRef(0);

  const handleHfSearch = useCallback((query: string, mlxOnlyOverride?: boolean, limitOverride?: number, taskOverride?: string | null) => {
    if (debounceRef.current) clearTimeout(debounceRef.current);
    const seq = ++searchSeqRef.current;
    // A changed query restarts paging at one page.
    let limit = limitOverride ?? hfLimit;
    if (query !== lastQueryRef.current && limitOverride === undefined) {
      limit = 50;
      setHfLimit(50);
    }
    lastQueryRef.current = query;
    if (!query.trim()) {
      setHfResults([]);
      setHfSearching(false);
      return;
    }
    setHfSearching(true);
    const useMlxOnly = mlxOnlyOverride ?? mlxOnly;
    debounceRef.current = setTimeout(async () => {
      try {
        const params = new URLSearchParams({ query, limit: String(limit), mlx_only: String(useMlxOnly) });
        const task = taskOverride === undefined ? hfTask : taskOverride;
        if (task) params.set('pipeline_tag', task);
        const res = await fetch(`/models/search?${params}`);
        if (res.ok && seq === searchSeqRef.current) {
          const results = (await res.json()) as HuggingFaceModel[];
          setHfResults(results);
          setHfHasMore(results.length >= limit);
        }
      } catch { /* ignore */ }
      finally { if (seq === searchSeqRef.current) setHfSearching(false); }
    }, 500);
  }, [mlxOnly, hfLimit, hfTask]);

  const handleHfTaskChange = useCallback((task: string | null) => {
    setHfTask(task);
    setHfLimit(50);
    // Trending refetches via its effect; an active search refetches here.
    if (lastQueryRef.current.trim()) {
      handleHfSearch(lastQueryRef.current, undefined, 50, task);
    }
  }, [handleHfSearch]);

  const handleHfLoadMore = useCallback(() => {
    const next = Math.min(hfLimit + 50, 200);
    if (next === hfLimit) { setHfHasMore(false); return; }
    setHfLimit(next);
    // Trending refetches via its effect; an active search refetches here.
    if (lastQueryRef.current.trim()) {
      handleHfSearch(lastQueryRef.current, undefined, next);
    }
  }, [hfLimit, handleHfSearch]);

  const handleSelect = useCallback(async (modelId: string, ggufFile?: string | null, revision?: string | null) => {
    try {
      const res = await fetch(`/store/models/${encodeURIComponent(modelId)}/download`, {
        method: 'POST',
        ...(ggufFile || revision ? {
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ gguf_file: ggufFile, source_revision: revision }),
        } : {}),
      });
      // The API answers HTTP 200 even when the store host rejected the
      // request (the rejection rides in the body as status "error"), so a
      // status check alone would show a false success toast.
      const accepted = res.ok ? await readAcceptedDownload(res) : null;
      if (accepted && !accepted.rejected) {
        addToast({
          type: 'success',
          message: accepted.destination === 'node'
            ? t('modelSearch.toasts.downloadingToNode', 'Downloading {modelId} to this node', { modelId })
            : t('modelSearch.toasts.downloadingToStore', 'Downloading {modelId} to store', { modelId }),
        });
        setRecentIds((prev) => [modelId, ...prev.filter((id) => id !== modelId)].slice(0, MAX_RECENT_MODELS));
        onDownloadStarted(modelId);
      } else if (accepted?.rejected) {
        addToast({
          type: 'error',
          message: accepted.reason
            ? t('modelSearch.toasts.downloadStartFailedWithReason', 'Failed to start download for {modelId}: {reason}', { modelId, reason: accepted.reason })
            : t('modelSearch.toasts.downloadStartFailedForModel', 'Failed to start download for {modelId}', { modelId }),
        });
      } else {
        const reason = await extractErrorDetail(res);
        addToast({
          type: 'error',
          message: reason
            ? t('modelSearch.toasts.downloadStartFailedWithReason', 'Failed to start download for {modelId}: {reason}', { modelId, reason })
            : t('modelSearch.toasts.downloadStartFailedForModel', 'Failed to start download for {modelId}', { modelId }),
        });
      }
    } catch {
      addToast({ type: 'error', message: t('modelSearch.toasts.downloadStartFailed', 'Failed to start download') });
    }
  }, [onDownloadStarted, t]);

  const handleAddModel = useCallback(async (modelId: string, ggufFile?: string | null): Promise<boolean | AddedModel> => {
    try {
      const res = await fetch('/models/add', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_id: modelId, gguf_file: ggufFile ?? null }),
      });
      if (res.ok) {
        const added = await res.json() as AddedModel;
        if (!added || typeof added.id !== 'string' || !added.id) throw new Error('Missing model ID');
        addToast({ type: 'success', message: t('modelSearch.toasts.addedModel', 'Added {modelId}', { modelId }) });
        // Refresh model list
        const listRes = await fetch('/models');
        if (listRes.ok) {
          const data = await listRes.json();
          setModels(data.data ?? []);
        }
        return added;
      }
      const reason = await extractErrorDetail(res);
      addToast({
        type: 'error',
        message: reason
          ? t('modelSearch.toasts.addModelFailedWithReason', 'Failed to add {modelId}: {reason}', { modelId, reason })
          : t('modelSearch.toasts.addModelFailed', 'Failed to add {modelId}', { modelId }),
      });
    } catch {
      addToast({ type: 'error', message: t('modelSearch.toasts.addModelFailed', 'Failed to add {modelId}', { modelId }) });
    }
    return false;
  }, [t]);

  const handleToggleMlxOnly = useCallback(() => {
    setMlxOnly(prev => !prev);
    setHfResults([]);
  }, []);

  const toggleFavorite = useCallback((groupId: string) => {
    setFavorites(prev => {
      const next = new Set(prev);
      if (next.has(groupId)) next.delete(groupId);
      else next.add(groupId);
      return next;
    });
  }, []);

  // Burst verdicts: catalog variants judge by card-truth size and format;
  // Hugging Face results fall back to a name-derived size estimate.
  const modelById = useMemo(() => {
    const map = new Map<string, ModelInfo>();
    for (const m of models) map.set(m.id, m);
    return map;
  }, [models]);

  const getBurstInfo = useCallback((variantId: string): BurstInfo | null => {
    if (!fleet) return null;
    const info = modelById.get(variantId);
    const weightBytes = info?.storage_size_megabytes
      ? info.storage_size_megabytes * 1024 * 1024
      : null;
    return burstVerdict(fleet, weightBytes, false, deriveFormatLabel(variantId));
  }, [fleet, modelById]);

  const getHfBurstInfo = useCallback((model: HuggingFaceModel): BurstInfo | null => {
    if (!fleet) return null;
    const quant = deriveQuantLabel(model.id, model.matched_file, model.tags);
    const format = deriveFormatLabel(model.id, model.matched_file, model.tags);
    const weight = hfWeightBytes(model, quant);
    return burstVerdict(fleet, weight?.bytes ?? null, weight?.estimated ?? true, format);
  }, [fleet]);

  const cancelDownload = async (modelId: string) => {
    try {
      const response = await fetch(`/store/models/${encodeURIComponent(modelId)}/download`, { method: 'DELETE' });
      if (!response.ok) throw new Error(await extractErrorDetail(response) ?? t('modelSearch.cancelFailed', 'Could not cancel the download. Refresh its status before retrying.'));
    } catch (error) {
      addToast({ type: 'error', message: error instanceof Error ? error.message : t('modelSearch.cancelFailed', 'Could not cancel the download. Refresh its status before retrying.') });
    }
  };

  // Build a download status map so models already in store show a checkmark
  const storeDownloadMap = useMemo(() => {
    const map = new Map<string, DownloadAvailability>();
    for (const id of existingModelIds) {
      map.set(id, { available: true, nodeNames: ['store'], nodeIds: [] });
    }
    return map;
  }, [existingModelIds]);

  if (!open && !preserveViewWhileClosed) return null;

  return (
    <>
      {open && <Backdrop onClick={onClose} />}
      <ModalContainer ref={modalRef} style={{ display: open ? undefined : 'none' }} aria-hidden={!open} tabIndex={-1} role={open ? 'dialog' : undefined} aria-modal={open ? true : undefined} aria-label={t('modelSearch.title', 'Find Models')}>
        <ModalBody>
          <ModelBrowser
            heading={t('modelSearch.title', 'Find Models')}
            defaultFitsOnly={fleet !== null}
            onClose={onClose}
            models={downloadableModels}
            catalogState={models.length > 0 ? 'ready' : catalogState}
            selectedModelId={null}
            favorites={favorites}
            recentModelIds={recentIds}
            existingModelIds={existingModelIds}
            activeDownloads={activeDownloads}
            instanceStatuses={instanceStatuses}
            onCancelDownload={modelId => void cancelDownload(modelId)}
            onLaunch={onLaunch}
            downloadStatusMap={storeDownloadMap}
            canModelFit={() => true}
            getModelFitStatus={() => 'fits_now'}
            onSelect={handleSelect}
            onToggleFavorite={toggleFavorite}
            onAddModel={handleAddModel}
            hfSearchResults={hfResults}
            hfTrendingModels={hfTrending}
            hfIsSearching={hfSearching}
            onHfSearch={handleHfSearch}
            mlxOnly={mlxOnly}
            onToggleMlxOnly={handleToggleMlxOnly}
            mode="store-download"
            getBurstInfo={getBurstInfo}
            getHfBurstInfo={getHfBurstInfo}
            fleetMemoryBytes={fleet?.totalMemoryBytes}
            onHfLoadMore={hfHasMore && hfLimit < 200 ? handleHfLoadMore : undefined}
            hfTask={hfTask}
            onHfTaskChange={handleHfTaskChange}
          />
        </ModalBody>
      </ModalContainer>
    </>
  );
}

const Backdrop = styled.div`
  position: fixed;
  inset: 0;
  z-index: 50;
  background: ${({ theme }) => theme.colors.overlay};
`;

const ModalContainer = styled.div`
  position: fixed;
  top: 50%;
  left: 50%;
  transform: translate(-50%, -50%);
  z-index: 51;
  display: flex;
  flex-direction: column;
  width: min(94vw, 1120px);
  height: min(86vh, 760px);
  /* Composite the elevated tint over the base so background content cannot bleed through. */
  background: linear-gradient(${({ theme }) => theme.colors.surfaceElevated}, ${({ theme }) => theme.colors.surfaceElevated}), ${({ theme }) => theme.colors.bg};
  &:focus-visible { outline: none; }
  border: 1px solid ${({ theme }) => theme.colors.borderControl};
  border-radius: 14px;
  overflow: hidden;
  box-shadow: ${({ theme }) => theme.colors.shadowPop};

  @media (max-width: 640px) {
    width: calc(100vw - 16px);
    height: calc(100dvh - 16px);
  }
`;

const ModalBody = styled.div`
  flex: 1;
  overflow: hidden;
`;
