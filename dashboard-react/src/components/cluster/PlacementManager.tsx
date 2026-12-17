import { backendLabel } from '../../utils/servingEngine';
import { useModalFocus } from '../../hooks/useModalFocus';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import styled, { css } from 'styled-components';
import { FiX, FiInfo, FiArrowLeft } from 'react-icons/fi';
import { MdPlayArrow } from 'react-icons/md';
import type { TopologyData } from '../../types/topology';
import { detectDeviceModel } from '../../types/topology';
import type { PlacementPreview } from '../../types/models';
import { ModelCard } from '../models/ModelCard';
import { InferenceAssessmentPanel } from '../models/InferenceAssessmentPanel';
import { Button } from '../common/Button';
import { useSkulkTranslation } from '../../i18n/tolgee';

/* ── Types ────────────────────────────────────────────── */

/** Existing placement options, with optional return to the discovery dialog. */
export interface PlacementManagerProps {
  onBack?: () => void;
  modelId: string;
  modelSizeMb?: number;
  topology: TopologyData;
  open: boolean;
  onClose: () => void;
  onLaunch: (params: {
    modelId: string;
    sharding: string;
    instanceMeta: string;
    minNodes: number;
    excludedNodes: string[];
    /** Chosen context window; omitted to take the fleet default. */
    contextTokens?: number;
    engineOrder?: string[];
    requiredEngine?: string;
  }) => void;
  /** Embedding models: hide sharding/networking selectors and node slider */
  isEmbedding?: boolean;
}

interface ComboStatus {
  available: boolean;
  error?: string;
  preview?: PlacementPreview;
}

interface NodeCountOptions {
  pipeline_ring: ComboStatus;
  pipeline_jaccl: ComboStatus;
  tensor_ring: ComboStatus;
  tensor_jaccl: ComboStatus;
}

/* ── Helpers ──────────────────────────────────────────── */

function modelLabel(modelId: string): string {
  const parts = modelId.split('/');
  return parts[parts.length - 1];
}

function comboKey(sharding: string, meta: string): keyof NodeCountOptions {
  const s = sharding === 'Tensor' ? 'tensor' : 'pipeline';
  const m = meta === 'MlxJaccl' ? 'jaccl' : 'ring';
  return `${s}_${m}` as keyof NodeCountOptions;
}

function extractHosts(preview: PlacementPreview): string[] {
  if (!preview.instance || typeof preview.instance !== 'object') return [];
  const inner = (preview.instance as Record<string, unknown>).MlxRingInstance
    ?? (preview.instance as Record<string, unknown>).MlxJacclInstance
    ?? (preview.instance as Record<string, unknown>).LlamaRpcInstance;
  if (!inner || typeof inner !== 'object') return [];
  const sa = (inner as Record<string, unknown>).shardAssignments;
  if (!sa || typeof sa !== 'object') return [];
  const ntr = (sa as Record<string, unknown>).nodeToRunner;
  if (!ntr || typeof ntr !== 'object') return [];
  return Object.keys(ntr as Record<string, unknown>);
}

function extractNodeCount(preview: PlacementPreview): number {
  if (!preview.instance || typeof preview.instance !== 'object') return 1;
  const inner = (preview.instance as Record<string, unknown>).MlxRingInstance
    ?? (preview.instance as Record<string, unknown>).MlxJacclInstance
    ?? (preview.instance as Record<string, unknown>).LlamaRpcInstance;
  if (!inner || typeof inner !== 'object') return 1;
  const sa = (inner as Record<string, unknown>).shardAssignments;
  if (!sa || typeof sa !== 'object') return 1;
  const ntr = (sa as Record<string, unknown>).nodeToRunner;
  if (!ntr || typeof ntr !== 'object') return 1;
  return Object.keys(ntr as Record<string, unknown>).length;
}

/* ── Styles ───────────────────────────────────────────── */

const Overlay = styled.div`
  position: fixed;
  inset: 0;
  z-index: 100;
  background: ${({ theme }) => theme.colors.overlay};
  display: flex;
  align-items: center;
  justify-content: center;
`;

const Modal = styled.div`
  background: ${({ theme }) => theme.colors.surfaceElevated};
  border: 1px solid ${({ theme }) => theme.colors.borderControl};
  border-radius: ${({ theme }) => theme.radii.lg};
  box-shadow: ${({ theme }) => theme.colors.shadowPop};
  width: 560px;
  max-width: calc(100vw - 24px);
  max-height: 85vh;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
`;

const Header = styled.div`
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 14px 18px;
  border-bottom: 1px solid ${({ theme }) => theme.colors.border};
`;

const Title = styled.div`
  flex: 1; min-width: 0; overflow-wrap: anywhere;
  font-size: 17px;
  font-family: ${({ theme }) => theme.fonts.body};
  font-weight: 600;
  color: ${({ theme }) => theme.colors.text};
`;

const ModelName = styled.span`
  color: ${({ theme }) => theme.colors.accentText};
  font-weight: 500;
`;

const CloseBtn = styled.button`
  flex-shrink: 0;
  all: unset;
  cursor: pointer;
  color: ${({ theme }) => theme.colors.subtleText};
  &:hover { color: ${({ theme }) => theme.colors.text}; }
`;

const Body = styled.div`
  overflow-y: auto;
  min-height: 0;
  padding: 16px 18px;
  display: flex;
  flex-direction: column;
  gap: 20px;
`;

const Section = styled.div`
  display: flex;
  flex-direction: column;
  gap: 8px;
`;

const SectionLabel = styled.div`
  font-size: ${({ theme }) => theme.fontSizes.xs};
  font-family: ${({ theme }) => theme.fonts.body};
  font-weight: 600;
  color: ${({ theme }) => theme.colors.textSecondary};
  text-transform: uppercase;
  letter-spacing: 0.5px;
`;

const SliderRow = styled.div`
  display: flex;
  align-items: center;
  gap: 12px;
`;

/**
 * Pill row used to toggle per-placement node exclusions. Each pill is the
 * click target the user asked for — single click flips inclusion. Excluded
 * pills lose their fill and gain a strikethrough so the state reads at a
 * glance without a separate legend.
 */
const NodePillRow = styled.div`
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
`;

const NodePill = styled.button<{ $excluded: boolean; $ineligible?: boolean }>`
  all: unset;
  cursor: ${({ $ineligible }) => ($ineligible ? 'not-allowed' : 'pointer')};
  padding: 4px 10px;
  border-radius: 999px;
  font-family: ${({ theme }) => theme.fonts.body};
  font-size: ${({ theme }) => theme.fontSizes.xs};
  opacity: ${({ $ineligible }) => ($ineligible ? 0.4 : 1)};
  border: 1px solid
    ${({ $excluded, theme }) => ($excluded ? theme.colors.borderLight : theme.colors.border)};
  background: ${({ $excluded, $ineligible, theme }) =>
    $ineligible ? theme.colors.surfaceSunken : $excluded ? 'transparent' : theme.colors.goldBg};
  color: ${({ $excluded, theme }) =>
    $excluded ? theme.colors.textMuted : theme.colors.text};
  text-decoration: ${({ $excluded }) => ($excluded ? 'line-through' : 'none')};
  transition: background 0.15s, color 0.15s, border-color 0.15s;

  ${({ $ineligible, $excluded }) => !$ineligible && css`
    &:hover {
      background: ${({ theme }) => ($excluded ? theme.colors.surfaceHover : theme.colors.goldBg)};
      color: ${({ theme }) => theme.colors.text};
    }
  `}

  &:focus-visible {
    outline: 2px solid ${({ theme }) => theme.colors.goldDim};
    outline-offset: 2px;
  }
`;

const NodePillHint = styled.div`
  font-family: ${({ theme }) => theme.fonts.body};
  font-size: ${({ theme }) => theme.fontSizes.xs};
  color: ${({ theme }) => theme.colors.subtleText};
`;

const Slider = styled.input`
  flex: 1;
  accent-color: ${({ theme }) => theme.colors.accentText};
`;

const SliderValue = styled.span`
  font-size: ${({ theme }) => theme.fontSizes.sm};
  font-family: ${({ theme }) => theme.fonts.mono};
  color: ${({ theme }) => theme.colors.accentText};
  min-width: 60px;
  text-align: right;
`;

const OptionRow = styled.div`
  display: flex;
  gap: 12px;
`;

const OptionBtn = styled.button<{ $selected: boolean; $disabled: boolean }>`
  all: unset;
  cursor: ${({ $disabled }) => $disabled ? 'not-allowed' : 'pointer'};
  flex: 1;
  padding: 10px 14px;
  border-radius: ${({ theme }) => theme.radii.md};
  border: 1px solid ${({ $selected, $disabled, theme }) =>
    $disabled ? theme.colors.borderLight : $selected ? theme.colors.goldDim : theme.colors.border};
  background: ${({ $selected, $disabled, theme}) => $disabled ? theme.colors.surfaceSunken : $selected ? theme.colors.goldBg : theme.colors.surface};
  opacity: ${({ $disabled }) => $disabled ? 0.5 : 1};
  transition: all 0.15s;
  text-align: center;

  ${({ $disabled }) => !$disabled && css`
    &:hover {
      border-color: ${({ theme }) => theme.colors.goldDim};
    }
  `}
`;

const OptionLabel = styled.div<{ $selected: boolean }>`
  font-size: ${({ theme }) => theme.fontSizes.sm};
  font-family: ${({ theme }) => theme.fonts.body};
  font-weight: 500;
  color: ${({ $selected, theme }) => $selected ? theme.colors.gold : theme.colors.text};
`;

const OptionSub = styled.div`
  font-size: ${({ theme }) => theme.fontSizes.xs};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.subtleText};
  margin-top: 2px;
`;

const Callout = styled.div`
  display: flex;
  align-items: flex-start;
  gap: 6px;
  padding: 8px 10px;
  border-radius: ${({ theme }) => theme.radii.sm};
  background: ${({ theme }) => theme.colors.warningBg};
  border: 1px solid ${({ theme }) => theme.colors.borderLive};
  font-size: ${({ theme }) => theme.fontSizes.xs};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.warningText};
`;

/** Smallest context window the server accepts for a placement. */
const MIN_CONTEXT_TOKENS = 256;

/** Group a token count for display, e.g. 32768 -> "32,768". */
function formatTokens(tokens: number): string {
  return tokens.toLocaleString();
}

/** Human-readable size for a reserved KV estimate. */
function formatBytes(bytes: number): string {
  const gib = bytes / 1024 ** 3;
  if (gib >= 1) return `${gib.toFixed(1)} GiB`;
  return `${Math.max(1, Math.round(bytes / 1024 ** 2))} MiB`;
}

const ContextRow = styled.div`
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
`;

const ContextInput = styled.input`
  width: 120px;
  padding: 6px 8px;
  border-radius: 6px;
  border: 1px solid ${({ theme }) => theme.colors.border};
  background: ${({ theme }) => theme.colors.surface};
  color: ${({ theme }) => theme.colors.text};
  font: inherit;
  &[aria-invalid='true'] {
    border-color: ${({ theme }) => theme.colors.error};
  }
`;

const ContextMeta = styled.span`
  color: ${({ theme }) => theme.colors.textSecondary};
  font-size: 12px;
`;

const ContextReset = styled.button`
  background: none;
  border: none;
  padding: 0;
  color: ${({ theme }) => theme.colors.accentText};
  font: inherit;
  font-size: 12px;
  cursor: pointer;
`;

const ErrorCallout = styled.div`
  display: flex;
  align-items: flex-start;
  gap: 8px;
  padding: 10px 12px;
  border-radius: ${({ theme }) => theme.radii.md};
  background: ${({ theme }) => theme.colors.errorBg};
  border: 1px solid ${({ theme }) => theme.colors.borderDanger};
  font-size: ${({ theme }) => theme.fontSizes.sm};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.errorText};
`;

const Footer = styled.div`
  flex-shrink: 0;
  display: flex;
  justify-content: flex-end;
  padding: 12px 18px;
  border-top: 1px solid ${({ theme }) => theme.colors.border};
`;

const LaunchBtn = styled(Button)`
  gap: 6px;
`;

const Loading = styled.div`
  padding: 40px;
  text-align: center;
  font-size: ${({ theme }) => theme.fontSizes.sm};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.subtleText};
`;

const CardWrapper = styled.div`
  pointer-events: none;
`;

/* ── Component ────────────────────────────────────────── */

/** Review placements in a keyboard-contained modal without launching on entry. */
export function PlacementManager({ modelId, modelSizeMb, topology, open, onClose, onLaunch, onBack, isEmbedding }: PlacementManagerProps) {
  const { t } = useSkulkTranslation();
  const modalRef = useRef<HTMLDivElement>(null);
  useModalFocus(open, modalRef, onClose);
  const [previews, setPreviews] = useState<PlacementPreview[]>([]);
  const [engine, setEngine] = useState('');
  const [requireEngine, setRequireEngine] = useState(false);
  const [choices, setChoices] = useState<string[]>([]);
  const [savedOrder, setSavedOrder] = useState<string[]>([]);
  const [saving, setSaving] = useState(false);
  const [saveFailed, setSaveFailed] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const [loading, setLoading] = useState(false);
  const [minNodes, setMinNodes] = useState(1);
  const [sharding, setSharding] = useState<'Pipeline' | 'Tensor'>('Pipeline');
  const [instanceMeta, setInstanceMeta] = useState<'MlxRing' | 'MlxJaccl'>('MlxRing');
  // Per-placement node exclusions. Local state — never persisted; reset every
  // time the modal opens. Click a node pill to toggle. The set is sent along
  // with the PlaceInstance command so the master's planner treats those
  // nodes as if they were absent for *this* placement only.
  const [excludedNodes, setExcludedNodes] = useState<Set<string>>(new Set());
  // Context window typed by the operator, as text so a cleared field stays
  // cleared while they type; null keeps the fleet default. Engines that
  // reserve their window at load commit this memory up front.
  const [contextText, setContextText] = useState<string | null>(null);

  // The cluster preview, slider, and combo evaluation all run against the
  // *effective* topology — the original minus excluded nodes. The master
  // planner does the same filter when it picks ranks, so what the operator
  // sees in this modal matches what will actually be placed.
  const effectiveNodes = useMemo(() => {
    const all = topology?.nodes ?? {};
    if (excludedNodes.size === 0) return all;
    const filtered: typeof all = {};
    for (const [nodeId, info] of Object.entries(all)) {
      if (!excludedNodes.has(nodeId)) filtered[nodeId] = info;
    }
    return filtered;
  }, [topology?.nodes, excludedNodes]);

  const totalNodes = Object.keys(effectiveNodes).length;

  // Per-node placement eligibility. Once previews are loaded, the planner is
  // the source of truth: a node is eligible when it appears in ANY returned
  // preview (ranked pick or per-host alternative, #557) - this is exactly the
  // case the old chip-family heuristic mispredicted (a CUDA node serving GGUF
  // rendered as "can't run this model" while the planner placed on it).
  // Nodes the operator has excluded stay eligible so their pill remains
  // clickable to re-include (an excluded node cannot appear in previews).
  // Until previews arrive, fall back to the chip-family heuristic: MLX
  // (safetensors) on Apple Silicon, GGUF on AMD/Strix.
  const isGguf = /gguf/i.test(modelId);
  const previewHosts = useMemo(() => {
    const hosts = new Set<string>();
    for (const p of previews) {
      if (!p.instance || p.error) continue;
      for (const host of extractHosts(p)) hosts.add(host);
    }
    return hosts;
  }, [previews]);
  // Once the previews response has arrived (even if it contains only error
  // entries), the planner is authoritative: a node is eligible iff it appears
  // in some successful preview. Only before the first response do we fall back
  // to the chip-family heuristic (#557).
  const previewsLoaded = previews.length > 0;
  const nodeEligibility = useMemo(() => {
    const map: Record<string, boolean> = {};
    for (const [nodeId, info] of Object.entries(topology?.nodes ?? {})) {
      // An excluded node stays eligible so its pill remains clickable to
      // re-include it (an excluded node never appears in previews).
      if (excludedNodes.has(nodeId)) {
        map[nodeId] = true;
        continue;
      }
      if (previewsLoaded) {
        // Planner truth: eligible only if a successful preview placed here.
        // If the response was all errors, nothing (bar excluded pills) is
        // eligible, which is correct - the planner said nothing places.
        map[nodeId] = previewHosts.has(nodeId);
        continue;
      }
      const detectedModel = detectDeviceModel(
        info.system_info?.model_id,
        info.system_info?.chip,
        info.system_info?.accelerator_vendor,
        info.os_version,
      );
      const isGgufHost =
        detectedModel === 'amd-strix' ||
        detectedModel === 'nvidia-gpu' ||
        detectedModel === 'windows-pc';
      map[nodeId] = isGguf ? isGgufHost : !isGgufHost;
    }
    return map;
  }, [topology?.nodes, isGguf, previewsLoaded, previewHosts, excludedNodes]);
  const eligibleNodeIds = useMemo(
    () => Object.keys(nodeEligibility).filter((id) => nodeEligibility[id]),
    [nodeEligibility],
  );
  // Node selection (exclusion pills + count slider) is only meaningful when more
  // than one node can actually host this model; with a single eligible target
  // there is nothing to choose, so the whole selector is hidden.
  const showNodeSelector = eligibleNodeIds.length > 1 || excludedNodes.size > 0;
  const effectiveEligibleCount = eligibleNodeIds.filter((id) => !excludedNodes.has(id)).length;
  const nodeSliderMax = Math.max(effectiveEligibleCount, 1);

  // Fetch previews when modal opens
  useEffect(() => {
    if (!open) return;
    // Modal-open transition: reset transient choices. The fetch lives in its
    // own effect below so it can also react to exclusion-pill clicks without
    // re-clobbering minNodes / sharding etc.
    setMinNodes(1);
    setSharding('Pipeline');
    setInstanceMeta('MlxRing');
    setExcludedNodes(new Set());
    setContextText(null);
    setEngine('');
    setRequireEngine(false);
    setChoices([]);
    setSavedOrder([]);
    setSaveFailed(false);
  }, [open, modelId]);

  // Re-fetch previews whenever the modal opens for a model, the model
  // changes, or the operator's exclusion set changes. Sending `excluded_node_ids`
  // makes the backend planner produce previews against the topology subset
  // the operator actually wants — so the cluster preview's chosen nodes and
  // memory deltas update on every pill click instead of going stale.
  useEffect(() => {
    if (!open) return;
    setLoading(true);
    setPreviews([]);

    const controller = new AbortController();
    (async () => {
      try {
        const params = new URLSearchParams({ model_id: modelId });
        for (const nodeId of excludedNodes) {
          params.append('excluded_node_ids', nodeId);
        }
        if (engine) params.append('engine_order', engine);
        if (engine && requireEngine) params.set('required_engine', engine);
        const res = await fetch(`/instance/previews?${params.toString()}`, {
          signal: controller.signal,
        });
        if (res.ok && !controller.signal.aborted) {
          const data = await res.json();
          if (controller.signal.aborted) return;
          setChoices(data.candidate_engines ?? []);
          setSavedOrder(data.saved_engine_order ?? []);
          setPreviews(data.previews ?? data ?? []);
        }
      } catch {
        if (controller.signal.aborted) return;
      }
      finally { if (!controller.signal.aborted) setLoading(false); }
    })();
    return () => controller.abort();
  }, [open, modelId, excludedNodes, engine, requireEngine, refresh]);

  // A separate, explicit action. Closing or launching never changes cluster defaults.
  const savePreference = async (clear: boolean) => {
    setSaving(true);
    setSaveFailed(false);
    try {
      const endpoint = '/models/engine-order';
      const response = clear
        ? await fetch(endpoint + '?' + new URLSearchParams({ model_id: modelId }), { method: 'DELETE' })
        : await fetch(endpoint, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ modelId, engineOrder: [engine] }),
          });
      if (!response.ok) setSaveFailed(true);
    } catch {
      setSaveFailed(true);
    } finally {
      setSaving(false);
      setRefresh(n => n + 1);
    }
  };

  // Group previews by node count
  const optionsByNodeCount = useMemo(() => {
    const map: Record<number, NodeCountOptions> = {};
    const empty: ComboStatus = {
      available: false,
      error: t('placement.noPreviewAvailable', 'No preview available'),
    };

    for (let n = 1; n <= totalNodes; n++) {
      map[n] = { pipeline_ring: { ...empty }, pipeline_jaccl: { ...empty }, tensor_ring: { ...empty }, tensor_jaccl: { ...empty } };
    }

    for (const p of previews) {
      const key = comboKey(p.sharding, p.instance_meta);

      if (p.alternative) {
        // A losing-but-valid host: it feeds node eligibility (the pills) but
        // must never clobber the ranked pick's option slot (#557).
        continue;
      }
      if (p.instance && !p.error) {
        // Successful placement — map to the actual node count
        const count = extractNodeCount(p);
        if (map[count]) {
          map[count][key] = { available: true, preview: p };
        }
      } else if (p.error) {
        // Error preview — no instance, so apply error to all node counts
        // that don't already have a successful placement for this combo
        for (let n = 1; n <= totalNodes; n++) {
          if (map[n] && !map[n][key].available) {
            map[n][key] = { available: false, error: p.error };
          }
        }
      }
    }

    return map;
  }, [previews, totalNodes, t]);

  // Default to first valid node count + combo after previews load
  const defaultsSet = useRef(false);
  useEffect(() => {
    if (defaultsSet.current || Object.keys(optionsByNodeCount).length === 0) return;
    const combos: (keyof NodeCountOptions)[] = ['pipeline_ring', 'tensor_ring', 'pipeline_jaccl', 'tensor_jaccl'];
    for (let n = 1; n <= totalNodes; n++) {
      const opts = optionsByNodeCount[n];
      if (!opts) continue;
      for (const k of combos) {
        if (opts[k]?.available) {
          setMinNodes(n);
          setSharding(k.startsWith('tensor') ? 'Tensor' : 'Pipeline');
          setInstanceMeta(k.endsWith('jaccl') ? 'MlxJaccl' : 'MlxRing');
          defaultsSet.current = true;
          return;
        }
      }
    }
  }, [optionsByNodeCount, totalNodes]);

  // Reset defaults flag when modal reopens
  useEffect(() => {
    if (open) defaultsSet.current = false;
  }, [open]);

  const currentOptions = optionsByNodeCount[minNodes];
  const currentKey = comboKey(sharding, instanceMeta);
  const currentCombo = currentOptions?.[currentKey];
  const currentPreview = currentCombo?.available ? currentCombo.preview ?? null : null;
  const trustRequirement = previews.find((preview) => preview.trust_requirement)?.trust_requirement ?? null;

  // Auto-select first available combo when node count changes
  useEffect(() => {
    if (!currentOptions) return;
    if (currentOptions[currentKey]?.available) return;

    const priorities: (keyof NodeCountOptions)[] = ['pipeline_ring', 'tensor_ring', 'pipeline_jaccl', 'tensor_jaccl'];
    for (const k of priorities) {
      if (currentOptions[k]?.available) {
        setSharding(k.startsWith('tensor') ? 'Tensor' : 'Pipeline');
        setInstanceMeta(k.endsWith('jaccl') ? 'MlxJaccl' : 'MlxRing');
        return;
      }
    }
  }, [minNodes, currentOptions, currentKey]);

  const contextMax = currentPreview?.max_context_tokens ?? null;
  const contextDefault = currentPreview?.default_context_tokens ?? contextMax;
  const parsedContext = contextText === null ? null : Number.parseInt(contextText, 10);
  const contextTokens = parsedContext !== null && Number.isFinite(parsedContext) ? parsedContext : null;
  const contextChoice = contextText === null ? contextDefault : contextTokens;
  const contextInvalid =
    contextText !== null
    && (contextTokens === null
      || contextTokens < MIN_CONTEXT_TOKENS
      || (contextMax !== null && contextTokens > contextMax));

  const handleLaunch = useCallback(() => {
    const excludedNodesArr = [...excludedNodes];
    const selection = engine ? {
      engineOrder: [engine],
      ...(requireEngine ? { requiredEngine: engine } : {}),
    } : {};
    if (isEmbedding) {
      onLaunch({ modelId, sharding: 'Pipeline', instanceMeta: 'MlxRing', minNodes: 1, excludedNodes: excludedNodesArr, ...selection });
    } else {
      onLaunch({
        modelId,
        sharding,
        instanceMeta,
        minNodes,
        excludedNodes: excludedNodesArr,
        ...selection,
        ...(contextTokens !== null ? { contextTokens } : {}),
      });
    }
    onClose();
  }, [modelId, sharding, instanceMeta, minNodes, excludedNodes, contextTokens, engine, requireEngine, isEmbedding, onLaunch, onClose]);

  const toggleNodeExclusion = useCallback((nodeId: string) => {
    setExcludedNodes((prev) => {
      const next = new Set(prev);
      if (next.has(nodeId)) next.delete(nodeId);
      else next.add(nodeId);
      return next;
    });
  }, []);

  // Clamp the slider when an exclusion drops the eligible node count below its
  // current value — otherwise the operator can leave the modal pointed at a
  // node count that exceeds what's actually available, and previewing for that
  // count quietly stops working.
  useEffect(() => {
    if (minNodes > nodeSliderMax) {
      setMinNodes(nodeSliderMax);
    }
  }, [nodeSliderMax, minNodes]);

  if (!open) return null;

  const embeddingComboAvailable = isEmbedding
    ? (optionsByNodeCount[1]?.pipeline_ring?.available ?? false)
    : false;
  const planned = (isEmbedding ? optionsByNodeCount[1]?.pipeline_ring.preview : currentPreview)?.resolved_backends ?? [];
  const fallback = engine && planned.some(tag => tag.split('-')[0] !== engine);
  const canLaunch = isEmbedding ? embeddingComboAvailable : ((currentCombo?.available ?? false) && !contextInvalid);
  const pipelineRing = currentOptions?.pipeline_ring;
  const pipelineJaccl = currentOptions?.pipeline_jaccl;
  const tensorRing = currentOptions?.tensor_ring;
  const tensorJaccl = currentOptions?.tensor_jaccl;

  const noComboAvailable = currentOptions
    && !pipelineRing?.available && !pipelineJaccl?.available
    && !tensorRing?.available && !tensorJaccl?.available;

  // Check if ANY node count has a valid placement at all
  const anyPlacementPossible = Object.values(optionsByNodeCount).some((opts) =>
    opts.pipeline_ring.available || opts.pipeline_jaccl.available
    || opts.tensor_ring.available || opts.tensor_jaccl.available,
  );

  // Find the most relevant error to show when nothing works
  const placementError = noComboAvailable
    ? (pipelineRing?.error ?? tensorRing?.error ?? pipelineJaccl?.error ?? tensorJaccl?.error
      ?? t('placement.error.noValidPlacement', 'No valid placement found'))
    : null;

  const shardingError = !noComboAvailable && sharding === 'Tensor'
    ? tensorRing?.error ?? tensorJaccl?.error
    : !noComboAvailable ? (pipelineRing?.error ?? pipelineJaccl?.error) : undefined;
  const networkError = !noComboAvailable && instanceMeta === 'MlxJaccl'
    ? (sharding === 'Pipeline' ? pipelineJaccl?.error : tensorJaccl?.error)
    : undefined;

  return (
    <Overlay onClick={onClose}>
      <Modal ref={modalRef} tabIndex={-1} role="dialog" aria-modal="true" aria-label={t('placement.dialog', 'Placement options')} onClick={(e) => e.stopPropagation()}>
        <Header>
          {onBack && <Button variant="ghost" size="sm" icon onClick={onBack} aria-label={t('placement.backToDiscovery', 'Back to Find Models')}><FiArrowLeft aria-hidden /></Button>}
          <Title>{t('placement.title', 'Place')} <ModelName>{modelLabel(modelId)}</ModelName></Title>
          <CloseBtn onClick={onClose} aria-label={t('placement.close', 'Close placement manager')}><FiX size={18} /></CloseBtn>
        </Header>

        <Body>
          {(choices.length > 0 || savedOrder.length > 0 || engine) && (
            <Section>
              <SectionLabel as="label" htmlFor="placement-engine">{t('placement.engine', 'Engine')}</SectionLabel>
              <ContextRow>
                <ContextInput as="select" id="placement-engine" style={{ width: 'auto', maxWidth: '100%' }}
                  value={engine} disabled={saving}
                  onChange={event => {
                    setEngine(event.target.value);
                    if (!event.target.value) setRequireEngine(false);
                  }}>
                  <option value="">{t('placement.automatic', 'Automatic')}</option>
                  {[...new Set([...choices, ...(engine ? [engine] : [])])].map(tag => (
                    <option key={tag} value={tag}>{backendLabel(tag)}</option>
                  ))}
                </ContextInput>
                {engine && <ContextMeta as="label" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <input type="checkbox" checked={requireEngine}
                    onChange={event => setRequireEngine(event.target.checked)} />
                  {t('placement.requireEngine', 'Require this engine')}
                </ContextMeta>}
              </ContextRow>
              <ContextMeta role="status">
                {!loading && planned.length > 0 && <>
                  {t('placement.planned', 'Planned engine')} · {planned.map(backendLabel).join(', ')}
                  {fallback && !requireEngine && <> · {t('placement.fallback', 'Preferred engine unavailable')}</>}
                </>}
              </ContextMeta>
              {engine && <ContextMeta>{requireEngine
                ? t('placement.strict', 'This launch will fail if the engine cannot serve the model.')
                : t('placement.prefer', 'Skulk can fall back to another engine for this launch.')}</ContextMeta>}
              <ContextRow>
                {savedOrder.length > 0 && <>
                  <ContextMeta>{t('placement.saved', 'Cluster preference')} · {savedOrder.map(backendLabel).join(' → ')}</ContextMeta>
                  <ContextReset disabled={loading || saving} onClick={() => savePreference(true)}>
                    {t('placement.clearOrder', 'Clear preference')}
                  </ContextReset>
                </>}
                {engine && !requireEngine && savedOrder[0] !== engine && (
                  <ContextReset disabled={loading || saving} onClick={() => savePreference(false)}>
                    {savedOrder.length ? t('placement.replaceOrder', 'Replace cluster preference for this model')
                      : t('placement.saveOrder', 'Save as cluster preference for this model')}
                  </ContextReset>
                )}
              </ContextRow>
              {saveFailed && <ContextMeta role="alert">{t('placement.saveError', 'Could not confirm the preference. Check the cluster order before retrying.')}</ContextMeta>}
            </Section>
          )}
          {!loading && trustRequirement && (
            <ErrorCallout>
              <FiInfo size={16} style={{ flexShrink: 0, marginTop: 1 }} />
              {trustRequirement}
            </ErrorCallout>
          )}
          {loading ? (
            <Loading>{t('placement.loading', 'Analyzing placement options...')}</Loading>
          ) : isEmbedding ? (
            /* ── Simplified embedding placement ─────────────── */
            <>
              <Section>
                <SectionLabel>{t('placement.clusterPreview', 'Cluster Preview')}</SectionLabel>
                <CardWrapper>
                  <ModelCard
                    model={{ id: modelId, name: modelLabel(modelId), storage_size_megabytes: modelSizeMb }}
                    nodes={topology?.nodes ?? {}}
                    sharding="Pipeline"
                    runtime="MlxRing"
                    apiPreview={currentPreview}
                    hideActions
                    excludedNodeIds={excludedNodes}
                  />
                </CardWrapper>
              </Section>

              {!anyPlacementPossible && placementError && (
                <ErrorCallout>
                  <FiInfo size={16} style={{ flexShrink: 0, marginTop: 1 }} />
                  {placementError}
                </ErrorCallout>
              )}

              {anyPlacementPossible && (
                <Callout>
                  <FiInfo size={14} style={{ flexShrink: 0, marginTop: 1 }} />
                  {t(
                    'placement.embeddingCallout',
                    'Embedding models run on a single node. The cluster will automatically select the best node.',
                  )}
                </Callout>
              )}
            </>
          ) : (
            <>
              {/* Cluster visualization via ModelCard */}
              <Section>
                <SectionLabel>{t('placement.clusterPreview', 'Cluster Preview')}</SectionLabel>
                <CardWrapper>
                  <ModelCard
                    model={{ id: modelId, name: modelLabel(modelId), storage_size_megabytes: modelSizeMb }}
                    nodes={topology?.nodes ?? {}}
                    sharding={sharding}
                    runtime={instanceMeta}
                    apiPreview={currentPreview}
                    hideActions
                    excludedNodeIds={excludedNodes}
                  />
                </CardWrapper>
              </Section>

              {/* Per-placement node exclusion — click a pill to exclude that
                  node from this placement only. Already-running instances on
                  the node are unaffected. Only shown when more than one node can
                  host this model; ineligible nodes (wrong engine/hardware) are
                  rendered disabled so the operator can't steer to a dead end. */}
              {showNodeSelector && (
                <Section>
                  <SectionLabel>{t('placement.availableNodes', 'Available Nodes')}</SectionLabel>
                  <NodePillRow>
                    {Object.entries(topology?.nodes ?? {})
                      .map(([nodeId, info]) => ({
                        nodeId,
                        label: info.friendly_name?.trim() || nodeId.slice(0, 8),
                      }))
                      .sort((a, b) =>
                        a.label.localeCompare(b.label, undefined, { sensitivity: 'base' }),
                      )
                      .map(({ nodeId, label }) => {
                        const eligible = nodeEligibility[nodeId];
                        const isExcluded = eligible && excludedNodes.has(nodeId);
                        return (
                          <NodePill
                            key={nodeId}
                            type="button"
                            $excluded={isExcluded}
                            $ineligible={!eligible}
                            disabled={!eligible}
                            onClick={() => { if (eligible) toggleNodeExclusion(nodeId); }}
                            aria-pressed={eligible ? !isExcluded : undefined}
                            aria-disabled={!eligible}
                            title={!eligible
                              ? t('placement.ineligibleNodeTitle', "This node can't run this model")
                              : isExcluded
                                ? t('placement.includeNodeTitle', 'Click to include this node')
                                : t('placement.excludeNodeTitle', 'Click to exclude this node from this placement')}
                          >
                            {label}
                          </NodePill>
                        );
                      })}
                  </NodePillRow>
                  <NodePillHint>
                    {t(
                      'placement.nodeExclusionHint',
                      'Click a node to exclude it from this placement. Excluded nodes are skipped only for this launch - already-running instances on them are unaffected.',
                    )}
                  </NodePillHint>
                </Section>
              )}

              {!isEmbedding && !engine && <InferenceAssessmentPanel key={modelId} modelId={modelId} contextTokens={contextChoice} excludedNodeIds={[...excludedNodes]} />}

              {/* Context window: the window the engine serves. Engines that
                  reserve it at load commit its memory whether or not requests
                  use it, so the default is modest and the maximum is shown. */}
              {!isEmbedding && currentPreview && contextMax !== null && (
                <Section>
                  <SectionLabel>{t('placement.contextWindow', 'Context window')}</SectionLabel>
                  <ContextRow>
                    <ContextInput
                      type="number"
                      min={MIN_CONTEXT_TOKENS}
                      max={contextMax}
                      step={1024}
                      aria-label={t('placement.contextWindow', 'Context window')}
                      aria-invalid={contextInvalid}
                      value={contextText ?? String(contextDefault ?? '')}
                      onChange={(e) => setContextText(e.target.value)}
                    />
                    <ContextMeta>
                      {t('placement.contextTokensOf', 'tokens, up to {max}', { max: formatTokens(contextMax) })}
                    </ContextMeta>
                    {contextText !== null && (
                      <ContextReset type="button" onClick={() => setContextText(null)}>
                        {t('placement.contextUseDefault', 'Use default ({tokens})', { tokens: formatTokens(contextDefault ?? contextMax) })}
                      </ContextReset>
                    )}
                  </ContextRow>
                  <NodePillHint>
                    {currentPreview.reserves_context_at_load
                      ? currentPreview.kv_bytes_per_token && contextChoice
                        ? t(
                          'placement.contextReservedHint',
                          'This engine reserves the whole window when the model loads: about {size} of memory for {tokens} tokens.',
                          { size: formatBytes(currentPreview.kv_bytes_per_token * contextChoice), tokens: formatTokens(contextChoice) },
                        )
                        : t(
                          'placement.contextReservedNoSizeHint',
                          'This engine reserves the whole window when the model loads.',
                        )
                      : t(
                        'placement.contextLazyHint',
                        'This engine grows its cache per request; the window is a ceiling, not a reservation.',
                      )}
                  </NodePillHint>
                  {contextInvalid && (
                    <Callout>
                      <FiInfo size={14} style={{ flexShrink: 0, marginTop: 1 }} />
                      {t('placement.contextOutOfRange', 'Choose between {min} and {max} tokens for this placement.', {
                        min: formatTokens(MIN_CONTEXT_TOKENS),
                        max: formatTokens(contextMax),
                      })}
                    </Callout>
                  )}
                </Section>
              )}

              {/* Placement error — shown when nothing works at any node count */}
              {!anyPlacementPossible && placementError && (
                <ErrorCallout>
                  <FiInfo size={16} style={{ flexShrink: 0, marginTop: 1 }} />
                  {placementError}
                </ErrorCallout>
              )}

              {/* Node count slider: only when placement is possible and more
                  than one node can host the model. */}
              {anyPlacementPossible && showNodeSelector && (
                <Section>
                  <SectionLabel>{t('placement.nodes', 'Nodes')}</SectionLabel>
                  <SliderRow>
                    <Slider
                      type="range"
                      min={1}
                      max={nodeSliderMax}
                      value={minNodes}
                      onChange={(e) => setMinNodes(Number(e.target.value))}
                    />
                    <SliderValue>{t('placement.nodeCount', '{selected} of {total}', { selected: minNodes, total: effectiveEligibleCount })}</SliderValue>
                  </SliderRow>
                </Section>
              )}

              {/* Per-node-count error */}
              {anyPlacementPossible && noComboAvailable && placementError && (
                <ErrorCallout>
                  <FiInfo size={16} style={{ flexShrink: 0, marginTop: 1 }} />
                  {placementError}
                </ErrorCallout>
              )}

              {anyPlacementPossible && (
                <>
                  {/* Sharding */}
                  <Section>
                    <SectionLabel>{t('placement.sharding', 'Sharding')}</SectionLabel>
                    <OptionRow>
                      <OptionBtn
                        $selected={sharding === 'Pipeline'}
                        $disabled={!pipelineRing?.available && !pipelineJaccl?.available}
                        onClick={() => {
                          if (pipelineRing?.available || pipelineJaccl?.available) setSharding('Pipeline');
                        }}
                      >
                        <OptionLabel $selected={sharding === 'Pipeline'}>{t('common.pipeline', 'Pipeline')}</OptionLabel>
                        <OptionSub>{t('placement.pipelineDescription', 'Layers split across nodes')}</OptionSub>
                      </OptionBtn>
                      <OptionBtn
                        $selected={sharding === 'Tensor'}
                        $disabled={!tensorRing?.available && !tensorJaccl?.available}
                        onClick={() => {
                          if (tensorRing?.available || tensorJaccl?.available) setSharding('Tensor');
                        }}
                      >
                        <OptionLabel $selected={sharding === 'Tensor'}>{t('common.tensor', 'Tensor')}</OptionLabel>
                        <OptionSub>{t('placement.tensorDescription', 'Weights split across nodes')}</OptionSub>
                      </OptionBtn>
                    </OptionRow>
                    {shardingError && !canLaunch && (
                      <Callout><FiInfo size={14} style={{ flexShrink: 0, marginTop: 1 }} /> {shardingError}</Callout>
                    )}
                  </Section>

                  {/* Networking: MLX Ring / Jaccl are MLX transports, so the
                      choice only applies to the MLX engine. GGUF models run on
                      the single-node llama.cpp / served engines, which have no
                      MLX transport to pick, so the section is hidden for them. */}
                  {(planned.length ? planned.some(tag => tag.split('-')[0] === 'mlx') : !isGguf) && (
                  <Section>
                    <SectionLabel>{t('placement.networking', 'Networking')}</SectionLabel>
                    <OptionRow>
                      <OptionBtn
                        $selected={instanceMeta === 'MlxRing'}
                        $disabled={!(sharding === 'Pipeline' ? pipelineRing : tensorRing)?.available}
                        onClick={() => {
                          const combo = sharding === 'Pipeline' ? pipelineRing : tensorRing;
                          if (combo?.available) setInstanceMeta('MlxRing');
                        }}
                      >
                        <OptionLabel $selected={instanceMeta === 'MlxRing'}>{t('placement.mlxRing', 'MLX Ring')}</OptionLabel>
                        <OptionSub>{t('placement.mlxRingDescription', 'Works over any network')}</OptionSub>
                      </OptionBtn>
                      <OptionBtn
                        $selected={instanceMeta === 'MlxJaccl'}
                        $disabled={!(sharding === 'Pipeline' ? pipelineJaccl : tensorJaccl)?.available}
                        onClick={() => {
                          const combo = sharding === 'Pipeline' ? pipelineJaccl : tensorJaccl;
                          if (combo?.available) setInstanceMeta('MlxJaccl');
                        }}
                      >
                        <OptionLabel $selected={instanceMeta === 'MlxJaccl'}>{t('placement.mlxJaccl', 'MLX Jaccl')}</OptionLabel>
                        <OptionSub>{t('placement.mlxJacclDescription', 'RDMA / Thunderbolt 5')}</OptionSub>
                      </OptionBtn>
                    </OptionRow>
                    {networkError && (
                      <Callout><FiInfo size={14} style={{ flexShrink: 0, marginTop: 1 }} /> {networkError}</Callout>
                    )}
                  </Section>
                  )}
                </>
              )}
            </>
          )}
        </Body>

        {anyPlacementPossible && (
          <Footer>
            <LaunchBtn
              variant="primary"
              size="md"
              disabled={!canLaunch || loading || saving || (requireEngine && (!planned.length || Boolean(fallback)))}
              onClick={handleLaunch}
            >
              <MdPlayArrow size={18} /> {t('placement.launchModel', 'Launch Model')}
            </LaunchBtn>
          </Footer>
        )}
      </Modal>
    </Overlay>
  );
}
