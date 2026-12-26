import { useMemo } from 'react';
import styled, { css, keyframes, useTheme } from 'styled-components';
import { MOBILE_BREAKPOINT_PX } from '../../hooks/useMediaQuery';
import type { Theme } from '../../theme';
import { FiTrash2, FiExternalLink, FiRefreshCw } from 'react-icons/fi';
import { MdPlayArrow, MdClose, MdTune, MdAutoFixHigh, MdExtension } from 'react-icons/md';
import { BsChatDotsFill } from 'react-icons/bs';
import { formatBytes } from '../../utils/format';
import { Button } from '../common/Button';
import { InfoTooltip } from '../common/InfoTooltip';
import { buildTagColors, CapabilityTagBadge } from '../common/capabilityTags';
import { ClusterCard, type ClusterCardProps } from '../cluster/ClusterCard';
import { useSkulkTranslation, type SkulkTranslate } from '../../i18n/tolgee';
import { modelSupportsTextChat } from '../../types/models';

/* ================================================================
   Types
   ================================================================ */

export interface StoreRegistryEntry {
  model_id: string;
  total_bytes: number;
  files: string[];
  downloaded_at: string;
  installed_card?: {
    installed_identity: string;
    verification: 'registry_verified' | 'local_legacy' | 'custom' | 'unresolved';
    artifact_role: 'base' | 'vision_weights' | 'mtp_sidecar' | 'assistant' | 'served_draft' | 'vllm_draft';
    owner_model_id?: string | null;
    owner_card_id?: string | null;
  } | null;
  cached_on_nodes?: Array<{
    node_id: string;
    complete: boolean;
    installed_identity: string;
    bytes: number;
    last_use_epoch_seconds: number;
    in_use: boolean;
  }>;
  update_available?: boolean;
  installed_not_current?: boolean;
  /** The signed card the registry currently publishes for this alias, when one exists. */
  current_registry_identity?: string | null;
  reconciliation_state?: string;
  advisories?: Array<{
    advisory_id: string;
    severity: 'low' | 'moderate' | 'high' | 'critical';
    title: string;
    description: string;
    enforcement: 'warn';
  }>;
}

/**
 * Fleet cache-to-store reconciliation progress returned by `/store/reconciliation`.
 * Transitional states (`scanning` and `importing`) describe an active pass;
 * `complete` and `failed` are terminal for that pass, while `idle` means no pass
 * has been scheduled yet.
 */
export interface StoreReconciliationStatus {
  state: 'idle' | 'scanning' | 'importing' | 'complete' | 'failed';
  inventory_only: boolean;
  scanned_nodes: number;
  discovered_artifacts: number;
  imported_artifacts: number;
  pending_imports: string[];
  failures: string[];
  last_verified_at?: string | null;
}

export interface StoreDownloadProgress {
  modelId: string;
  progress: number;
  status: string;
  /** Actionable failure explanation from the store, set when status is 'failed'. */
  error?: string | null;
}

export interface ModelCardInfo {
  family?: string;
  quantization?: string;
  baseModel?: string;
  supportsTensor?: boolean;
  capabilities?: string[];
  tags?: string[];
  tasks?: string[];
  resolvedCapabilities?: {
    supportsThinking?: boolean;
    supportsThinkingToggle?: boolean;
    supportsThinkingBudget?: boolean;
    supportsImageInput?: boolean;
    supportsAudioInput?: boolean;
    supportsSpeechSynthesis?: boolean;
    supportsTranscription?: boolean;
    supportsSpeechTranslation?: boolean;
    supportsAudioOutput?: boolean;
    supportsRealtimeAudio?: boolean;
    defaultAudioResponseFormat?: string;
    audioResponseFormats?: string[];
    supportsToolCalling?: boolean;
    builtinTools?: string[];
    thinkingFormat?: string;
    promptRenderer?: string;
    outputParser?: string;
    supportsNativeMultimodal?: boolean;
  };
}

/** A store entry that is a speculative-decoding companion of another model
 *  (a separate draft model, or an MTP prediction-head sidecar) rather than an
 *  independently placeable model. Companions are downloaded and loaded
 *  automatically with their parent, so they get no launch/placement/optiq
 *  actions in the store, only an identifying badge. */
export interface CompanionInfo {
  role: 'drafter' | 'sidecar';
  /** model_id of the parent model that pulls this companion in. */
  parent: string;
}

export type LibraryEntry = {
  backend_issue?: 'no_compatible_worker' | 'needs_vllm_gpu' | null;
  requires_owner_approval?: boolean;
  review_id: string;
  model_id: string;
  repository?: string;
  file_count?: number | null;
  revision: string;
  quantization: string;
  size_bytes: number;
};

interface SovereignRows {
  entries: LibraryEntry[];
  unavailable: boolean;
  pending: string;
  onUse: (entry: LibraryEntry) => void;
}

export interface StoreRegistryTableProps {
  sovereign?: SovereignRows;
  entries: StoreRegistryEntry[];
  activeDownloads?: StoreDownloadProgress[];
  loading?: boolean;
  activeModelIds?: string[];
  modelCards?: Record<string, ModelCardInfo>;
  actions?: React.ReactNode;
  onRefresh: () => void;
  onDelete: (entry: StoreRegistryEntry, isActive: boolean) => void;
  onLaunch?: (modelId: string) => void;
  onStop?: (modelId: string) => void;
  onChat?: (modelId: string) => void;
  onPlacement?: (modelId: string) => void;
  clusterCards?: Record<string, Omit<ClusterCardProps, 'onLaunch'>>;
  /** Total available cluster RAM in bytes — used to disable launch for models that won't fit */
  totalClusterMemoryBytes?: number;
  onOptimize?: (modelId: string) => void;
  /** Adopt the signed card the registry currently publishes for an installed
   *  generation that is behind it (a custom, legacy, or older signed card). The
   *  store swaps the sidecar without moving bytes when the bundle is the same. */
  onUpdate?: (entry: StoreRegistryEntry) => void;
  /** Companion (drafter / MTP-head sidecar) entries keyed by model_id. These are
   *  not independently placeable, so their launch/placement/optiq actions are
   *  suppressed and a role badge is shown instead. */
  companions?: Record<string, CompanionInfo>;
  reconciliation?: StoreReconciliationStatus | null;
}

/* ---- helpers ---- */

function timeAgo(iso: string, t: SkulkTranslate): string {
  const diff = Date.now() - new Date(iso).getTime();
  const sec = Math.floor(diff / 1000);
  if (sec < 60) return t('storeRegistry.time.justNow', 'just now');
  const min = Math.floor(sec / 60);
  if (min < 60) return t('storeRegistry.time.minutesAgo', '{count}m ago', { count: min });
  const hr = Math.floor(min / 60);
  if (hr < 24) return t('storeRegistry.time.hoursAgo', '{count}h ago', { count: hr });
  return t('storeRegistry.time.daysAgo', '{count}d ago', { count: Math.floor(hr / 24) });
}

/* ================================================================
   Styles
   ================================================================ */

const pulse = keyframes`
  0%, 100% { opacity: 1; }
  50%      { opacity: 0.4; }
`;

const shimmer = keyframes`
  0%   { background-position: -200% 0; }
  100% { background-position: 200% 0; }
`;

const Container = styled.div`
  display: flex;
  flex-direction: column;
  gap: 16px;
  min-height: 0;
  flex: 1;
`;

const HeaderRow = styled.div`
  display: flex;
  align-items: center;
  justify-content: space-between;

  /* Phone width: the count text and the toolbar stack instead of squeezing
   * the text into a one-word-per-line column. */
  @media (max-width: ${MOBILE_BREAKPOINT_PX}px) {
    flex-direction: column;
    align-items: flex-start;
    gap: 8px;
  }
`;

/*
 * Phone width: rows leave the 7-column grid and restack as a card via
 * grid-template-areas (see TRow); each cell declares which area it fills.
 * Purely presentational: same DOM, same handlers, no behavior change.
 * The union type guards against a typo silently breaking the layout: it
 * must match the areas named in TRow's grid-template-areas.
 */
type MobileGridArea = 'model' | 'size' | 'files' | 'status' | 'play' | 'place' | 'actions';

const mobileArea = css<{ $area?: MobileGridArea }>`
  @media (max-width: ${MOBILE_BREAKPOINT_PX}px) {
    grid-area: ${({ $area }) => $area ?? 'auto'};
  }
`;

/* Field label rendered only at phone width, where the table header row
 * (which normally names the columns) is hidden. */
const MobileLabel = styled.span`
  display: none;

  @media (max-width: ${MOBILE_BREAKPOINT_PX}px) {
    display: inline;
    margin-right: 4px;
    font-size: ${({ theme }) => theme.fontSizes.xs};
    color: ${({ theme }) => theme.colors.subtleText};
  }
`;

const HeaderActions = styled.div`
  display: flex;
  align-items: center;
  gap: 8px;
`;

const HeaderText = styled.span`
  font-size: ${({ theme }) => theme.fontSizes.sm};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.textSecondary};
`;


const ShimmerRow = styled.div`
  height: 48px;
  border-radius: ${({ theme }) => theme.radii.md};
  background: ${({ theme }) =>
    `linear-gradient(90deg, ${theme.colors.surfaceSunken} 25%, ${theme.colors.surfaceHover} 50%, ${theme.colors.surfaceSunken} 75%)`};
  background-size: 200% 100%;
  animation: ${shimmer} 1.5s ease-in-out infinite;
`;

const EmptyBox = styled.div`
  border: 1px solid ${({ theme }) => theme.colors.border};
  border-radius: ${({ theme }) => theme.radii.md};
  background: ${({ theme }) => theme.colors.surfaceSunken};
  padding: 24px;
  text-align: center;
  font-size: ${({ theme }) => theme.fontSizes.tableBody};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.subtleText};
`;

const Table = styled.div`
  border: 1px solid ${({ theme }) => theme.colors.border};
  border-radius: ${({ theme }) => theme.radii.md};
  /* Dense content keeps its ground: near-opaque so the scene backdrop
   * cannot compete with a column of identifiers (atmosphere yields to
   * density). */
  background: ${({ theme }) => theme.colors.surfaceElevated};
  overflow: hidden;
  display: flex;
  flex-direction: column;
  /* Fill available height in the parent so the body scrolls, not the page */
  min-height: 0;
  flex: 1;
`;

const THead = styled.div`
  display: grid;
  grid-template-columns: 36px 32px 1fr 80px 60px 100px 100px;

  @media (max-width: ${MOBILE_BREAKPOINT_PX}px) {
    /* Cards are self-labeling at phone width (MobileLabel); no header row. */
    display: none;
  }
  gap: 8px;
  padding: 8px 12px;
  background: ${({ theme }) => theme.colors.surfaceSunken};
  font-size: ${({ theme }) => theme.fontSizes.tableHead};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.subtleText};
  flex-shrink: 0;
`;

const TBody = styled.div`
  overflow-y: auto;
  min-height: 0;
  flex: 1;
`;

const TRow = styled.div<{ $highlight?: boolean }>`
  display: grid;
  grid-template-columns: 36px 32px 1fr 80px 60px 100px 100px;
  gap: 8px;
  padding: 10px 12px;
  align-items: center;

  @media (max-width: ${MOBILE_BREAKPOINT_PX}px) {
    grid-template-columns: auto auto 1fr;
    grid-template-areas:
      'model model model'
      'size  files status'
      'play  place actions';
    row-gap: 10px;
    padding: 12px;
  }
  border-top: 1px solid ${({ theme }) => theme.colors.borderLight};
  transition: background 0.15s;

  &:hover { background: ${({ theme }) => theme.colors.surfaceHover}; }

  ${({ $highlight }) =>
    $highlight &&
    css`background: ${({ theme }) => theme.colors.liveBg};`}
`;

const ModelCell = styled.div<{ $area?: MobileGridArea }>`
  ${mobileArea}
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
  flex-wrap: wrap;
`;

const ModelId = styled.span`
  font-size: ${({ theme }) => theme.fontSizes.tableBody};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.text};
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
`;

const ReadyBadge = styled.span`
  display: flex;
  align-items: center;
  gap: 4px;
  flex-shrink: 0;
  font-size: ${({ theme }) => theme.fontSizes.xs};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.healthy};
  background: ${({ theme }) => theme.colors.accentBg};
  border: 1px solid ${({ theme }) => theme.colors.accentBg};
  border-radius: ${({ theme }) => theme.radii.sm};
  padding: 1px 6px;
`;

const ActiveBadge = styled.span`
  display: flex;
  align-items: center;
  gap: 4px;
  flex-shrink: 0;
  font-size: ${({ theme }) => theme.fontSizes.xs};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.live};
  background: ${({ theme }) => theme.colors.liveBg};
  border: 1px solid ${({ theme }) => theme.colors.liveBg};
  border-radius: ${({ theme }) => theme.radii.sm};
  padding: 1px 6px;
`;

const PulseDot = styled.span`
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: ${({ theme }) => theme.colors.healthy};
  animation: ${pulse} 1.5s ease-in-out infinite;
`;

const ActiveDot = styled.span`
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: ${({ theme }) => theme.colors.live};
  animation: ${pulse} 1.5s ease-in-out infinite;
`;

// Capability chips share one dialect with the Find Models modal — see
// common/capabilityTags. TagBadge keeps its local name for the JSX below.
const TagBadge = CapabilityTagBadge;

/** Badge marking a store entry as a speculative-decoding companion (a drafter
 *  or an MTP-head sidecar) rather than a launchable model. Muted so it reads as
 *  metadata, not a call to action. */
const CompanionBadge = styled.span`
  flex-shrink: 0;
  display: inline-flex;
  align-items: center;
  gap: 3px;
  font-size: 10px;
  font-family: ${({ theme }) => theme.fonts.body};
  font-weight: 500;
  color: ${({ theme }) => theme.colors.subtleText};
  background: ${({ theme }) => theme.colors.surfaceSunken};
  border: 1px solid ${({ theme }) => theme.colors.border};
  border-radius: ${({ theme }) => theme.radii.sm};
  padding: 0 6px;
  text-transform: uppercase;
  letter-spacing: 0.3px;
`;

const StateBadge = styled.span<{ $tone?: 'ok' | 'warn' | 'danger' }>`
  flex-shrink: 0;
  font-size: 10px;
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme, $tone }) =>
    $tone === 'danger' ? theme.colors.error : $tone === 'warn' ? theme.colors.gold : theme.colors.healthy};
  background: ${({ theme, $tone }) =>
    $tone === 'danger' ? theme.colors.errorBg : $tone === 'warn' ? theme.colors.goldBg : theme.colors.accentBg};
  border-radius: ${({ theme }) => theme.radii.sm};
  padding: 1px 6px;
`;

const ChatBubble = styled.button`
  all: unset;
  cursor: pointer;
  display: flex;
  align-items: center;
  color: ${({ theme }) => theme.colors.healthy};
  padding: 2px;
  border-radius: ${({ theme }) => theme.radii.sm};
  transition: all 0.15s;

  &:hover {
    color: ${({ theme }) => theme.colors.accentHover};
    filter: drop-shadow(0 0 4px ${({ theme }) => theme.colors.accentBg});
  }
`;

const Cell = styled.div<{ $align?: string; $area?: MobileGridArea }>`
  font-size: ${({ theme }) => theme.fontSizes.tableBody};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.textSecondary};
  text-align: ${({ $align }) => $align ?? 'left'};
  ${mobileArea}

  @media (max-width: ${MOBILE_BREAKPOINT_PX}px) {
    text-align: left;
  }
`;

const ProgressTrack = styled.div`
  width: 96px;
  height: 6px;
  background: ${({ theme }) => theme.colors.surfaceSunken};
  border-radius: 3px;
  overflow: hidden;
`;

const ProgressFill = styled.div<{ $pct: number }>`
  width: ${({ $pct }) => $pct}%;
  height: 100%;
  background: ${({ theme }) => theme.colors.live};
  border-radius: 3px;
  transition: width 0.3s ease-out;
`;

const ProgressText = styled.span`
  font-size: ${({ theme }) => theme.fontSizes.label};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.live};
`;

const spin = keyframes`
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
`;

const RefreshBtn = styled.button<{ $spinning: boolean }>`
  all: unset;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  width: 32px;
  height: 32px;
  border-radius: 50%;
  color: ${({ theme }) => theme.colors.textSecondary};
  transition: color 0.15s, background 0.15s;

  &:hover {
    color: ${({ theme }) => theme.colors.accentText};
    background: ${({ theme }) => theme.colors.goldBg};
  }

  svg {
    ${({ $spinning }) => $spinning && css`animation: ${spin} 0.8s linear infinite;`}
  }
`;

const PlayCell = styled.div<{ $area?: MobileGridArea }>`
  ${mobileArea}
  display: flex;
  align-items: center;
  justify-content: center;
`;

const PlayBtn = styled.button`
  all: unset;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  border-radius: 50%;
  color: ${({ theme }) => theme.colors.accentText};
  background: ${({ theme }) => theme.colors.goldBg};
  transition: background 0.15s, transform 0.1s;

  &:disabled { opacity: 0.5; cursor: wait; }
  &:disabled[aria-describedby] { cursor: not-allowed; }
  &:focus-visible { outline: 2px solid currentColor; outline-offset: 2px; }
  &:hover:not(:disabled) {
    background: ${({ theme }) => theme.colors.goldDim};
    transform: scale(1.1);
  }
`;

const DisabledBtn = styled.span`
  display: flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  border-radius: 50%;
  color: ${({ theme }) => theme.colors.subtleText};
  opacity: 0.4;
  cursor: not-allowed;
`;

const PlacementBtn = styled.button`
  all: unset;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  border-radius: 50%;
  color: ${({ theme }) => theme.colors.subtleText};
  transition: all 0.15s;

  &:hover {
    color: ${({ theme }) => theme.colors.accentText};
    background: ${({ theme }) => theme.colors.goldBg};
  }
`;

const UpdateBtn = styled.button`
  all: unset;
  cursor: pointer;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  color: ${({ theme }) => theme.colors.accentText};
  border: 1px solid ${({ theme }) => theme.colors.accentText};
  transition: all 0.15s;

  &:hover {
    background: ${({ theme }) => theme.colors.goldBg};
  }
`;

const StopBtn = styled.button`
  all: unset;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  border-radius: 50%;
  color: ${({ theme }) => theme.colors.error};
  background: ${({ theme }) => theme.colors.errorBg};
  transition: background 0.15s, transform 0.1s;

  &:hover {
    background: ${({ theme }) => theme.colors.error};
    color: ${({ theme }) => theme.colors.textOnAccent};
    transform: scale(1.1);
  }
`;

const ActionsCell = styled.div<{ $area?: MobileGridArea }>`
  ${mobileArea}

  @media (max-width: ${MOBILE_BREAKPOINT_PX}px) {
    justify-self: end;
  }
  display: flex;
  align-items: center;
  gap: 6px;
  opacity: 0.7;
  transition: opacity 0.15s;
  ${TRow}:hover & { opacity: 1; }
`;


/* ================================================================
   Component
   ================================================================ */

const LinkIcon = () => <FiExternalLink size={14} style={{ flexShrink: 0 }} />;

const ModelInfo = styled.div`
  min-width: min(240px, calc(100vw - 44px));
  max-width: 100%;
`;

const ModelInfoTitle = styled.div`
  display: flex;
  align-items: flex-start;
  gap: 6px;
  min-width: 0;
  margin-bottom: 6px;

  > span {
    min-width: 0;
    overflow-wrap: anywhere;
  }
`;

const ModelInfoGrid = styled.div`
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  gap: 4px 12px;
  min-width: 0;

  > * {
    min-width: 0;
    overflow-wrap: anywhere;
  }
`;

function ModelInfoContent({ entry, card }: { entry: StoreRegistryEntry; card?: ModelCardInfo }) {
  const { t } = useSkulkTranslation();
  const theme = useTheme() as Theme;
  const hfUrl = entry.model_id.includes('/')
    ? `https://huggingface.co/${entry.model_id}`
    : null;
  const resolved = card?.resolvedCapabilities;

  return (
    <ModelInfo>
      <ModelInfoTitle>
        <span style={{ color: theme.colors.gold, fontWeight: 600 }}>
          {entry.model_id}
        </span>
        {hfUrl && (
          <a
            href={hfUrl}
            target="_blank"
            rel="noopener noreferrer"
            style={{ color: theme.colors.textMuted, display: 'flex', transition: 'color 0.15s' }}
            onMouseEnter={(e) => { e.currentTarget.style.color = theme.colors.gold; }}
            onMouseLeave={(e) => { e.currentTarget.style.color = theme.colors.textMuted; }}
            title={t('common.openOnHuggingFace', 'Open on HuggingFace')}
          >
            <LinkIcon />
          </a>
        )}
      </ModelInfoTitle>
      <ModelInfoGrid>
        <span style={{ color: theme.colors.textMuted }}>{t('common.size', 'Size')}</span>
        <span>{formatBytes(entry.total_bytes)}</span>
        {entry.installed_card && (
          <>
            <span style={{ color: theme.colors.textMuted }}>{t('storeRegistry.installedIdentity', 'Installed identity')}</span>
            <span>{entry.installed_card.installed_identity}</span>
            <span style={{ color: theme.colors.textMuted }}>{t('storeRegistry.verification', 'Verification')}</span>
            <span>{entry.installed_card.verification}</span>
          </>
        )}
        {(entry.cached_on_nodes?.length ?? 0) > 0 && (
          <>
            <span style={{ color: theme.colors.textMuted }}>{t('storeRegistry.cachedOn', 'Cached on')}</span>
            <span>{entry.cached_on_nodes?.map((node) => node.node_id).join(', ')}</span>
          </>
        )}
        {card?.baseModel && (
          <>
            <span style={{ color: theme.colors.textMuted }}>{t('modelInfo.baseModel', 'Base model')}</span>
            <span>{card.baseModel}</span>
          </>
        )}
        {card?.family && (
          <>
            <span style={{ color: theme.colors.textMuted }}>{t('modelInfo.family', 'Family')}</span>
            <span>{card.family}</span>
          </>
        )}
        {card?.quantization && (
          <>
            <span style={{ color: theme.colors.textMuted }}>{t('modelInfo.quantization', 'Quantization')}</span>
            <span>{card.quantization}</span>
          </>
        )}
        <span style={{ color: theme.colors.textMuted }}>{t('modelInfo.tensorParallel', 'Tensor parallel')}</span>
        <span style={{ color: card?.supportsTensor ? theme.colors.healthy : theme.colors.textSecondary }}>
          {card?.supportsTensor ? t('common.yes', 'Yes') : t('common.no', 'No')}
        </span>
        {card?.capabilities && card.capabilities.length > 0 && (
          <>
            <span style={{ color: theme.colors.textMuted }}>{t('modelInfo.capabilities', 'Capabilities')}</span>
            <span>{card.capabilities.join(', ')}</span>
          </>
        )}
        {resolved && (
          <>
            <span style={{ color: theme.colors.textMuted }}>{t('modelInfo.thinkingToggle', 'Thinking toggle')}</span>
            <span>{resolved.supportsThinkingToggle ? t('common.supported', 'Supported') : t('common.notSupported', 'Not supported')}</span>
            <span style={{ color: theme.colors.textMuted }}>{t('modelInfo.thinkingBudget', 'Thinking budget')}</span>
            <span>{resolved.supportsThinkingBudget ? t('common.supported', 'Supported') : t('common.notSupported', 'Not supported')}</span>
            <span style={{ color: theme.colors.textMuted }}>{t('modelInfo.toolCalling', 'Tool calling')}</span>
            <span>{resolved.supportsToolCalling ? t('common.supported', 'Supported') : t('common.notSupported', 'Not supported')}</span>
            <span style={{ color: theme.colors.textMuted }}>{t('modelInfo.imageInput', 'Image input')}</span>
            <span>{resolved.supportsImageInput ? t('common.supported', 'Supported') : t('common.notSupported', 'Not supported')}</span>
            <span style={{ color: theme.colors.textMuted }}>{t('modelInfo.audioInput', 'Audio input')}</span>
            <span>{resolved.supportsAudioInput ? t('common.supported', 'Supported') : t('common.notSupported', 'Not supported')}</span>
            <span style={{ color: theme.colors.textMuted }}>{t('modelInfo.speechSynthesis', 'Speech synthesis')}</span>
            <span>{resolved.supportsSpeechSynthesis ? t('common.supported', 'Supported') : t('common.notSupported', 'Not supported')}</span>
            <span style={{ color: theme.colors.textMuted }}>{t('modelInfo.transcription', 'Transcription')}</span>
            <span>{resolved.supportsTranscription ? t('common.supported', 'Supported') : t('common.notSupported', 'Not supported')}</span>
            <span style={{ color: theme.colors.textMuted }}>{t('modelInfo.audioOutput', 'Audio output')}</span>
            <span>{resolved.supportsAudioOutput ? t('common.supported', 'Supported') : t('common.notSupported', 'Not supported')}</span>
            <span style={{ color: theme.colors.textMuted }}>{t('modelInfo.realtimeAudio', 'Realtime audio')}</span>
            <span>{resolved.supportsRealtimeAudio ? t('common.supported', 'Supported') : t('common.notSupported', 'Not supported')}</span>
            <span style={{ color: theme.colors.textMuted }}>{t('modelInfo.reasoningFormat', 'Reasoning format')}</span>
            <span>{resolved.thinkingFormat ?? t('common.none', 'none')}</span>
          </>
        )}
        <span style={{ color: theme.colors.textMuted }}>{t('common.files', 'Files')}</span>
        <span>{entry.files.length}</span>
        <span style={{ color: theme.colors.textMuted }}>{t('storeRegistry.downloaded', 'Downloaded')}</span>
        <span>{new Date(entry.downloaded_at).toLocaleString()}</span>
      </ModelInfoGrid>
      {entry.files.length > 0 && (
        <div style={{ marginTop: 8, borderTop: `1px solid ${theme.colors.borderLight}`, paddingTop: 6 }}>
          <div style={{ color: theme.colors.textMuted, textTransform: 'uppercase', letterSpacing: 1, marginBottom: 4 }}>
            {t('common.files', 'Files')}
          </div>
          <div style={{ color: theme.colors.textSecondary, maxHeight: 120, overflowY: 'auto' }}>
            {entry.files.map((f) => (
              <div key={f}>{f}</div>
            ))}
          </div>
        </div>
      )}
    </ModelInfo>
  );
}

const SectionHeading = styled.h3`
  margin: 0;
  padding: 14px 16px 8px;
  font-family: ${({ theme }) => theme.fonts.body};
  font-size: ${({ theme }) => theme.fontSizes.label};
  font-weight: 600;
  color: ${({ theme }) => theme.colors.textSecondary};
  border-top: 1px solid ${({ theme }) => theme.colors.borderLight};
`;

const BackendNote = styled.span`
  flex-basis: 100%;
  font-size: ${({ theme }) => theme.fontSizes.sm};
  color: ${({ theme }) => theme.colors.textSecondary};
`;

const SectionNote = styled.p`
  margin: 0;
  padding: 0 16px 12px;
  font: inherit;
  font-size: ${({ theme }) => theme.fontSizes.sm};
  color: ${({ theme }) => theme.colors.textSecondary};
`;

// Keep Library reviews separate from installed artifacts. They never inherit
// Store downloads, placement overrides, updates, optimization or deletion.
function SovereignSection({ entries, unavailable, pending, onUse }: SovereignRows) {
  const { t } = useSkulkTranslation();
  const theme = useTheme() as Theme;
  const title = t('downloads.sovereign.title', 'From Sovereign');
  return (
    <section aria-label={title}>
      <SectionHeading>{title}</SectionHeading>
      {unavailable && <SectionNote>{t('downloads.sovereign.unavailable', 'Some saved copies can’t be listed here. Open Sovereign to see all your copies.')}</SectionNote>}
      {entries.map(entry => {
        const name = entry.repository || entry.model_id;
        const starting = pending === entry.review_id;
        const reason = entry.backend_issue === 'needs_vllm_gpu'
          ? t('downloads.sovereign.gpu', 'This copy needs a computer with a supported NVIDIA or AMD GPU running vLLM.')
          : entry.backend_issue === 'no_compatible_worker'
            ? t('downloads.sovereign.worker', 'No connected computer supports this model format.')
            : '';
        const noteId = reason ? `sovereign-reason-${entry.review_id}` : undefined;
        const action = t('downloads.sovereign.play', 'Use {model} from Sovereign', { model: name });
        return (
          <TRow key={entry.review_id}>
            <PlayCell $area="play">
              <PlayBtn
                disabled={!!pending || !!reason}
                aria-describedby={noteId}
                aria-label={action}
                aria-haspopup={entry.requires_owner_approval ? 'dialog' : undefined}
                title={reason || t('downloads.sovereign.use', 'Use this model')}
                onClick={() => onUse(entry)}
              >
                <MdPlayArrow size={20} />
              </PlayBtn>
            </PlayCell>
            <Cell $area="place" />
            <ModelCell $area="model">
              <ModelId title={name}>{name}</ModelId>
              {entry.quantization && (
                <TagBadge $color={theme.colors.textSecondary} $bg={theme.colors.surfaceSunken} $border={theme.colors.border}>
                  {entry.quantization}
                </TagBadge>
              )}
              {reason && <BackendNote id={noteId}>{reason}</BackendNote>}
            </ModelCell>
            <Cell $align="right" $area="size">
              <MobileLabel>{t('common.size', 'Size')}</MobileLabel>
              {entry.size_bytes ? formatBytes(entry.size_bytes) : '—'}
            </Cell>
            <Cell $align="right" $area="files">
              <MobileLabel>{t('common.files', 'Files')}</MobileLabel>
              {entry.file_count ?? '—'}
            </Cell>
            <Cell $align="right" $area="status">
              <MobileLabel>{t('common.status', 'Status')}</MobileLabel>
              {starting ? t('downloads.sovereign.starting', 'Starting…') : t('downloads.sovereign.saved', 'Saved')}
            </Cell>
            <ActionsCell $area="actions">
              <InfoTooltip
                triggerLabel={t('downloads.sovereign.details', 'Details for {model}', { model: name })}
                placement="left"
                filled
                delay={100}
                content={
                  <ModelInfo>
                    <ModelInfoTitle><span>{entry.model_id}</span></ModelInfoTitle>
                    <ModelInfoGrid>
                      <span>{t('downloads.sovereign.revision', 'Revision')}</span><span>{entry.revision}</span>
                    </ModelInfoGrid>
                    {t('downloads.sovereign.space', 'Skulk uses your saved files. Starting a model may need space for a local copy.')}
                  </ModelInfo>
                }
              />
            </ActionsCell>
          </TRow>
        );
      })}
    </section>
  );
}

export function StoreRegistryTable({
  entries,
  sovereign,
  activeDownloads = [],
  loading = false,
  activeModelIds = [],
  modelCards = {},
  actions,
  onRefresh,
  onDelete,
  onLaunch,
  onStop,
  onChat,
  onPlacement,
  clusterCards = {},
  totalClusterMemoryBytes = 0,
  onOptimize,
  onUpdate,
  companions = {},
  reconciliation = null,
}: StoreRegistryTableProps) {
  const { t } = useSkulkTranslation();
  const theme = useTheme() as Theme;
  const TAG_COLORS = useMemo(() => buildTagColors(theme), [theme]);
  const orderedEntries = useMemo(() => [...entries].sort((left, right) => {
    const leftOwner = left.installed_card?.owner_model_id ?? left.model_id;
    const rightOwner = right.installed_card?.owner_model_id ?? right.model_id;
    const ownerOrder = leftOwner.localeCompare(rightOwner);
    if (ownerOrder !== 0) return ownerOrder;
    const leftCompanion = left.installed_card?.artifact_role !== undefined && left.installed_card.artifact_role !== 'base';
    const rightCompanion = right.installed_card?.artifact_role !== undefined && right.installed_card.artifact_role !== 'base';
    return Number(leftCompanion) - Number(rightCompanion) || left.model_id.localeCompare(right.model_id);
  }), [entries]);
  const registeredIds = useMemo(() => new Set(orderedEntries.map((e) => e.model_id)), [orderedEntries]);
  const pendingDownloads = useMemo(
    () => activeDownloads.filter((d) => !registeredIds.has(d.modelId)),
    [activeDownloads, registeredIds],
  );
  const downloadMap = useMemo(() => {
    const m = new Map<string, StoreDownloadProgress>();
    for (const d of activeDownloads) m.set(d.modelId, d);
    return m;
  }, [activeDownloads]);

  const libraryCount = sovereign?.entries.length ?? 0;
  const showLibrary = libraryCount > 0 || sovereign?.unavailable;
  const showStoreCount = entries.length > 0 || !libraryCount;
  const isActive = (id: string) => activeModelIds.includes(id);
  // Failed entries stay in the listing so their reason can be shown; only
  // live transfers count toward the "downloading" header.
  const downloadingCount = activeDownloads.filter((d) => d.status !== 'failed').length;

  return (
    <Container>
      <HeaderRow>
        <HeaderText>
          {showStoreCount && t('storeRegistry.modelCount', '{count} model{plural} in store', {
            count: entries.length,
            plural: entries.length !== 1 ? 's' : '',
          })}
          {libraryCount > 0 && <>{showStoreCount && ' · '}{t('downloads.sovereign.count', '{count} from Sovereign', { count: libraryCount })}</>}
          {downloadingCount > 0 && t('storeRegistry.downloadingCount', ', {count} downloading', { count: downloadingCount })}
          {reconciliation && reconciliation.state !== 'idle' && (
            <> · {reconciliation.state === 'importing'
              ? t('storeRegistry.reconciling', 'reconciling {count} artifact(s)', { count: reconciliation.pending_imports.length })
              : t('storeRegistry.reconciliationState', 'reconciliation {state}', { state: reconciliation.state })}</>
          )}
        </HeaderText>
        <HeaderActions>
          {actions}
          <RefreshBtn onClick={onRefresh} $spinning={loading} title={t('common.refresh', 'Refresh')}>
            <FiRefreshCw size={16} />
          </RefreshBtn>
        </HeaderActions>
      </HeaderRow>

      {loading ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          {[1, 2, 3, 4].map((i) => <ShimmerRow key={i} />)}
        </div>
      ) : entries.length === 0 && pendingDownloads.length === 0 && !showLibrary ? (
        <EmptyBox>{t('storeRegistry.empty', 'No models in store.')}</EmptyBox>
      ) : (
        <Table>
          <THead>
            <div />
            <div />
            <div>{t('common.model', 'Model')}</div>
            <div style={{ textAlign: 'right' }}>{t('common.size', 'Size')}</div>
            <div style={{ textAlign: 'right' }}>{t('common.files', 'Files')}</div>
            <div style={{ textAlign: 'right' }}>{t('common.status', 'Status')}</div>
            <div />
          </THead>

          <TBody>
          {showLibrary && (entries.length > 0 || pendingDownloads.length > 0) && (
            <SectionHeading>{t('storeRegistry.inStore', 'In Model Store')}</SectionHeading>
          )}
          {/* Pending downloads (not yet registered) */}
          {pendingDownloads.map((dl) => (
            <TRow key={dl.modelId} $highlight>
              <Cell $area="play" />
              <Cell $area="place" />
              <ModelCell $area="model">
                <ModelId title={dl.modelId}>{dl.modelId}</ModelId>
              </ModelCell>
              <Cell $area="size" />
              <Cell $area="files" />
              <Cell $align="right" $area="status">
                <MobileLabel>{t('common.status', 'Status')}</MobileLabel>
                {dl.status === 'failed' ? (
                  <InfoTooltip
                    content={dl.error ?? t('storeRegistry.downloadFailedNoReason', 'Download failed. Check the store host logs for details.')}
                    placement="left"
                    delay={0}
                  >
                    <StateBadge $tone="danger">{t('storeRegistry.downloadFailed', 'Download failed')}</StateBadge>
                  </InfoTooltip>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: 4 }}>
                    <ProgressTrack>
                      <ProgressFill $pct={dl.progress * 100} />
                    </ProgressTrack>
                    <ProgressText>{(dl.progress * 100).toFixed(0)}%</ProgressText>
                  </div>
                )}
              </Cell>
              <Cell $area="actions" />
            </TRow>
          ))}

          {/* Registered entries */}
          {orderedEntries.map((entry) => {
            const dl = downloadMap.get(entry.model_id);
            // A failed download must not lock the row's actions: the operator
            // fixes the cause (token, gated terms) and retries via Download.
            const downloading = dl !== undefined && dl.status !== 'failed';
            const active = isActive(entry.model_id);
            const tooLarge = totalClusterMemoryBytes > 0 && entry.total_bytes > totalClusterMemoryBytes;
            // Speculative-decoding companion (drafter / MTP-head sidecar): loaded
            // automatically with its parent, never placed on its own, so it gets
            // no launch/placement/optiq actions, only a role badge.
            const installedRole = entry.installed_card?.artifact_role;
            const companion = installedRole && installedRole !== 'base'
              ? {
                  role: installedRole === 'mtp_sidecar' ? 'sidecar' as const : 'drafter' as const,
                  parent: entry.installed_card?.owner_model_id ?? t('common.unknown', 'Unknown'),
                }
              : companions[entry.model_id];
            // OptiQ is mlx-optiq mixed-precision quantization, which operates on
            // MLX (safetensors) weights. GGUF models carry llama.cpp's own quant
            // format, so OptiQ doesn't apply — hide the optimize action for them.
            const isGguf = /gguf/i.test(entry.model_id);
            const supportsTextChat = modelSupportsTextChat(modelCards[entry.model_id]);
            return (
              <TRow key={entry.model_id}>
                <PlayCell $area="play">
                  {active && onStop ? (
                    <StopBtn onClick={() => onStop(entry.model_id)} title={t('storeRegistry.stopModel', 'Stop model')}>
                      <MdClose size={20} />
                    </StopBtn>
                  ) : !active && !downloading && !companion && onLaunch ? (
                    tooLarge ? (
                      <InfoTooltip content={t('storeRegistry.insufficientClusterMemory', 'Insufficient cluster memory')} placement="right" delay={0}>
                        <DisabledBtn aria-label={t('storeRegistry.insufficientMemory', 'Insufficient memory')}>
                          <MdPlayArrow size={20} />
                        </DisabledBtn>
                      </InfoTooltip>
                    ) : (
                      <PlayBtn
                        onClick={() => onLaunch(entry.model_id)}
                        title={t('storeRegistry.launchModel', 'Launch model')}
                        aria-label={t(
                          'storeRegistry.launchNamedModel',
                          'Launch {modelId}',
                          { modelId: entry.model_id },
                        )}
                      >
                        <MdPlayArrow size={20} />
                      </PlayBtn>
                    )
                  ) : null}
                </PlayCell>
                <PlayCell $area="place">
                  {!active && !downloading && !companion && onPlacement ? (
                    <PlacementBtn
                      onClick={() => onPlacement(entry.model_id)}
                      title={t('storeRegistry.configurePlacement', 'Configure placement')}
                      aria-label={t('storeRegistry.configurePlacement', 'Configure placement')}
                    >
                      <MdTune size={18} />
                    </PlacementBtn>
                  ) : null}
                </PlayCell>
                <ModelCell $area="model">
                  <ModelId title={entry.model_id}>{entry.model_id}</ModelId>
                  {companion && (
                    <InfoTooltip
                      content={companion.role === 'sidecar'
                        ? t('storeRegistry.companionSidecarTooltip', 'MTP prediction heads for {parent}. Loaded alongside its parent model; it is not launched on its own.', { parent: companion.parent })
                        : t('storeRegistry.companionDrafterTooltip', 'Speculative-decoding draft model for {parent}. Loaded with its parent model; it is not launched on its own.', { parent: companion.parent })}
                      placement="right"
                      delay={0}
                    >
                      <CompanionBadge>
                        <MdExtension size={11} />
                        {companion.role === 'sidecar'
                          ? t('storeRegistry.companionSidecar', 'Sidecar')
                          : t('storeRegistry.companionDrafter', 'Drafter')}
                      </CompanionBadge>
                    </InfoTooltip>
                  )}
                  <StateBadge>{t('storeRegistry.central', 'Central')}</StateBadge>
                  {entry.installed_card?.verification === 'registry_verified' ? (
                    <StateBadge>{t('storeRegistry.verified', 'Verified')}</StateBadge>
                  ) : entry.installed_card?.verification === 'local_legacy' ? (
                    <StateBadge $tone="warn">{t('storeRegistry.localLegacy', 'Local legacy')}</StateBadge>
                  ) : null}
                  {(entry.cached_on_nodes?.length ?? 0) > 0 && (
                    <StateBadge>{t('storeRegistry.cachedNodes', '{count} node(s)', { count: entry.cached_on_nodes?.length ?? 0 })}</StateBadge>
                  )}
                  {entry.update_available && (
                    <StateBadge $tone="warn">{t('storeRegistry.updateAvailable', 'Update available')}</StateBadge>
                  )}
                  {entry.update_available && entry.current_registry_identity && onUpdate && !active && !downloading && !companion && (
                    <UpdateBtn
                      type="button"
                      onClick={() => onUpdate(entry)}
                      aria-label={t('storeRegistry.updateNamedModel', 'Update {modelId} to the signed card', { modelId: entry.model_id })}
                    >
                      {t('storeRegistry.update', 'Update')}
                    </UpdateBtn>
                  )}
                  {(entry.advisories?.length ?? 0) > 0 && (
                    <InfoTooltip
                      content={entry.advisories?.map((advisory) => `${advisory.advisory_id}: ${advisory.title}`).join('\n')}
                      placement="right"
                      delay={0}
                    >
                      <StateBadge $tone="danger">{t('storeRegistry.securityAdvisory', 'Security advisory')}</StateBadge>
                    </InfoTooltip>
                  )}
                  {(() => {
                    let tags = modelCards?.[entry.model_id]?.tags ?? [];
                    // Fallback: detect from model ID if no card data
                    if (tags.length === 0 && entry.model_id.toLowerCase().includes('optiq')) {
                      tags = ['optiq'];
                    }
                    return tags.length > 0 ? tags.map((tag) => {
                      const colors = TAG_COLORS[tag];
                      if (!colors) return null;
                      return <TagBadge key={tag} $color={colors.color} $bg={colors.bg} $border={colors.border}>{tag}</TagBadge>;
                    }) : null;
                  })()}
                  {active && (() => {
                    const card = clusterCards[entry.model_id];
                    const ready = card?.isReady ?? false;
                    const badge = ready
                      ? <ReadyBadge><PulseDot /> {t('common.ready', 'Ready')}</ReadyBadge>
                      : <ActiveBadge><ActiveDot /> {t('common.loading', 'Loading')}</ActiveBadge>;
                    return <>
                      {card ? (
                        <InfoTooltip
                          placement="bottom"
                          delay={100}
                          content={<ClusterCard {...card} />}
                        >
                          {badge}
                        </InfoTooltip>
                      ) : badge}
                      {ready && onChat && supportsTextChat && (
                        <ChatBubble
                          onClick={() => onChat(entry.model_id)}
                          title={t('storeRegistry.chatWithModel', 'Chat with model')}
                          aria-label={t(
                            'storeRegistry.chatWithNamedModel',
                            'Chat with {modelId}',
                            { modelId: entry.model_id },
                          )}
                        >
                          <BsChatDotsFill size={14} />
                        </ChatBubble>
                      )}
                    </>;
                  })()}
                </ModelCell>
                <Cell $align="right" $area="size">
                  <MobileLabel>{t('common.size', 'Size')}</MobileLabel>
                  {formatBytes(entry.total_bytes)}
                </Cell>
                <Cell $align="right" $area="files">
                  <MobileLabel>{t('common.files', 'Files')}</MobileLabel>
                  {entry.files.length}
                </Cell>
                <Cell $align="right" $area="status">
                  <MobileLabel>{t('common.status', 'Status')}</MobileLabel>
                  {dl && dl.status === 'failed' ? (
                    <InfoTooltip
                      content={dl.error ?? t('storeRegistry.downloadFailedNoReason', 'Download failed. Check the store host logs for details.')}
                      placement="left"
                      delay={0}
                    >
                      <StateBadge $tone="danger">{t('storeRegistry.downloadFailed', 'Download failed')}</StateBadge>
                    </InfoTooltip>
                  ) : dl ? (
                    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: 4 }}>
                      <ProgressTrack>
                        <ProgressFill $pct={dl.progress * 100} />
                      </ProgressTrack>
                      <ProgressText>{(dl.progress * 100).toFixed(0)}%</ProgressText>
                    </div>
                  ) : (
                    timeAgo(entry.downloaded_at, t)
                  )}
                </Cell>
                <ActionsCell $area="actions">
                  <InfoTooltip
                    content={<ModelInfoContent entry={entry} card={modelCards[entry.model_id]} />}
                    placement="left"
                    filled
                    delay={100}
                  />
                  {!active && !companion && !isGguf && onOptimize && !(modelCards?.[entry.model_id]?.tags ?? []).includes('optiq') && !entry.model_id.toLowerCase().includes('optiq') && (
                    <InfoTooltip
                      content={t(
                        'storeRegistry.optimizeTooltip',
                        "Create an OptiQ mixed-precision version. Analyzes each layer's sensitivity and assigns precision individually for better quality.",
                      )}
                      placement="left"
                      delay={0}
                    >
                      <Button
                        variant="outline"
                        size="sm"
                        icon
                        onClick={() => onOptimize(entry.model_id)}
                        title={t('storeRegistry.optimizeModel', 'Optimize model')}
                      >
                        <MdAutoFixHigh size={16} />
                      </Button>
                    </InfoTooltip>
                  )}
                  <Button
                    variant="danger"
                    size="sm"
                    icon
                    onClick={() => onDelete(entry, active)}
                    title={t('storeRegistry.deleteModel', 'Delete model')}
                    aria-label={t('storeRegistry.deleteNamedModel', 'Delete {modelId}', { modelId: entry.model_id })}
                  >
                    <FiTrash2 size={18} />
                  </Button>
                </ActionsCell>
              </TRow>
            );
          })}
          {showLibrary && sovereign && <SovereignSection {...sovereign} />}
          </TBody>
        </Table>
      )}
    </Container>
  );
}
