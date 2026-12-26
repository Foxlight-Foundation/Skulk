import type { StoreDownloadProgress } from '../layout/StoreRegistryTable';
import { FiX } from 'react-icons/fi';
import { useEffect, useMemo, useRef, useState } from 'react';
import { groupModels } from '../../types/models';
import styled, { css } from 'styled-components';
import { Button } from '../common/Button';
import { Spinner } from '../common/Spinner';
import type {
  ModelInfo,
  ModelFitStatus,
  DownloadAvailability,
  InstanceStatus,
  PickerMode,
  HuggingFaceModel,
  ModelGroup,
} from '../../types/models';
import { useModelPicker } from '../../hooks/useModelPicker';
import { SearchBar } from '../common/SearchBar';
import { ModelFilterPopover } from './ModelFilterPopover';
import { ModelPickerGroup } from './ModelPickerGroup';
import { HuggingFaceResultItem } from './HuggingFaceResultItem';
import { useSkulkTranslation } from '../../i18n/tolgee';
import { InfoTooltip } from '../common/InfoTooltip';
import type { BurstInfo } from './burst';

/** Exact download coordinates returned by the operator add endpoint. */
export interface AddedModel {
  id: string;
  artifact_file?: string | null;
  source_revision?: string | null;
}

/** Data and actions used to browse Skulk-supported models or search Hugging Face. */
/** Whether `models` is the real list yet, so an empty one is never read as "no models". */
export type ModelCatalogState = 'loading' | 'ready' | 'failed';

export interface ModelBrowserProps {
  /** Optional modal heading composed alongside search and source selection. */
  heading?: string;
  /** Apply the capacity facet on initial discovery; callers without fleet evidence leave it off. */
  defaultFitsOnly?: boolean;
  /** Close the containing discovery modal. */
  onClose?: () => void;
  models: ModelInfo[];
  /** Defaults to ready for callers that already hold the list. */
  catalogState?: ModelCatalogState;
  selectedModelId: string | null;
  favorites: Set<string>;
  recentModelIds?: string[];
  existingModelIds?: Set<string>;
  canModelFit: (modelId: string) => boolean;
  getModelFitStatus: (modelId: string) => ModelFitStatus;
  onSelect: (modelId: string, ggufFile?: string | null, revision?: string | null) => void;
  onToggleFavorite: (groupId: string) => void;
  onShowInfo?: (group: ModelGroup) => void;
  onAddModel?: (modelId: string, ggufFile?: string | null) => Promise<boolean | AddedModel>;
  /** Observed transfers from the existing store poll, never synthetic progress. */
  activeDownloads?: StoreDownloadProgress[];
  /** Enter the existing placement workflow for a downloaded variant. */
  onLaunch?: (modelId: string) => void;
  /** Cancel a store transfer through the existing download controller. */
  onCancelDownload?: (modelId: string) => void;
  downloadStatusMap?: Map<string, DownloadAvailability>;
  instanceStatuses?: Record<string, InstanceStatus>;
  mode?: PickerMode;

  /** HuggingFace integration — optional, browser works without it */
  hfSearchResults?: HuggingFaceModel[];
  hfTrendingModels?: HuggingFaceModel[];
  hfIsSearching?: boolean;
  onHfSearch?: (query: string, mlxOnly?: boolean) => void;
  mlxOnly?: boolean;
  onToggleMlxOnly?: () => void;

  /** Burst verdict for one catalog variant id; enables fleet-first ordering. */
  getBurstInfo?: (variantId: string) => BurstInfo | null;
  /** Burst verdict for one Hugging Face result (estimate-based). */
  getHfBurstInfo?: (model: HuggingFaceModel) => BurstInfo | null;
  /** Fleet total memory, shown in burst tooltips. */
  fleetMemoryBytes?: number;
  /** Fetch another page of Hugging Face results; absent when exhausted. */
  onHfLoadMore?: () => void;
  /** Active Hugging Face task filter (pipeline tag); null browses all. */
  hfTask?: string | null;
  /** Change the Hugging Face task filter. */
  onHfTaskChange?: (task: string | null) => void;
}

/* ---------- layout ---------- */

const Container = styled.div`
  display: flex;
  flex-direction: column;
  height: 100%;
  background: transparent;
  color: ${({ theme }) => theme.colors.text};
  overflow: hidden;
`;

const SourceSwitcher = styled.div`
  display: flex;
  gap: 0;
  margin: 0;
  padding: 0;
  border: 1px solid ${({ theme }) => theme.colors.borderLight};
  border-radius: ${({ theme }) => theme.radii.md};
  background: ${({ theme }) => theme.colors.surfaceSunken};
  flex-shrink: 0;
`;

const SourceButton = styled.button<{ $active: boolean }>`
  appearance: none;
  flex: 1;
  white-space: nowrap;
  border: 1px solid transparent;
  border-radius: ${({ theme }) => theme.radii.sm};
  background: transparent;
  color: ${({ theme }) => theme.colors.body};
  cursor: pointer;
  font-family: ${({ theme }) => theme.fonts.body};
  font-size: 12.5px;
  font-weight: 600;
  padding: 7px 12px;
  transition: background 0.15s, border-color 0.15s, color 0.15s;

  &:hover {
    color: ${({ theme }) => theme.colors.text};
  }

  ${({ $active }) => $active && css`
    background: ${({ theme }) => theme.colors.selected};
    border-color: transparent;
    color: ${({ theme }) => theme.colors.text};
  `}
`;

const FacetLayout = styled.div`
  display: flex; min-height: 0; flex: 1;
  @media (max-width: 768px) { flex-direction: column; }
`;
const Facets = styled.aside<{ $open: boolean }>`
  width: 220px; flex-shrink: 0; overflow-y: auto; border-right: 1px solid ${({ theme }) => theme.colors.border};
  @media (max-width: 768px) { width: auto; max-height: 45vh; border-right: none; border-bottom: 1px solid ${({ theme }) => theme.colors.border}; display: ${({ $open }) => $open ? 'block' : 'none'}; }
`;
const Main = styled.div`
  flex: 1;
  display: flex;
  flex-direction: column;
  min-width: 0;
  overflow: hidden;
`;

const Toolbar = styled.div`
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 14px 18px;
  border-bottom: 1px solid ${({ theme }) => theme.colors.border};
  position: relative;
  flex-shrink: 0;

  > :has(input) { flex: 1; min-width: 160px; height: 40px; }
  @media (max-width: 768px) { flex-wrap: wrap; }

`;

const SearchContainer = styled.div`
  position: relative; flex: 1; min-width: 160px;
  > div { height: 40px; }
  input { padding-right: 28px; }
  kbd { position: absolute; right: 12px; top: 11px; pointer-events: none; padding: 0 5px; border: 1px solid ${({ theme }) => theme.colors.border}; border-radius: 4px; color: ${({ theme }) => theme.colors.textSecondary}; font: 11px ${({ theme }) => theme.fonts.mono}; }
`;

const FilterBtn = styled(Button)<{ $active: boolean }>`
  ${({ $active, theme }) =>
    $active &&
    `
      color: ${theme.colors.gold};
      border-color: ${theme.colors.goldDim};
    `}
`;

/* Horizontally scrollable rail of family scope chips. */
const FamilyRail = styled.div`
  display: flex; flex-direction: column; align-items: stretch; gap: 0; padding: 16px;
`;

const FacetHeading = styled.div`font: 600 10px ${({ theme }) => theme.fonts.mono}; letter-spacing: .1em; text-transform: uppercase; color: ${({ theme }) => theme.colors.textSecondary}; padding: 0 4px 8px;`;

const FamilyChip = styled.button<{ $active: boolean }>`
  &::after { content: attr(data-count); float: right; margin-left: 12px; font-family: ${({ theme }) => theme.fonts.mono}; }
  appearance: none;
  flex-shrink: 0;
  border: 1px solid transparent;
  border-radius: 6px;
  text-align: left;
  background: transparent;
  color: ${({ theme }) => theme.colors.body};
  cursor: pointer;
  font-family: ${({ theme }) => theme.fonts.body};
  font-size: 13px;
  font-weight: 500;
  padding: 6px 8px;
  transition: background 0.15s, border-color 0.15s, color 0.15s;
  white-space: normal;
  overflow-wrap: anywhere;

  &:hover {
    color: ${({ theme }) => theme.colors.text};
    background: ${({ theme }) => theme.colors.surfaceHover};
  }

  ${({ $active }) => $active && css`
    background: ${({ theme }) => theme.colors.goldBg};
    border-color: ${({ theme }) => theme.colors.goldDim};
    color: ${({ theme }) => theme.colors.accentText};

    &:hover {
      background: ${({ theme }) => theme.colors.goldBg};
      color: ${({ theme }) => theme.colors.accentText};
    }
  `}
`;

const ListArea = styled.div`
  flex: 1;
  min-width: 0;
  overflow-y: auto;
  padding: 0 0 16px;
`;

/* Card wrapping result rows so the list reads as one surface, matching the
 * store table's bordered-card dialect. */
const ListCard = styled.div`min-width: 0;`;

const SectionHeader = styled.div`
  font-size: ${({ theme }) => theme.fontSizes.label};
  font-weight: 600;
  color: ${({ theme }) => theme.colors.textSecondary};
  padding: 14px 16px 8px;
`;

const MoreRow = styled.div`
  display: flex;
  justify-content: center;
  padding: 12px 0 4px;
`;

const EmptyMsg = styled.div`
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  padding: 40px 24px;
  text-align: center;
  color: ${({ theme }) => theme.colors.textSecondary};
  font-size: ${({ theme }) => theme.fontSizes.tableBody};
`;

const FilterIcon = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
    <polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3" />
  </svg>
);

const FAMILY_TOKEN_LABELS: Readonly<Record<string, string>> = {
  audiodit: 'AudioDiT',
  bert: 'BERT',
  glm: 'GLM',
  gpt: 'GPT',
  longcat: 'LongCat',
  oss: 'OSS',
  qwen: 'Qwen',
  qwen3: 'Qwen3',
  stt: 'STT',
  tts: 'TTS',
  vl: 'VL',
};

function familyLabel(family: string): string {
  return family
    .split(/[_-]/)
    .filter(Boolean)
    .map((token) => FAMILY_TOKEN_LABELS[token.toLowerCase()]
      ?? `${token.charAt(0).toUpperCase()}${token.slice(1)}`)
    .join(' ');
}

/* ---------- component ---------- */

/** Render model discovery with separate source selection and catalog filtering. */
export function ModelBrowser({
  heading,
  defaultFitsOnly = false,
  onClose,
  models,
  catalogState = 'ready',
  selectedModelId,
  favorites,
  recentModelIds,
  existingModelIds = new Set(),
  canModelFit,
  getModelFitStatus,
  onSelect,
  onToggleFavorite,
  onShowInfo,
  onAddModel,
  activeDownloads,
  onLaunch,
  onCancelDownload,
  downloadStatusMap,
  instanceStatuses,
  mode = 'launch',
  hfSearchResults,
  hfTrendingModels,
  hfIsSearching,
  onHfSearch,
  mlxOnly = false,
  onToggleMlxOnly,
  getBurstInfo,
  getHfBurstInfo,
  fleetMemoryBytes,
  onHfLoadMore,
  hfTask = null,
  onHfTaskChange,
}: ModelBrowserProps) {
  const { t } = useSkulkTranslation();
  const searchContainer = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const focusSearch = (event: KeyboardEvent) => {
      if (event.key !== '/' || event.ctrlKey || event.metaKey || event.altKey || event.defaultPrevented || event.isComposing) return;
      const target = event.target;
      if (target instanceof HTMLElement && (target.closest('input, textarea, select') || target.isContentEditable)) return;
      const input = searchContainer.current?.querySelector('input');
      // Nested placement can retain this browser hidden; it must not steal focus.
      if (!input?.getClientRects().length) return;
      event.preventDefault();
      input.focus();
    };
    window.addEventListener('keydown', focusSearch);
    return () => window.removeEventListener('keydown', focusSearch);
  }, []);
  const [fitsOnly, setFitsOnly] = useState(defaultFitsOnly);
  const [source, setSource] = useState<'catalog' | 'huggingface'>('catalog');
  const picker = useModelPicker({
    models,
    favorites,
    recentModelIds,
    canModelFit,
    getModelFitStatus,
    downloadStatusMap,
    instanceStatuses,
  });

  const catalogGroups = useMemo(() => groupModels(models), [models]);
  const isHf = source === 'huggingface';

  const hasActiveFilters =
    picker.filters.capabilities.length > 0 ||
    picker.filters.sizeRange !== null ||
    picker.filters.downloadedOnly ||
    picker.filters.readyOnly;

  // Hugging Face task filters offered on the search tab: the slice of the
  // Hub typology Skulk users act on, labeled in the catalog's vocabulary.
  const hfTaskOptions = [
    { tag: 'text-generation', label: t('modelBrowser.taskText', 'Text') },
    { tag: 'image-text-to-text', label: t('modelBrowser.taskVision', 'Vision') },
    { tag: 'automatic-speech-recognition', label: t('modelBrowser.taskStt', 'STT') },
    { tag: 'text-to-speech', label: t('modelBrowser.taskTts', 'TTS') },
    { tag: 'sentence-similarity', label: t('modelBrowser.taskEmbedding', 'Embedding') },
    { tag: 'text-to-image', label: t('modelBrowser.taskImageGen', 'Image gen') },
  ];

  const hfModelsRaw = (hfSearchResults && hfSearchResults.length > 0)
    ? hfSearchResults
    : (picker.searchQuery.trim() ? [] : hfTrendingModels ?? []);

  // Fleet-first ordering: stable partition so favorites/recents/popularity
  // order survives inside each half. A group is locally placeable when ANY
  // of its variants is; rows we can make no claim about stay with the
  // placeable half rather than being demoted on a guess.
  const groupIsBurst = (g: ModelGroup) =>
    getBurstInfo !== undefined && g.variants.every((v) => getBurstInfo(v.id) !== null);
  const fitsGroup = (group: ModelGroup) => group.variants.some(variant => getModelFitStatus(variant.id) === 'fits_now' || getModelFitStatus(variant.id) === 'fits_cluster_capacity') && !groupIsBurst(group);
  const visibleGroups = fitsOnly ? picker.filteredGroups.filter(fitsGroup) : picker.filteredGroups;
  const localGroups = visibleGroups.filter((g) => !groupIsBurst(g));
  const burstGroups = visibleGroups.filter(groupIsBurst);

  const hfIsBurst = (m: HuggingFaceModel) =>
    getHfBurstInfo !== undefined && getHfBurstInfo(m) !== null;
  const hfLocal = hfModelsRaw.filter((m) => !hfIsBurst(m));
  const hfBurst = hfModelsRaw.filter(hfIsBurst);
  const hfModels = hfModelsRaw;

  const burstSectionHeader = (
    <SectionHeader style={{ paddingTop: 12, display: 'flex', alignItems: 'center', gap: 6 }}>
      {t('modelBrowser.needsBurst', 'Needs burst capacity')}
      <InfoTooltip
        size={13}
        placement="right"
        delay={100}
        content={
          <div style={{ maxWidth: 280 }}>
            {t(
              'modelBrowser.needsBurstExplainer',
              'These models will not fit on your local hardware, either by size or because no local node runs their artifact format. Serving one means adding remote resources to the fabric, such as a cloud GPU node. Automated burst provisioning arrives in a follow-up release.',
            )}
          </div>
        }
      />
    </SectionHeader>
  );

  const addAndDownload = async (modelId: string, ggufFile?: string | null) => {
    const added = await onAddModel?.(modelId, ggufFile);
    if (added === false) return;
    if (typeof added === 'object') {
      // A quant can have its own alias and a shard group starts at part one.
      onSelect(added.id, added.artifact_file ?? ggufFile, added.source_revision);
    } else {
      onSelect(modelId, ggufFile);
    }
  };

  const renderHfItem = (m: HuggingFaceModel) => (
    <HuggingFaceResultItem
      key={m.id}
      model={m}
      isAdded={models.some((mod) => mod.id === m.id)}
      isInStore={existingModelIds.has(m.id) && !m.matched_file}
      isAdding={false}
      burst={getHfBurstInfo?.(m) ?? null}
      fleetMemoryBytes={fleetMemoryBytes}
      onSelectQuant={(ggufFile) => addAndDownload(m.id, ggufFile)}
      onAdd={() => addAndDownload(m.id, m.matched_file)}
      onSelect={() => m.matched_file ? addAndDownload(m.id, m.matched_file) : onSelect(m.id, m.matched_file)}
    />
  );

  const renderGroup = (g: ModelGroup) => (
    <ModelPickerGroup
      key={g.id}
      group={g}
      isExpanded={picker.expandedGroups.has(g.id)}
      isFavorite={favorites.has(g.id)}
      selectedModelId={selectedModelId}
      canModelFit={canModelFit}
      getModelFitStatus={getModelFitStatus}
      onToggleExpand={() => picker.toggleExpanded(g.id)}
      onSelectModel={onSelect}
      onToggleFavorite={onToggleFavorite}
      onShowInfo={onShowInfo}
      activeDownloads={activeDownloads}
      onLaunch={onLaunch}
      onCancelDownload={onCancelDownload}
      downloadStatusMap={downloadStatusMap}
      instanceStatuses={instanceStatuses}
      mode={mode}
      getBurstInfo={getBurstInfo}
      fleetMemoryBytes={fleetMemoryBytes}
    />
  );

  return (
    <Container>
      {/* Main content */}
      <Main>
        {/* Toolbar */}
        <Toolbar>
          {heading && <h2 style={{ flex: '0 0 auto', fontSize: 18 }}>{heading}</h2>}
          <SearchContainer ref={searchContainer}>
          <SearchBar
            value={picker.searchQuery}
            onChange={(q) => {
              picker.setSearchQuery(q);
              if (isHf && onHfSearch) onHfSearch(q);
            }}
            placeholder={isHf
              ? (mlxOnly
                  ? t('modelBrowser.searchMlxCommunity', 'Search mlx-community...')
                  : t('modelBrowser.searchHuggingFace', 'Search all of Hugging Face...'))
              : t('modelBrowser.searchModels', 'Search supported models...')}
            autoFocus
            ariaLabel={t('modelBrowser.searchAriaLabel', 'Search models')}
          />
          {!picker.searchQuery && <kbd aria-hidden="true">/</kbd>}
          </SearchContainer>
      <SourceSwitcher role="group" aria-label={t('modelBrowser.source', 'Model source')}>
        <SourceButton
          type="button"
          aria-pressed={!isHf}
          $active={!isHf}
          onClick={() => {
            setSource('catalog');
            picker.setSelectedFamily(null);
          }}
        >
          {t('modelBrowser.supported', 'Supported')}
        </SourceButton>
        <SourceButton
          type="button"
          aria-pressed={isHf}
          $active={isHf}
          onClick={() => {
            setSource('huggingface');
            if (picker.searchQuery.trim() && onHfSearch) {
              onHfSearch(picker.searchQuery);
            }
          }}
        >
          {t('modelBrowser.huggingFace', 'Hugging Face')}
        </SourceButton>
      </SourceSwitcher>

          {onClose && <Button variant="ghost" icon aria-label={t('common.close', 'Close')} onClick={onClose}><FiX /></Button>}
          {isHf && onToggleMlxOnly && (
            <FilterBtn
              variant="outline"
              size="sm"
              $active={mlxOnly}
              onClick={() => {
                const nextMlxOnly = !mlxOnly;
                onToggleMlxOnly();
                if (picker.searchQuery.trim() && onHfSearch) {
                  onHfSearch(picker.searchQuery, nextMlxOnly);
                }
              }}
            >
              {t('modelBrowser.mlxOnly', 'MLX only')}
            </FilterBtn>
          )}
          {(
            <FacetToggle
              variant="outline"
              size="sm"
              $active={hasActiveFilters}
              aria-expanded={picker.showFilters}
              onClick={() => picker.setShowFilters(!picker.showFilters)}
            >
              <FilterIcon />
              {t('modelBrowser.filters', 'Filters')}
            </FacetToggle>
          )}
        </Toolbar>

        <FacetLayout>
        <Facets $open={picker.showFilters} aria-label={t('modelBrowser.facets', 'Model filters')}>
        {/* Hugging Face task scope */}
        {isHf && onHfTaskChange && (
          <FamilyRail role="group" aria-label={t('modelBrowser.taskScope', 'Filter Hugging Face results by task')}>
            <FamilyChip
              type="button"
              $active={hfTask === null}
              aria-pressed={hfTask === null}
              onClick={() => onHfTaskChange(null)}
            >
              {t('modelBrowser.allFamilies', 'All')}
            </FamilyChip>
            {hfTaskOptions.map(({ tag, label }) => (
              <FamilyChip
                key={tag}
                type="button"
                $active={hfTask === tag}
                aria-pressed={hfTask === tag}
                onClick={() => onHfTaskChange(tag)}
              >
                {label}
              </FamilyChip>
            ))}
          </FamilyRail>
        )}

        {/* Catalog family scope */}
        {!isHf && (
          <FamilyRail role="group" aria-label={t('modelBrowser.catalogScope', 'Filter supported models by family')}>
            <FacetHeading>{t('modelInfo.family', 'Family')}</FacetHeading>
            <FamilyChip
              type="button"
              data-count={catalogGroups.length}
              $active={picker.selectedFamily === null}
              aria-pressed={picker.selectedFamily === null}
              onClick={() => picker.setSelectedFamily(null)}
            >
              {t('modelBrowser.allFamilies', 'All')}
            </FamilyChip>
            {picker.hasFavorites && (
              <FamilyChip
                type="button"
                $active={picker.selectedFamily === 'favorites'}
                aria-pressed={picker.selectedFamily === 'favorites'}
                onClick={() => picker.setSelectedFamily('favorites')}
              >
                {t('familySidebar.favorites', 'Favorites')}
              </FamilyChip>
            )}
            {picker.hasRecents && (
              <FamilyChip
                type="button"
                $active={picker.selectedFamily === 'recents'}
                aria-pressed={picker.selectedFamily === 'recents'}
                onClick={() => picker.setSelectedFamily('recents')}
              >
                {t('familySidebar.recent', 'Recent')}
              </FamilyChip>
            )}
            {picker.uniqueFamilies.map((family) => (
              <FamilyChip
                key={family}
                data-count={catalogGroups.filter(group => group.family === family).length}
                type="button"
                $active={picker.selectedFamily === family}
                aria-pressed={picker.selectedFamily === family}
                onClick={() => picker.setSelectedFamily(family)}
              >
                {familyLabel(family)}
              </FamilyChip>
            ))}
          </FamilyRail>
        )}


        {!isHf && <ModelFilterPopover inline fitsOnly={fitsOnly} onFitsOnlyChange={setFitsOnly} filters={picker.filters} onChange={picker.setFilters} onClear={picker.clearFilters} onClose={() => picker.setShowFilters(false)} />}
        </Facets>
        {/* List */}
        <ListArea>
          {!isHf && catalogState === 'ready' && <SectionHeader>{t('modelBrowser.resultCount', '{count} model groups', { count: visibleGroups.length })}</SectionHeader>}
          {!isHf && <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', padding: '0 16px 8px' }}>
            {fitsOnly && <Button size="sm" onClick={() => setFitsOnly(false)}>{t('modelBrowser.fitsOnly', 'Fits this cluster')} <FiX aria-hidden="true" /></Button>}
            {picker.selectedFamily && <Button size="sm" onClick={() => picker.setSelectedFamily(null)}>{familyLabel(picker.selectedFamily)} <FiX aria-hidden="true" /></Button>}
            {picker.filters.capabilities.map(capability => <Button key={capability} size="sm" onClick={() => picker.setFilters({ ...picker.filters, capabilities: picker.filters.capabilities.filter(value => value !== capability) })}>{capability.replaceAll('_', ' ')} <FiX aria-hidden="true" /></Button>)}
            {picker.filters.sizeRange && <Button size="sm" onClick={() => picker.setFilters({ ...picker.filters, sizeRange: null })}>{t('common.size', 'Size')} <FiX aria-hidden="true" /></Button>}
            {picker.filters.downloadedOnly && <Button size="sm" onClick={() => picker.setFilters({ ...picker.filters, downloadedOnly: false })}>{t('modelPickerGroup.inStore', 'In store')} <FiX aria-hidden="true" /></Button>}
            {picker.filters.readyOnly && <Button size="sm" onClick={() => picker.setFilters({ ...picker.filters, readyOnly: false })}>{t('modelBrowser.readyNow', 'Ready now')} <FiX aria-hidden="true" /></Button>}
          </div>}

          {isHf ? (
            /* HuggingFace results */
            <>
              {hfIsSearching && (
                <EmptyMsg>
                  <Spinner size={20} />
                  {t('modelBrowser.searching', 'Searching...')}
                </EmptyMsg>
              )}
              {!hfIsSearching && hfModels.length === 0 && picker.searchQuery && (
                <EmptyMsg>{t('modelBrowser.noResultsFound', 'No results found')}</EmptyMsg>
              )}
              {!hfIsSearching && hfModels.length > 0 && (
                <>
                  {!picker.searchQuery.trim() && (
                    <SectionHeader>{t('modelBrowser.trending', 'Trending')}</SectionHeader>
                  )}
                  <ListCard>
                    {hfLocal.map((m) => renderHfItem(m))}
                  </ListCard>
                  {onHfLoadMore && (
                    <MoreRow>
                      <Button variant="outline" size="sm" onClick={onHfLoadMore}>
                        {t('modelBrowser.showMore', 'Show more')}
                      </Button>
                    </MoreRow>
                  )}
                  {hfBurst.length > 0 && (
                    <>
                      {burstSectionHeader}
                      <ListCard>
                        {hfBurst.map((m) => renderHfItem(m))}
                      </ListCard>
                    </>
                  )}
                </>
              )}
            </>
          ) : (
            /* Curated catalog groups */
            <>
              {mode === 'store-download' && localGroups.length > 0 && (
                <ListCard>
                  {localGroups.map(renderGroup)}
                </ListCard>
              )}
              {mode === 'store-download' && burstGroups.length > 0 && (
                <>
                  {burstSectionHeader}
                  <ListCard>
                    {burstGroups.map(renderGroup)}
                  </ListCard>
                </>
              )}
              {mode !== 'store-download' && picker.recommendedGroups.length > 0 && (
                <>
                  <SectionHeader>{t('modelBrowser.recommended', 'Fits this cluster')}</SectionHeader>
                  <ListCard>
                    {picker.recommendedGroups.map(renderGroup)}
                  </ListCard>
                </>
              )}
              {mode !== 'store-download' && !fitsOnly && picker.otherGroups.length > 0 && (
                <>
                  {picker.recommendedGroups.length > 0 && (
                    <SectionHeader style={{ paddingTop: 12 }}>{t('modelBrowser.other', 'Other')}</SectionHeader>
                  )}
                  <ListCard>
                    {picker.otherGroups.map(renderGroup)}
                  </ListCard>
                </>
              )}
              {visibleGroups.length === 0 && (
                <EmptyMsg role="status">
                  {catalogState === 'loading'
                    ? t('modelBrowser.loadingModels', 'Loading models…')
                    : catalogState === 'failed'
                    ? t('modelBrowser.modelsFailed', 'The model list could not be loaded. Close this window and open it again to retry.')
                    : picker.searchQuery
                    ? t('modelBrowser.noModelsMatch', 'No models match your search')
                    : t('modelBrowser.noModelsAvailable', 'No models available')}
                </EmptyMsg>
              )}
            </>
          )}
        </ListArea>
        </FacetLayout>
      </Main>
    </Container>
  );
}

const FacetToggle = styled(FilterBtn)`
  @media (min-width: 769px) { display: none; }
`;
