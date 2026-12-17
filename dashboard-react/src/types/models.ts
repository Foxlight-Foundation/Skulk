/** Dashboard-friendly model metadata derived from the Skulk model catalog. */
export interface ReasoningCapabilityInfo {
  supports_toggle?: boolean;
  supports_budget?: boolean;
  format?: string;
  default_effort?: string;
  disabled_effort?: string;
}

/** Optional declarative modality metadata copied from a model card. */
export interface ModalitiesCapabilityInfo {
  supports_audio_input?: boolean;
  supports_native_multimodal?: boolean;
}

/** Optional declarative speech metadata copied from a model card. */
export interface AudioCapabilityInfo {
  kind?: string;
  default_response_format?: string;
  response_formats?: string[];
  supports_streaming?: boolean;
  supports_realtime?: boolean;
  supports_voice_listing?: boolean;
  default_voice?: string | null;
  voices?: string[];
  supports_reference_audio?: boolean;
  supports_translation?: boolean;
  sample_rates?: number[];
}

/** Optional declarative tool-calling metadata copied from a model card. */
export interface ToolingCapabilityInfo {
  supports_tool_calling?: boolean;
  builtin_tools?: string[];
  tool_call_format?: string;
}

/** Optional declarative runtime hints copied from a model card. */
export interface RuntimeCapabilityInfo {
  prompt_renderer?: string;
  output_parser?: string;
}

/** Normalized runtime capability contract returned by `/v1/models`. */
export interface ResolvedModelCapabilities {
  family: string;
  supports_thinking: boolean;
  supports_thinking_toggle: boolean;
  supports_thinking_budget: boolean;
  default_reasoning_effort: string;
  disabled_reasoning_effort: string;
  /**
   * Reasoning efforts the model accepts while thinking, lowest first. Empty or
   * absent means the model has no effort scale of its own.
   */
  reasoning_effort_levels?: string[];
  /** Whether the model expects earlier turns' reasoning in the conversation it is sent. */
  preserve_reasoning_history?: boolean;
  thinking_format: string;
  supports_image_input: boolean;
  supports_audio_input: boolean;
  supports_speech_synthesis: boolean;
  supports_transcription: boolean;
  supports_speech_translation: boolean;
  supports_audio_output: boolean;
  supports_realtime_audio: boolean;
  default_audio_response_format?: string | null;
  audio_response_formats: string[];
  supports_tool_calling: boolean;
  builtin_tools: string[];
  tool_call_format: string;
  prompt_renderer: string;
  output_parser: string;
  supports_native_multimodal: boolean;
}

/** Open signed model/artifact capability independent of engine availability. */
export interface RegistryCapabilityClaim {
  capability_id: string;
  scope: 'model' | 'artifact';
  status: 'claimed' | 'observed' | 'complete' | 'incomplete' | 'unknown';
  source: 'upstream_structured' | 'artifact_manifest' | 'agent_analysis';
  confidence: number;
  evidence_urls: string[];
  reviewer_model?: string | null;
  input_modalities: string[];
  output_modalities: string[];
  details: Record<string, unknown>;
}

/** Active signed engine/build compatibility decision for an exact artifact. */
export interface RegistryEngineSupportClaim {
  claim_id: string;
  engine: string;
  engine_build: string;
  architecture: string;
  artifact_format: string;
  artifact_card_id?: string | null;
  quantization?: string | null;
  capability_id: string;
  status: 'supported' | 'experimental' | 'unsupported';
  evidence_kind: 'upstream_compatibility' | 'load_qualification' | 'feature_qualification';
  evidence_trust: string;
  source_url: string;
  source_sha256: string;
  rationale: string;
  hardware_classes: string[];
  supersedes_claim_id?: string | null;
}

/** Image geometry and sampling contract returned by the model catalog. */
export interface ImageCapabilityInfo {
  /** Exact native image checkpoint family. */
  family: 'qwen_image_21' | 'qwen_image_21_turbo' | 'flux_2_klein_4b' | 'flux_3_klein' | 'flux_3_klein_base' | 'moss_image' | 'z_image_turbo' | 'sdxl';
  defaultWidth: number;
  defaultHeight: number;
  dimensionMultiple: number;
  maxPixels: number;
  maxReferenceImages: number;
  supportsAlpha: boolean;
  defaultSteps: number;
  defaultGuidance: number;
  fixedSigmas: readonly number[];
}

/** Complete dashboard-facing model metadata entry returned by the model catalog. */
export interface ModelInfo {
  id: string;
  /** Cached owner-delegated inference, separate from mounted capacity. */
  inference_capability?: {
    contract: string;
    processing_domain: 'local' | 'private_site' | 'external';
    usage: 'none' | 'included_only' | 'credits_possible' | 'unknown';
    usage_label: string;
    usage_url: string | null;
    expires_at: number;
    /** Provider-declared features narrowed by this integration's owner policy. */
    features?: Array<'image_input' | 'function_tools' | 'reasoning_toggle' | 'text_file_input' | 'pdf_input'>;
    /** Explicit independently authorized continuation destination, separate from gateway chat. */
    continuation?: {
      contract: 'chat.continuation@0.1.0';
      authorization: 'caller.ed25519@0.1.0';
      callable_version: '0.1.0';
      proof_header: 'Skulk-Continuation-Proof';
      receipt_path: '/v1/chat/continuation/receipt';
      /** Explicit native transport selector, independent of the application proof target. */
      native_model?: string;
      target: import('../store/chatContinuation').ContinuationTarget;
    };
  } | null;
  name?: string;
  context_length?: number;
  tags?: string[];
  storage_size_megabytes?: number;
  base_model?: string;
  artifact_repository?: string;
  artifact_file?: string | null;
  registry_card_id?: string | null;
  registry_snapshot_id?: string | null;
  registry_provenance?: 'foxlight' | 'agent' | 'community' | null;
  registry_architecture?: string | null;
  capability_claims?: RegistryCapabilityClaim[];
  engine_support?: RegistryEngineSupportClaim[];
  catalog_source?: 'registry' | 'installed' | 'custom';
  /** @deprecated Current cards are authorized by signed publication, explicit addition, or an installed card recorded from an earlier release. */
  remote_code_approval_required?: boolean;
  /** @deprecated Identity from the retired secondary approval ceremony. */
  remote_code_trust_identity?: string | null;
  /** @deprecated Legacy compatibility state with no execution effect. */
  remote_code_approved_for_cluster?: boolean;
  /** @deprecated Use remote_code_approved_for_cluster. */
  remote_code_approved_on_this_node?: boolean;
  /** Whether the card entry path authorizes its selected repository code. */
  remote_code_automatically_trusted?: boolean;
  quantization?: string;
  supports_tensor?: boolean;
  capabilities?: string[];
  family?: string;
  is_custom?: boolean;
  tasks?: string[];
  hugging_face_id?: string;
  reasoning?: ReasoningCapabilityInfo;
  modalities?: ModalitiesCapabilityInfo;
  audio?: AudioCapabilityInfo;
  image?: ImageCapabilityInfo | null;
  tooling?: ToolingCapabilityInfo;
  runtime?: RuntimeCapabilityInfo;
  resolved_capabilities?: ResolvedModelCapabilities;
}

/** Model-card fields needed to decide whether the dashboard may open text chat. */
export interface ModelTextChatMetadata {
  tasks?: readonly string[];
  capabilities?: readonly string[];
  tags?: readonly string[];
  resolved_capabilities?: Partial<Pick<
    ResolvedModelCapabilities,
    'supports_speech_synthesis' | 'supports_transcription' | 'supports_speech_translation'
  >>;
}

/**
 * Return whether a model can be selected as the direct target of dashboard text chat.
 *
 * Text generation wins for multi-capability models. Speech-only and embedding-only
 * models remain available to their dedicated APIs and chat voice controls without
 * being offered as `/v1/chat/completions` targets.
 */
export function modelSupportsTextChat(model: ModelTextChatMetadata | undefined): boolean {
  if (!model) return true;

  const tasks = new Set(model.tasks ?? []);
  if (tasks.has('TextGeneration')) return true;
  if (tasks.has('TextEmbedding')) return false;
  if (
    tasks.has('TextToSpeech')
    || tasks.has('SpeechToText')
    || tasks.has('SpeechTranslation')
  ) {
    return false;
  }

  const capabilities = new Set([...(model.capabilities ?? []), ...(model.tags ?? [])]);
  if (capabilities.has('embedding')) return false;
  if (capabilities.has('text')) return true;

  const resolved = model.resolved_capabilities;
  return !(
    capabilities.has('tts')
    || capabilities.has('stt')
    || resolved?.supports_speech_synthesis
    || resolved?.supports_transcription
    || resolved?.supports_speech_translation
  );
}

/** Group of related model variants shown as one family in the picker UI. */
export interface ModelGroup {
  id: string;
  name: string;
  capabilities: string[];
  family: string;
  variants: ModelInfo[];
  smallestVariant: ModelInfo;
  hasMultipleVariants: boolean;
}

/** Filter state for the dashboard model picker. */
export interface FilterState {
  capabilities: string[];
  sizeRange: { min: number; max: number } | null;
  downloadedOnly: boolean;
  readyOnly: boolean;
}

export const EMPTY_FILTERS: FilterState = {
  capabilities: [],
  sizeRange: null,
  downloadedOnly: false,
  readyOnly: false,
};

export type ModelFitStatus = 'fits_now' | 'fits_cluster_capacity' | 'too_large';

/** Availability of a model across nodes or store-backed downloads. */
export interface DownloadAvailability {
  available: boolean;
  nodeNames: string[];
  nodeIds: string[];
}

/** UI-friendly summary of whether a model is already launched and ready. */
export interface InstanceStatus {
  status: string;
  statusClass: string;
}

/** Lightweight search result returned by the Hugging Face search API. */
export interface HuggingFaceModel {
  id: string;
  author: string;
  downloads: number;
  likes: number;
  last_modified: string;
  tags: string[];
  /** Exact repo-relative GGUF path matched by a filename search. */
  matched_file?: string | null;
  /** Hugging Face task tag (text-generation, image-text-to-text, ...). */
  pipeline_tag?: string | null;
  /** Framework the repository targets (transformers, diffusers, mlx, gguf). */
  library_name?: string | null;
  /** True when the license must be accepted and a token presented to download. */
  gated?: boolean;
  /** License identifier from the model card. */
  license?: string | null;
  /** Total parameter count from safetensors/GGUF metadata. */
  param_count?: number | null;
  /** Exact total artifact bytes from GGUF metadata. */
  total_file_size?: number | null;
  /** Context window from GGUF metadata. */
  context_length?: number | null;
  /** Parent repository this model derives from, when tagged. */
  base_model_repo?: string | null;
  /** Derivation kind: finetune, quantized, merge, or adapter. */
  base_model_relation?: string | null;
  /** arXiv paper identifiers tagged on the repository. */
  arxiv_ids?: string[];
  /** ISO 639-1 language tags declared on the repository. */
  languages?: string[];
  /** Model architecture from repository config or GGUF metadata. */
  architecture?: string | null;
}

/** Progress snapshot for a download shown in the dashboard. */
export interface DownloadProgress {
  totalBytes: number;
  downloadedBytes: number;
  speed: number;
  etaMs: number;
  percentage: number;
  completedFiles: number;
  totalFiles: number;
  files: Array<{
    name: string;
    totalBytes: number;
    downloadedBytes: number;
  }>;
}

/** An engine a placement installs on its node before the model can load. */
export interface PlacementEngineInstall {
  /** Engine that installs on demand, such as `vllm` or `comfy`. */
  engine: string;
  /** Nodes in the placement that install it first. */
  node_ids: string[];
  /** Approximate download the install adds on each node. */
  approximate_download_bytes: number;
  /** Server-written notice, used for engines the dashboard has no wording for. */
  detail: string;
}

/** Placement preview returned by the Skulk placement preview endpoint. */
export interface PlacementPreview {
  /** Engine tags resolved for this shape, absent on older hosts. */
  resolved_backends?: string[];
  model_id: string;
  sharding: 'Pipeline' | 'Tensor';
  instance_meta: 'MlxRing' | 'MlxJaccl' | 'LlamaRpc';
  instance: unknown | null;
  memory_delta_by_node: Record<string, number> | null;
  error: string | null;
  /** Stable failure category for an unavailable preview. */
  error_code?:
    | 'no_valid_placement'
    | 'placement_info_pending'
    | 'model_code_approval_required'
    | null;
  /** @deprecated Compatibility detail emitted only by older Skulk nodes. */
  trust_requirement?: string | null;
  /** Whether card compatibility or the signed engine matrix admitted the backend. */
  compatibility_source?: 'card' | 'signed_engine_support' | null;
  /** Signed claims applicable when the matrix admitted the placement. */
  support_claim_ids?: string[];
  /** Operator-readable missing artifact, engine/build, or platform detail. */
  compatibility_detail?: string | null;
  /** Set when this placement first installs an on-demand engine, so placing
   * it takes longer than usual. */
  engine_install?: PlacementEngineInstall | null;
  /** Per-host alternative to the ranked pick: a single-node placement on a
   * host that passes admission but lost the planner ranking (#557). */
  alternative?: boolean;
  /** Largest context window this placement holds; a larger request is refused. */
  max_context_tokens?: number | null;
  /** Window an unspecified launch gets: the fleet default for engines that
   * reserve at load, otherwise the maximum. */
  default_context_tokens?: number | null;
  /** Whether the engine reserves the whole window's KV memory at load. */
  reserves_context_at_load?: boolean;
  /** Estimated KV bytes per token of window across the placement. */
  kv_bytes_per_token?: number | null;
}

/** All known capability tags. */
export const CAPABILITIES = [
  'text',
  'thinking',
  'code',
  'vision',
  'image_gen',
  'image_edit',
  'video_gen',
  'embedding',
  'tts',
  'stt',
] as const;

export type Capability = (typeof CAPABILITIES)[number];

/** Size range presets for the filter popover. */
export const SIZE_RANGES = [
  { min: 0, max: 10 * 1024 },
  { min: 10 * 1024, max: 50 * 1024 },
  { min: 50 * 1024, max: 200 * 1024 },
  { min: 200 * 1024, max: Infinity },
] as const;

export type PickerMode = 'launch' | 'store-download';

function isKnownCapability(value: string): value is Capability {
  return (CAPABILITIES as readonly string[]).includes(value);
}

function modelFilterCapabilities(model: ModelInfo): string[] {
  const capabilities = new Set<string>();
  for (const value of model.capabilities ?? []) {
    if (isKnownCapability(value)) capabilities.add(value);
  }
  for (const value of model.tags ?? []) {
    if (isKnownCapability(value)) capabilities.add(value);
  }
  const resolved = model.resolved_capabilities;
  if (resolved?.supports_speech_synthesis) capabilities.add('tts');
  if (resolved?.supports_transcription || resolved?.supports_speech_translation) {
    capabilities.add('stt');
  }
  return Array.from(capabilities);
}

/**
 * Group model variants by base model (or model id if no base model is present).
 * Variants are sorted by size ascending so the UI can show the smallest representative first.
 */
export function groupModels(models: ModelInfo[]): ModelGroup[] {
  const map = new Map<string, ModelInfo[]>();
  for (const m of models) {
    const key = m.base_model || m.id;
    const existing = map.get(key);
    if (existing) existing.push(m);
    else map.set(key, [m]);
  }

  return Array.from(map.entries()).map(([key, variants]) => {
    const sorted = [...variants].sort(
      (a, b) => (a.storage_size_megabytes ?? 0) - (b.storage_size_megabytes ?? 0),
    );
    const first = sorted[0];
    return {
      id: key,
      name: first.name ?? first.id,
      capabilities: Array.from(
        new Set(sorted.flatMap((variant) => modelFilterCapabilities(variant))),
      ),
      family: first.family ?? '',
      variants: sorted,
      smallestVariant: first,
      hasMultipleVariants: sorted.length > 1,
    };
  });
}
