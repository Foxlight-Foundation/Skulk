# pyright: reportAny=false
"""
Skulk cluster configuration schema — ``skulk.yaml`` (legacy name ``skulk.yaml`` still honored).

Overview
--------
This module defines the Pydantic models for ``skulk.yaml``, the optional
cluster-level configuration file for Skulk.  The file is placed alongside
the project root on **every node** in the cluster.  If the file is absent,
Skulk behaves identically to the zero-config default.

The ``model_store`` section is the first feature gated by this config.  The
design deliberately leaves room for future sections (e.g. networking tuning,
custom inference backends, cluster-level resource policies) without breaking
existing deployments.

Model store design summary
--------------------------
Without a model store every node independently downloads its assigned
model shard from HuggingFace at inference time.  For a small home cluster
this means:

* Redundant external bandwidth — every node pulls the same files.
* Slow cold starts on large models (30B+).
* Version drift between nodes.
* No offline capability after the first run.

The model store solves this by designating one node as the **store host**.
The store host serves model files to all other nodes over HTTP on the local
network (typically Thunderbolt or 10 GbE).  Worker nodes stage their
assigned shard to node-local storage before MLX loads it.  MLX always
receives a **local filesystem path** — the inference stack is completely
unaware the store exists.

HuggingFace is used as a fallback when a model is not yet in the store (if
``download.allow_hf_fallback`` is ``true``).  For air-gapped deployments set
it to ``false`` to ensure all models come from the store.

Configuration file location
---------------------------
``skulk.yaml`` must be placed at the **same relative path on every node**
(alongside the project root).  Node-specific behaviour is handled via
``node_overrides`` keyed by hostname or node_id rather than per-node files.

Example ``skulk.yaml``::

    model_store:
      enabled: true
      store_host: mac-studio-1    # hostname of the node with attached storage
      store_port: 12415
      store_path: /Volumes/ModelStore/models

      download:
        allow_hf_fallback: true

      staging:
        enabled: true
        node_cache_path: ~/.skulk/staging
        cleanup_on_deactivate: true       # evict staged copies on instance end
        staging_keep_recent_gb: 40        # but keep this much recently-used data

      node_overrides:
        mac-studio-1:
          staging:
            node_cache_path: /Volumes/ModelStore/models  # load directly from store
            cleanup_on_deactivate: false
"""

from __future__ import annotations

import hashlib
import os
import re
import socket
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Final, Literal, cast, final

import yaml
from loguru import logger
from pydantic import Field, ValidationError, field_validator, model_validator

from skulk.shared.constants import SKULK_DATA_HOME, SKULK_HOME_IS_SET
from skulk.shared.models.engine_memory_settings import (
    VLLM_DEFAULT_KV_CACHE_DTYPE,
    VLLM_KV_CACHE_DTYPE_ENV,
    VLLM_KV_CACHE_DTYPES,
    VllmKvCacheDtype,
)
from skulk.shared.models.llama_server_settings import (
    LLAMA_SERVER_DEFAULT_KV_CACHE_TYPE,
    LLAMA_SERVER_KV_CACHE_TYPE_ENV,
    LLAMA_SERVER_KV_CACHE_TYPES,
    LlamaServerKvCacheType,
)
from skulk.shared.models.memory_estimate import (
    MAX_REQUESTED_CONTEXT_TOKENS,
    MIN_REQUESTED_CONTEXT_TOKENS,
    SERVED_CONTEXT_DEFAULT_TOKENS,
)
from skulk.utils.pydantic_ext import FrozenModel
from skulk.utils.relay_origin import validate_relay_origin

# Keep the shipped listener outside the IANA dynamic/private range and the
# lower ephemeral ranges commonly used by Linux. A fresh macOS install failed
# to restart when mDNSResponder legitimately acquired the old 58080 default as
# an outbound source port before Skulk could bind it.
DEFAULT_MODEL_STORE_PORT: Final = 12415
_CONFIG_UPDATE_LOCK: Final = threading.RLock()


def _normalize_hostname(hostname: str) -> str:
    """Return a comparable hostname token.

    Hostname matching is intended to be user-friendly for the common macOS
    case where one surface reports ``kite3`` while config may use
    ``kite3.local``.  We therefore compare hostnames case-insensitively and
    ignore any trailing dot used in FQDN notation.
    """

    return hostname.strip().rstrip(".").lower()


def hostname_aliases(hostname: str) -> set[str]:
    """Return hostname aliases that should identify the same machine.

    The alias set includes the normalized hostname itself, the short hostname,
    and a ``.local`` variant for short names.  This keeps config matching
    stable across macOS host reporting differences without weakening node-id
    matching semantics.
    """

    normalized = _normalize_hostname(hostname)
    if not normalized:
        return set()

    aliases = {normalized}
    short_hostname = normalized.split(".", 1)[0]
    if short_hostname:
        aliases.add(short_hostname)
        aliases.add(f"{short_hostname}.local")
    return aliases


def normalized_hf_token(value: object) -> str | None:
    """Return a usable Hugging Face token from a config value, else ``None``.

    Whitespace is not a credential: downstream resolution strips tokens before
    use, so a whitespace-only value would ride the wire as "present", clobber
    a real local token on merge, and then resolve as blank. Every propagation
    guard (send and receive) must therefore treat it as absent.
    """
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


HF_TOKEN_USER_SET_MARKER = "_SKULK_HF_TOKEN_USER_SET"
"""Internal marker: ``HF_TOKEN`` was supplied by the operator at launch.

Same pattern as ``_SKULK_KV_BACKEND_USER_SET``: an operator-exported value
outranks config sync forever, while a value merely promoted from config may be
replaced when a newer fleet token arrives, so token rotation through Settings
actually converges without restarts.
"""


def stamp_hf_token_provenance() -> None:
    """Record at startup whether ``HF_TOKEN`` was operator-supplied.

    An inherited marker is trusted rather than recomputed: an in-place restart
    (``os.execv``) carries the previous process's environment, so a
    config-promoted ``HF_TOKEN`` would otherwise look operator-supplied after
    every ``/admin/restart`` and block rotation forever.
    """
    if HF_TOKEN_USER_SET_MARKER not in os.environ:
        os.environ[HF_TOKEN_USER_SET_MARKER] = "1" if "HF_TOKEN" in os.environ else ""


def promote_hf_token(value: object, *, source: str) -> bool:
    """Promote a config-carried token into ``HF_TOKEN`` when allowed.

    Normalizes first (whitespace never lands in the environment), refuses to
    touch an operator-supplied launch value, and otherwise replaces the
    current config-derived value so rotation takes effect without a restart.

    Args:
        value: The raw ``hf_token`` config value.
        source: Human-readable origin for the log line.

    Returns:
        Whether the environment was updated.
    """
    token = normalized_hf_token(value)
    if token is None:
        return False
    if os.environ.get(HF_TOKEN_USER_SET_MARKER) == "1":
        return False
    if os.environ.get("HF_TOKEN") == token:
        return False
    os.environ["HF_TOKEN"] = token
    logger.info(f"HF token updated from {source}")
    return True


def node_matches_store_host(
    store_host: str,
    node_id: str,
    hostname: str | None = None,
) -> bool:
    """Return whether the local node should consider itself the store host.

    Matching remains strict for libp2p peer IDs, while hostname matching is
    tolerant of short-name versus ``.local`` spelling differences.
    """

    if store_host == node_id:
        return True
    return _normalize_hostname(store_host) in hostname_aliases(
        hostname or socket.gethostname()
    )


DEFAULT_NODE_CACHE_PATH: Final = "~/.skulk/staging"
"""Where a node stages models when nothing says otherwise.

It is ``~/.skulk`` on every platform, Linux included, where Skulk's data
folder is an XDG one: nodes there have staged under ``~/.skulk`` since staging
existed, and moving the default would strand every copy they hold."""

STAGING_DIRECTORY_NAME: Final = "staging"
"""Folder inside a moved home that holds that node's staged models."""


def default_node_cache_path() -> str:
    """Return the staging folder for a node whose settings name none.

    A node whose home was moved with ``SKULK_HOME`` stages inside that home.
    Without this, a second node on one machine staged into the first node's
    folder: a fresh second node's own model store then imported every model
    the first had staged, and either node's cleanup could delete the other's
    copies. Every other node keeps ``~/.skulk/staging``, exactly as before.

    Returns:
        The default ``node_cache_path``. A path written in ``skulk.yaml``
        always takes its place.
    """
    if SKULK_HOME_IS_SET:
        return str(SKULK_DATA_HOME / STAGING_DIRECTORY_NAME)
    return DEFAULT_NODE_CACHE_PATH


@final
class StagingNodeConfig(FrozenModel):
    """Per-node staging configuration.

    Controls where model files are staged on the node-local filesystem
    before MLX loads them, and whether those files are cleaned up when
    the model instance is deactivated.

    Attributes:
        enabled: When ``False`` staging is skipped entirely and MLX loads
            directly from the store path (only useful on the store host when
            ``node_cache_path == store_path``).
        node_cache_path: Absolute or ``~``-prefixed path to the directory
            where staged model files are written.  Each model occupies a
            subdirectory named ``<org>--<model>`` (e.g.
            ``mlx-community--Qwen3-30B-A3B-4bit``).  Defaults to
            ``~/.skulk/staging``, or to ``staging`` inside the node's home
            when ``SKULK_HOME`` moved it (see
            :func:`default_node_cache_path`).
        cleanup_on_deactivate: When ``True`` (the default), staged copies
            become eviction candidates when their model instance is shut
            down, and the staging directory is held to the
            ``staging_keep_recent_gb`` budget. Staged copies are cheap to
            recreate from the LAN store, while local disk on small-disk
            nodes is the scarce resource — unbounded staging filled two
            nodes to 58-70 GB and killed one of them during the 2026-06-06
            launch smoke. Set ``False`` to keep every staged copy and
            skip lifecycle cleanup. The independent pre-download capacity
            safety pass may still reclaim idle copies to keep a new transfer
            from filling the filesystem.
        staging_keep_recent_gb: Most-recently-used grace budget, in GiB.
            Eviction never reduces the staging cache below this much of
            recently used, not-in-use model data — so node crashes,
            restarts, and repeated place/delete cycles of the same model
            do not re-pay the staging copy every time. The pre-download
            capacity guard may override this grace budget. Set to ``0`` for
            strict lifecycle eviction.
    """

    enabled: bool = True
    node_cache_path: str = Field(default_factory=default_node_cache_path)
    cleanup_on_deactivate: bool = True
    staging_keep_recent_gb: float = Field(default=40.0, ge=0)


@final
class DownloadStoreConfig(FrozenModel):
    """Download policy for the model store.

    Attributes:
        allow_hf_fallback: When ``True`` (the default), nodes fall back to
            downloading from HuggingFace if a requested model is not present
            in the store, or if the store host is unreachable at the
            transport level (a store-answered "not present" routes through
            the store host; an unanswered store downloads directly, #657).
            Set to ``False`` for air-gapped clusters where all models must
            be pre-staged in the store.
    """

    allow_hf_fallback: bool = True


@final
class ReconciliationStoreConfig(FrozenModel):
    """Automatic node-cache inventory and canonical-store import policy."""

    enabled: bool = True
    inventory_only: bool = False
    interval_seconds: int = Field(default=300, ge=30)


@final
class NodeOverrideConfig(FrozenModel):
    """Per-node configuration overrides.

    Overrides are matched by **hostname** (``socket.gethostname()``) or by
    libp2p **node_id**.  The first match wins.  Unspecified fields fall back
    to the base configuration.

    Attributes:
        staging: Node-specific staging settings.  ``None`` means "use the
            base staging config unchanged".
    """

    staging: StagingNodeConfig | None = None


@final
class ModelStoreConfig(FrozenModel):
    """Configuration for the cluster-wide model store feature.

    All fields except ``store_host`` and ``store_path`` have sensible
    defaults so most clusters only need to set those two values.

    Attributes:
        enabled: Master switch.  ``False`` disables the store entirely even
            if the config file is present — useful for temporarily reverting
            to standard HF downloads without removing the file.
        store_host: Hostname or node_id of the node that hosts the model
            store.  Used only for identity resolution (determining whether
            this node is the store host).  Hostname matching accepts the
            usual short-name and ``.local`` variants for the same machine,
            while node_id matching remains exact.
        store_http_host: Hostname or IP address used by worker nodes to
            reach the store host over HTTP.  Defaults to ``store_host``
            when ``None``.  Set this when ``store_host`` is a libp2p peer
            ID (which is not a valid DNS name) so that workers can still
            resolve the HTTP address (e.g. ``mac-studio-1`` or
            ``192.168.1.10``).  At startup the store host replaces a
            hostname (or a loopback/link-local literal) here with its own
            best routable IPv4 before broadcasting it to the cluster, so a
            bare ``.local`` name cannot resolve to an unreachable Thunderbolt
            link-local address on peers; a routable IP literal is broadcast
            verbatim (see ``_routable_store_advertise_host`` in ``main.py``).
        store_port: HTTP port for ``ModelStoreServer`` on the store host.
            Must be reachable from all worker nodes.
        store_path: Absolute path to the model store root on the store host.
            All model directories live here as
            ``<store_path>/<org>--<model>/``.
        download: Download fallback policy.
        staging: Default staging config applied to all nodes that do not have
            a matching entry in ``node_overrides``.
        node_overrides: Per-node config overrides keyed by hostname or
            node_id.  Typically used to configure the store host to load
            directly from ``store_path`` instead of making a local copy.
    """

    enabled: bool = True
    store_host: str
    store_http_host: str | None = None
    store_port: int = DEFAULT_MODEL_STORE_PORT
    store_path: str
    download: DownloadStoreConfig = DownloadStoreConfig()
    staging: StagingNodeConfig = Field(default_factory=StagingNodeConfig)
    reconciliation: ReconciliationStoreConfig = ReconciliationStoreConfig()
    node_overrides: dict[str, NodeOverrideConfig] = {}

    @model_validator(mode="after")
    def _enabled_requires_identity(self) -> "ModelStoreConfig":  # pyright: ignore[reportUnusedFunction]
        """Refuse an enabled store whose identity fields are blank.

        ``store_host: ''`` matches no node, so no store server ever starts,
        and every client interpolates the empty host into ``http://:12415``
        URLs whose failure defeated the direct-HF fallback: nothing on the
        cluster could place a model that was not already staged, while every
        node looked healthy (#888). The shape reached real fleets through a
        dashboard settings save that materialized empty defaults, so the
        refusal fires at validation, which is both node startup and the
        Settings API's pre-persist check. Disagreement is loud by doctrine;
        running without a store is spelled ``enabled: false``.
        """
        if self.enabled and (
            not self.store_host.strip() or not self.store_path.strip()
        ):
            raise ValueError(
                "model_store.enabled is true but "
                + ("store_host" if not self.store_host.strip() else "store_path")
                + " is empty. Name the store host and its store_path, or set "
                "model_store.enabled: false to run without a store."
            )
        return self


@final
class TailscaleConnectivityConfig(FrozenModel):
    """Tailscale connectivity settings.

    When present and ``enabled`` is ``True``, Skulk queries tailscaled at
    startup, logs the node's Tailscale IP and tailnet name, and merges
    ``bootstrap_peers`` into the libp2p peer list so nodes can discover each
    other across the Tailscale overlay network.

    Attributes:
        enabled: Master switch.  ``False`` disables all Tailscale-aware
            behaviour while preserving the config section for reference.
        bootstrap_peers: libp2p multiaddrs using Tailscale IPs, e.g.
            ``/ip4/100.101.102.103/tcp/52416``.  These are merged with any
            peers supplied via ``--bootstrap-peers`` or
            ``SKULK_BOOTSTRAP_PEERS``.
    """

    enabled: bool = Field(
        default=True, description="Master switch for Tailscale-aware behaviour."
    )
    bootstrap_peers: list[str] = Field(
        default_factory=list,
        description="libp2p multiaddrs with Tailscale IPs, e.g. /ip4/100.x.x.x/tcp/52416.",
    )


@final
class RelayConnectivityConfig(FrozenModel):
    """Self-service relay registration for phone pairing.

    The pairing gateway registers one on-demand route with this relay the first
    time an operator pairs a phone, so the Skulk Operator app can reach the
    cluster from any network. The relay is content-blind: app traffic stays in
    TLS that terminates on the gateway.

    Attributes:
        enabled: Allow the gateway to register a route. ``False`` limits phone
            pairing to direct LAN or Tailscale URLs and hand-provisioned relay
            routes.
        registration_url: Relay origin to register with, such as
            ``https://relay.example``. ``None`` uses the build's default relay.
    """

    enabled: bool = Field(
        default=True,
        description=(
            "Allow the pairing gateway to register an on-demand relay route "
            "when an operator first pairs a phone."
        ),
    )
    registration_url: str | None = Field(
        default=None,
        description=(
            "Relay origin (https://host[:port]) to register with; unset uses "
            "the build's default relay."
        ),
    )

    @field_validator("registration_url")
    @classmethod
    def validate_registration_url(cls, value: str | None) -> str | None:
        """Accept only an HTTPS origin, or HTTP on loopback for development."""

        return None if value is None else validate_relay_origin(value)


@final
class ConnectivityConfig(FrozenModel):
    """Cluster connectivity settings.

    Attributes:
        tailscale: Tailscale overlay network settings.  ``None`` means the
            Tailscale integration is disabled.
        relay: Self-service relay registration for phone pairing. ``None``
            uses the defaults: registration allowed, build's default relay.
    """

    tailscale: TailscaleConnectivityConfig | None = None
    relay: RelayConnectivityConfig | None = None


@final
class ExperimentsConfig(FrozenModel):
    """Opt-in switches for in-development features.

    This section is meaningful only on nodes running with
    ``SKULK_ENABLE_EXPERIMENTAL_MODE``. Each flag defaults to ``False`` so
    released builds can carry unfinished work without exposing it by accident.

    Every speech flag has graduated: the whole section is currently
    deprecated compatibility surface, retained because the strict config
    (``extra="forbid"``) would otherwise refuse to start on an existing
    ``skulk.yaml`` that still carries it. Future experiments add fresh fields
    here rather than reusing the graduated names.

    Attributes:
        tts_streaming: Deprecated compatibility field. Stable TTS streaming is
            controlled by mounted model capability metadata; this value is
            accepted but ignored.
        stt_realtime: Deprecated compatibility field. Realtime STT is a stable
            capability selected from mounted model truth and runner readiness;
            this value is accepted but ignored.
        speech_translation: Deprecated compatibility field. Speech translation
            is a standard capability gated only by the mounted card declaring
            ``audio.supports_translation``; this value is accepted but ignored.
    """

    tts_streaming: bool = Field(
        default=False,
        description=(
            "Deprecated compatibility field; stable TTS streaming is controlled "
            "by mounted model capability metadata."
        ),
    )
    stt_realtime: bool = False
    speech_translation: bool = Field(
        default=False,
        description=(
            "Deprecated compatibility field; speech translation is standard "
            "and gated only by mounted model capability metadata."
        ),
    )


@final
class SkulkConfig(FrozenModel):
    """Root configuration model for ``skulk.yaml``.

    This is the top-level object parsed from the config file.  The design
    leaves room for future top-level sections without breaking existing
    deployments.

    Attributes:
        model_store: Model store configuration.  ``None`` when the section is
            absent, which means the model store feature is disabled.
        inference: Inference settings (KV cache backend).  ``None`` uses
            defaults.
        logging: Centralized logging configuration (enabled toggle, ingest
            URL).  ``None`` disables remote log shipping.
        connectivity: Cluster connectivity settings.  ``None`` means all
            connectivity options use their defaults (mDNS + CLI bootstrap peers
            only).
        experiments: Opt-in toggles for in-development features. These are
            inert unless ``SKULK_ENABLE_EXPERIMENTAL_MODE`` is also enabled on
            the node.
        telemetry: Field-telemetry consent and settings.  ``None`` means the
            operator has never been asked (nothing is queued or sent).
        intelligent_fabric: Intelligent-fabric (resident steward) settings.
            ``None`` means the mode is off.
        restart_recovery: Restart recovery settings. ``None`` means the
            defaults: models come back after a restart.
        engines: Engine package settings. ``None`` means the defaults: nodes
            install released engine builds only.
        model_trust: Deprecated persisted compatibility state from the retired
            secondary repository-code approval ceremony. Current execution
            authorization does not consult it.
        verified_weights: Optional Verify-Before-Load v1 cryptographic model
            admission policy (``disabled``, ``observe``, or ``enforce``).
            ``None`` preserves legacy disabled behavior.
        hf_token: HuggingFace API token.  Stripped from ``GET /config``
            responses for security.
    """

    model_store: ModelStoreConfig | None = None
    inference: "InferenceConfig | None" = None
    logging: "LoggingConfig | None" = None
    tracing: "TracingConfig | None" = None
    connectivity: ConnectivityConfig | None = None
    experiments: ExperimentsConfig | None = None
    telemetry: "TelemetryConfig | None" = None
    intelligent_fabric: "IntelligentFabricConfig | None" = None
    restart_recovery: "RestartRecoveryConfig | None" = None
    engines: "EnginesConfig | None" = None
    model_trust: "ModelTrustConfig | None" = None
    verified_weights: "VerifiedWeightsConfig | None" = None
    hf_token: str | None = None


@final
class ModelTrustConfig(FrozenModel):
    """Deprecated exact-card approval state retained for compatibility.

    Signed publication, explicit model addition, or bundled distribution is the
    current repository-code authorization boundary. Older nodes and clients may
    still persist this structure during a rolling upgrade, so the strict config
    reader accepts and preserves it without consulting it for execution.

    Attributes:
        approved_remote_code_identities: Historical signed ``card_...`` or
            content-derived ``local_...`` identities retained during upgrade.
    """

    approved_remote_code_identities: list[str] = Field(default_factory=list)

    @field_validator("approved_remote_code_identities")
    @classmethod
    def validate_approved_remote_code_identities(cls, values: list[str]) -> list[str]:
        """Validate, deduplicate, and deterministically order trust identities."""
        identity_pattern = re.compile(r"^(?:card|local)_[a-z2-7]{52}$")
        invalid = [
            value for value in values if identity_pattern.fullmatch(value) is None
        ]
        if invalid:
            raise ValueError(
                "model trust identities must be immutable card_ or local_ ids"
            )
        return sorted(set(values))


@final
class VerifiedWeightsConfig(FrozenModel):
    """Durable cluster policy for Verify-Before-Load v1 model admission.

    Skulk Core owns enforcement so stopping, crashing, or uninstalling any
    management capability cannot silently weaken ``enforce`` mode.

    Attributes:
        mode: ``disabled`` (default, no check), ``observe`` (verify and log
            findings without blocking loads), or ``enforce`` (fail closed
            before any runner loads unverified, tampered, or untrusted weights).
        policy_path: Path to an operator-owned ``pmf.runtime-policy.v1`` JSON
            document enrolling trusted publisher/converter public keys.
        policy_version: Monotonic minimum policy version expected by the cluster
            so a stale policy file cannot silently roll back enrolled roots.
    """

    mode: Literal["disabled", "observe", "enforce"] = "disabled"
    policy_path: str | None = None
    policy_version: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def require_policy_path_when_active(self) -> "VerifiedWeightsConfig":
        """Refuse active observe/enforce modes without an explicit policy file."""
        if self.mode != "disabled" and (
            self.policy_path is None or not self.policy_path.strip()
        ):
            raise ValueError(
                "verified_weights.policy_path is required when mode is observe or enforce"
            )
        return self


@final
class IntelligentFabricConfig(FrozenModel):
    """Intelligent-fabric mode: the resident steward (cluster-synced).

    When ``enabled`` is ``True``, the master maintains exactly one hidden
    steward placement as a planner invariant: it places the steward model on
    the best available nodes, re-places it after node loss or master
    failover, and protects it from ordinary deletion. The steward answers
    operator questions about the cluster through the steward chat surface.

    Attributes:
        enabled: Master switch for intelligent-fabric mode. Off by default
            while the feature hardens; flipping it on makes the master
            establish the steward placement within one planning cycle.
        steward_models: Ordered model-card preference list for the steward
            brain. The master places the first card the cluster can serve,
            so the list descends from the best brain to the universal
            floor and a fleet simply falls through to the largest model it
            can host. Qwen3.6-35B-A3B (GGUF first, then MLX) is the benched
            v1 brain; Qwen3.5-4B in GGUF and MLX form is the small-fleet
            tier; the Qwen3.5-0.8B GGUF is the floor that lets a CPU-only
            fleet place a steward at all. Operators may override with any
            bundled or custom text model that supports tool calling.
    """

    enabled: bool = False
    # list (not tuple): strict validation rejects YAML sequences for tuple
    # fields, which would make the documented override unloadable; matches
    # the convention of other config lists (e.g. bootstrap_peers).
    #
    # The 35B brain leads with its GGUF card because that card is text-only
    # and therefore eligible for the served lanes as well as the in-process
    # ones, so it is placeable on strictly more node classes than its MLX
    # sibling; an Apple-only fleet has no GGUF engine at all and falls
    # through to the MLX entry on the next line. The 4B and 0.8B tiers keep
    # the order they already shipped with, so a fleet that cannot host the
    # 35B brain behaves exactly as it did before.
    steward_models: list[str] = Field(
        default_factory=lambda: [
            "unsloth/Qwen3.6-35B-A3B-GGUF",
            "mlx-community/Qwen3.6-35B-A3B-4bit",
            "Qwen/Qwen3.6-35B-A3B-FP8",
            "mlx-community/Qwen3.5-4B-MLX-4bit",
            "unsloth/Qwen3.5-4B-GGUF",
            "unsloth/Qwen3.5-0.8B-GGUF",
        ]
    )


@final
class RestartRecoveryConfig(FrozenModel):
    """Restart recovery settings (cluster-synced).

    Attributes:
        enabled: Whether a cluster that restarts brings its placed models back
            on its own, and whether a model is placed again when the one
            machine it ran on restarts. On by default. Turned off, a restart
            places nothing;
            steward proposal history (made terminal) still comes back, and
            nodes keep recording what runs, so turning it on again applies
            from the next restart. ``SKULK_NO_RESTART_RECOVERY=1`` turns the
            whole feature off at launch instead.
    """

    enabled: bool = True


EnginePackageChannel = Literal["stable", "candidate"]
"""Which published engine builds a cluster installs: released builds only, or
also builds still being tested."""


@final
class EnginesConfig(FrozenModel):
    """Engine package settings (cluster-synced).

    Attributes:
        package_channel: Which published builds of an engine package the
            cluster's nodes install when a model needs one. ``stable`` (the
            default) means released builds only. ``candidate`` means a node
            also installs builds that are still being tested. It is a setting
            and not a launch switch because a packaged Skulk has no launch
            environment a person can change. A node applies a change within
            about a minute, and a package a node already holds is never
            replaced by this setting.
        packages_enabled: Whether nodes use engine packages at all. On by
            default.
    """

    package_channel: EnginePackageChannel = "stable"
    packages_enabled: bool = Field(
        default=True,
        description=(
            "Whether the cluster's nodes use engine packages at all. Turned "
            "off, every node ignores the packages it holds: it offers none, "
            "installs none and loads no model on one. Packages already on "
            "disk stay there and come back when this is turned on again. A "
            "model already running on a packaged engine keeps running until "
            "it is stopped. SKULK_ENGINE_PACKAGES_DISABLE=1 turns packages "
            "off on one node at launch, whatever this says."
        ),
    )


def engine_package_channel(config: "SkulkConfig | None") -> EnginePackageChannel:
    """Return the engine package channel from a loaded config.

    Args:
        config: The loaded ``skulk.yaml``, or ``None`` when none exists.

    Returns:
        ``engines.package_channel``, or ``stable`` when the section is absent.
    """
    if config is None or config.engines is None:
        return "stable"
    return config.engines.package_channel


def engine_packages_enabled(config: "SkulkConfig | None") -> bool:
    """Return whether a loaded config leaves engine packages turned on.

    Args:
        config: The loaded ``skulk.yaml``, or ``None`` when none exists.

    Returns:
        ``engines.packages_enabled``, or ``True`` when the section is absent.
    """
    if config is None or config.engines is None:
        return True
    return config.engines.packages_enabled


@final
class LoggingConfig(FrozenModel):
    """Central log aggregation configuration.

    When ``enabled`` is ``True`` and ``ingest_url`` is set, Skulk emits
    structured JSON on stdout (one object per line) alongside the
    human-readable stderr output.  A local log shipper such as Vector
    reads stdout and forwards to the ingest endpoint.

    All fields are synced to all nodes via gossipsub.

    Attributes:
        enabled: Master switch for centralized logging.  Nodes only emit
            structured stdout when this is ``True`` and ``ingest_url`` is
            set.
        ingest_url: Full VictoriaLogs (or compatible) ingest URL, e.g.
            ``http://192.168.0.118:9428/insert/jsonline?_stream_fields=node_id,component&_msg_field=msg&_time_field=ts``.
    """

    enabled: bool = False
    ingest_url: str = ""


@final
class TelemetryConfig(FrozenModel):
    """Opt-in field-telemetry consent and settings.

    Consent is acquired through the dashboard's first-run modal and persists
    here (in ``skulk.yaml``) so it survives restarts; cluster ``State`` is
    rebuilt per session and would forget it. Nothing is ever queued or sent
    while ``consent`` is ``unasked`` or ``disabled`` (the collector keeps
    only an in-process node-set baseline for death diffing, which never
    leaves the process), and the node-local
    ``SKULK_TELEMETRY_DISABLE=1`` kill switch overrides everything.

    Attributes:
        consent: Tri-state performance/reliability telemetry consent.
            ``unasked`` (default) shows the dashboard consent modal and
            collects nothing; only ``enabled`` collects.
        diagnostics_consent: SEPARATE tri-state consent for crash
            diagnostics (scrubbed tracebacks to a private store; not yet
            collected in this version). Enabling telemetry never enables
            this.
        install_id: Random UUID generated when either consent is first
            enabled (client-side, or backfilled server-side on save).
            The anonymous rate-limit/dedup key AND the deletion capability:
            it never appears on the public site, so presenting it to the
            ingest API proves ownership. Rotatable and clearable from the
            dashboard.
        consented_at: ISO-8601 stamp of the consent decision.
        consented_version: Skulk version that acquired consent, so a future
            material change to what is collected can deliberately re-ask.
        ingest_url: Telemetry ingest API base URL.
    """

    consent: Literal["unasked", "enabled", "disabled"] = "unasked"
    diagnostics_consent: Literal["unasked", "enabled", "disabled"] = "unasked"
    install_id: str = ""
    consented_at: str = ""
    consented_version: str = ""
    ingest_url: str = "https://skulk-ledger-ingest.thomastupper92618.workers.dev"


@final
class TracingConfig(FrozenModel):
    """Runtime tracing configuration.

    Saved Chrome-trace JSON files accumulate under
    ``SKULK_TRACING_CACHE_DIR`` indefinitely otherwise; the janitor task
    in the API process drops files older than ``retention_days``.

    Attributes:
        retention_days: Saved traces older than this number of days are
            deleted by the API's hourly trace janitor. Defaults to 3 — short
            enough to keep disk use bounded, long enough to cover a weekend
            of "did this happen yesterday?" debugging. Set to 0 to disable
            pruning entirely.
    """

    retention_days: int = 3


_LLAMA_SERVER_KV_USER_SET_ENV: Final = "_SKULK_LLAMA_SERVER_KV_USER_SET"
_VLLM_KV_USER_SET_ENV: Final = "_SKULK_VLLM_KV_USER_SET"
_MLX_KV_BITS_ENV: Final = "SKULK_KV_CACHE_BITS"
_MLX_KV_BITS_USER_SET_ENV: Final = "_SKULK_KV_BITS_USER_SET"
_VALID_MLX_KV_BITS: Final[tuple[int, ...]] = (2, 3, 4, 6, 8)
MlxKvCacheBits = Literal[2, 3, 4, 6, 8]


def stamp_served_kv_env_provenance() -> None:
    """Record whether KV-quantization env vars were supplied by the operator at launch.

    Preserves inherited provenance markers across in-place ``os.execv`` restarts
    so config-promoted values continue to converge on cluster sync while
    operator-exported launch overrides are never overwritten.
    """
    if _LLAMA_SERVER_KV_USER_SET_ENV not in os.environ:
        os.environ[_LLAMA_SERVER_KV_USER_SET_ENV] = (
            "1" if LLAMA_SERVER_KV_CACHE_TYPE_ENV in os.environ else ""
        )
    if _VLLM_KV_USER_SET_ENV not in os.environ:
        os.environ[_VLLM_KV_USER_SET_ENV] = (
            "1" if VLLM_KV_CACHE_DTYPE_ENV in os.environ else ""
        )
    if _MLX_KV_BITS_USER_SET_ENV not in os.environ:
        os.environ[_MLX_KV_BITS_USER_SET_ENV] = (
            "1" if _MLX_KV_BITS_ENV in os.environ else ""
        )


def apply_served_kv_config_to_env(
    inference: "Mapping[str, object] | InferenceConfig | None",
) -> None:
    """Promote KV quantization settings (served engines and MLX bits) into env.

    Replacement-style config updates (``PUT /config`` and cluster
    ``SyncConfig``) omit fields that return to their schema defaults; missing
    or ``None`` keys therefore resolve to defaults (clearing previously
    config-promoted env values). Operator-supplied launch overrides stamped by
    ``stamp_served_kv_env_provenance()`` are never modified. Unrecognized
    non-empty values are ignored.
    """
    if isinstance(inference, InferenceConfig):
        raw_llama: object = inference.llama_server_kv_cache_type
        raw_vllm: object = inference.vllm_kv_cache_dtype
        raw_mlx_bits: object = inference.kv_cache_bits
    elif inference is None:
        raw_llama = LLAMA_SERVER_DEFAULT_KV_CACHE_TYPE
        raw_vllm = VLLM_DEFAULT_KV_CACHE_DTYPE
        raw_mlx_bits = None
    else:
        raw_llama = inference.get("llama_server_kv_cache_type")
        if raw_llama is None:
            raw_llama = LLAMA_SERVER_DEFAULT_KV_CACHE_TYPE
        raw_vllm = inference.get("vllm_kv_cache_dtype")
        if raw_vllm is None:
            raw_vllm = VLLM_DEFAULT_KV_CACHE_DTYPE
        raw_mlx_bits = inference.get("kv_cache_bits")

    if (
        isinstance(raw_llama, str)
        and raw_llama in LLAMA_SERVER_KV_CACHE_TYPES
        and not os.environ.get(_LLAMA_SERVER_KV_USER_SET_ENV)
    ):
        if raw_llama == LLAMA_SERVER_DEFAULT_KV_CACHE_TYPE:
            os.environ.pop(LLAMA_SERVER_KV_CACHE_TYPE_ENV, None)
        else:
            os.environ[LLAMA_SERVER_KV_CACHE_TYPE_ENV] = raw_llama
    if (
        isinstance(raw_vllm, str)
        and raw_vllm in VLLM_KV_CACHE_DTYPES
        and not os.environ.get(_VLLM_KV_USER_SET_ENV)
    ):
        if raw_vllm == VLLM_DEFAULT_KV_CACHE_DTYPE:
            os.environ.pop(VLLM_KV_CACHE_DTYPE_ENV, None)
        else:
            os.environ[VLLM_KV_CACHE_DTYPE_ENV] = raw_vllm
    if not os.environ.get(_MLX_KV_BITS_USER_SET_ENV):
        if raw_mlx_bits is None:
            os.environ.pop(_MLX_KV_BITS_ENV, None)
        elif (
            isinstance(raw_mlx_bits, int)
            and not isinstance(raw_mlx_bits, bool)
            and raw_mlx_bits in _VALID_MLX_KV_BITS
        ):
            os.environ[_MLX_KV_BITS_ENV] = str(raw_mlx_bits)


@final
class InferenceConfig(FrozenModel):
    """Inference-related configuration.

    Attributes:
        kv_cache_backend: MLX KV cache backend to use.
        llama_server_kv_cache_type: GGML KV cache quantization type for
            ``llama-server`` (``f16``, ``q8_0``, or ``q4_0``).
        vllm_kv_cache_dtype: KV cache dtype for ``vLLM`` (``auto``, ``fp8``,
            ``fp8_e4m3``, or ``fp8_e5m2``).
        served_context_tokens: Fleet default context window for engines that
            reserve their whole KV cache at load (llama-server, in-process
            llama.cpp, vLLM) when a placement names none.
    """

    kv_cache_backend: Literal[
        "default", "mlx_quantized", "turboquant", "turboquant_adaptive", "optiq"
    ] = "default"
    kv_cache_bits: MlxKvCacheBits | None = Field(
        default=None,
        description=(
            "Quantization bit width (2, 3, 4, 6, or 8) for MLX when "
            "kv_cache_backend is 'mlx_quantized'. Supported in both "
            "BatchGenerator (continuous batching) and SequentialGenerator."
        ),
    )
    llama_server_kv_cache_type: LlamaServerKvCacheType = Field(
        default=LLAMA_SERVER_DEFAULT_KV_CACHE_TYPE,
        description=(
            "GGML KV-cache quantization type for llama-server (f16, q8_0, or "
            "q4_0). Quantized caches enable --flash-attn on and reduce KV RAM "
            "by ~47% (q8_0) or ~72% (q4_0) in lockstep with placement admission."
        ),
    )
    vllm_kv_cache_dtype: VllmKvCacheDtype = Field(
        default=VLLM_DEFAULT_KV_CACHE_DTYPE,
        description=(
            "KV-cache dtype passed to vLLM --kv-cache-dtype (auto, fp8, "
            "fp8_e4m3, or fp8_e5m2). FP8 halves KV RAM and shrinks vLLM's "
            "placement-sized --gpu-memory-utilization share."
        ),
    )
    served_context_tokens: int = Field(
        default=SERVED_CONTEXT_DEFAULT_TOKENS,
        ge=MIN_REQUESTED_CONTEXT_TOKENS,
        le=MAX_REQUESTED_CONTEXT_TOKENS,
        description=(
            "Context window, in tokens, that llama-server, in-process llama.cpp "
            "and vLLM placements get when the placement names none. These "
            "engines reserve the whole window's memory when the model loads, so "
            "the default keeps them from committing memory for the card's full "
            "context. A placement may request more, up to what its nodes hold; "
            "MLX grows its cache per request and is not affected."
        ),
    )


def served_context_default(config: "SkulkConfig | None") -> int:
    """Return the fleet's served context default from a loaded config.

    Args:
        config: The loaded ``skulk.yaml``, or ``None`` when none exists.

    Returns:
        ``inference.served_context_tokens``, or the built-in default when the
        section is absent.
    """
    if config is None or config.inference is None:
        return SERVED_CONTEXT_DEFAULT_TOKENS
    return config.inference.served_context_tokens


def resolve_config_path() -> Path:
    """Return the cluster config path (``skulk.yaml`` in the working directory)."""
    return Path("skulk.yaml")


BOOTSTRAP_STORE_DIRECTORY_NAME: Final = "model-store"
"""Folder under Skulk's data directory that holds a fresh node's model store."""

BOOTSTRAP_STORE_HTTP_HOST: Final = "127.0.0.1"
"""Loopback keeps a single node's own store client working even when its short
hostname does not resolve locally. The store host replaces a loopback literal
with its best routable IPv4 before broadcasting, so the value stays correct if
the node later joins a cluster."""

_BOOTSTRAP_CONFIG_HEADER: Final = """\
# Written by Skulk at first start: a single-node model store so downloads work
# immediately. Safe to edit or delete. If other nodes join, Skulk converges
# them on the elected master's store. Set an explicit shared store_host on
# every node to override that choice (see the Model Store page in the docs).
"""


FIRST_START_CONFIG_MARKER: Final = _BOOTSTRAP_CONFIG_HEADER.splitlines()[0]
"""First line of the header Skulk writes into a ``skulk.yaml`` nobody configured.

Its presence, with a matching :data:`_FIRST_START_DIGEST_PREFIX` line, marks
settings with first-start origin: written by Skulk itself at first start, or
adopted from another first-start node, and never changed by a person. Cluster
config payloads carry the same lines as leading YAML comments, which older
builds ignore, so receivers can tell first-start settings apart without a
schema or wire change."""

_FIRST_START_DIGEST_PREFIX: Final = "# first-start settings digest: "
"""Comment line holding the SHA-256 of the settings below it. Any edit to the
settings, by hand or by Skulk, changes them away from this digest, so an edited
file reads as configured even when its header comments were kept."""

_INSTALLER_FIRST_START_MARKER: Final = (
    "# Generated by install.sh: bootstrap model-store defaults"
)
"""First line of the ``skulk.yaml`` that ``install.sh`` writes on a fresh box.

That file holds the same single-node store the runtime writes and carries no
digest, so it counts as first-start while it still holds only that store."""


def _holds_only_the_first_start_store(config_text: str) -> bool:
    """Whether YAML holds exactly the store this machine set up at first start.

    Files without a digest count as first-start only when they hold nothing
    but the default model store, naming this machine as its host, on the
    default port, in one of the two default store folders. That covers the
    file an earlier release wrote at first start, the one ``install.sh``
    writes, and the comment-free copy an earlier release left behind after a
    lone node applied its own store broadcast (every other store setting at
    its default, the HTTP host resolved to an address). Anything else is
    somebody's choice and stays configured.
    """
    try:
        decoded = cast(object, yaml.safe_load(config_text))
        if not isinstance(decoded, dict):
            return False
        config = SkulkConfig.model_validate(decoded)
    except (yaml.YAMLError, ValidationError, ValueError):
        return False
    store = config.model_store
    # Earlier releases also wrote an empty legacy trust section on their own
    # (snapshot hydration), so an empty one is still nobody's choice.
    automatic_trust = config.model_trust is None or (
        config.model_trust == ModelTrustConfig()
    )
    if (
        store is None
        or not automatic_trust
        or any(
            getattr(config, name) is not None
            for name in SkulkConfig.model_fields
            if name not in ("model_store", "model_trust")
        )
    ):
        return False
    default_paths = {
        str(SKULK_DATA_HOME / BOOTSTRAP_STORE_DIRECTORY_NAME),
        str(Path.home() / ".skulk" / BOOTSTRAP_STORE_DIRECTORY_NAME),
    }
    first_start_store = ModelStoreConfig(
        store_host=store.store_host,
        store_http_host=store.store_http_host,
        store_port=DEFAULT_MODEL_STORE_PORT,
        store_path=store.store_path,
    )
    return (
        store == first_start_store
        and _normalize_hostname(store.store_host)
        in hostname_aliases(socket.gethostname())
        and store.store_path in default_paths
    )


def _first_start_digest(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


_CONFIGURED_SETTINGS_MARKER: Final = "# Skulk settings origin: configured"
"""First line of a ``skulk.yaml`` whose settings somebody chose.

Written by a Settings save and by adopting configured settings from the
cluster, and kept by automatic writes. Only a file with neither this line nor
the first-start header (one an earlier release wrote) is judged by content."""


def config_text_is_first_start(config_text: str) -> bool:
    """Return whether a sync payload carries untouched first-start settings.

    The text must begin with :data:`FIRST_START_CONFIG_MARKER`, only that
    header may precede the digest line, and the digest must match the settings
    below it. Payloads are judged by this marker alone, so a real Settings
    change that happens to look like defaults is never refused.

    Args:
        config_text: Raw YAML text, comments included.

    Returns:
        True for marked, untouched first-start settings.
    """
    if not config_text.lstrip().startswith(FIRST_START_CONFIG_MARKER):
        return False
    for line in config_text.splitlines(keepends=True):
        if line.startswith(_FIRST_START_DIGEST_PREFIX):
            head, body = config_text.split(line, 1)
            # Only the header may precede the digest: a setting slipped in
            # above it would otherwise escape the digest.
            if head.lstrip() != _BOOTSTRAP_CONFIG_HEADER:
                return False
            recorded = line[len(_FIRST_START_DIGEST_PREFIX) :].strip()
            return recorded == _first_start_digest(body)
    return False


def _local_text_is_first_start(config_text: str) -> bool:
    """Classify this node's own ``skulk.yaml`` text by its recorded origin.

    A configured marker means configured, and a first-start header with a
    digest is judged by that digest (an edit that broke it is configured). A
    file that records no origin came from an earlier release or from
    ``install.sh``; it is first-start only while it holds nothing but the
    store first start set up on this machine (see
    :func:`_holds_only_the_first_start_store`).
    """
    stripped = config_text.lstrip()
    if stripped.startswith(_CONFIGURED_SETTINGS_MARKER):
        return False
    if any(
        line.startswith(_FIRST_START_DIGEST_PREFIX) for line in config_text.splitlines()
    ):
        return config_text_is_first_start(config_text)
    return _holds_only_the_first_start_store(config_text)


def local_config_is_first_start(path: Path | None = None) -> bool:
    """Return whether this node's ``skulk.yaml`` still has first-start origin.

    A missing file counts as first-start: the node has no settings to protect.
    An unreadable one does not, so a node that cannot tell keeps refusing
    first-start settings rather than risk losing configured ones.

    Args:
        path: Config path override; defaults to :func:`resolve_config_path`.
    """
    if path is None:
        path = resolve_config_path()
    try:
        if not path.exists():
            return True
        return _local_text_is_first_start(path.read_text(encoding="utf-8"))
    except OSError:
        return False


def mark_first_start_config(config_yaml: str) -> str:
    """Prefix serialized settings with the first-start header.

    Args:
        config_yaml: YAML produced from a first-start node's settings.

    Returns:
        The same YAML, marked as first-start for receivers and for disk.
    """
    return (
        _BOOTSTRAP_CONFIG_HEADER
        + _FIRST_START_DIGEST_PREFIX
        + _first_start_digest(config_yaml)
        + "\n"
        + config_yaml
    )


def refuses_first_start_config(config_yaml: str, path: Path | None = None) -> bool:
    """Whether a received payload must not replace this node's settings.

    Settings nobody configured never overwrite settings somebody did: a
    first-start payload is refused when this node's own file is not
    first-start. Two first-start nodes still converge (so a brand-new fleet
    shares one store), and configured settings are adopted everywhere.

    Args:
        config_yaml: Received payload text.
        path: Local config path override.
    """
    return config_text_is_first_start(config_yaml) and not local_config_is_first_start(
        path
    )


def bootstrap_model_store_config() -> ModelStoreConfig:
    """Return the single-node model store a fresh node starts with.

    This machine hosts the store in Skulk's data directory, the same default
    ``install.sh`` writes for source installs. When nodes form a cluster,
    followers adopt the elected master's store through config sync, so the
    default never splits a fleet across stores.

    Returns:
        The store configuration naming this host and its default store path.
    """
    return ModelStoreConfig(
        store_host=socket.gethostname().split(".", 1)[0],
        store_http_host=BOOTSTRAP_STORE_HTTP_HOST,
        store_port=DEFAULT_MODEL_STORE_PORT,
        store_path=str(SKULK_DATA_HOME / BOOTSTRAP_STORE_DIRECTORY_NAME),
    )


def write_bootstrap_config_if_absent(
    path: Path | None = None,
) -> ModelStoreConfig | None:
    """Give a node that starts without ``skulk.yaml`` the single-node store.

    A node without a config has no model store, so the store-first download
    flow answers ``Store not configured`` (#629). The source installer writes
    this default, but the packaged apps never run it, so the runtime writes
    the same file when none exists. An existing config is never touched, and
    neither is a node that still has a legacy ``exo.yaml`` awaiting its rename
    (loading refuses that case loudly).

    Args:
        path: Config path override; defaults to :func:`resolve_config_path`.

    Returns:
        The store written, or ``None`` when a config file already exists.
    """
    if path is None:
        path = resolve_config_path()
    if path.exists() or path.with_name("exo.yaml").exists():
        return None
    store = bootstrap_model_store_config()
    Path(store.store_path).mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(
        {
            "model_store": {
                "store_host": store.store_host,
                "store_port": store.store_port,
                "store_http_host": store.store_http_host,
                "store_path": store.store_path,
            }
        },
        sort_keys=False,
    )
    write_skulk_config_atomic(path, mark_first_start_config(body))
    return store


def fill_model_store_defaults(raw_store: Mapping[str, object]) -> dict[str, object]:
    """Fill the blank identity fields of an enabled store with this node's.

    Turning the store on from Settings used to leave ``store_host`` and
    ``store_path`` empty and then refuse the save (#888), so a new user could
    not enable it without knowing their hostname and choosing a path. An
    enabled store now takes the same defaults a fresh node starts with: this
    node as the store host and the default store path. Explicit values are
    kept, and a disabled store is returned unchanged.

    Args:
        raw_store: The ``model_store`` mapping from a config update.

    Returns:
        A copy with blank identity fields replaced by the defaults.
    """
    store = dict(raw_store)
    if store.get("enabled", True) is False:
        return store
    defaults = bootstrap_model_store_config()
    host = store.get("store_host")
    if not isinstance(host, str) or not host.strip():
        store["store_host"] = defaults.store_host
        http_host = store.get("store_http_host")
        if not isinstance(http_host, str) or not http_host.strip():
            store["store_http_host"] = defaults.store_http_host
    store_path = store.get("store_path")
    if not isinstance(store_path, str) or not store_path.strip():
        store["store_path"] = defaults.store_path
    return store


def without_unset_sections(config: object) -> object:
    """Drop top-level sections whose value is null; they mean "unset".

    Every top-level section defaults to unset, so ``section: null`` and an
    absent section load the same. Writing nulls, and refusing them, made any
    new section fatal to an older build: a file a newer node had written with
    ``new_section: null`` stopped the older one at startup with
    ``extra_forbidden`` (a rollback or a bisect took a whole fleet down this
    way). Writers leave unset sections out, and loading ignores null ones, so
    only a section someone actually set can be unknown to an older build, and
    that still fails loudly.

    Args:
        config: A decoded YAML object; anything but a mapping is returned
            unchanged for validation to reject.

    Returns:
        The mapping without null top-level values.
    """
    if not isinstance(config, dict):
        return config
    mapping = cast("dict[object, object]", config)
    return {key: value for key, value in mapping.items() if value is not None}


def write_skulk_config_atomic(path: Path, config_yaml: str) -> None:
    """Atomically replace a cluster config with owner-only permissions.

    Args:
        path: Destination ``skulk.yaml`` path.
        config_yaml: Complete serialized configuration.

    Side effects:
        Creates the parent directory, fsyncs a private temporary file, and
        atomically replaces the destination. The resulting file is always
        mode ``0o600`` because it may contain local credentials.
    """
    with _CONFIG_UPDATE_LOCK:
        _write_skulk_config_atomic_unlocked(path, config_yaml)


def update_skulk_config_atomic(
    path: Path,
    update: Callable[[dict[str, object]], dict[str, object]],
    *,
    first_start: bool | None = None,
) -> dict[str, object]:
    """Read, transform, and atomically replace cluster config under one lock.

    Args:
        path: Destination ``skulk.yaml`` path.
        update: Pure transformation receiving the current YAML object.
        first_start: Settings origin to record (see
            :func:`refuses_first_start_config`). ``None``, for automatic
            writes, keeps the file's current origin. ``False`` records the
            settings as configured (:data:`_CONFIGURED_SETTINGS_MARKER`): a
            person saved them, or configured settings arrived from the
            cluster. ``True`` keeps them first-start: they came from another
            first-start node.

    Returns:
        The complete object written to disk.

    Side effects:
        Serializes in-process config read-modify-write operations and writes an
        owner-only atomic replacement.
    """
    with _CONFIG_UPDATE_LOCK:
        current: dict[str, object] = {}
        # A missing file counts as first-start (see local_config_is_first_start).
        keep_first_start = True if first_start is None else first_start
        if path.exists():
            current_text = path.read_text(encoding="utf-8")
            if first_start is None:
                keep_first_start = _local_text_is_first_start(current_text)
            decoded = yaml.safe_load(current_text)
            if decoded is not None:
                if not isinstance(decoded, dict):
                    raise ValueError("Skulk config must be a YAML object")
                decoded_mapping = cast("Mapping[object, object]", decoded)
                current = {str(key): value for key, value in decoded_mapping.items()}
        updated = update(current)
        # Leave unset sections out of the file (see without_unset_sections).
        written = cast("dict[str, object]", without_unset_sections(updated))
        config_yaml = yaml.safe_dump(
            written,
            default_flow_style=False,
            sort_keys=False,
        )
        if keep_first_start:
            config_yaml = mark_first_start_config(config_yaml)
        else:
            config_yaml = f"{_CONFIGURED_SETTINGS_MARKER}\n{config_yaml}"
        _write_skulk_config_atomic_unlocked(path, config_yaml)
        # Callers broadcast this, so it must be what was written: returning
        # the unfiltered mapping would send unset sections back out as null.
        return written


def persist_model_trust_config(
    path: Path,
    approved_identities: Iterable[str],
) -> SkulkConfig:
    """Persist legacy approval state while preserving every other setting.

    Args:
        path: Destination ``skulk.yaml`` path.
        approved_identities: Complete legacy set from replicated State.

    Returns:
        The validated complete configuration written to disk.

    Side effects:
        Atomically updates only ``model_trust`` under the process-wide config
        transaction lock.
    """
    model_trust = ModelTrustConfig(
        approved_remote_code_identities=sorted(set(approved_identities))
    )

    def apply_trust(current: dict[str, object]) -> dict[str, object]:
        updated = dict(current)
        updated["model_trust"] = model_trust.model_dump(mode="python")
        SkulkConfig.model_validate(updated)
        return updated

    written = update_skulk_config_atomic(path, apply_trust)
    return SkulkConfig.model_validate(written)


def _write_skulk_config_atomic_unlocked(path: Path, config_yaml: str) -> None:
    """Replace one config while the caller holds ``_CONFIG_UPDATE_LOCK``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as temporary:
            file_descriptor_chmod = getattr(os, "fchmod", None)
            if file_descriptor_chmod is not None:
                # Windows has no descriptor chmod. Its mkstemp permissions are
                # already owner-scoped by the process ACL; Unix tightens the
                # temporary before any secret-bearing bytes are written.
                file_descriptor_chmod(temporary.fileno(), 0o600)
            temporary.write(config_yaml)
            temporary.flush()
            os.fsync(temporary.fileno())
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_skulk_config(
    path: Path | None = None,
) -> SkulkConfig | None:
    """Load cluster config from ``skulk.yaml``.

    Returns ``None`` if no config file exists, preserving zero-config
    compatibility: all downstream code must check for ``None`` before using
    the returned config and fall back to default behaviour.

    Args:
        path: Explicit path override.  When ``None`` (the default), the
              function reads ``skulk.yaml`` in the current working directory.

    Returns:
        Parsed :class:`SkulkConfig` instance, or ``None`` if the file is absent.

    Raises:
        :class:`pydantic.ValidationError`: If the file exists but contains
            invalid configuration.
        :class:`yaml.YAMLError`: If the file exists but is not valid YAML.
        :class:`FileNotFoundError`: If ``skulk.yaml`` is absent but a legacy
            ``exo.yaml`` sits beside it. The legacy file is no longer read, and
            booting zero-config would silently drop the operator's
            ``model_store``/``logging``/``hf_token``/tracing/Tailscale settings,
            so we fail loudly with the rename instead.
    """
    if path is None:
        path = resolve_config_path()
    if not path.exists():
        # Don't silently degrade to zero-config when a pre-rename node still
        # only has exo.yaml: that would drop every store/logging/auth setting
        # without warning. exo.yaml is no longer parsed (#324), so point the
        # operator at the one-step rename rather than booting misconfigured.
        legacy = path.with_name("exo.yaml")
        if legacy.exists():
            raise FileNotFoundError(
                f"Found legacy {legacy} but no {path}. exo.yaml is no longer "
                f"read as of the EXO_ deprecation runway removal (#324). Rename "
                f"it: `mv {legacy} {path}`."
            )
        return None
    with path.open() as f:
        raw = yaml.safe_load(f)
    # An empty or comment-only file yields None from safe_load — treat
    # it the same as a missing file to preserve zero-config compatibility.
    if raw is None:
        return None
    return SkulkConfig.model_validate(without_unset_sections(raw))


def omit_unwritten_staging_paths(
    model_store: ModelStoreConfig, shared: dict[str, object]
) -> None:
    """Take out of a store section about to be shared what nobody wrote in it.

    The store host sends its settings to every node, and every node writes
    them to its own file. A staging folder nobody wrote is this node's own
    default, which another node must not inherit: a host whose home was moved
    with ``SKULK_HOME`` would hand its folder to every node, including a
    second node on the same machine, the exact sharing the default exists to
    prevent. A node override is sent with only the fields a person set, so a
    partial override stays partial and goes on inheriting the rest from the
    base section, as :func:`resolve_node_staging` intends. Anything a person
    wrote is sent as written.

    Args:
        model_store: The store section as loaded, which remembers which
            fields its file named.
        shared: That section's serialized form, changed in place.
    """
    staging = shared.get("staging")
    if (
        isinstance(staging, dict)
        and "node_cache_path" not in model_store.staging.model_fields_set
    ):
        cast(dict[str, object], staging).pop("node_cache_path", None)
    overrides = shared.get("node_overrides")
    if not isinstance(overrides, dict):
        return
    for name, override in model_store.node_overrides.items():
        entry = cast(dict[str, object], overrides).get(name)
        if override.staging is not None and isinstance(entry, dict):
            cast(dict[str, object], entry)["staging"] = override.staging.model_dump(
                exclude_unset=True
            )


def resolve_node_staging(
    config: ModelStoreConfig,
    node_id: str,
) -> StagingNodeConfig:
    """Return the effective :class:`StagingNodeConfig` for a node.

    Resolution order (first match wins):

    1. ``node_overrides[<node_id>].staging`` — matched by libp2p peer ID.
    2. ``node_overrides[<hostname>].staging`` — matched by
       ``socket.gethostname()``.
    3. ``config.staging`` — the base (default) staging config.

    Args:
        config: The parsed ``model_store`` config section.
        node_id: The libp2p peer ID of this node (as a string).

    Returns:
        The :class:`StagingNodeConfig` that should be used on this node.
    """
    local_hostname_aliases = hostname_aliases(socket.gethostname())
    for key, override in config.node_overrides.items():
        key_matches_node = key == node_id
        key_matches_hostname = _normalize_hostname(key) in local_hostname_aliases
        if override.staging is not None and (key_matches_node or key_matches_hostname):
            # Merge: start from the base config and overlay only the fields
            # that the override explicitly sets, so a partial override like
            # ``cleanup_on_deactivate: false`` inherits node_cache_path etc.
            # from the base rather than silently resetting to defaults.
            base = config.staging.model_dump()
            override_data = override.staging.model_dump(
                exclude_unset=True,
            )
            base.update(override_data)
            return StagingNodeConfig.model_validate(base)
    return config.staging
