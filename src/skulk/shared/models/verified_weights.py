"""Durable Skulk Core pre-load admission gate for Open Verified Weights.

Implements the Skulk Core side of ``Verify-Before-Load v1`` (coordinated with
``Verified Inference`` VI-0..VI-2 and Sovereign's ``PMF-Verify v1`` verifier).

Core owns this security boundary: stopping or uninstalling any management
capability cannot disable an active ``enforce`` policy. All enforcement
failures raise :class:`VerifiedWeightsError` (a ``PermissionError`` subclass
prefixed with :data:`MODEL_TRUST_FAILURE_MARKER`) so the worker emits a
deterministic, non-retriable ``RunnerFailed`` state rather than retry-looping.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Literal, Protocol, cast, final

import loguru
from pydantic import Field

from skulk.shared.models.remote_code_approval import MODEL_TRUST_FAILURE_MARKER
from skulk.store.config import SkulkConfig, VerifiedWeightsConfig, load_skulk_config
from skulk.utils.pydantic_ext import FrozenModel

logger = loguru.logger

MAX_POLICY_BYTES = 8 * 1024 * 1024

AdmissionMode = Literal["disabled", "observe", "enforce"]
AdmissionDecision = Literal["allow", "observe_only", "deny"]


class VerifiedWeightsError(PermissionError):
    """Terminal, non-retriable refusal when pre-load weight verification fails."""

    def __init__(
        self,
        reason_code: str,
        detail: str,
        *,
        manifest_id: str | None = None,
        authority_class: str = "none",
    ) -> None:
        self.reason_code = reason_code
        self.detail = detail
        self.manifest_id = manifest_id
        self.authority_class = authority_class
        super().__init__(
            f"{MODEL_TRUST_FAILURE_MARKER}: verified-weights admission refused "
            f"({reason_code}): {detail}"
        )


@final
class VerifiedWeightsOutcome(FrozenModel):
    """Structured Core admission result recorded for audit or observe mode."""

    allowed: bool
    mode: AdmissionMode
    decision: AdmissionDecision
    reason_code: str | None = None
    detail: str
    authority_class: str = "none"
    manifest_id: str | None = None
    policy_version: int = Field(default=1, ge=1)


class _ReceiptLike(Protocol):
    @property
    def allowed(self) -> bool: ...

    @property
    def decision(self) -> AdmissionDecision: ...

    @property
    def reason_code(self) -> str | None: ...

    @property
    def detail(self) -> str: ...

    @property
    def authority_class(self) -> str: ...

    @property
    def manifest_id(self) -> str | None: ...

    @property
    def policy_version(self) -> int: ...


class _PolicyLike(Protocol):
    @property
    def policy_version(self) -> int: ...

    def model_copy(self, *, update: dict[str, object]) -> "_PolicyLike": ...


class _VerifierModule(Protocol):
    def load_runtime_policy(self, data: bytes) -> _PolicyLike: ...

    def verify_for_runtime(
        self, model_dir: Path, policy: _PolicyLike
    ) -> _ReceiptLike: ...


VerifierBackend = Callable[[Path, bytes, AdmissionMode, int], _ReceiptLike]


def _default_sovereign_verifier(
    model_directory: Path,
    policy_bytes: bytes,
    mode: AdmissionMode,
    minimum_policy_version: int,
) -> _ReceiptLike:
    """Delegate verification to ``foxlight_model_preservation.verifier``."""
    try:
        raw_module = importlib.import_module("foxlight_model_preservation.verifier")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "foxlight_model_preservation.verifier is not installed in this runtime"
        ) from error

    module = cast(_VerifierModule, cast(object, raw_module))
    policy = module.load_runtime_policy(policy_bytes)
    if policy.policy_version < minimum_policy_version:
        raise ValueError(
            f"policy version {policy.policy_version} is older than required "
            f"minimum version {minimum_policy_version}"
        )
    # Cluster config owns the effective mode so a stale policy file cannot
    # downgrade an active enforce cluster into observe or disabled.
    effective_policy = policy.model_copy(update={"mode": mode})
    return module.verify_for_runtime(model_directory, effective_policy)


def _read_bounded_policy(policy_path: Path) -> bytes:
    with policy_path.open("rb") as stream:
        data = stream.read(MAX_POLICY_BYTES + 1)
    if len(data) > MAX_POLICY_BYTES:
        raise ValueError("verified-weights policy file exceeds 8 MiB limit")
    return data


def _resolve_verified_weights_config(
    config: SkulkConfig | None,
) -> VerifiedWeightsConfig | None:
    resolved = config
    if resolved is None:
        try:
            resolved = load_skulk_config()
        except Exception as error:
            logger.warning(
                "Could not read skulk.yaml while checking verified_weights policy: {}",
                error,
            )
            return None
    if resolved is None:
        return None
    return resolved.verified_weights


def verify_model_directory_for_load(
    model_directory: Path,
    *,
    config: SkulkConfig | None = None,
    model_id: str | None = None,
    verifier: VerifierBackend | None = None,
) -> VerifiedWeightsOutcome:
    """Enforce Skulk Core's Verify-Before-Load policy before any runner loads weights.

    Args:
        model_directory: Exact resolved artifact directory the runner will open.
        config: Optional pre-loaded :class:`SkulkConfig`. When omitted, reads the
            node's converged ``skulk.yaml``.
        model_id: Optional model identifier for structured audit logging.
        verifier: Optional verifier callable for tests or custom adapters.

    Returns:
        :class:`VerifiedWeightsOutcome` when loading is permitted (``disabled``,
        ``observe``, or verified ``enforce``).

    Raises:
        VerifiedWeightsError: When ``mode == "enforce"`` and verification fails,
            the policy is missing/stale/unreadable, or the verifier backend is
            unavailable. Never falls back to a permissive allow in enforce mode.
    """
    vw_config = _resolve_verified_weights_config(config)
    if vw_config is None or vw_config.mode == "disabled":
        return VerifiedWeightsOutcome(
            allowed=True,
            mode="disabled",
            decision="allow",
            reason_code=None,
            detail="verified-weights admission is disabled",
        )

    mode = vw_config.mode
    label = model_id or str(model_directory)
    if vw_config.policy_path is None or not vw_config.policy_path.strip():
        detail = "verified_weights.policy_path is unset"
        if mode == "enforce":
            raise VerifiedWeightsError("policy_unavailable", detail)
        logger.warning("Verified weights observe-only ({}): {}", label, detail)
        return VerifiedWeightsOutcome(
            allowed=True,
            mode="observe",
            decision="observe_only",
            reason_code="policy_unavailable",
            detail=detail,
            policy_version=vw_config.policy_version,
        )

    policy_file = Path(vw_config.policy_path).expanduser()
    try:
        policy_bytes = _read_bounded_policy(policy_file)
    except (OSError, ValueError) as error:
        detail = f"unable to read verified-weights policy at {policy_file}: {error}"
        if mode == "enforce":
            raise VerifiedWeightsError("policy_unavailable", detail) from error
        logger.warning("Verified weights observe-only ({}): {}", label, detail)
        return VerifiedWeightsOutcome(
            allowed=True,
            mode="observe",
            decision="observe_only",
            reason_code="policy_unavailable",
            detail=detail,
            policy_version=vw_config.policy_version,
        )

    backend = verifier or _default_sovereign_verifier
    try:
        receipt = backend(
            model_directory,
            policy_bytes,
            mode,
            vw_config.policy_version,
        )
    except Exception as error:
        detail = f"verified-weights verifier failed: {error}"
        if mode == "enforce":
            raise VerifiedWeightsError("policy_unavailable", detail) from error
        logger.warning("Verified weights observe-only ({}): {}", label, detail)
        return VerifiedWeightsOutcome(
            allowed=True,
            mode="observe",
            decision="observe_only",
            reason_code="policy_unavailable",
            detail=detail,
            policy_version=vw_config.policy_version,
        )

    outcome = VerifiedWeightsOutcome(
        allowed=receipt.allowed,
        mode=mode,
        decision=receipt.decision,
        reason_code=receipt.reason_code,
        detail=receipt.detail,
        authority_class=receipt.authority_class,
        manifest_id=receipt.manifest_id,
        policy_version=receipt.policy_version,
    )
    if mode == "enforce" and not outcome.allowed:
        raise VerifiedWeightsError(
            outcome.reason_code or "unverified_artifact",
            outcome.detail,
            manifest_id=outcome.manifest_id,
            authority_class=outcome.authority_class,
        )
    if outcome.reason_code is not None:
        logger.warning(
            "Verified weights observe-only ({}): code={} detail={}",
            label,
            outcome.reason_code,
            outcome.detail,
        )
    else:
        logger.info(
            "Verified weights admitted ({}): authority={} manifest={}",
            label,
            outcome.authority_class,
            outcome.manifest_id,
        )
    return outcome
