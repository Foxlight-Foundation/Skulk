"""Bounded load diagnoses that may leave the runner's local log."""

from enum import StrEnum


class LoadFailure(StrEnum):
    """Stable causes for a failed model load, independent of local diagnostics."""

    PROJECTOR = "unsupported_projector"
    ARCHITECTURE = "unsupported_architecture"
    MEMORY = "insufficient_memory"
    TIMEOUT = "engine_start_timeout"
    STARTUP = "engine_start_failed"

    @property
    def message(self) -> str:
        """Return only worker-authored text safe for the cluster's failure history."""
        return _MESSAGES[self]

    @property
    def incompatible(self) -> bool:
        """Whether retrying the same files and engine cannot change this outcome."""
        return self in (LoadFailure.PROJECTOR, LoadFailure.ARCHITECTURE)


_MESSAGES = {
    LoadFailure.PROJECTOR: (
        "This version of llama.cpp does not support the model's vision projector. "
        "Update llama.cpp on the serving computer or choose a compatible model."
    ),
    LoadFailure.ARCHITECTURE: (
        "This version of llama.cpp does not support the model architecture. "
        "Update llama.cpp on the serving computer or choose a compatible model."
    ),
    LoadFailure.MEMORY: (
        "llama.cpp ran out of memory while loading the model. "
        "Free memory or try a smaller model or context window."
    ),
    LoadFailure.TIMEOUT: (
        "llama.cpp did not become ready in time. Check the serving computer's "
        "engine log for loading progress or errors."
    ),
    LoadFailure.STARTUP: (
        "llama.cpp exited while loading the model. "
        "Check the serving computer's engine log for the cause."
    ),
}
_BY_MESSAGE = {cause.message: cause for cause in LoadFailure}


def known_load_failure(message: str | None) -> LoadFailure | None:
    """Recognize only an exact safe message, never a substring of an exception."""
    return _BY_MESSAGE.get(message or "")


def llama_startup_failure(tail: str, *, timed_out: bool) -> LoadFailure:
    """Classify a local llama-server log without including its contents in events."""
    evidence = tail.lower()
    if "load_hparams: unknown projector type:" in evidence:
        return LoadFailure.PROJECTOR
    if (
        "unknown model architecture:" in evidence
        or "unknown model architecture '" in evidence
    ):
        return LoadFailure.ARCHITECTURE
    if any(
        marker in evidence
        for marker in (
            "cuda error: out of memory",
            "cuda out of memory",
            "vk_error_out_of_device_memory",
            "erroroutofdevicememory",
            "std::bad_alloc",
            "cannot allocate memory",
        )
    ):
        return LoadFailure.MEMORY
    return LoadFailure.TIMEOUT if timed_out else LoadFailure.STARTUP
