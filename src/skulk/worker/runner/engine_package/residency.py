"""Final admission for a published, exact whole-file bound."""

import hashlib
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from skulk.shared.models.model_cards import ArtifactBundleConfig

from skulk.engines.protocol import LoadSettings
from skulk.provisioning.engine_install import InstalledEngine, verify_installed_engine
from skulk.shared.models.memory_estimate import estimate_shard_footprint
from skulk.shared.models.package_residency import file_reservation, reservations_enabled
from skulk.shared.types.profiling import MemoryUsage
from skulk.shared.types.worker.shards import ShardMetadata


def verify_file_load(
    installed: InstalledEngine,
    shard: ShardMetadata,
    settings: LoadSettings,
    directory: Path,
    state: Path,
) -> None:
    """Check the actual signed descriptor, selection and current headroom before conversion."""
    from skulk.shared.models.memory_estimate import gpu_working_set_ceiling

    policy = shard.memory_settings
    if policy is None or policy.file_reservation is None:
        return
    bounds = policy.file_reservation
    card = shard.model_card
    bundle = card.artifact_bundle
    checked = verify_installed_engine(installed.root, deep=True)
    if (
        not reservations_enabled()
        or sys.platform != "darwin"
        or checked.claims.lane != "metal"
        or checked.digest != shard.resolved_engine_build
        or checked.digest != installed.digest
        or checked.claims.backend_tag != shard.resolved_backend
        or policy.package_overhead_bytes != checked.claims.conservative_overhead_bytes
        or shard.world_size != 1
        or shard.start_layer != 0
        or shard.end_layer != card.n_layers
        or settings.parallel_streams != 1
        or settings.drafting
        or bundle is None
        or file_reservation(
            checked.descriptor,
            card,
            backend=checked.claims.backend_tag,
            build=checked.digest,
            context=settings.context_tokens,
            options=settings.options_digest,
        )
        != bounds
    ):
        raise RuntimeError(
            "Disk-backed placement inputs changed. Replan before loading."
        )
    verify_file_inventory(bundle, directory, state, bounds.profile.scratch)
    local = MemoryUsage.from_local_gpu_wireable()
    need = estimate_shard_footprint(
        card,
        1.0,
        settings.context_tokens,
        resolved_backend=shard.resolved_backend,
        memory_settings=policy,
    )
    if need > min(local.ram_available, gpu_working_set_ceiling(local.ram_total)):
        raise RuntimeError("Unified memory changed before load. Refresh and replan.")


def verify_file_inventory(
    bundle: "ArtifactBundleConfig", directory: Path, state: Path, scratch: int
) -> None:
    """Recheck all local identities and free scratch space before reserving RAM."""
    identities: set[tuple[int, int]] = set()
    for entry in bundle.files:
        path = directory / entry.path
        if not path.is_file() or path.resolve() != path:
            raise RuntimeError("Disk-backed placement requires regular local files")
        stat = path.stat()
        key = (stat.st_dev, stat.st_ino)
        if (
            key in identities
            or stat.st_size != entry.size_bytes
            or entry.object_id is None
        ):
            raise RuntimeError("Disk-backed file inventory changed")
        identities.add(key)
        with path.open("rb") as src:
            if entry.object_id.startswith("sha256:"):
                observed = "sha256:" + hashlib.file_digest(src, "sha256").hexdigest()
            elif entry.object_id.startswith("git-sha1:"):
                digest = hashlib.sha1(
                    f"blob {stat.st_size}\0".encode(), usedforsecurity=False
                )
                for block in iter(lambda: src.read(1024 * 1024), b""):
                    digest.update(block)
                observed = "git-sha1:" + digest.hexdigest()
            else:
                raise RuntimeError("Unknown whole-file identity")
        after = path.stat()
        if (
            entry.object_id != observed
            or after.st_mtime_ns != stat.st_mtime_ns
            or key != (after.st_dev, after.st_ino)
            or path.resolve() != path
        ):
            raise RuntimeError("Disk-backed model verification failed")
    if shutil.disk_usage(state).free < scratch:
        raise RuntimeError("Insufficient temporary disk space for engine preparation")
