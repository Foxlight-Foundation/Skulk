"""Promotion cannot replace a qualified CPU set with incomplete or changed bytes."""

import hashlib
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Callable, Literal, Protocol, cast

import pytest


class PromotionModule(Protocol):
    """Typed contract for the standalone artifact verification script."""

    verify_artifacts: Callable[
        [Path, Literal["cpu", "vulkan", "cuda"], str], tuple[Path, ...]
    ]


def _verifier() -> PromotionModule:
    script = Path(__file__).resolve().parents[4] / "scripts" / "verify_audio_cpp_promotion.py"
    spec = spec_from_file_location("audio_cpp_promotion_under_test", script)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(PromotionModule, cast(object, module))


def _cpu_set(directory: Path) -> dict[str, str]:
    expected: dict[str, str] = {}
    for platform in ("macosx_15_0_arm64", "manylinux_2_35_x86_64", "manylinux_2_35_aarch64"):
        name = f"skulk_audio_cpp_cpu-0.8.2.post2-py3-none-{platform}.whl"
        data = platform.encode()
        (directory / name).write_bytes(data)
        expected[name] = hashlib.sha256(data).hexdigest()
    return expected


def test_promotes_complete_cpu_set_while_ignoring_other_variants(tmp_path: Path) -> None:
    """Downloading all workflow artifacts must not publish a GPU wheel as CPU."""
    expected = _cpu_set(tmp_path)
    (tmp_path / "skulk_audio_cpp_cuda-unrelated.whl").write_bytes(b"unrelated")

    wheels = _verifier().verify_artifacts(tmp_path, "cpu", json.dumps(expected))

    assert {wheel.name for wheel in wheels} == set(expected)


@pytest.mark.parametrize("change", ["missing", "extra", "mixed_version", "wrong_platform", "changed_bytes"])
def test_rejects_changed_or_incomplete_cpu_publication(tmp_path: Path, change: str) -> None:
    """Each promoted platform must be the exact version and bytes qualified."""
    expected = _cpu_set(tmp_path)
    name = next(iter(expected))
    path = tmp_path / name
    if change == "missing":
        path.unlink()
    elif change == "extra":
        extra = name.replace("post2", "post1")
        (tmp_path / extra).write_bytes(path.read_bytes())
        expected[extra] = expected[name]
    elif change in {"mixed_version", "wrong_platform"}:
        replacement = name.replace("post2", "post1") if change == "mixed_version" else name.replace("macosx_15_0_arm64", "win32")
        path.rename(tmp_path / replacement)
        expected[replacement] = expected.pop(name)
    else:
        path.write_bytes(b"rebuilt bytes")

    with pytest.raises(ValueError):
        _verifier().verify_artifacts(tmp_path, "cpu", json.dumps(expected))


def test_rejects_duplicate_digest_map_keys(tmp_path: Path) -> None:
    """JSON's last-value-wins behavior must not conceal a duplicate wheel pin."""
    expected = _cpu_set(tmp_path)
    name, digest = next(iter(expected.items()))
    encoded = json.dumps(expected)[:-1] + f', "{name}": "{digest}"' + "}"

    with pytest.raises(ValueError, match="duplicate expected wheel"):
        _verifier().verify_artifacts(tmp_path, "cpu", encoded)


@pytest.mark.parametrize("encoded", ['[]', '{"file": 12}', '{"file": "not-a-digest"}'])
def test_rejects_invalid_cpu_digest_input(tmp_path: Path, encoded: str) -> None:
    """Malformed dispatch inputs cannot authorize publication."""
    _cpu_set(tmp_path)
    with pytest.raises(ValueError):
        _verifier().verify_artifacts(tmp_path, "cpu", encoded)


@pytest.mark.parametrize("variant", ["vulkan", "cuda"])
def test_preserves_single_gpu_wheel_contract(
    tmp_path: Path, variant: Literal["vulkan", "cuda"],
) -> None:
    """Existing single-wheel promotions still require exact bytes and one artifact."""
    wheel = tmp_path / f"skulk_audio_cpp_{variant}-qualified.whl"
    wheel.write_bytes(b"qualified")
    digest = hashlib.sha256(b"qualified").hexdigest()
    verifier = _verifier()
    assert verifier.verify_artifacts(tmp_path, variant, digest) == (wheel,)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verifier.verify_artifacts(tmp_path, variant, "0" * 64)
    (tmp_path / f"skulk_audio_cpp_{variant}-extra.whl").write_bytes(b"extra")
    with pytest.raises(ValueError, match="exactly one"):
        verifier.verify_artifacts(tmp_path, variant, digest)


def _cuda_set(directory: Path) -> dict[str, str]:
    expected: dict[str, str] = {}
    for platform in ("manylinux_2_35_x86_64", "manylinux_2_35_aarch64"):
        name = f"skulk_audio_cpp_cuda-0.8.2.post1-py3-none-{platform}.whl"
        data = platform.encode()
        (directory / name).write_bytes(data)
        expected[name] = hashlib.sha256(data).hexdigest()
    return expected


def test_gpu_map_authorizes_only_the_selected_platform(tmp_path: Path) -> None:
    """The other downloaded CUDA platform must never enter the publication set."""
    expected = _cuda_set(tmp_path)
    name, digest = next(iter(expected.items()))
    (tmp_path / "skulk_audio_cpp_cpu-unrelated.whl").write_bytes(b"unrelated")
    other = next(value for value in expected if value != name)
    (tmp_path / other).write_bytes(b"unqualified rebuild")
    wheels = _verifier().verify_artifacts(tmp_path, "cuda", json.dumps({name: digest}))
    assert wheels == (tmp_path / name,)


@pytest.mark.parametrize("change", ["missing", "changed_bytes", "wrong_platform", "extra", "multiple", "wrong_variant"])
def test_gpu_map_rejects_invalid_selection(tmp_path: Path, change: str) -> None:
    """No missing, changed, additional, or invalid platform can be promoted."""
    expected = _cuda_set(tmp_path)
    name, digest = next(iter(expected.items()))
    selected = {name: digest}
    if change == "missing":
        (tmp_path / name).unlink()
    elif change == "changed_bytes":
        (tmp_path / name).write_bytes(b"rebuilt")
    elif change == "wrong_platform":
        wrong = name.replace("manylinux_2_35_x86_64", "win32")
        (tmp_path / name).rename(tmp_path / wrong)
        selected = {wrong: digest}
    elif change == "extra":
        (tmp_path / name.replace("post1", "post2")).write_bytes(b"extra")
    elif change == "multiple":
        selected = expected
    else:
        selected = {name.replace("_cuda-", "_vulkan-"): digest}
    with pytest.raises(ValueError):
        _verifier().verify_artifacts(tmp_path, "cuda", json.dumps(selected))


def test_windows_cpu_and_gpu_promotions_select_only_win_amd64(tmp_path: Path) -> None:
    """Windows win_amd64 wheels can be promoted individually without republishing POSIX wheels."""
    verifier = _verifier()
    cpu_dir = tmp_path / "cpu"
    cpu_dir.mkdir()
    for platform in ("macosx_15_0_arm64", "manylinux_2_35_x86_64", "manylinux_2_35_aarch64", "win_amd64"):
        (cpu_dir / f"skulk_audio_cpp_cpu-0.8.2.post3-py3-none-{platform}.whl").write_bytes(platform.encode())
    win_cpu = "skulk_audio_cpp_cpu-0.8.2.post3-py3-none-win_amd64.whl"
    win_cpu_sha = hashlib.sha256(b"win_amd64").hexdigest()
    assert verifier.verify_artifacts(cpu_dir, "cpu", json.dumps({win_cpu: win_cpu_sha})) == (cpu_dir / win_cpu,)

    posix_expected = {
        f"skulk_audio_cpp_cpu-0.8.2.post3-py3-none-{platform}.whl": hashlib.sha256(platform.encode()).hexdigest()
        for platform in ("macosx_15_0_arm64", "manylinux_2_35_x86_64", "manylinux_2_35_aarch64")
    }
    assert {
        wheel.name for wheel in verifier.verify_artifacts(cpu_dir, "cpu", json.dumps(posix_expected))
    } == set(posix_expected)
    all_expected = {**posix_expected, win_cpu: win_cpu_sha}
    assert {
        wheel.name for wheel in verifier.verify_artifacts(cpu_dir, "cpu", json.dumps(all_expected))
    } == set(all_expected)

    for variant in ("vulkan", "cuda"):
        gpu_dir = tmp_path / variant
        gpu_dir.mkdir()
        win_gpu = f"skulk_audio_cpp_{variant}-0.8.2.post2-py3-none-win_amd64.whl"
        (gpu_dir / win_gpu).write_bytes(variant.encode())
        (gpu_dir / f"skulk_audio_cpp_{variant}-0.8.2.post2-py3-none-manylinux_2_35_x86_64.whl").write_bytes(b"linux")
        win_gpu_sha = hashlib.sha256(variant.encode()).hexdigest()
        assert verifier.verify_artifacts(gpu_dir, variant, json.dumps({win_gpu: win_gpu_sha})) == (gpu_dir / win_gpu,)
