# Copyright 2026 Foxlight Foundation

"""Tests for MLX-native image processor discovery."""

from collections import UserDict
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, cast

import numpy as np
import pytest
from PIL import Image

from skulk.shared.models.model_cards import VisionCardConfig
from skulk.shared.types.common import ModelId
from skulk.worker.engines.mlx import vision as vision_module
from skulk.worker.engines.mlx.vision import VisionEncoder


class _FakeImageProcessor:
    """Sentinel image processor returned by a fake family processor."""


class _FakeCombinedProcessor:
    """Minimal MLX-VLM combined processor with an image processor member."""

    image_processor = _FakeImageProcessor()


class _FakeFamilyProcessor:
    """Minimal family processor exposing the Hugging Face loader contract."""

    seen_repo: str | None = None
    seen_trust_remote_code: bool | None = None

    @classmethod
    def from_pretrained(
        cls,
        repo: str,
        **kwargs: object,
    ) -> _FakeCombinedProcessor:
        cls.seen_repo = repo
        cls.seen_trust_remote_code = cast(bool, kwargs["trust_remote_code"])
        return _FakeCombinedProcessor()


def test_processor_output_accepts_mapping_implementations() -> None:
    """Hugging Face BatchFeature-style mappings must retain pixel values."""
    object_dict = cast(
        Callable[[object], dict[str, object]],
        vision_module.__dict__["_object_dict"],
    )
    pixel_values = np.zeros((1, 3, 8, 8), dtype=np.float32)
    processor_output = UserDict[str, object]({"pixel_values": pixel_values})

    assert object_dict(processor_output)["pixel_values"] is pixel_values


def test_gemma4_processor_batches_single_image_before_generation_slicing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Gemma 4 CHW output must be normalized before pipeline media slicing."""

    class _FakeGemma4Processor:
        max_soft_tokens: int | None = None

        def preprocess(
            self,
            _messages: list[dict[str, object]],
            *,
            return_tensors: str,
            **_kwargs: object,
        ) -> dict[str, object]:
            raise AssertionError("Gemma 4 should use the callable processor path")

        def __call__(
            self,
            *,
            images: list[Image.Image],
            return_tensors: str,
            **_kwargs: object,
        ) -> tuple[dict[str, object], list[int]]:
            assert len(images) == 1
            assert return_tensors == "np"
            return {"pixel_values": np.zeros((3, 768, 768), dtype=np.float32)}, [256]

    def _model_path(*_args: object) -> Path:
        return tmp_path

    monkeypatch.setattr(vision_module, "build_model_path", _model_path)
    encoder = VisionEncoder(
        VisionCardConfig(
            image_token_id=262144,
            model_type="gemma4",
            weights_repo="mlx-community/example",
        ),
        ModelId("mlx-community/example"),
    )
    vars(encoder)["_processor"] = _FakeGemma4Processor()
    vars(encoder)["_processor_loaded"] = True

    pixel_values, grid_thw, token_counts = encoder.preprocess_images(
        [Image.new("RGB", (32, 24))]
    )

    assert not isinstance(pixel_values, list)
    assert pixel_values.shape == (1, 3, 768, 768)
    assert grid_thw is None
    assert token_counts == [256]


@pytest.mark.parametrize(
    ("model_type", "family_module_name"),
    [
        ("qwen3_5", "mlx_vlm.models.qwen3_5"),
        ("qwen3_vl", "mlx_vlm.models.qwen3_vl.processing_qwen3_vl"),
    ],
)
def test_processor_loader_uses_mlx_vlm_family_without_torchvision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_type: str,
    family_module_name: str,
) -> None:
    """Qwen processors should load from MLX-VLM before Transformers."""
    (tmp_path / "config.json").write_text(
        '{"vision_config": {"model_type": "qwen"}}',
        encoding="utf-8",
    )

    def _model_path(*_args: object) -> Path:
        return tmp_path

    def _no_upstream_processor(_repo: str) -> None:
        return None

    monkeypatch.setattr(vision_module, "build_model_path", _model_path)
    monkeypatch.setattr(vision_module, "load_image_processor", _no_upstream_processor)

    def _fake_import_module(module_name: str) -> object:
        if module_name == family_module_name:
            return SimpleNamespace(Qwen3VLProcessor=_FakeFamilyProcessor)
        raise ModuleNotFoundError(name=module_name)

    monkeypatch.setattr(vision_module.importlib, "import_module", _fake_import_module)

    def _fail_transformers_loader(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("MLX-VLM family processor should load first")

    monkeypatch.setattr(
        vision_module,
        "AutoImageProcessor",
        SimpleNamespace(from_pretrained=_fail_transformers_loader),
    )

    encoder = VisionEncoder(
        VisionCardConfig(
            image_token_id=1,
            model_type=model_type,
            weights_repo="mlx-community/example",
        ),
        ModelId("mlx-community/example"),
    )
    encoder.ensure_processor_loaded()

    assert isinstance(encoder.processor, _FakeImageProcessor)
    assert _FakeFamilyProcessor.seen_repo == str(tmp_path)
    assert _FakeFamilyProcessor.seen_trust_remote_code is True


def test_gemma4_processor_restores_numpy_video_slot_without_torchvision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Gemma 4 must restore the slot required by its NumPy-only processor."""
    (tmp_path / "config.json").write_text(
        '{"vision_config": {"model_type": "gemma4"}}',
        encoding="utf-8",
    )
    from transformers.processing_utils import MODALITY_TO_AUTOPROCESSOR_MAPPING

    mapping = cast(
        dict[str, object],
        MODALITY_TO_AUTOPROCESSOR_MAPPING._MAPPING_NAMES,  # type: ignore
    )
    vision_module.__dict__["_restore_video_processor"]()
    original_video_entry = mapping["video_processor"]
    monkeypatch.setattr(vision_module, "_video_processor_patched", False)
    monkeypatch.setattr(
        vision_module,
        "_video_processor_mapping_entry",
        original_video_entry,
    )
    monkeypatch.setitem(mapping, "video_processor", original_video_entry)
    vision_module.__dict__["_patch_video_processor"]()
    assert "video_processor" not in mapping

    class _FakeGemma4Processor:
        seen_repo: str | None = None

        @classmethod
        def from_pretrained(
            cls,
            repo: str,
            **_kwargs: object,
        ) -> _FakeCombinedProcessor:
            assert mapping.get("video_processor") == original_video_entry
            cls.seen_repo = repo
            return _FakeCombinedProcessor()

    def _model_path(*_args: object) -> Path:
        return tmp_path

    def _no_upstream_processor(_repo: str) -> None:
        return None

    def _fake_import_module(module_name: str) -> object:
        if module_name == "mlx_vlm.models.gemma4":
            return SimpleNamespace(Gemma4Processor=_FakeGemma4Processor)
        raise ModuleNotFoundError(name=module_name)

    def _fail_transformers_loader(*_args: object, **_kwargs: object) -> object:
        raise AssertionError(
            "Gemma 4 must not fall through to the pre-patchified HF processor"
        )

    monkeypatch.setattr(vision_module, "build_model_path", _model_path)
    monkeypatch.setattr(vision_module, "load_image_processor", _no_upstream_processor)
    monkeypatch.setattr(vision_module.importlib, "import_module", _fake_import_module)
    monkeypatch.setattr(
        vision_module,
        "AutoImageProcessor",
        SimpleNamespace(from_pretrained=_fail_transformers_loader),
    )

    encoder = VisionEncoder(
        VisionCardConfig(
            image_token_id=1,
            model_type="gemma4",
            weights_repo="mlx-community/example",
        ),
        ModelId("mlx-community/example"),
    )
    encoder.ensure_processor_loaded()

    assert isinstance(encoder.processor, _FakeImageProcessor)
    assert _FakeGemma4Processor.seen_repo == str(tmp_path)
    assert mapping.get("video_processor") == original_video_entry


def test_gemma4_weight_loading_restores_video_slot_before_model_import(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Distributed Gemma 4 vision must restore the slot before loading weights."""
    (tmp_path / "config.json").write_text(
        '{"vision_config": {"model_type": "gemma4"}}',
        encoding="utf-8",
    )
    from transformers.processing_utils import MODALITY_TO_AUTOPROCESSOR_MAPPING

    mapping = cast(
        dict[str, object],
        MODALITY_TO_AUTOPROCESSOR_MAPPING._MAPPING_NAMES,  # type: ignore
    )
    vision_module.__dict__["_restore_video_processor"]()
    original_video_entry = mapping["video_processor"]
    monkeypatch.setattr(vision_module, "_video_processor_patched", False)
    monkeypatch.setattr(
        vision_module,
        "_video_processor_mapping_entry",
        original_video_entry,
    )
    monkeypatch.setitem(mapping, "video_processor", original_video_entry)
    vision_module.__dict__["_patch_video_processor"]()
    assert "video_processor" not in mapping

    def _model_path(*_args: object) -> Path:
        return tmp_path

    class _StopAfterCompatibilityCheckError(Exception):
        """Stop weight loading after the mapping state has been verified."""

    def _verify_mapping_before_import(*_submodules: str) -> object:
        assert mapping.get("video_processor") == original_video_entry
        raise _StopAfterCompatibilityCheckError

    monkeypatch.setattr(vision_module, "build_model_path", _model_path)
    encoder = VisionEncoder(
        VisionCardConfig(
            image_token_id=1,
            model_type="gemma4",
            weights_repo="mlx-community/example",
        ),
        ModelId("mlx-community/example"),
    )
    monkeypatch.setattr(encoder, "_import_mlx_vlm", _verify_mapping_before_import)

    with pytest.raises(_StopAfterCompatibilityCheckError):
        encoder.ensure_loaded()

    assert mapping.get("video_processor") == original_video_entry


def test_processor_loader_reports_transformers_torchvision_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A missing torchvision dependency should become a clear load failure."""
    (tmp_path / "config.json").write_text(
        '{"vision_config": {"model_type": "unknown"}}',
        encoding="utf-8",
    )

    def _model_path(*_args: object) -> Path:
        return tmp_path

    def _no_upstream_processor(_repo: str) -> None:
        return None

    def _missing_module(module_name: str) -> object:
        raise ModuleNotFoundError(name=module_name)

    monkeypatch.setattr(vision_module, "build_model_path", _model_path)
    monkeypatch.setattr(vision_module, "load_image_processor", _no_upstream_processor)
    monkeypatch.setattr(
        vision_module.importlib,
        "import_module",
        _missing_module,
    )

    def _raise_torchvision_import(*_args: object, **_kwargs: object) -> object:
        raise ImportError("AutoImageProcessor requires the Torchvision library")

    monkeypatch.setattr(
        vision_module,
        "AutoImageProcessor",
        SimpleNamespace(from_pretrained=_raise_torchvision_import),
    )

    encoder = VisionEncoder(
        VisionCardConfig(
            image_token_id=1,
            model_type="unknown",
            weights_repo="mlx-community/example",
        ),
        ModelId("mlx-community/example"),
    )

    with pytest.raises(RuntimeError, match="requires the Torchvision library"):
        encoder.ensure_processor_loaded()


def test_separate_processor_repository_is_loaded_at_pinned_revision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Every Hugging Face processor fallback must preserve signed identity."""
    (tmp_path / "config.json").write_text(
        '{"vision_config": {"model_type": "external"}}',
        encoding="utf-8",
    )
    processor_revision = "a" * 40
    observed: dict[str, object] = {}

    def _model_path(*_args: object) -> Path:
        return tmp_path

    def _no_upstream_processor(_repo: str, **_kwargs: object) -> None:
        return None

    def _no_processor_modules(_model_type: str) -> list[object]:
        return []

    def _auto_processor(repo: str, **kwargs: object) -> _FakeImageProcessor:
        observed["repo"] = repo
        observed["kwargs"] = kwargs
        return _FakeImageProcessor()

    monkeypatch.setattr(vision_module, "build_model_path", _model_path)
    monkeypatch.setattr(vision_module, "load_image_processor", _no_upstream_processor)
    monkeypatch.setattr(
        vision_module,
        "_mlx_vlm_processor_modules",
        _no_processor_modules,
    )
    monkeypatch.setattr(
        vision_module,
        "AutoImageProcessor",
        SimpleNamespace(from_pretrained=_auto_processor),
    )
    encoder = VisionEncoder(
        VisionCardConfig(
            image_token_id=1,
            model_type="external",
            weights_repo="org/model",
            processor_repo="org/processor",
            processor_revision=processor_revision,
        ),
        ModelId("org/model"),
    )

    encoder.ensure_processor_loaded()

    assert observed == {
        "repo": "org/processor",
        "kwargs": {
            "trust_remote_code": True,
            "revision": processor_revision,
        },
    }


def test_separate_vision_weights_use_their_immutable_revision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A split vision tower cannot silently resolve from mutable main."""
    calls: list[tuple[ModelId, str | None]] = []

    def _model_path(model_id: ModelId, revision: str | None = None) -> Path:
        calls.append((model_id, revision))
        return tmp_path

    monkeypatch.setattr(vision_module, "build_model_path", _model_path)
    revision = "b" * 40

    VisionEncoder(
        VisionCardConfig(
            image_token_id=1,
            model_type="external",
            weights_repo="org/vision",
            weights_revision=revision,
        ),
        ModelId("registry/alias"),
        "a" * 40,
        ModelId("org/base"),
    )

    assert calls == [
        (ModelId("registry/alias"), "a" * 40),
        (ModelId("org/vision"), revision),
    ]


def test_gemma3n_processor_uses_configured_pil_backend_without_torchvision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Gemma 3n should produce its configured image tensor on the PIL backend."""
    (tmp_path / "config.json").write_text(
        '{"vision_config": {"model_type": "gemma3n"}}',
        encoding="utf-8",
    )
    (tmp_path / "preprocessor_config.json").write_text(
        """{
          "do_convert_rgb": true,
          "do_normalize": false,
          "do_rescale": true,
          "do_resize": true,
          "image_mean": [0.5, 0.5, 0.5],
          "image_processor_type": "SiglipImageProcessorFast",
          "image_std": [0.5, 0.5, 0.5],
          "resample": 2,
          "rescale_factor": 0.00392156862745098,
          "size": {"height": 768, "width": 768}
        }""",
        encoding="utf-8",
    )

    def _model_path(*_args: object) -> Path:
        return tmp_path

    def _no_upstream_processor(_repo: str) -> None:
        return None

    def _fail_transformers_loader(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Gemma 3n should use the concrete PIL backend")

    monkeypatch.setattr(vision_module, "build_model_path", _model_path)
    monkeypatch.setattr(vision_module, "load_image_processor", _no_upstream_processor)
    monkeypatch.setattr(
        vision_module,
        "AutoImageProcessor",
        SimpleNamespace(from_pretrained=_fail_transformers_loader),
    )

    encoder = VisionEncoder(
        VisionCardConfig(
            image_token_id=262145,
            model_type="gemma3n",
            weights_repo="mlx-community/example",
        ),
        ModelId("mlx-community/example"),
    )
    encoder.ensure_processor_loaded()

    processor = encoder.processor
    assert processor is not None
    assert type(processor).__name__ == "SiglipImageProcessorPil"
    pixel_values, grid_thw, token_counts = encoder.preprocess_images(
        [Image.new("RGB", (32, 24))]
    )
    assert not isinstance(pixel_values, list)
    assert pixel_values.shape == (1, 3, 768, 768)
    assert grid_thw is None
    assert token_counts == [256]
    assert np.asarray(pixel_values).dtype == np.float32


def test_bundled_qwen35_uses_staged_processor_and_native_grid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An explicit same-revision processor must never resolve a Hub name."""
    revision = "a" * 40
    repo = ModelId("example/qwen")
    (tmp_path / "config.json").write_text('{"model_type":"qwen3_5"}')
    (tmp_path / "preprocessor_config.json").write_text(
        '{"image_processor_type":"Qwen2VLImageProcessorFast","patch_size":16,'
        '"merge_size":2,"temporal_patch_size":2}'
    )

    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("unexpected processor discovery")

    def staged(*_args: object, **_kwargs: object) -> Path:
        return tmp_path

    monkeypatch.setattr(vision_module, "build_model_path", staged)
    monkeypatch.setattr(vision_module, "load_image_processor", unexpected)
    encoder = VisionEncoder(
        VisionCardConfig(
            model_type="qwen3_5",
            weights_repo=str(repo),
            processor_repo=str(repo),
            processor_revision=revision,
        ),
        ModelId("sovereign/example"),
        revision,
        repo,
        custom_checkpoint=True,
    )
    _, grid, counts = encoder.preprocess_images([Image.new("RGB", (256, 256))])
    assert grid is not None
    assert grid.tolist() == [[1, 16, 16]]
    assert counts == [64]


@pytest.mark.parametrize("weights_repo", ["example/model", "example/vision-weights"])
def test_own_processor_repository_reads_the_local_copy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, weights_repo: str
) -> None:
    """A card naming its own repository must not download the model again.

    Catalog cards for MLX picture models name themselves as the processor
    source. Skulk looked that up online, fetched every weight file, and then
    read the result in the separate-processor format, so pictures failed.
    """
    repo = ModelId("example/model")
    revision = "a" * 40
    local = tmp_path / "model"
    local.mkdir()
    (local / "config.json").write_text('{"model_type":"qwen3_5"}')

    def staged(model_id: ModelId, *_args: object, **_kwargs: object) -> Path:
        return local if model_id == repo else tmp_path / "weights"

    class _Processor:
        def __call__(
            self, *, images: list[Image.Image], return_tensors: str
        ) -> dict[str, object]:
            assert return_tensors == "np"
            return {
                "pixel_values": np.zeros((16, 8), dtype=np.float32),
                "image_grid_thw": np.array([[1, 4, 4]]),
            }

    def load_local(name: str, **options: object) -> _Processor:
        assert name == str(local)
        assert options == {}
        return _Processor()

    monkeypatch.setattr(vision_module, "build_model_path", staged)
    monkeypatch.setattr(vision_module, "load_image_processor", load_local)
    encoder = VisionEncoder(
        VisionCardConfig(
            model_type="qwen3_5",
            weights_repo=weights_repo,
            weights_revision=revision,
            processor_repo=str(repo),
            processor_revision=revision,
        ),
        repo,
        revision,
        repo,
    )

    _, grid, counts = encoder.preprocess_images([Image.new("RGB", (64, 64))])

    assert grid is not None
    assert grid.tolist() == [[1, 4, 4]]
    assert counts == [4]


@pytest.mark.parametrize(
    ("processor_repo", "listed", "allowed"),
    [
        ("org/model", False, False),
        ("org/model", True, True),
        # The card itself names and pins a separate processor repository.
        ("org/processor", False, True),
    ],
)
def test_image_processor_code_follows_the_listed_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    processor_repo: str,
    listed: bool,
    allowed: bool,
) -> None:
    """Both processor fallbacks refuse repository code the card does not list."""
    (tmp_path / "config.json").write_text('{"model_type":"external"}')
    seen: list[object] = []

    def staged(*_args: object, **_kwargs: object) -> Path:
        return tmp_path

    def missing(*_args: object, **_kwargs: object) -> None:
        return None

    class FamilyProcessor:
        @classmethod
        def from_pretrained(cls, _repo: str, **kwargs: object) -> object:
            seen.append(kwargs["trust_remote_code"])
            raise ValueError("no native processor")

    def auto(_repo: str, **kwargs: object) -> _FakeImageProcessor:
        seen.append(kwargs["trust_remote_code"])
        return _FakeImageProcessor()

    def modules(_model_type: str) -> list[object]:
        return [SimpleNamespace(FamilyProcessor=FamilyProcessor)]

    monkeypatch.setattr(vision_module, "build_model_path", staged)
    monkeypatch.setattr(vision_module, "load_image_processor", missing)
    monkeypatch.setattr(vision_module, "_mlx_vlm_processor_modules", modules)
    monkeypatch.setattr(
        vision_module, "AutoImageProcessor", SimpleNamespace(from_pretrained=auto)
    )
    revision = "a" * 40
    VisionEncoder(
        VisionCardConfig(
            model_type="external",
            weights_repo="org/model",
            processor_repo=processor_repo,
            processor_revision=revision,
        ),
        ModelId("org/model"),
        revision,
        repository_code=listed,
    ).ensure_processor_loaded()

    assert seen == [allowed, allowed]
