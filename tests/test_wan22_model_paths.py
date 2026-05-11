from pathlib import Path

import pytest

from scripts.resolve_wan22_model_paths import resolve_model_paths


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def test_resolve_model_paths_groups_dit_shards_and_required_wan_files(tmp_path):
    root = tmp_path / "Wan2.2-TI2V-5B"
    _touch(root / "diffusion_pytorch_model-00002-of-00002.safetensors")
    _touch(root / "diffusion_pytorch_model-00001-of-00002.safetensors")
    _touch(root / "models_t5_umt5-xxl-enc-bf16.pth")
    _touch(root / "Wan2.2_VAE.pth")

    model_paths = resolve_model_paths(root)

    assert model_paths == [
        [
            str(root / "diffusion_pytorch_model-00001-of-00002.safetensors"),
            str(root / "diffusion_pytorch_model-00002-of-00002.safetensors"),
        ],
        str(root / "models_t5_umt5-xxl-enc-bf16.pth"),
        str(root / "Wan2.2_VAE.pth"),
    ]


def test_resolve_model_paths_reports_missing_required_files(tmp_path):
    root = tmp_path / "Wan2.2-TI2V-5B"
    root.mkdir()

    with pytest.raises(FileNotFoundError, match="diffusion_pytorch_model"):
        resolve_model_paths(root)
