from pathlib import Path


SCRIPT = Path("scripts/run_smoke_b200.sh").read_text()


def test_run_smoke_b200_uses_cuda0_single_process_and_inner_paths():
    assert 'CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"' in SCRIPT
    assert "--num_processes 1" in SCRIPT
    assert "/srv/workspace/Kirin_AI_Workspace/TMG_I/l00832862/shared_checkpoints/Wan2.2-TI2V-5B" in SCRIPT
    assert "/srv/workspace/Kirin_AI_Workspace/TMG_II/c00946193/Project/DataSet/人像分类/大头照_video_matched.json" in SCRIPT


def test_run_smoke_b200_uses_local_model_paths_resolver():
    assert "scripts/resolve_wan22_model_paths.py" in SCRIPT
    assert "--model_paths" in SCRIPT
    assert "--model_id_with_origin_paths" not in SCRIPT
