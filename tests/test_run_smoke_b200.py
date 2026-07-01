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


def test_gpu_train_scripts_enable_structured_metrics_logs():
    for script_path in [
        Path("scripts/run_smoke_b200.sh"),
        Path("scripts/run_debug_a800.sh"),
        Path("scripts/run_debug_h20.sh"),
    ]:
        script = script_path.read_text()
        assert "METRICS_LOG_PATH" in script
        assert "--metrics_log_path" in script
        assert "--metrics_log_interval" in script


def test_gpu_train_scripts_add_diffsynth_to_pythonpath():
    for script_path in [
        Path("scripts/run_smoke_b200.sh"),
        Path("scripts/run_debug_a800.sh"),
        Path("scripts/run_debug_h20.sh"),
    ]:
        script = script_path.read_text()
        assert 'export PYTHONPATH="${DIFFSYNTH_ROOT}:${PYTHONPATH:-}"' in script


def test_run_debug_h20_uses_local_paths_and_small_frame_count():
    script = Path("scripts/run_debug_h20.sh").read_text()

    assert 'PROCESSED_DIR="${PROCESSED_DIR:-data/processed_h20_debug}"' in script
    assert 'NUM_FRAMES="${NUM_FRAMES:-73}"' in script
    assert 'SAVE_STEPS="${SAVE_STEPS:-4}"' in script
    assert "scripts/resolve_wan22_model_paths.py" in script
    assert "--model_paths" in script
    assert "--model_id_with_origin_paths" not in script
    assert "/root/wan22_spill/models_t5_umt5-xxl-enc-bf16.pth" in script
