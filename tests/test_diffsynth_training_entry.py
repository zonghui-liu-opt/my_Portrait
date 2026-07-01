from pathlib import Path


def test_wan_train_only_builds_audio_operator_when_audio_key_is_requested():
    source = Path("DiffSynth-Studio/examples/wanvideo/model_training/train.py").read_text()

    assert 'data_file_keys = args.data_file_keys.split(",")' in source
    assert 'if "input_audio" in data_file_keys:' in source
    assert 'special_operator_map["input_audio"] = ToAbsolutePath(args.dataset_base_path) >> LoadAudio(sr=16000)' in source
