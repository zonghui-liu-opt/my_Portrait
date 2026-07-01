from pathlib import Path


def test_diffusion_parser_exposes_training_metrics_options():
    parser_source = Path("DiffSynth-Studio/diffsynth/diffusion/parsers.py").read_text()

    assert "--metrics_log_path" in parser_source
    assert "--metrics_log_interval" in parser_source
    assert "--tokens_per_sample" in parser_source
    assert "--disable_train_metrics" in parser_source
