from pathlib import Path
import pytest
from qfl.experiments.scientific_pipeline import ScientificPipeline, load_pipeline_config


def test_pipeline_config_requires_five_confirmatory_seeds(tmp_path: Path):
    config = tmp_path / "bad.yaml"
    config.write_text("seeds: {confirmatory: [1]}\nscreening: {}\nrefinement: {}\nselection: {split: validation}\nunlearning: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="five confirmatory"):
        load_pipeline_config(config)


def test_dry_run_never_accesses_test(tmp_path: Path):
    config_path = Path("experiments/pipeline_v3.yaml")
    config = load_pipeline_config(config_path)
    result = ScientificPipeline(config, config_path, output_root=tmp_path, run_id="dry", dry_run=True).run()
    assert result["status"] == "planned"
    assert result["test_accessed"] is False
    assert result["plan"]["screening_trials"] == 72
