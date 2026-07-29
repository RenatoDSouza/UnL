from qfl.evaluation.statistics import summarize_samples


def test_single_run_has_no_fabricated_interval():
    result = summarize_samples([.79])
    assert result["sd"] is None and result["ci95_low"] is None
    assert result["uncertainty_estimable"] is False
