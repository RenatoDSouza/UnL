from qfl.experiments.grid_search import expand_grid, rank_candidates


def test_grid_deduplicates_irrelevant_reuploads():
    candidates = expand_grid({"fixed": {"num_layers": 2}, "grid": {"encoding": ["angle", "reupload"], "data_reuploads": [1, 2]}})
    assert len(candidates) == 3
    assert len({c.candidate_id for c in candidates}) == 3


def test_one_se_selects_simplest_eligible():
    rows = [
        {"candidate_id": "simple", "num_valid_trials": 5, "metrics_valid": True, "macro_balanced_accuracy_mean": .79, "macro_balanced_accuracy_sd": .01, "macro_balanced_accuracy_n": 5, "num_parameters": 10, "duration_median": 2, "worst_client_balanced_accuracy_mean": .7},
        {"candidate_id": "complex", "num_valid_trials": 5, "metrics_valid": True, "macro_balanced_accuracy_mean": .792, "macro_balanced_accuracy_sd": .02, "macro_balanced_accuracy_n": 5, "num_parameters": 20, "duration_median": 4, "worst_client_balanced_accuracy_mean": .71},
    ]
    assert next(row for row in rank_candidates(rows) if row["selected"])["candidate_id"] == "simple"
