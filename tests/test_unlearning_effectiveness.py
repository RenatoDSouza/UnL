import numpy as np
from qfl.evaluation.unlearning import classify_unlearning_effectiveness


def test_unchanged_weights_are_no_effect():
    result = classify_unlearning_effectiveness(weights_before=np.zeros(2), weights_after=np.zeros(2), distance_before=.2, distance_after=.2, retain_metric_drop=0)
    assert result["effectiveness"] == "no_effect"
