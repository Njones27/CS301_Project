from routing import baselines, phase3
from routing.metrics import macro_f1


def test_shared_macro_f1_counts_absent_intents_and_zero_division():
    assert baselines.macro_f1 is phase3.macro_f1 is macro_f1
    # The absent third intent contributes zero; it must not disappear from the mean.
    assert macro_f1(["a", "b"], ["a", "b"], ["a", "b", "c"]) == 2 / 3
