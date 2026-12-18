import numpy as np

from qdbench import stats


def test_bootstrap_ci_brackets_mean_and_is_seeded():
    x = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1]
    lo, hi = stats.bootstrap_ci(x)
    assert lo <= np.mean(x) <= hi
    assert (lo, hi) == stats.bootstrap_ci(x)


def test_balanced_accuracy_of_constant_guesser_is_half():
    yes = [1.0] * 13   # always-YES is right on every YES problem
    no = [0.0] * 17    # and wrong on every NO problem
    assert stats.balanced(yes, no) == 0.5
    assert stats.balanced_ci(yes, no) == (0.5, 0.5)


def test_permutation_test_separates_clear_difference_only():
    a = [1.0] * 40 + [0.0] * 10
    b = [0.0] * 40 + [0.0] * 10
    assert stats.paired_permutation_p(a, b) < 0.001
    assert stats.paired_permutation_p(a, a) == 1.0


def test_rank_ranges():
    strong = [1.0] * 50
    weak = [0.0] * 50
    tie = [1.0] * 25 + [0.0] * 25
    rr = stats.rank_ranges(["s", "t", "w"], [strong, tie, weak], [1.0, 0.5, 0.0])
    assert rr == {"s": "1", "t": "2", "w": "3"}
    rr2 = stats.rank_ranges(["a", "b"], [tie, tie[::-1]], [0.5, 0.5])
    assert rr2 == {"a": "1-2", "b": "1-2"}
