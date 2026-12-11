from pathlib import Path

from inspection.heatmaps import mask_path, select_cases


def make_results():
    # (path, defect_type, gt_label, score), threshold 10 in the tests
    return [
        ("a/test/good/000.png", "good", 0, 5.0),  # TN
        ("a/test/good/001.png", "good", 0, 12.0),  # FP
        ("a/test/good/002.png", "good", 0, 15.0),  # FP, most confident
        ("a/test/scratch_head/000.png", "scratch_head", 1, 20.0),  # TP
        ("a/test/scratch_head/001.png", "scratch_head", 1, 9.0),  # FN, close miss
        ("a/test/thread_top/000.png", "thread_top", 1, 3.0),  # FN, worst miss
    ]


def test_select_cases_puts_each_image_in_the_right_case():
    cases = select_cases(make_results(), threshold=10.0, n=10)
    # number of images in each of the 4 cases
    assert len(cases["true_positive"]) == 1
    assert len(cases["false_positive"]) == 2
    assert len(cases["false_negative"]) == 2
    assert len(cases["true_negative"]) == 1


def test_select_cases_orders_worst_first_and_keeps_n():
    cases = select_cases(make_results(), threshold=10.0, n=1)
    # false_negative keeps only the 3.0 one, false_positive keeps only the 15.0 one
    assert cases["false_negative"][0][3] == 3.0
    assert cases["false_positive"][0][3] == 15.0


def test_score_equal_to_threshold_is_flagged():
    # one defect with score exactly 10.0 must be a true positive
    results = [
        ("a/test/scratch_head/000.png", "scratch_head", 1, 10.0),  # TP
        ("a/test/good/000.png", "good", 0, 10.0),  # FP
    ]
    cases = select_cases(results, threshold=10.0, n=1)
    assert len(cases["true_positive"]) == 1
    assert len(cases["false_positive"]) == 1


def test_mask_path_for_a_defect():
    # Path("a/test/scratch_head/000.png") -> Path("a/ground_truth/scratch_head/000_mask.png")
    original_path = Path("a/test/scratch_head/000.png")
    expected_mask_path = Path("a/ground_truth/scratch_head/000_mask.png")
    assert mask_path(original_path) == expected_mask_path


def test_mask_path_is_none_for_a_good_part():
    original_path = Path("a/test/good/000.png")
    assert mask_path(original_path) is None


def test_true_positives_are_the_lower_median_of_each_defect_type():
    results = [
        ("a/test/scratch_head/000.png", "scratch_head", 1, 30.0),  # TP
        ("a/test/scratch_head/001.png", "scratch_head", 1, 11.0),  # TP
        ("a/test/scratch_head/002.png", "scratch_head", 1, 20.0),  # TP
        ("a/test/thread_top/000.png", "thread_top", 1, 15.0),  # TP
        ("a/test/thread_top/001.png", "thread_top", 1, 17.0),  # TP
        ("a/test/thread_top/002.png", "thread_top", 1, 25.0),  # TP
        ("a/test/thread_top/003.png", "thread_top", 1, 20.0),  # TP
        ("a/test/scratch_neck/000.png", "scratch_neck", 1, 9.0),  # FN
        ("a/test/scratch_neck/001.png", "scratch_neck", 1, 5.0),  # FN
        ("a/test/scratch_neck/002.png", "scratch_neck", 1, 7.0),  # FN
        ("a/test/good/000.png", "good", 0, 3.0),  # TN
        ("a/test/good/001.png", "good", 0, 1.0),  # TN
    ]
    cases = select_cases(results, threshold=10.0, n=1)
    assert len(cases["true_positive"]) == 2
    tp_scratch_head = [result for result in cases["true_positive"] if result[1] == "scratch_head"][
        0
    ]
    assert tp_scratch_head[3] == 20.0  # median of [30.0, 11.0, 20.0] is 20.0
    tp_thread_top = [result for result in cases["true_positive"] if result[1] == "thread_top"][0]
    assert tp_thread_top[3] == 17.0  # lower median of [15.0, 17.0, 25.0, 20.0] is 17.0
