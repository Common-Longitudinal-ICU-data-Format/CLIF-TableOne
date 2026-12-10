"""Self-tests for the golden normalizer/comparer (fast, no pipeline run)."""
from tests.golden.compare import diff_values
from tests.golden.normalize import mask_text, norm_json, norm_scalar


def test_dtype_families_collapse_in_tolerant_mode():
    a = mask_text("Column 'x' should be DATETIME but is Int32", "tolerant")
    b = mask_text("Column 'x' should be DATETIME but is INTEGER", "tolerant")
    assert a == b
    assert mask_text("Int32", "strict") != mask_text("INTEGER", "strict")


def test_numbers_in_messages_masked_only_when_tolerant():
    s = "9 invalid categorical values (2.8%)"
    assert mask_text(s, "tolerant") == "<N> invalid categorical values (<N>)"
    assert mask_text(s, "strict") == s


def test_paths_and_timestamps_masked_in_both_modes():
    s = "saved to /Users/x/y.csv at 2026-08-21 11:42:27"
    assert mask_text(s, "strict") == "saved to <PATH> at <TS>"


def test_null_equivalence_and_numeric_strings():
    for v in ("", "nan", "NA", None, float("nan")):
        assert norm_scalar(v, "tolerant") is None
    assert norm_scalar("12", "strict") == 12
    assert norm_scalar("12.0", "tolerant") == 12.0
    assert norm_scalar("1,234", "tolerant") == 1234.0


def test_categorical_distribution_order_insensitive():
    a = {"values": ["a", "b"], "counts": [5, 5], "percentages": [50.0, 50.0], "missing_count": 0}
    b = {"values": ["b", "a"], "counts": [5, 5], "percentages": [50.0, 50.0], "missing_count": 0}
    assert norm_json(a, "tolerant") == norm_json(b, "tolerant")


def test_volatile_keys_dropped_and_issue_lists_sorted():
    a = {"backend": "duckdb", "errors": [{"message": "b"}, {"message": "a"}]}
    b = {"backend": "polars", "errors": [{"message": "a"}, {"message": "b"}]}
    assert not diff_values(norm_json(a, "strict"), norm_json(b, "strict"), "strict")


def test_float_tolerance_boundaries():
    assert not diff_values(1.0, 1.0 + 5e-7, "tolerant")
    assert diff_values(1.0, 1.0 + 5e-7, "strict")
    assert diff_values(1.0, 1.01, "tolerant")
