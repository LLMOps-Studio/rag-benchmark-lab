import pytest

from rag_benchmark_lab.scoring import ScorerConfig, score


def test_contains_is_case_insensitive():
    assert score("The request is approved.", "APPROVED", ScorerConfig())
    assert not score("No decision yet.", "APPROVED", ScorerConfig())


def test_exact_trims_and_ignores_case():
    cfg = ScorerConfig(name="exact")
    assert score("  Approved \n", "approved", cfg)
    assert not score("approved, probably", "approved", cfg)


def test_label_set_rejects_answers_with_two_labels():
    cfg = ScorerConfig(name="label_set", labels=["APPROVED", "REJECTED", "PENDING"])
    assert score("Decision: APPROVED", "APPROVED", cfg)
    assert not score("APPROVED or REJECTED, unclear", "APPROVED", cfg)
    assert not score("PENDING", "APPROVED", cfg)


def test_label_set_matches_whole_words_only():
    cfg = ScorerConfig(name="label_set", labels=["ok", "not_ok"])
    assert not score("token", "ok", cfg)


def test_regex_uses_pattern_or_expected():
    assert score(
        "Order ORD-88213 shipped", "", ScorerConfig(name="regex", pattern=r"ORD-\d{5}")
    )
    assert score("code A7", r"[A-Z]\d", ScorerConfig(name="regex"))
    assert not score("anything", "(", ScorerConfig(name="regex"))


def test_json_field_reads_object_inside_a_code_fence():
    cfg = ScorerConfig(name="json_field", field="intent")
    assert score('```json\n{"intent": "Refund"}\n```', "refund", cfg)
    assert not score("not json", "refund", cfg)
    assert not score('{"other": "refund"}', "refund", cfg)


@pytest.mark.parametrize(
    "kwargs",
    [{"name": "label_set"}, {"name": "json_field"}, {"name": "regex", "pattern": "("}],
)
def test_invalid_configs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ScorerConfig(**kwargs)
