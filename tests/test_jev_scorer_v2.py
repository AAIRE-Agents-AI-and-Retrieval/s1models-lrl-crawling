"""State v2 (adds the source page language). v1 must stay as in the Jev pilot."""
import pytest

from src import costguard
from src.jev_scorer import JevScorer, cache_key, link_state, source_language
from tests.test_jev_scorer import FakeSession, rec


def rec2(i, src_label="eng_Latn", **kw):
    r = rec(i, **kw)
    r["src_lid_label"] = src_label
    return r


def test_v1_state_unchanged():
    st = link_state(rec2(1))
    assert set(st) == {"link_url", "anchor_text", "text_before_anchor", "text_after_anchor", "source_page_url"}
    assert link_state(rec2(1)) == link_state(rec2(1), version=1)


def test_v2_state_adds_language_name_only():
    st = link_state(rec2(1, "bre_Latn"), version=2, names={"bre_Latn": "Breton"})
    assert st["source_page_language"] == "Breton (Latin script)"
    assert {k: v for k, v in st.items() if k != "source_page_language"} == link_state(rec2(1, "bre_Latn"))
    assert set(st) - set(link_state(rec2(1))) == {"source_page_language"}  # no target facts


def test_source_language_names():
    assert source_language("rus_Cyrl") == "Russian (Cyrillic script)"
    assert source_language("xyz_Latn") == "language code xyz_Latn"  # unknown code: no guess
    assert source_language(None) == "unknown"
    assert source_language("bre_Latn", {"bre_Latn": "Breton"}) == "Breton (Latin script)"


def test_unknown_version_is_error():
    with pytest.raises(ValueError):
        link_state(rec2(1), version=3)


def test_cache_key_includes_version_and_language():
    a1, a2 = link_state(rec2(1, "eng_Latn")), link_state(rec2(1, "eng_Latn"), version=2)
    b2 = link_state(rec2(1, "fra_Latn"), version=2)
    assert cache_key("x", a1, 1) != cache_key("x", a2, 2)
    assert cache_key("x", a2, 2) != cache_key("x", b2, 2)
    assert cache_key("x", a1) == cache_key("x", a1, 1)  # v1 key form is the Jev pilot form


def test_v2_payload_and_cache_separate(tmp_path):
    s = FakeSession()
    g = costguard.Guard("T", "typesafe", "jev", run_cap=1.0, ledger=str(tmp_path / "c.csv"))
    path = str(tmp_path / "cache.jsonl")
    sc1 = JevScorer("bre_Latn", "Breton", "Latin", path, g, key="k", session=s)
    sc2 = JevScorer("bre_Latn", "Breton", "Latin", path, g, key="k", session=s, state_version=2)
    sc1.score([rec2(1)])
    assert s.calls == 1
    body = sc2.payload([link_state(rec2(1, "eng_Latn"), version=2)])
    assert body["state"]["links"]["l0"]["source_page_language"] == "English (Latin script)"
    sc2.score([rec2(1)])
    assert s.calls == 2  # the v1 judgment was not reused for v2
