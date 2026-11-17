"""Test-bed host filter of scripts/build_needs_live_web/sample_sites.py for test labels with data (design 5.1 step 1, 8.3)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "build_needs_live_web"))  # release layout
import sample_sites as s  # noqa


def test_keep_test_bed():
    urls = ["https://www.a.org/x", "http://m.a.org/y", "https://b.org/z", "https://ceb.m.wikipedia.org/w",
            "https://sub.a.org/q"]
    assert s.keep_test_bed(urls, {"a.org", "ceb.wikipedia.org"}) == urls[:2] + [urls[3]]


def test_with_data_labels():
    w = s.with_data_labels(os.path.join(ROOT, "config", "panel60.tsv"))
    assert len(w) == 10 and "ceb_Latn" in w and "pfl_Latn" in w and "maz_Latn" not in w
