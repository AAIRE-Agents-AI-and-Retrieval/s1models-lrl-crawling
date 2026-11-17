"""The scorer must contain the crawl label; else C and CN fail at start (no silent FIFO)."""
import json

import pytest

from src.loop_crawler import FastTextScorer, scorer_from_map


def _train(path, labels):
    fasttext = pytest.importorskip("fasttext")
    data = str(path) + ".txt"
    with open(data, "w") as f:
        for lab in labels:
            for i in range(40):
                f.write("__label__%s __url__ x%s.example/%s __anchor__ w%d\n" % (lab, lab, lab, i % 3))
    fasttext.train_supervised(data, epoch=2, dim=4, minCount=1, thread=1, verbose=0).save_model(str(path))


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    multi, tgt = d / "multi_F2.bin", d / "target_F2.bin"
    _train(multi, ("aaa_Latn", "other"))
    _train(tgt, ("target", "other"))
    return multi, tgt, d


def test_label_present(models):
    multi, _, _ = models
    s = FastTextScorer(str(multi), "aaa_Latn")
    assert s({"url": "http://xaaa_Latn.example/aaa_Latn", "anchor": "w1"}) > 0.0


def test_label_missing_fails(models):
    multi, _, _ = models
    with pytest.raises(ValueError, match="__label__bbb_Latn"):
        FastTextScorer(str(multi), "bbb_Latn")


def test_target_mode(models):
    multi, tgt, _ = models
    FastTextScorer(str(tgt), "any_Latn", label_mode="target")
    with pytest.raises(ValueError, match="__label__target"):
        FastTextScorer(str(multi), "aaa_Latn", label_mode="target")


def test_map(models):
    multi, tgt, d = models
    m = d / "map.json"
    m.write_text(json.dumps({"aaa_Latn": str(multi),
                             "ccc_Latn": {"model": str(tgt), "mode": "target"},
                             "bbb_Latn": str(multi)}))
    assert scorer_from_map(str(m), "aaa_Latn").label == "__label__aaa_Latn"
    assert scorer_from_map(str(m), "ccc_Latn").label == "__label__target"
    with pytest.raises(ValueError):
        scorer_from_map(str(m), "bbb_Latn")  # label not in model
    with pytest.raises(ValueError, match="no entry"):
        scorer_from_map(str(m), "zzz_Latn")
