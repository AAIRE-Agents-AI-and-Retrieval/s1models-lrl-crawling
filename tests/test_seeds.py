from src import seeds


def test_blocklist_substring():
    urls = ["http://a.org/x", "http://bible.com/y", "http://b.org/ebible.org/z"]
    assert seeds.drop_blocked(urls, ["bible.com", "ebible.org"]) == ["http://a.org/x"]


def test_shuffle_fixed_seed_and_order_independent():
    urls = ["http://h%d.org/" % i for i in range(20)]
    a = seeds.shuffle(urls)
    assert a == seeds.shuffle(list(reversed(urls)))
    assert sorted(a) == sorted(urls) and a != sorted(urls)


def test_cap_per_host_in_sequence():
    urls = ["http://A.org/%d" % i for i in range(5)] + ["http://b.org/1"]
    out = seeds.cap_per_host(urls)
    assert out == urls[:3] + ["http://b.org/1"]


def test_is_keep_strict():
    assert seeds.is_keep("bre_Latn", 0.71, "bre_Latn")
    assert not seeds.is_keep("bre_Latn", 0.7, "bre_Latn")
    assert not seeds.is_keep("fra_Latn", 0.99, "bre_Latn")
    assert not seeds.is_keep(None, None, "bre_Latn")


def test_build_seeds_stops_at_target_with_stub():
    cands = ["http://h%d.org/" % i for i in range(20)]

    def stub(url, lang, ctx):
        n = int(url.split("//h")[1].split(".")[0])
        return {"url": url, "kept": n % 2 == 0, "robots_skipped": False, "error": None}

    kept, recs = seeds.build_seeds("x", cands, {}, target=5, check=stub)
    assert kept == ["http://h%d.org/" % i for i in (0, 2, 4, 6, 8)]
    assert len(recs) == 9


def test_build_seeds_runs_out():
    kept, recs = seeds.build_seeds("x", ["http://a/"], {}, target=5,
                                   check=lambda u, l, c: {"url": u, "kept": True})
    assert kept == ["http://a/"]
