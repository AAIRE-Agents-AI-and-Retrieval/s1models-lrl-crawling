"""The post-filter post-filter tests. Synthetic fetches, stub robots fetcher, no network."""
import json

from src import postfilter as P


def fx(idx, url, sha=None, verified=True, final=None):
    return {'crawler': 'A', 'lang': 'xxx', 'fetch_idx': idx, 'phase': 'A', 'url': url,
            'final_url': final or url, 'verified': verified,
            'text_sha1': sha if sha is not None else f'h{idx}'}


def stub(robots):
    """Robots: {robots_url: text or None}; records requests."""
    calls = []

    def f(u):
        calls.append(u)
        return robots.get(u)
    f.calls = calls
    return f


def cache(robots=None, **kw):
    return P.RobotsCache(stub(robots or {}), **kw)


def test_blocklist_substring():
    rows = [fx(1, 'http://ebible.org/a'), fx(2, 'http://x.org/bible.com/a'), fx(3, 'http://ok.org/')]
    out = P.step_blocklist(rows, ['bible.com', 'ebible.org'])
    assert [r['fetch_idx'] for r in out] == [3]


def test_default_blocklist_loads():
    assert 'ebible.org' in P.load_blocklist()


def test_robots_text_quirks():
    assert P.ccbot_blocked_from_text("User-agent: CCBot\nDisallow: /")
    assert not P.ccbot_blocked_from_text("User-agent: *\nDisallow: /")
    assert not P.ccbot_blocked_from_text("User-agent: CCBot\nDisallow: /private")
    assert not P.ccbot_blocked_from_text("user-agent: CCBot\nDisallow: /")
    assert not P.ccbot_blocked_from_text("User-agent: CCBot\nDisallow: / # c")
    assert not P.ccbot_blocked_from_text("User-agent: CCBot\nAllow: /\nDisallow: /")
    assert not P.ccbot_blocked_from_text("User-agent: CCBot\nUser-agent: Other\nDisallow: /")


def test_robots_step_and_cache():
    c = cache({'http://bad.org/robots.txt': 'User-agent: CCBot\nDisallow: /',
               'http://err.org/robots.txt': None})
    rows = [fx(1, 'http://bad.org/a'), fx(2, 'http://bad.org/b'), fx(3, 'http://err.org/a'),
            fx(4, 'https://bad.org/a')]
    out, blocked = P.step_robots(rows, c)
    assert [r['fetch_idx'] for r in out] == [3, 4]  # https is a separate site check
    assert blocked == ['http://bad.org']
    assert len(c.fetcher.calls) == 3  # one per scheme://host


def test_robots_cache_ttl_and_file(tmp_path):
    t = [1000.0]
    path = str(tmp_path / 'rc.json')
    c = cache({}, path=path, now=lambda: t[0])
    c.blocked('http://a.org')
    c.blocked('http://a.org')
    assert len(c.fetcher.calls) == 1
    t[0] += P.ROBOTS_TTL + 1
    c.blocked('http://a.org')
    assert len(c.fetcher.calls) == 2
    c.save()
    c2 = cache({}, path=path, ttl=None, now=lambda: t[0] + 10 ** 7)
    c2.blocked('http://a.org')
    assert c2.fetcher.calls == []  # frozen snapshot


def test_merge_exact_url_union_only():
    rows = [fx(1, 'http://a.org/x'), fx(2, 'https://www.a.org/x'), fx(3, 'https://a.org/x'),
            fx(4, 'http://a.org/x'), fx(5, 'http://b.org/y'), fx(6, 'http://b.org/y')]
    groups, removed = P.step_merge(rows)
    kept = sorted(r['fetch_idx'] for rs in groups.values() for r in rs)
    # A.org group: 4 duplicates 1. b.org single site keeps its duplicate.
    assert kept == [1, 2, 3, 5, 6]
    assert removed == 1


def test_fragment_removal_per_site():
    rows = [fx(1, 'http://a.org/x#1'), fx(2, 'http://a.org/x#2'), fx(3, 'http://a.org/x?'),
            fx(4, 'https://a.org/x#1')]
    groups, _ = P.step_merge(rows)
    out, removed = P.step_fragment(groups)
    by = {r['fetch_idx']: r['url'] for r in out}
    assert by == {1: 'http://a.org/x', 4: 'https://a.org/x'}
    assert removed == 2


def test_step_order_and_report():
    f = [fx(1, 'http://ebible.org/a'),            # blocklist
         fx(2, 'http://bad.org/a'),               # robots
         fx(3, 'http://ok.org/a#x'),
         fx(4, 'http://ok.org/a#y'),              # fragment dup of 3
         fx(5, 'http://ok.org/b', verified=False),
         fx(6, 'http://ok.org/c')]
    c = cache({'http://bad.org/robots.txt': 'User-agent: CCBot\nDisallow: /'})
    out, rep = P.run_postfilter(f, ['ebible.org'], c)
    assert [r['fetch_idx'] for r in out] == [3, 6]
    assert out[0]['url'] == 'http://ok.org/a' and out[0]['host'] == 'ok.org'
    assert rep['verified_in'] == 5 and rep['removed_blocklist'] == 1
    assert rep['removed_robots_ccbot'] == 1 and rep['removed_fragment'] == 1
    assert rep['removed_http_www_merge'] == 0 and rep['verified_kept'] == 2
    # Blocklist runs before robots: ebible.org robots.txt is never requested
    assert 'http://ebible.org/robots.txt' not in c.fetcher.calls


def test_curve_duplicates():
    rows = [
        {'fetch_idx': 2, 'url': 'http://a.org/1', 'text_sha1': 'h1'},
        {'fetch_idx': 3, 'url': 'https://www.a.org/1/', 'text_sha1': 'h2'},  # same url_norm
        {'fetch_idx': 5, 'url': 'http://a.org/2', 'text_sha1': 'h1'},        # same hash
        {'fetch_idx': 6, 'url': 'http://a.org/3', 'text_sha1': 'h3'},
        {'fetch_idx': 9, 'url': 'http://a.org/4', 'text_sha1': 'h4'},        # beyond budget
    ]
    assert P.unique_verified_curve(rows, 8) == [0, 1, 1, 1, 1, 2, 2, 2]
    assert P.unique_verified_curve([], 3) == [0, 0, 0]


def test_cli_files(tmp_path):
    d = tmp_path / 'run'
    d.mkdir()
    with open(d / 'fetches.jsonl', 'w') as f:
        for r in [fx(1, 'http://ok.org/a'), fx(2, 'http://ok.org/a#z', sha='h1')]:
            f.write(json.dumps(r) + '\n')
    out, rep = P.postfilter_dir(str(d), stub({}), robots_cache=str(tmp_path / 'rc.json'))
    assert (d / 'verified_filtered.jsonl').exists()
    assert json.load(open(d / 'postfilter_report.json'))['verified_kept'] == 1
    assert (tmp_path / 'rc.json').exists()
