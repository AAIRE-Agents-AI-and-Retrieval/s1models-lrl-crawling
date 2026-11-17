"""The test bed controller: state per label and scheduler rules (no ssh, dry step)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "build_needs_live_web"))  # release layout
import build_controller as c  # noqa


def job(rc=None, alive=False, starting=False):
    return {"rc": rc, "alive": alive, "starting": starting}


def poll(jobs=None, batches=None, free=100.0, mem=20.0, e55=False):
    return {"jobs": jobs or {}, "batches": batches or {}, "free_gb": free, "mem_avail_gb": mem, "e55": e55}


def test_label_state_stages():
    p = poll({"site_a": job(0), "onehop_1": job(0), "label_a": job(alive=True)}, {"onehop_1": ["a"]})
    assert c.label_state(p, "a") == ("label", "run")
    assert c.label_state(p, "b") == ("site", None)
    p = poll({"site_a": job(0), "onehop_1": job(0), "label_a": job(0), "replay_a": job(0)}, {"onehop_1": ["a"]})
    assert c.label_state(p, "a") == ("done", "ok")
    assert c.label_state(poll({"site_a": job(1)}), "a") == ("site", "failed")
    assert c.label_state(poll({"site_a": job()}), "a") == ("site", "lost")
    assert c.label_state(poll({"site_a": job(starting=True)}), "a") == ("site", "run")


def test_conflicts():
    s = {"a": {"sampled": [{"host": "x.org"}, {"host": "y.org"}]}, "b": {"sampled": [{"host": "x.org"}]},
         "c": {"sampled": [{"host": "z.org"}]}}
    assert c.conflicts(s) == {"a": {"b"}, "b": {"a"}, "c": set()}


def test_step_rules():
    plan = [{"label": "a", "host": "hostB", "order": 1}, {"label": "b", "host": "hostB", "order": 2},
            {"label": "c", "host": "hostA", "order": 3}, {"label": "d", "host": "hostA", "order": 4},
            {"label": "e", "host": "hostA", "order": 5}]
    conf = {"a": {"b"}, "b": {"a"}}
    polls = {"hostB": poll(), "hostA": poll(e55=True, jobs={"site_x": job(alive=True)})}
    got = c.step(plan, polls, conf, log=lambda m: None, dry=True)
    # A starts, b waits for a (shared host); hostA: the Jev CN pilot runs, 1 job runs already -> only one more
    assert got == [("hostB", "site_a"), ("hostA", "site_c")]
    # Low disk: no new site job
    polls = {"hostB": poll(free=44), "hostA": poll(free=44)}
    assert c.step(plan, polls, conf, log=lambda m: None, dry=True) == []
    # One-hop: one batch over both hosts, all waiting labels of the first host
    polls = {"hostB": poll({"site_a": job(0), "site_b": job(0)}, free=44),
             "hostA": poll({"site_c": job(0)}, free=44)}
    got = c.step(plan, polls, conf, log=lambda m: None, dry=True)
    assert got == [("hostB", "onehop_1")]


def test_overlap():
    assert c.overlap({"WWW.x.org:80"}, {"x.org"})
    assert c.overlap({"a.x.org"}, {"x.org"})  # netloc in scope of the sampled host
    assert c.overlap({"x.org"}, {"a.x.org"})
    assert not c.overlap({"notx.org", "y.org"}, {"x.org"})
    assert not c.overlap(set(), {"x.org"})


def test_onehop_site_overlap():
    plan = [{"label": "a", "host": "hostB", "order": 1}, {"label": "b", "host": "hostA", "order": 2},
            {"label": "c", "host": "hostA", "order": 3}]
    sh = {"a": {"x.org"}, "b": {"y.org"}, "c": {"z.org"}}
    nets = {"b": {"www.x.org"}, "c": {"q.org"}}
    nf = lambda h, l: nets[l]  # noqa
    # Site a runs; b and c wait for one-hop; b fetches x.org -> deferred, c starts
    polls = {"hostB": poll({"site_a": job(alive=True)}, free=44),
             "hostA": poll({"site_b": job(0), "site_c": job(0)}, free=44)}
    got = c.step(plan, polls, {}, log=lambda m: None, dry=True, shosts=sh, netlocs=nf)
    assert got == [("hostA", "onehop_1")]
    # Only b waits: deferred, nothing starts
    polls["hostA"] = poll({"site_b": job(0), "site_c": job(0), "onehop_1": job(0), "label_c": job(0)}, {"onehop_1": ["c"]}, free=44)
    got = c.step(plan, polls, {}, log=lambda m: None, dry=True, shosts=sh, netlocs=nf)
    assert not [g for g in got if g[1].startswith("onehop")]
    # First host has only blocked labels: the other host gets the one-hop job
    plan2 = [{"label": "b", "host": "hostA", "order": 1}, {"label": "c", "host": "hostB", "order": 2}]
    polls = {"hostA": poll({"site_b": job(0), "site_a": job(alive=True)}, free=44),
             "hostB": poll({"site_c": job(0)}, free=44)}
    sh2 = dict(sh, a={"x.org"})
    plan3 = plan2 + [{"label": "a", "host": "hostA", "order": 3}]
    got = c.step(plan3, polls, {}, log=lambda m: None, dry=True, shosts=sh2, netlocs=nf)
    assert got == [("hostB", "onehop_1")]
    # Reverse: one-hop of b runs and fetches x.org -> site a does not start
    polls = {"hostB": poll(), "hostA": poll({"site_b": job(0), "onehop_1": job(alive=True)}, {"onehop_1": ["b"]})}
    got = c.step(plan, polls, {}, log=lambda m: None, dry=True, shosts=sh, netlocs=nf)
    assert got == [("hostA", "site_c")]
