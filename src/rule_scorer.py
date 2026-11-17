"""Simple-rule link scorers R1 and R2 (design 6.4 arms 7 and 8). Fixed formulas: no training, no tuning.

R1: score = src_conf_L, the GlotLID confidence of the source page if its label is L, else 0
    (the feature `src_conf_L` of src.zeroshot.src_feats; no 0.7 limit).
R2: score = src_conf_L + u_tag_is_L (the feature `u_tag_is_L` of src.zeroshot.url_feats: a language tag of L in
    the target URL, first subdomain label or first two path segments). src_conf_L <= 1, so R2 puts the links with
    a tag of L first, each group ordered by the source-page confidence (lexicographic: tag, then confidence).

The crawler calls `score_many` once per fetched page, as for the ZS arm (design 6.4). Same link-time inputs as
the zero-shot GBM: the source label and confidence of the link record, the target URL.
"""
from src import zeroshot as Z

RULES = ("R1", "R2")


class RuleScorer:
    def __init__(self, rule, lang, thr=0.7):
        if rule not in RULES:
            raise ValueError("unknown rule %r" % rule)
        self.rule, self.lang, self.thr = rule, lang, thr
        self.codes = Z.l_codes(lang)
        self.n_links = self.n_src_L = self.n_tag_L = 0

    def _one(self, r):
        conf = Z.src_feats(r.get("src_lid_label"), r.get("src_lid_conf"), self.lang, self.thr)["src_conf_L"]
        self.n_src_L += conf > 0
        if self.rule == "R1":
            return float(conf)
        tag = Z.url_feats(r["dst_url"], r["src_url"], self.codes, r.get("attrs"))["u_tag_is_L"]
        self.n_tag_L += tag
        return float(conf + tag)

    def score_many(self, recs):
        self.n_links += len(recs)
        return [self._one(r) for r in recs]

    def __call__(self, rec):
        return self.score_many([rec])[0]

    def report(self):
        return dict(rule=self.rule, links_scored=self.n_links, links_src_L=int(self.n_src_L),
                    links_tag_L=int(self.n_tag_L) if self.rule == "R2" else None)
