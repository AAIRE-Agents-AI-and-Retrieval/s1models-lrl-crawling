# Trained-scorer-weakness: why the per-language scorer (PL) is not better than B

Raw numbers: `results/trained_scorer_weakness.json`. Code: `scripts/trained_scorer_weakness.py`, `scripts/collect_traces.py`.
Cache: `results/fetch_traces.tsv` (60 rows), `results/trained_scorer_models.json` (10 PL model metadata records).
Test: `tests/test_trained_scorer_weakness.py`.

This is a diagnosis only. It does not change a method, a run or a main number. All V values come from
`results/harvest_statistics.json`. The main statistic stays as the main runs give it: PL vs B median V/B 1.168 [0.732, 1.847],
n 9, set D26-B, Holm p 0.81.

## Method

1. Per label: the CC pair files of the PL labels (`lrl-crawl-data/cc/e43/<L>/pairs*.jsonl`). The script applies
   the same host rule as `src/pl_train.py` (`select_pairs`): it drops the pairs on a store site of L and on a
   test-bed-half site, and it keeps only sources on training sites. Positive = target page in L with GlotLID
   confidence >= 0.7 (the PL training rule).
2. Training data versus test bed: the share of in-site pairs, of Wikipedia pairs, and the concentration of
   positives on few sites (effective sites = 1/HHI). The script counts this before the store rule, on the
   training-half sources. The test-bed side is the top host of the ORACLE run and its share of ORACLE V.
3. Run traces: a small stdlib script reads `fetches.jsonl` and `curve.json` of the main runs (arms B, ORACLE, ZS,
   ZSL, JEV, PL, all mode CN, seed 0) on the run hosts. It prints only counts, shares, host names and medians.
   It does not copy page text.
4. The own-data curve: mean AP over 3 seeds of the own-data scorer with all positives (N = "all"), and the zero-shot AP, from
   `results/own_data_curve.json (not shipped)`.
5. Rank correlations: Spearman rho, n 10 and n 9. They are descriptive only. There is no test.

## How to rebuild

```
# 1. cache (read-only on the hosts, stdout only; done on 2026-11-06)
ssh <host> 'nice -n 19 python3 - ~/lrl-crawl-data/e39/runs' < scripts/collect_traces.py > /tmp/<host>.out   # once per run host
~/lrl-crawl-data/venv/bin/python scripts/trained_scorer_weakness.py merge-traces /tmp/*.out
# 2. analysis (about 45 s; reads the cache, results/harvest_statistics.json, results/own_data_curve.json (not shipped),
#    the CC pair files and the host split)
~/lrl-crawl-data/venv/bin/python scripts/trained_scorer_weakness.py analyze
```

Step 1 is only necessary if the main runs change. Step 2 uses the committed cache.

## T1 per label (Q1)

Pairs, positives and sites are after the full host rule (the PL training data). D26-B: y = in the main set.

| Label | D26-B | pairs kept | positives | negatives | pos. share | sites with pos. | main neg. class (share) | B | ZS | ZSL | JEV | PL | ORACLE | PL/B | PL/ZS | PL/ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ast_Latn | y | 34767 | 1299 | 33468 | 0.037 | 5 | spa_Latn (0.86) | 6345 | 6768 | 7040 | 6964 | 6498 | 7100 | 1.024 | 0.960 | 0.915 |
| bew_Latn | y | 142082 | 2069 | 140013 | 0.015 | 20 | ind_Latn (0.81) | 238 | 441 | 408 | 472 | 278 | 409 | 1.168 | 0.630 | 0.680 |
| ceb_Latn | y | 207304 | 2150 | 205154 | 0.010 | 22 | eng_Latn (0.17) | 3499 | 3903 | 4633 | 4671 | 4660 | 4693 | 1.332 | 1.194 | 0.993 |
| cos_Latn | y | 147961 | 1652 | 146309 | 0.011 | 25 | eng_Latn (0.27) | 1357 | 2615 | 2905 | 3507 | 2625 | 4781 | 1.934 | 1.004 | 0.549 |
| dsb_Latn | y | 2051 | 595 | 1456 | 0.290 | 1 | eng_Latn (0.47) | 2515 | 3679 | 4305 | 4055 | 2621 | 5356 | 1.042 | 0.712 | 0.489 |
| hsb_Latn | y | 20348 | 5040 | 15308 | 0.248 | 5 | deu_Latn (0.70) | 2653 | 3612 | 4093 | 5328 | 4900 | 5522 | 1.847 | 1.357 | 0.887 |
| lld_Latn | y | 24062 | 1565 | 22497 | 0.065 | 7 | deu_Latn (0.46) | 521 | 758 | 723 | 1078 | 917 | 668 | 1.760 | 1.210 | 1.373 |
| ltg_Latn | y | 20685 | 685 | 20000 | 0.033 | 7 | lvs_Latn (0.77) | 960 | 1328 | 1390 | 2168 | 703 | 2320 | 0.732 | 0.529 | 0.303 |
| pfl_Latn | y | 34596 | 1182 | 33414 | 0.034 | 10 | deu_Latn (0.95) | 1790 | 3377 | 3642 | 3246 | 30 | 5466 | 0.017 | 0.009 | 0.005 |
| rmn_Latn | n | 21787 | 660 | 21127 | 0.030 | 7 | swe_Latn (0.47) | 66 | 66 | 66 | 68 | 68 | 66 | 1.030 | 1.030 | 1.030 |

Labels that still have >= 1000 positives on >= 9 sites after the full host rule: bew, ceb, cos, pfl (4 of 10).
Design 4.4 counts the group rule before the store rule. The store rule removes much data: dsb keeps 2051 of 11406
pairs (9355 dropped by the store rule) and has positives on 1 site only. ast has 6174 training-half positives
before the store rule (T3) and 1299 after it.

Sensitivity (D26-B, n 9):

| quantity | all 9 | without pfl |
|---|---|---|
| median PL/B | 1.168 | 1.250 |
| median ZS/B | 1.455 | 1.419 |
| median PL/ZS | 0.960 | 0.982 |

PL vs ZS on D26-B: 4 wins, 0 ties, 5 losses. Without pfl, PL is still below ZS in the median.

## T2 rank correlation with training size (Q2, descriptive only)

| pair | all 10 | D26-B (n 9) |
|---|---|---|
| PL/B ~ positives | 0.661 | 0.700 |
| PL/ZS ~ positives | 0.515 | 0.667 |
| PL/B ~ pairs kept | 0.212 | 0.217 |
| PL/ZS ~ pairs kept | -0.006 | 0.033 |
| PL/B ~ pos. share | -0.115 | -0.100 |
| PL/ZS ~ pos. share | 0.091 | 0.167 |
| PL/B ~ sites with positives | 0.252 | 0.286 |
| PL/ZS ~ sites with positives | -0.098 | -0.067 |

The correlation with the number of positives is positive (0.5 to 0.7). The correlation with the number of pairs,
the positive share and the number of sites is near zero. n is 9 or 10. This is weak evidence. Do not use it as a test.

## T3 training links vs test-bed links (Q3)

Training-half sources, before the store rule. Test side: the ORACLE run of the main runs.

| Label | pairs | positives | pos. share | in-site share | wiki share | sites with pos. | top site share of pos. | eff. sites | empty anchor pos/neg | test: ORACLE top host | its share of ORACLE V |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ast_Latn | 42330 | 6174 | 0.146 | 1.000 | 0.000 | 10 | 0.538 | 3.0 | 0.11 / 0.16 | ast.wikipedia.org | 0.707 |
| bew_Latn | 144943 | 2095 | 0.015 | 1.000 | 0.000 | 22 | 0.636 | 2.3 | 0.00 / 0.12 | arifien.com | 0.852 |
| ceb_Latn | 207304 | 2150 | 0.010 | 1.000 | 0.000 | 22 | 0.339 | 6.5 | 0.02 / 0.06 | ceb.eferrit.com | 0.957 |
| cos_Latn | 153653 | 1725 | 0.011 | 1.000 | 0.000 | 27 | 0.214 | 8.0 | 0.07 / 0.08 | co.wikipedia.org | 0.808 |
| dsb_Latn | 10636 | 3676 | 0.346 | 1.000 | 0.000 | 10 | 0.597 | 2.4 | 0.06 / 0.08 | dsb.wikipedia.org | 0.849 |
| hsb_Latn | 42699 | 15003 | 0.351 | 1.000 | 0.030 | 10 | 0.258 | 5.5 | 0.05 / 0.05 | serbske-nowiny.de | 0.715 |
| lld_Latn | 31975 | 2619 | 0.082 | 1.000 | 0.000 | 10 | 0.489 | 3.0 | 0.27 / 0.06 | chemun.urtijei.bz.it | 0.665 |
| ltg_Latn | 22526 | 1226 | 0.054 | 1.000 | 0.043 | 10 | 0.457 | 2.7 | 0.11 / 0.04 | lgsc.lv | 0.705 |
| pfl_Latn | 34604 | 1190 | 0.034 | 1.000 | 0.000 | 11 | 0.548 | 2.6 | 0.00 / 0.04 | pfl.wikipedia.org | 0.755 |
| rmn_Latn | 53596 | 1042 | 0.019 | 1.000 | 0.000 | 9 | 0.394 | 3.8 | 0.30 / 0.03 | socialstyrelsen.se | 0.114 |

Findings:
- All training pairs are in-site links (design 8.2 step 2). The crawl must also follow cross-site links, and PL
  never saw one.
- The positives come from few sites: 2.3 to 8.0 effective sites, and the top site holds 21 % to 64 % of them.
  The model can learn the URL tokens of these sites, not the language.
- The host split makes training sites and test-bed sites disjoint. In the test bed, one host gives most of the
  ORACLE V for 9 of 10 labels (66 % to 96 %). For ast, cos, dsb and pfl this host is the Wikipedia of L. The
  training data has almost no Wikipedia links (wiki share 0 to 0.043).

What the own-data curve predicted (T5): the own-data scorer beats zero-shot only on dev labels with many hosts (bre 125, ike 42).
It loses on chv (17 hosts), kbd (2), lug (6) and sma (10). By that rule, PL should be <= ZS on the 7 test labels
with <= 10 sites with positives (ast, dsb, hsb, lld, ltg, pfl, rmn). Observed: 4 of 7 are below ZS (ast, dsb, ltg,
pfl), 3 are at or above ZS (hsb, lld, rmn). Of the 3 labels with > 10 sites, 2 are at or above ZS (ceb, cos) and
1 is below (bew). The own-data curve prediction holds in direction, but weakly at the label level.

### T5 the own-data curve dev labels: own-data scorer with all positives vs zero-shot (AP on set B links)

| dev label | positives | hosts with pos. | own-data AP (all) | zero-shot AP | own >= zero-shot |
|---|---|---|---|---|---|
| bre_Latn | 33796 | 125 | 0.879 | 0.857 | y |
| chv_Cyrl | 3228 | 17 | 0.785 | 0.790 | n |
| ike_Cans | 9796 | 42 | 0.924 | 0.894 | y |
| kbd_Cyrl | 1668 | 2 | 0.031 | 0.302 | n |
| lug_Latn | 4435 | 6 | 0.386 | 0.714 | n |
| sma_Latn | 1328 | 10 | 0.495 | 0.510 | n |

## Inputs of PL and ZS (Q4)

| signal | ZS (design 7.1, 25 features) | PL (feature set F2) |
|---|---|---|
| target URL tokens (host, path, TLD) | language tags of the URL only | yes |
| anchor text | GlotLID P(L) and rank | yes (raw tokens) |
| context text (200 + 200 characters) | GlotLID P(L) and rank | no |
| language and confidence of the source page | yes | no |
| hreflang | yes | no |
| same host / same registered domain | yes | no |
| anchor length, links on the source page | yes | no |
| GlotLID language evidence (all languages) | yes | no (it learns tokens from 1 to 25 sites) |

In the first zero-shot runs (feature set v1), the strongest zero-shot features by permutation AP drop are source-page language
confidence (0.1156), URL language tag is L (0.1000) and anchor P(L) (0.0739). PL has none of the first two in this
form, and it sees the anchor only as raw tokens. Thus PL has no direct way to tell L from a close neighbour
language when the URL tokens and the anchor look the same.

E35b reports that a per-language map is a little better than zero-shot offline on the CC labels (site-AP 0.703 vs
0.664). That test uses CC links from the same kind of sites as the training data. The crawl test bed has other
sites (T3). This can explain why the offline gain does not carry over.

## Run traces (Q5)

### T4 fetched pages: share in L and main other language (GlotLID conf >= 0.7), top host share

Other = the most frequent other language of the fetches of that arm (it can differ by arm).

| Label | B other | ZS other | PL other | ZS in L | PL in L | PL top host (share of fetches) | PL/ZS at 10 / 25 / 50 / 100 % of budget |
|---|---|---|---|---|---|---|---|
| ast_Latn | spa 0.02 | spa 0.01 | eng 0.03 | 0.98 | 0.97 | ast.wikipedia.org (0.94) | 1.15 / 1.07 / 1.01 / 0.96 |
| bew_Latn | ind 0.84 | ind 0.55 | ind 0.68 | 0.39 | 0.24 | lolobua.blogspot.com (0.31) | 0.49 / 0.34 / 0.46 / 0.63 |
| ceb_Latn | eng 0.17 | eng 0.05 | eng 0.00 | 0.87 | 1.00 | ceb.eferrit.com (0.98) | 1.09 / 1.07 / 1.08 / 1.19 |
| cos_Latn | eng 0.08 | scn 0.04 | ita 0.03 | 0.93 | 0.92 | co.wikipedia.org (0.78) | 0.93 / 1.08 / 1.04 / 1.00 |
| dsb_Latn | deu 0.27 | deu 0.11 | deu 0.40 | 0.85 | 0.58 | dsb.wikipedia.org (0.98) | 0.97 / 0.64 / 0.65 / 0.71 |
| hsb_Latn | deu 0.09 | deu 0.07 | dsb 0.03 | 0.89 | 0.96 | serbske-nowiny.de (0.81) | 1.10 / 1.06 / 1.11 / 1.36 |
| lld_Latn | deu 0.30 | deu 0.34 | ita 0.14 | 0.37 | 0.63 | comune.santacristina.bz.it (0.32) | 0.79 / 0.85 / 0.64 / 1.21 |
| ltg_Latn | lvs 0.41 | lvs 0.13 | lvs 0.60 | 0.71 | 0.36 | vieteja.lv (0.28) | 0.55 / 0.70 / 0.49 / 0.53 |
| pfl_Latn | deu 0.32 | deu 0.11 | deu 0.96 | 0.80 | 0.01 | frankfurt-skyliners.de (0.98) | 0.09 / 0.03 / 0.02 / 0.01 |
| rmn_Latn | swe 0.78 | swe 0.77 | swe 0.71 | 0.04 | 0.04 | isof.se (0.57) | 1.23 / 0.95 / 1.01 / 1.03 |

The budget-share columns use the post-filter V curve of each run. Medians on D26-B: PL/ZS 0.934 at 10 %, 0.855 at
25 %, 0.649 at 50 %, 0.960 at 100 %. PL is not better than ZS early in the crawl.

Findings:
1. pfl collapse. PL sent 6417 of 6562 fetches (0.978) to one German basketball-club site. 4 of the 30 verified pfl
   pages are on that site, so the site is in the closed graph for a correct reason. PL scores were flat: median
   score 0.081 for verified fetches and 0.083 for other fetches, fetched-page AUC 0.52. PL V was 28 at 10 % of the
   budget and 30 at the end. ZS fetched 0.80 in pfl, with pfl.wikipedia.org as the top host.
2. Neighbour-language over-fetch. On the 4 labels where PL loses most to ZS, PL fetches a larger share of the
   main neighbour language than ZS: dsb deu 0.40 vs 0.11, ltg lvs 0.60 vs 0.13, bew ind 0.68 vs 0.55, pfl deu 0.96
   vs 0.11. For dsb, both arms fetch mostly from the same Wikipedia host (PL 0.98, ZS 0.78), but PL picks more
   German pages on it (PL in L 0.58, ZS 0.85). Thus PL does not separate L from the neighbour language inside
   one site.
3. Where PL wins (ceb, hsb, lld), it stays on one strong L host (ceb 0.98, hsb 0.81) or it avoids the neighbour
   language better than ZS (lld: PL in L 0.63 vs ZS 0.37; the main other language of ZS is deu 0.34, of PL
   it is ita 0.14).
4. Fetched-page AUC (base score vs verified, each arm's own fetches, D26-B medians): ZS 0.649, ZSL 0.795, JEV
   0.653, PL 0.576. This sample is biased (each arm sees only what it chose). Use it only as a hint.

## Paper paragraph (Q6)

> The per-language link scorer, trained on links from the label's own web data, did not reach the zero-shot
> scorer, and its gain over the breadth-first baseline was not significant. The diagnosis points to three causes.
> First, its training links are all in-site links from few sites (typically two to eight effective sites), and
> these sites are disjoint from the crawl sites; the scorer can learn site-specific URL tokens instead of the
> language. Second, it sees only the target URL and the anchor text. It has no view of the language of the
> source page or of the text around the link, which are the strongest zero-shot signals. On the labels where it
> lost most, it fetched a much larger share of the dominant neighbour language than the zero-shot scorer (for
> example 40 % versus 11 % German for Lower Sorbian, 60 % versus 13 % Latvian for Latgalian). Third, its
> failures are large: for one label it put almost all of its budget on a single off-language site and ended
> with under 1 % of the zero-shot V. Larger training sets go with better results, but with nine labels this
> trend is only descriptive. These results agree with our earlier offline finding that own-language data helps
> only when it covers many sites.

## Strongest evidence

1. pfl single-site trap with flat scores (T4, `results/fetch_traces.tsv` row pfl_Latn PL): 0.978 of fetches on one
   off-language site, median score 0.081 vs 0.083, V 30 vs ZS 3377. Strong for this label. It is one label only.
2. Neighbour-language over-fetch on dsb, ltg, bew and pfl (T4), together with the missing inputs of PL (design
   7.4; the first zero-shot runs importance). Medium strength: the link between input and fetch is plausible but not tested by an
   ablation.
3. Training data is in-site only, from few sites, site-disjoint from the test bed, with almost no Wikipedia (T3).
   Medium strength: it is consistent with the own-data curve, but the own-data curve predicts only 4 of 7 small-site labels right.

Weak or mixed:
- Training size: rho 0.5 to 0.7 with positives, n 9 or 10, no test.
- the own-data curve prediction: right in direction, weak at label level.
- PL is not uniformly weak: it is at or above ZS on 4 of 9 D26-B labels. Without pfl, the median PL/ZS is 0.982.

## Caveats

- T3 counts before the store rule; T1 counts after the full host rule. The PL model metadata
  (`results/trained_scorer_models.json`, `n_lines`) gives the line count of the real training file.
- Host names are `site` approximations (`src/host_split.py`). "www." is removed in the traces.
- the first zero-shot runs importance uses feature set v1, not the final zero-shot model.
- Fetched-page AUC uses each arm's own fetches. It is not an AUC on a shared link set.
- The traces are from seed 0 only (the main runs).
- No ablation was run (for example PL plus source-page language). The causes above are a diagnosis, not a proof.
