# Stored-copy-pilot: results

Date: 2026-11-01. Branch `stored-copy-pilot`. Labels: bre_Latn, ike_Cans, chv_Cyrl.
Design: Section 12.5. All numbers come from `results/budget_pilot.json`, which `the pilot summary script (not shipped)` writes from the store and the run files. Peak RSS comes from the watchdog logs (`lrl-crawl-data/dev_split/batch1/logs/wd_*.log`).

Note: CN is a smoke test only. The models in `models/scorer_map.json` were not trained with the host split of Section 12.5. Some test hosts can be in their training data. Do not read the CN numbers as a result.

## 1. Sample (`scripts/build_needs_live_web/sample_sites.py`, seed 34)

Bins are by the number of GlotCC pages per host: [1,10), [10,100), [100,inf). The sample takes 8 hosts per bin, or all hosts if a bin has fewer than 8. There are 3 seed URLs per host.

| Label | GlotCC hosts | Hosts per bin | Median / max host size | Sampled hosts | Seeds |
|---|---|---|---|---|---|
| bre_Latn | 330 | 255 / 62 / 13 | 2 / 4,574 | 24 (8/8/8) | 64 |
| ike_Cans | 136 | 114 / 22 / 0 | 2 / 46 | 16 (8/8/0) | 39 |
| chv_Cyrl | 62 | 40 / 16 / 6 | 3 / 2,672 | 22 (8/8/6) | 54 |

Source: `sample` per label in the JSON, and `data/dev_split/batch1/sample.json`.

Reason for the sample size: 8 hosts per bin gives each size class the same weight. Without this, the many 1-page hosts would make up most of the sample. With about 24 hosts per label, the site phase of one label takes about 1.1 to 1.5 h at 1 s per host. This is small enough for a pilot, and large enough to show how big the large hosts are.

## 2. Store size

| Label | Site rows | Site 2xx (N_L) | Hosts with pages | Hosts at cap 2000 | One-hop rows | One-hop netlocs | Verified L (site) | Verified L, unique text | Verified L (one-hop) | File (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| bre_Latn | 31,749 | 22,265 | 23 | 11 | 22,276 | 5,629 | 10,289 | 7,344 | 176 | 623 |
| ike_Cans | 10,610 | 9,923 | 16 | 3 | 5,031 | 1,412 | 803 | 424 | 2 | 232 |
| chv_Cyrl | 34,943 | 27,698 | 20 | 15 | 17,334 | 4,096 | 13,271 | 11,437 | 97 | 854 |
| Total | 77,302 | 59,886 | 59 | 29 | 44,641 | 11,137 | 24,363 | 19,205 | 275 | 1,710 |

Total rows: 121,943 (one row per redirect hop). Store directory: 1.77 GB (`du -sb`). Gzipped bodies: bre 539 MB, ike 195 MB, chv 759 MB. Source: `labels.<L>.store` and `totals`.

"Verified L" = GlotLID label L, confidence >= 0.7, status < 400. The post-filter runs in each replay (Section 7.3).

Hosts that hit the cap (source: `site_phase.hit_cap`):
- bre_Latn: br.wikipedia.org, br.m.wikipedia.org, br.m.wikisource.org, br.m.wiktionary.org, bretagne-et-diversite.net, brezhoneg.org, devri.bzh, www.brezhoneg.bzh, www.preder.net, www.rkb.bzh, www.teatr-brezhonek.bzh.
- ike_Cans: proudlyindigenouscrafts.com, www.dfo-mpo.gc.ca, www.nwb-oen.ca.
- chv_Cyrl: as.chv.su, bat1-batyr.moy.su, chuv.cap.ru, creativesociety.com, cv.m.wikipedia.org, en.chuvash.org, eo.chuvash.su, kasalen.ru, nsportal.ru, samah.chv.su, suvargazeta.ru, www.chuvash.org, www.nbchr.ru, xn--80ad7bbk5c.xn--p1ai, xn--e1aaatdp0e.xn--p1ai.

The capped hosts have many more URLs in the queue at the cap (`site_phase.overflow_hit_cap`), for example br.wikipedia.org 85,264, nsportal.ru 36,647, samah.chv.su 23,969. These sites are much larger than the cap.

One-hop phase: 171,493 (bre), 9,740 (ike) and 84,936 (chv) candidate URLs. The cap of 25 per netlocation per label took 20,954 / 4,053 / 15,492 of them. Source: `labels.<L>.onehop_phase`.

## 3. Build run time and resources

| Phase | Wall time | Requests | Robots-blocked | Errors | Peak RSS |
|---|---|---|---|---|---|
| Site, bre_Latn | 4,062 s | 31,753 | 2,795 | 11 | 310 MB |
| Site, chv_Cyrl | 4,951 s | 34,943 | 1,580 | 258 | 276 MB |
| Site, ike_Cans | 5,528 s | 10,610 | 1 | 18 | 138 MB |
| One-hop (3 labels) | 2,129 s | 43,740 (+12,981 robots.txt) | 2,502 | 2,564 | 1,370 MB |
| Label (GlotLID, 2 passes) | 1,237 s | - | - | - | 3,028 MB |

The three site phases ran at the same time. Wall time of the full build: 5,528 + 2,129 + 1,237 = 8,894 s (2.5 h). Source: `site_phase.seconds`, `site_phase.stats`, `onehop_phase`, `label_phase`, `totals`.

## 4. Replays (real loop crawler, seed scope, 1 worker, share 0.5)

Budget = ceil(0.5 x N_L). V at a share is read from the prefix of the 0.5 run. The prefix check shows that this is the same as a run with the smaller budget (Section 6).

| Label | Budget at 50% | Arm | Boundary rate at 50% | V@10% | V@25% | V@50% | Digest |
|---|---|---|---|---|---|---|---|
| bre_Latn | 11,133 | B (FIFO) | 0.655 | 785 | 1,180 | 1,983 | c63d99b198c9 |
| bre_Latn | 11,133 | CN (smoke test) | 0.803 | 534 | 1,002 | 1,335 | ba9fd8c4890d |
| bre_Latn | 11,133 | ORACLE | 0.037 | 1,621 | 3,806 | 7,221 | 22194e316627 |
| ike_Cans | 4,962 | B (FIFO) | 0.002 | 246 | 321 | 414 | fb2753f2dc2a |
| ike_Cans | 4,962 | CN (smoke test) | 0.422 | 336 | 400 | 403 | b0b9ff26a9b0 |
| ike_Cans | 4,962 | ORACLE | 0.000 | 382 | 399 | 423 | f369dfe1aa04 |
| chv_Cyrl | 13,849 | B (FIFO) | 0.235 | 2,089 | 3,951 | 7,378 | 19c955ceb5f4 |
| chv_Cyrl | 13,849 | CN (smoke test) | 0.801 | 644 | 1,451 | 2,571 | 7c2e90450449 |
| chv_Cyrl | 13,849 | ORACLE | 0.049 | 2,620 | 6,428 | 10,823 | a588eb981c24 |

Source: `runs[*]` (`V_at_share`, `boundary_rate`, `digest`). ORACLE is crawler C with a scorer that reads the store labels (`src.store.OracleScorer`). It shows how much V the store holds for a good crawler. It is not a crawler that we can use on the live web.

### Boundary rate by share (prefix of the 0.5 run)

| Label | Arm | 5% | 10% | 25% | 50% |
|---|---|---|---|---|---|
| bre_Latn | B | 0.145 | 0.388 | 0.656 | 0.655 |
| bre_Latn | CN | 0.533 | 0.638 | 0.720 | 0.803 |
| bre_Latn | ORACLE | 0.000 | 0.000 | 0.000 | 0.037 |
| ike_Cans | B | 0.000 | 0.000 | 0.000 | 0.002 |
| ike_Cans | CN | 0.000 | 0.000 | 0.193 | 0.422 |
| ike_Cans | ORACLE | 0.000 | 0.000 | 0.000 | 0.000 |
| chv_Cyrl | B | 0.002 | 0.001 | 0.240 | 0.235 |
| chv_Cyrl | CN | 0.703 | 0.760 | 0.785 | 0.801 |
| chv_Cyrl | ORACLE | 0.000 | 0.000 | 0.000 | 0.049 |

Source: `runs[*].boundary_detail.boundary_rate_at_share`.

All misses in all runs are on hosts that hit the cap (`misses_on_capped_hosts` = `misses`). Hosts under the cap have no misses. So the closed world holds for hosts that are fully stored, and it does not hold for capped hosts.

Main misses (source: `boundary_detail.top_hosts`, as fetches / misses):
- bre B: br.wikipedia.org 8,232 / 6,808. FIFO spends 74% of the budget on this host.
- bre CN: br.wikipedia.org 5,072 / 4,464; brezhoneg.org 2,373 / 2,171.
- chv CN: as.chv.su 9,730 / 7,923; cv.m.wikipedia.org 3,187 / 2,581.
- ike CN: www.dfo-mpo.gc.ca 2,461 / 1,929.

Causes:
1. The sites are much larger than the cap (see the queue sizes in Section 2). A crawler that spends more than the cap on one host must miss.
2. The builder fetches each host in its own BFS order. The crawler follows its own order (global FIFO or scores), and links between hosts change this order. So even B leaves the BFS ball of the builder.
3. The builder counted robots-blocked URLs against the cap. So capped hosts keep fewer pages than the cap (br.wikipedia.org: 1,424 pages with status 2xx in 1,496 rows).
4. CN goes deep into a few large hosts. This gives a high boundary rate at all shares.

## 5. Determinism

| Check | Runs | Result |
|---|---|---|
| Repeat | B ike r1 vs r2 | equal digest |
| Repeat | CN bre r1 vs r2 | equal digest |
| Repeat | CN chv r1 vs r2 | equal digest |
| Repeat | ORACLE ike r1 vs r2 | equal digest |
| Prefix | B ike share 0.1 vs share 0.5 (r1, r2), first 993 fetches | equal |
| Prefix | CN ike share 0.1 vs share 0.5, first 993 fetches | equal |

Source: `determinism_checks`. The digest is a SHA-1 of the ordered fetch records (URL, status, error).

## 6. Invalid runs and the frozen-store rule

The first replays ran while the one-hop and label phases wrote to the stores. SQLite then returned "database is locked". The crawler recorded this as a failed fetch with error `OperationalError` (bre CN 56, bre ORACLE 20, bre B 5, chv B 152). We found this because two CN bre runs did not agree (first difference at fetch 16). These runs are in `lrl-crawl-data/dev_split/batch1/runs_invalid/` and are not in the tables.

Fix: the store files are now read-only (chmod a-w). The replay compares the store fingerprint before and after the run, and stops with an error if the store changed or if any fetch had a store error. All runs in the tables passed this check. Design 12.5 has this as a new rule ("Frozen store").

## 7. Extrapolation to 50 labels

Mean of the 3 pilot labels x 50 (source: `totals.extrapolation_50_labels`):
- Rows: about 2.03 M. Requests: about 2.24 M.
- Store size: about 28.5 GB.
- Fetch time: one label takes 1.1 to 1.5 h for the site phase (the slowest host sets the time, at 1 s per request). The one-hop phase took 2,129 s for 3 labels, and labeling took 1,237 s for 3 labels. If 10 labels run at the same time: about 5 x 1.5 h (site) + 10 h (one-hop, scaled by netlocations) + 6 h (labeling) = about 23 h. If 3 labels run at the same time, as in the pilot: about 25 h (site) + 10 h + 6 h = about 41 h.

Doubts about the extrapolation:
- bre and chv have many large hosts. Many panel labels are smaller (like ike). So the mean can be too high.
- The store is about 5 to 9 x larger than the target in Section 12.5 (230,820 to 384,700 fetches).
- /home had 28 GB free when the one-hop phase started. A 28.5 GB store does not fit with the 15 GB free-disk limit. The full build needs a smaller cap, a smaller one-hop cap, or a different disk.

## 8. Recommendations

1. Cap accounting (rule added to design 12.5): the cap counts only fetches that spend crawler budget. Robots-blocked URLs do not count. Change `scripts/build_needs_live_web/build_store.py` (`fetched[o] += 1` for robots-blocked URLs) before the full build.
2. Boundary on capped hosts. No share in the pilot makes the CN boundary small on bre and chv (0.53 at 5%). A smaller share helps B only. The lead must select one of these options (a decision, not done here):
   - a. Closed graph: the replay shows the crawler only links to URLs in the store. A link to an unstored URL on a capped host is removed at extraction. The world is then the stored graph. It is the same for all crawlers, but it is not the live web.
   - b. Larger cap only for the few giant hosts (for example 10,000), and keep the measured boundary.
   - c. Exclude hosts above the cap from the sample, and report this as a limit.
3. Budget share. At a 50% share, ike saturates: the store has 424 unique verified ike pages, and CN and ORACLE reach about 400 at 25%. Recommend a share of 10% of N_L (bre 2,227, ike 993, chv 2,770). At 10%, ORACLE has no misses on any label, and B has 0.39 / 0.00 / 0.00.
4. Cap: keep 2,000 per host for the full build with options 2a or 2c. With option 2b, the store becomes larger (Section 7).
5. Frozen store (rule added to design 12.5).

## 9. Open doubts

- Hosts that block: robots.txt blocked 2,795 URLs on bre and 1,580 on chv in the site phase, and 2,502 in the one-hop phase. One sampled bre host (24 sampled, 23 with pages) and two sampled chv hosts (22 sampled, 20 with pages) have no stored pages.
- Very large sites: Wikimedia hosts and news portals dominate B (FIFO). The result of B depends on how these hosts are capped.
- One-hop share: only 275 verified L pages are on one-hop hosts (1.1% of all verified L pages). The cap of 25 per netlocation took only 12% of the bre candidates. In the stored world, cross-host discovery has a small value.
- BFS bias: the builder order is BFS, like B. This can favor B over scoring crawlers that go deep.
- Body reduction: inline base64 data URIs of 200 characters or more are removed from 4,673 bodies (`reduced`). The link targets do not change, but the stored body is not byte-equal to the live page.
- CN is a smoke test only (no host split).
- The live check (authenticity point 4) is not done in this pilot.
